from src.utils.exebench import ExebenchEvaluator
from src.utils.prompt import decomp_header_source_prompt, decomp_identifier_dict_prompt, build_header_source_target
from scripts.create_base_training_pairs import extract_input_data_and_header
import warnings
import re 
import json
from typing import Dict, Any, Optional
import traceback
import logging
logger = logging.getLogger(__name__)

def decomp_fun_regex(decomp_fun):
    all_matches = re.findall("FUN_[0-9a-f]+", decomp_fun)
    if len(all_matches) > 0:
        return list(set(all_matches))
    else:
        return []
    
def get_decomp_data_regex(decomp_fun):
    all_matches = re.findall("DAT_[0-9a-f]+", decomp_fun)
    if len(all_matches) > 0:
        return list(set(all_matches))
    else:
        return []


def map_decomp_identifiers_to_syms(stripped_decomp_identifiers, unstripped_sym_dict): 
    mapping = {}
    for stripped_identifier in stripped_decomp_identifiers: 
        found = False
        for unstripped_sym_dict_identifier, d in unstripped_sym_dict.items(): 
            hex_addr = d['hex_addr']
            lower_addr = hex_addr.lstrip("0")
            
            if stripped_identifier.endswith(lower_addr): 
                mapping[stripped_identifier] = unstripped_sym_dict_identifier
                found = True
                break
        if not found: 
            warnings.warn(f"Warning didnt find mapping for {stripped_identifier}")
    return mapping


def get_mapping_from_decomp_fun(stripped_decomp_fun, orig_symtab_dict): 
    stripped_decomp_funs = decomp_fun_regex(stripped_decomp_fun)
    stripped_decomp_data = get_decomp_data_regex(stripped_decomp_fun)
    stripped_decomp_identifiers = stripped_decomp_funs + stripped_decomp_data
    return map_decomp_identifiers_to_syms(stripped_decomp_identifiers, orig_symtab_dict)

### this is generally not to be used, because all we want is the mapping, not the reconstructed function with replaced symbols
def replace_decomp_identifiers_with_syms(stripped_decomp_fun, unstripped_sym_dict): 
    stripped_decomp_funs = decomp_fun_regex(stripped_decomp_fun)
    stripped_decomp_data = get_decomp_data_regex(stripped_decomp_fun)
    stripped_decomp_identifiers = stripped_decomp_funs + stripped_decomp_data
    mapped_identifiers = map_decomp_identifiers_to_syms(stripped_decomp_identifiers, unstripped_sym_dict)
    for stripped_decomp_identifier, real_identifier in mapped_identifiers.items(): 
        stripped_decomp_fun = stripped_decomp_fun.replace(stripped_decomp_identifier, real_identifier)
        if f"_{real_identifier}" in stripped_decomp_fun: 
            stripped_decomp_fun = stripped_decomp_fun.replace(f"_{real_identifier}", real_identifier)
    return stripped_decomp_fun

    

def compile_decompile_mapping_pipeline(row: Dict[str, Any], 
                                       flags: str = "-lm -pipe", 
                                       optimize_level: str = "-O2", 
                                       override_data_type: Optional[str] = None,
                                       decompile_src_column: str = "decompile_source_-O0", 
                                       ## TODO: 
                                       # 1. we need to think about how we construct the target code
                                       # as we did for the target for fine-tuning / making training pairs 
                                       ## 2. then we put these into the prompt
                                       ) -> Dict[str, Any]:
    # compile_flags = f"{flags} {optimize_level}"
    ee = ExebenchEvaluator(row, save_cache=False)
    unstripped_binary_path = ee.compile_for_decompilation(
        optimize_level=optimize_level, compiler_flags=flags)
    
    func_range = ee.get_range(binary_path=unstripped_binary_path)
    
    unstripped_decompile_dict = ee.decompile_exebench_function(
        binary_path=unstripped_binary_path, 
        function_address=func_range['start'])
    
    all_syms = ee.parse_symtab(unstripped_binary_path)
    
    stripped_binary_path = ee.compile_for_decompilation(
        optimize_level=optimize_level, compiler_flags=flags, strip=True)
    
    stripped_decompile_dict = ee.decompile_exebench_function(
        binary_path=stripped_binary_path, 
        function_address=func_range['start'])
    
    stripped_decomp_mapping = get_mapping_from_decomp_fun(stripped_decompile_dict["source"], all_syms)
    # Note: Keys are decompiled identifiers, values are unstripped identifiers
    
    ## build prompts now 
    if "_data_type" in row:
        data_type = row["_data_type"]
    else:
        data_type = None 
    
    if override_data_type is not None:
        data_type = override_data_type
    else:
        data_type = data_type
    
    if data_type is None:
        raise ValueError("Data type is not set")
    
    if data_type == "synthetic":
        deps_col = "synth_deps"
    elif data_type == "real":
        deps_col = "real_deps"
    else:
        raise ValueError(f"Invalid data type: {data_type}")
    
    deps = row[deps_col]
    func_def = row["func_def"]
    
    deps_first_target = build_header_source_target(deps, func_def, "deps_first", remove_redundant_deps=True)
    
    decompiled_source, decompiled_header = extract_input_data_and_header(row, decompile_src_column)
    
    decomp_header_source_prompt_str = decomp_header_source_prompt(
        decompiled_header=decompiled_header, 
        decompiled_source=decompiled_source, 
        goal_condition_label=None)
    
    decompiled_identifier_dict_prompt_str = decomp_identifier_dict_prompt(
        decompiled_header=decompiled_header, 
        decompiled_source=decompiled_source, 
        predicted_code=deps_first_target, 
        goal_condition_label=None)
    
    return {
        "decomp_header_source_prompt_str": decomp_header_source_prompt_str, # not used but kept for completeness
        "decomp_identifier_dict_prompt_str": decompiled_identifier_dict_prompt_str, # this is the prompt we want to use
        "stripped_decomp_mapping": stripped_decomp_mapping, # this is the target code that we want to predict (keys are stripped identifiers, values are unstripped identifiers)
        "stripped_decomp_mapping_str": json.dumps(stripped_decomp_mapping),
        "unstripped_sym_dict": all_syms,
    }
    
    
PROMPT_FOR_LLM = """
# Here are some examples of mapping source code identifiers to canonicalized decompiled identifiers: 

# here are the inputs
{EXAMPLE_1_PROMPT}

# here is the target dictionary
{EXAMPLE_1_DICT}

# here are the inputs
{EXAMPLE_2_PROMPT}

# here is the target dictionary
{EXAMPLE_2_DICT}

# here are the inputs
{EXAMPLE_3_PROMPT}

# here is the target dictionary
{EXAMPLE_3_DICT}

# now please predict the mapping for the following inputs:
{INPUT_PROMPT}
"""


