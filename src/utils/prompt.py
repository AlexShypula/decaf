from typing import Optional, List
from src.utils.asm_dist import canonicalize_assembly
import difflib 
import re
import json
import logging
import traceback

logger = logging.getLogger(__name__)

def clean_decompiled_source(decompiled_source: str) -> str:
    """Clean decompiled source code"""
    # Remove all comments
    decompiled_source = re.sub(r'/\*.*?\*/', '', decompiled_source, flags=re.DOTALL)
    decompiled_source = re.sub(r'//.*?\n', '', decompiled_source, flags=re.DOTALL)
    # Remove all empty lines
    decompiled_source = re.sub(r'\n\n+', '\n', decompiled_source, flags=re.DOTALL)
    # Remove all lines that only contain whitespace
    decompiled_source = re.sub(r'^\s*$', '', decompiled_source, flags=re.MULTILINE)
    return decompiled_source


DECOMPILED_HEADER_LINES_TO_REMOVE = ['typedef unsigned char undefined;',
 'typedef unsigned char byte;',
 'typedef unsigned char dwfenc;',
 'typedef unsigned int dword;',
 'typedef unsigned long qword;',
 'typedef unsigned int uint;',
 'typedef unsigned char undefined1;',
 'typedef unsigned int undefined4;',
 'typedef unsigned long undefined8;',
 'typedef unsigned short word;',
 'typedef unsigned long long unkbyte9;',
 'typedef unsigned long long unkbyte10;',
 'typedef unsigned long long unkbyte11;',
 'typedef unsigned long long unkbyte12;',
 'typedef unsigned long long unkbyte13;',
 'typedef unsigned long long unkbyte14;',
 'typedef unsigned long long unkbyte15;',
 'typedef unsigned long long unkbyte16;',
 'typedef unsigned long long unkuint9;',
 'typedef unsigned long long unkuint10;',
 'typedef unsigned long long unkuint11;',
 'typedef unsigned long long unkuint12;',
 'typedef unsigned long long unkuint13;',
 'typedef unsigned long long unkuint14;',
 'typedef unsigned long long unkuint15;',
 'typedef unsigned long long unkuint16;',
 'typedef long long unkint9;',
 'typedef long long unkint10;',
 'typedef long long unkint11;',
 'typedef long long unkint12;',
 'typedef long long unkint13;',
 'typedef long long unkint14;',
 'typedef long long unkint15;',
 'typedef long long unkint16;',
 'typedef float unkfloat1;',
 'typedef float unkfloat2;',
 'typedef float unkfloat3;',
 'typedef double unkfloat5;',
 'typedef double unkfloat6;',
 'typedef double unkfloat7;',
 'typedef long double unkfloat9;',
 'typedef long double unkfloat11;',
 'typedef long double unkfloat12;',
 'typedef long double unkfloat13;',
 'typedef long double unkfloat14;',
 'typedef long double unkfloat15;',
 'typedef long double unkfloat16;',
 'typedef void BADSPACEBASE;',
 'typedef void code;',
 '// C99 lacks bool, define it as byte for C-only output',
 '#if !defined(__cplusplus) && !defined(NO_BOOL)',
 'typedef unsigned char bool;',
 '#endif']


PSYCHE_C_REDUNDANT_DEPS = ['#define NULL ((void*)0)', 
'typedef unsigned long size_t;  // Customize by platform.', 
'typedef long intptr_t; typedef unsigned long uintptr_t;', 
'typedef long scalar_t__;  // Either arithmetic or pointer type.', 
'/* By default, we understand bool (as a convenience). */', 
'typedef int bool;', '#define false 0', '#define true 1']


def clean_decompiled_header(decompiled_header: str) -> str:
    """Clean the decompiled header"""
    ## first remove comments
    decompiled_header = clean_decompiled_source(decompiled_header)
    decompiled_header_split_lines = decompiled_header.split("\n")
    new_lines = []
    for line in decompiled_header_split_lines:
        # canoncalize whitespace in line 
        line = re.sub(r'\s+', ' ', line.strip())
        if line in DECOMPILED_HEADER_LINES_TO_REMOVE:
            continue
        else:
            new_lines.append(line)
    return "\n".join(new_lines)
    
## based on LLM4Decomp
def decomp_create_prompt(input_data: str, input_type: str, opt_level: str = "O0") -> str:
    """Create a prompt for the LLM based on input type - exactly matching original research"""
    opt_level = clean_dash_from_opt_level(opt_level)
    if input_type == "decompiled_source" or input_type == "decompile.source":
        # For decompiled code (pseudo code)
        before = "# This is the decompiled code:\n"
        after = "\n# What is the source code?\n"
        prompt = before + input_data.strip() + after
    elif input_type == "disassembly":
        # For assembly code - handle optimization levels like original research
        opts = {
            "O0": "# This is the assembly code:\n",
            "O1": "# This is the assembly code:\n", 
            "O2": "# This is the assembly code:\n",
            "O3": "# This is the assembly code:\n",
        }
        after = "\n# What is the source code?\n"
        before = opts.get(opt_level, "# This is the assembly code:\n")
        prompt = before + input_data.strip() + after
    else:
        raise ValueError(f"Unsupported input type: {input_type}")
    
    return prompt

def clean_dash_from_opt_level(opt_level: Optional[str]) -> Optional[str]:
    """Clean the dash from the opt level"""
    if isinstance(opt_level, str):
        return opt_level.replace("-", "")
    else:
        return opt_level

## edit based prompting 
def _edit_create_prompt(decompiled_input: str, 
                              ghidra_input: Optional[str] = None, 
                              reference_asm: Optional[str] = None, 
                              asm_diff: Optional[str] = None, 
                              opt_level: Optional[str] = None, 
                              compiler_errors: Optional[str] = None, 
                              c_dist: Optional[float] = None, 
                              goal_condition_label: Optional[str] = None) -> str:
    """Create a prompt for the LLM based on input type - exactly matching original research"""
    if asm_diff and (reference_asm is None or opt_level is None): 
        raise ValueError("reference_asm and opt_level are required if asm_diff is provided")
    
    opt_level = clean_dash_from_opt_level(opt_level)
    
    prompt = "# This is the decompiled code to edit:\n"
    prompt += decompiled_input.strip()
    
    if ghidra_input: 
        prompt += "# This is the Ghidra decompiled code:\n" 
        prompt += ghidra_input.strip()
    
    if asm_diff: 
        prompt += f"\n# This is the reference assembly for {opt_level}:\n"
        prompt += reference_asm.strip()
        prompt += f"\n# This is the assembly difference for {opt_level}:\n"
        prompt += asm_diff.strip()
    if compiler_errors: 
        prompt += "\n# This is the compiler errors:\n"
        prompt += compiler_errors.strip()
    if c_dist: 
        prompt += "\n# This is the idiomaticness of the decompiled code:\n"
        prompt += c_dist.strip()
    if goal_condition_label:
        prompt += f"\n# Decompile Level to Achieve: {goal_condition_label}\n"
        
    return prompt

def make_diff(ref_str: str, gen_str: str) -> str:
    """Make a diff string from two strings"""
    diff_str = difflib.unified_diff(ref_str.split("\n"), gen_str.split("\n"))
    return "\n".join(diff_str)
    
def edit_create_prompt(decompiled_input: str, 
                       ghidra_input: Optional[str] = None,
                              reference_asm: Optional[str] = None, 
                              decompile_asm: Optional[str] = None, 
                              opt_level: Optional[str] = None, 
                              compiler_errors: Optional[str] = None, 
                              c_dist: Optional[float] = None, 
                              goal_condition_label: Optional[str] = None) -> str:
    """Create a prompt for the LLM based on input type - exactly matching original research"""
    if decompile_asm and (opt_level is None or reference_asm is None): 
        raise ValueError("opt_level and reference_asm are required if decompile_asm is provided")
    
    if decompile_asm: 
        reference_asm = canonicalize_assembly(reference_asm)
        decompile_asm = canonicalize_assembly(decompile_asm)
        asm_diff = make_diff(reference_asm, decompile_asm)
    else: 
        asm_diff = None
        
    prompt = _edit_create_prompt(decompiled_input, ghidra_input, reference_asm, asm_diff, opt_level, compiler_errors, c_dist, goal_condition_label)
    
    return prompt


def _c_dist_prompt(ghidra_input: str, 
                  decompiled_input: str, 
                  reference_asm: Optional[str] = None, 
                  asm_diff: Optional[str] = None, 
                  opt_level: Optional[str] = None, 
                  compiler_errors: Optional[str] = None) -> str:
    
    prompt = "# This is the decompiled code to rate:\n"
    prompt += decompiled_input.strip()
    prompt += "# This is the original ghidra decompiled code:\n"
    prompt += ghidra_input.strip()
    if reference_asm:
        prompt += f"# This is the reference assembly for {opt_level}:\n"
        prompt += reference_asm.strip()
    if asm_diff:
        prompt += f"# This is the assembly difference for {opt_level}:\n"
        prompt += asm_diff.strip()
    if compiler_errors:
        prompt += "# This is the compiler errors for the decompiled code:\n"
        prompt += compiler_errors.strip()
    return prompt


def c_dist_prompt(ghidra_input: str, 
                  decompiled_input: str, 
                  reference_asm: Optional[str] = None, 
                  decompiled_asm: Optional[str] = None,
                  opt_level: Optional[str] = None, 
                  compiler_errors: Optional[str] = None) -> str:
    """Create a prompt for the LLM based on input type - exactly matching original research"""
    
    if reference_asm and opt_level:
        asm_diff = make_diff(reference_asm, decompiled_asm)
    else:
        asm_diff = None
        
    prompt = _c_dist_prompt(ghidra_input, decompiled_input, reference_asm, asm_diff, opt_level, compiler_errors)
    
    return prompt

def _asm_diff_prompt(reference_asm: str, 
                     decompiled_asm: str, 
                     asm_diff: str, 
                     ghidra_input: Optional[str] = None, 
                     decompiled_input: Optional[str] = None, 
                     use_diff: bool = True, 
                     split: Optional[str] = None) -> str: 
    prompt = "# This is the reference assembly:\n"
    prompt += reference_asm.strip() + "\n"
    if split: 
        prompt += f"# Split: {split}\n"
    if use_diff: 
        prompt += "# This is the assembly difference:\n"
        prompt += asm_diff.strip()
    else: 
        prompt += "# This is the decompiled assembly:\n"
        prompt += decompiled_asm.strip() + "\n"
    if ghidra_input: 
        assert decompiled_input is not None, "decompiled_input is required if ghidra_input is provided"
        prompt += "# This is the Ghidra decompiled code:\n"
        prompt += ghidra_input.strip() + "\n"
        prompt += "# This is the decompiled code:\n"
        prompt += decompiled_input.strip() 
    return prompt


def asm_diff_prompt(reference_asm: str, 
                    decompiled_asm: str, 
                    ghidra_input: Optional[str] = None, 
                    decompiled_input: Optional[str] = None, 
                    use_diff: bool = True, 
                    split: Optional[str] = None) -> str: 
    reference_asm = canonicalize_assembly(reference_asm)
    decompiled_asm = canonicalize_assembly(decompiled_asm)
    if use_diff:
        asm_diff = make_diff(reference_asm, decompiled_asm)
    else:
        asm_diff = None
    prompt = _asm_diff_prompt(reference_asm, decompiled_asm, asm_diff, ghidra_input, decompiled_input, use_diff, split)
    return prompt






def extract_c_function(response: str, stop_sequences: List[str] = None) -> str:
    """Extract C function code from LLM response"""
    
    # First, truncate at stop sequences if provided
    if stop_sequences:
        for stop_seq in stop_sequences:
            if stop_seq in response:
                response = response.split(stop_seq)[0]
    
    # Look for code between ```c and ``` or similar patterns
    patterns = [
        r'```c\s*\n(.*?)\n```',
        r'```\s*\n(.*?)\n```', 
        r'```c(.*?)```',
        r'```(.*?)```'
    ]
    
    for pattern in patterns:
        match = re.search(pattern, response, re.DOTALL)
        if match:
            return match.group(1).strip()
    
    # If no code blocks found, try to extract function-like content
    # Look for patterns like "type functionname(" 
    lines = response.split('\n')
    function_lines = []
    in_function = False
    brace_count = 0
    
    for line in lines:
        # Check if this looks like a function definition
        if not in_function and re.search(r'\w+\s+\w+\s*\([^)]*\)\s*\{?', line):
            in_function = True
            function_lines.append(line)
            brace_count += line.count('{') - line.count('}')
        elif in_function:
            function_lines.append(line)
            brace_count += line.count('{') - line.count('}')
            if brace_count <= 0 and '}' in line:
                break
    
    if function_lines:
        return '\n'.join(function_lines).strip()
    
    # Last resort: return the whole response
    return response.strip()


def decomp_header_source_prompt(decompiled_header: str, decompiled_source: str, goal_condition_label: Optional[str] = None) -> str:
    prompt = "# This is the decompiled header:\n"
    prompt += decompiled_header.strip() + "\n"
    prompt += "# This is the decompiled source:\n"
    prompt += decompiled_source.strip() + "\n"
    prompt += "\n# What is the source code?\n"
    if goal_condition_label:
        prompt += f"# Goal Condition Label: {goal_condition_label}\n"
    return prompt


def decomp_identifier_dict_prompt(decompiled_header: str, decompiled_source: str, predicted_code: str, goal_condition_label: Optional[str] = None) -> str:
    prompt = decomp_header_source_prompt(decompiled_header, decompiled_source, goal_condition_label)
    prompt += predicted_code.strip() + "\n"
    prompt += f"// What is the identifier mapping\n" 
    return prompt 


def clean_redundant_deps(header: str) -> str:
    """Clean the redundant dependencies"""
    new_lines = []
    for line in header.split("\n"):
        if line.strip() in PSYCHE_C_REDUNDANT_DEPS:
            continue
        else:
            new_lines.append(line)
    return "\n".join(new_lines)


def add_psyche_c_deps(header: str) -> str:
    """Add the psyche c dependencies to the header"""
    new_deps = "\n".join(PSYCHE_C_REDUNDANT_DEPS)
    return f"{new_deps}\n{header}"


def build_header_source_target(header: str, source: str, 
                             strategy: str = "deps_first", 
                             remove_redundant_deps: bool = False) -> str:
    assert strategy in ["deps_first", "source_first", "serialize_dict"] 
    
    if remove_redundant_deps:
        header = clean_redundant_deps(header)
    
    match strategy:
        case "deps_first":
            return f"// Deps\n{header}\n// Source\n{source}"  
        case "source_first":
            return f"// Source\n{source}\n// Deps\n{header}"
        case "serialize_dict":
            return json.dumps({"deps": header, "source": source}, indent=4)
        case _:
            raise ValueError(f"Invalid strategy: {strategy}")
    
    
def reformat_header_source_pair(header_source_pair: str, 
                                strategy: str = "deps_first") -> str:
    assert strategy in ["deps_first", "source_first", "serialize_dict"] 
    ## parse the output and reformat it into deps first format 
    match strategy:
        case "deps_first":
            return header_source_pair 
        case "source_first":
            if "// Deps\n" not in header_source_pair:
                logger.warning(f"Header source pair does not contain // Deps\n: {header_source_pair}")
                return header_source_pair
            else:
                try: 
                    deps = header_source_pair.split("// Deps\n")[0]
                    source = header_source_pair.split("// Deps\n")[1]
                    return build_header_source_pair(deps, source, "deps_first")
                except Exception as e:
                    logger.warning(f"Failed to parse header_source_pair: {traceback.format_exc()}")
                    return header_source_pair
        case "serialize_dict":
            try: 
                d = json.loads(header_source_pair)
                return build_header_source_pair(d["deps"], d["source"], "deps_first")
            except Exception as e:
                logger.warning(f"Failed to parse header_source_pair: {traceback.format_exc()}")
                return header_source_pair
        case _:
            raise ValueError(f"Invalid strategy: {strategy}")
        
def modify_prompt_for_udt(prompt: str): 
    new_prompt = f"#Decompile for UDT\n{prompt}"
    return new_prompt


def split_header_source_pair(header_source_pair: str, strategy: str = "deps_first", verbose: bool = False) -> str:
    assert strategy in ["deps_first", "source_first", "serialize_dict"] 
    match strategy:
        case "deps_first":
            try: 
                return header_source_pair.split("// Source\n")[0], header_source_pair.split("// Source\n")[1]
            except Exception as e:
                if verbose:
                    logger.warning(f"Failed to split header_source_pair: for header_source_pair: {header_source_pair} with traceback: {traceback.format_exc()}")
                return "", header_source_pair
        case "source_first":
            try: 
                return header_source_pair.split("// Deps\n")[1], header_source_pair.split("// Deps\n")[0]
            except Exception as e:
                if verbose:
                    logger.warning(f"Failed to split header_source_pair: for header_source_pair: {header_source_pair} with traceback: {traceback.format_exc()}")
                return "", header_source_pair
        case "serialize_dict":
            try: 
                return json.loads(header_source_pair)
            except Exception as e:
                if verbose:
                    logger.warning(f"Failed to split header_source_pair: for header_source_pair: {header_source_pair} with traceback: {traceback.format_exc()}")
                return "", header_source_pair
        case _:
            raise ValueError(f"Invalid strategy: {strategy}")
        
## From Idioms: https://github.com/squaresLab/idioms/blob/master/idioms/hf.py#L47-L48        
DECOMPILED_ORIG_SEP = "@@"

def decomp_create_idioms_prompt(canon_decompiled_code: str) -> str: 
    return canon_decompiled_code + DECOMPILED_ORIG_SEP 