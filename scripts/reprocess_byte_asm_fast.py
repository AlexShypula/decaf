

import json
import logging
import os
import sys
from pathlib import Path
from typing import Optional, Union
import traceback
from datetime import datetime
from collections import Counter
import pandas as pd
import yaml
from dataclasses import dataclass, field
from joblib import Parallel, delayed
from tqdm import tqdm
import contextlib
import random
import copy
from hexdump2 import hexdump
from scripts.driver import setup_logging, tqdm_joblib
import argparse
import subprocess

# Add the src directory to the path to import ExebenchEvaluator
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from src.utils.exebench import ExebenchEvaluator

setup_logging(debug=True, log_file="reprocess_byte_asm_fast.log")
logger = logging.getLogger(__name__)

def load_jsonl(input_path):
    """Load a JSONL file into a list of dicts."""
    rows = []
    with open(input_path, 'r') as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows

@dataclass
class Config:
    # Support both single file and list of files
    input_jsonl: Union[str, list]
    extract_ref_bytes: bool = False  # disabled by default for fast mode
    data_type: Union[str, list] = "synthetic"
    use_ref_deps: bool = True # don't use if the model was trained to emit deps or they're somewhere else 
    ref_optimization_levels: list = field(default_factory=lambda: ["-O0", "-O2"])
    optimization_levels: list = field(default_factory=lambda: ["-O0", "-O2"])
    compiler_flags: str = "-lm -pipe"
    output_jsonl: Union[str, list] = None
    n_jobs: int = 1
    start_from: Optional[int] = None
    limit: Optional[int] = None
    debug: bool = False
    generations_column: str = "generations"
    compiler_type: str = "gcc"

    
    def _resolve_unions(self, value):
        if isinstance(value, str):
            return [value]
        return value
    
    def get_input_jsonl(self):
        return self._resolve_unions(self.input_jsonl)
    
    def get_output_jsonl(self):
        return self._resolve_unions(self.output_jsonl)
    
    def get_data_type(self):
        return self._resolve_unions(self.data_type)
    
    
## logic 

## Row processor 
## 1. if we do ref bytes
## a. get the executable
## b. extract bytes + disas 
## c. strip then extract bytes + disas 

## 2. for the generations we then need to 
## a. compile to object (use the ref_deps if provided otherwise raise a NotImplemetedError)
## b. extract the bytes
## c. get the disas 
## d. get the stripped bytes (should be the same)
## e. get the disas for the stripped bytes 

## for the generations we'd just add those back to the results column as new fields 


def process_row(row, config):
    """Process a single row of the input data
    
    FAST VERSION: Only uses obtain_object_bytes, skips evaluate_byte_dist
    This avoids the expensive full binary compilation in evaluate_byte_dist.
    """
    logger = logging.getLogger(__name__)
    
    ee = ExebenchEvaluator(row, save_cache=False)
    
    if config.extract_ref_bytes:
        ## 1. get the executable
        for optimization_level in config.optimization_levels:
            try:
                executable = ee.compile_for_decompilation(optimize_level=optimization_level, compiler_flags="-lm -pipe")
                func_range = ee.get_range(binary_path=executable)
                bytes = ee.get_bytes_by_range(executable=executable, func_range=func_range)
                disas = ee.get_disassembly_by_range(executable=executable, func_range=func_range)
                row[f"ref_bytes_{optimization_level}"] = bytes
                row[f"ref_disas_{optimization_level}"] = disas
            
                stripped_executable = ee.compile_for_decompilation(optimize_level=optimization_level, compiler_flags="-lm -pipe", strip=True)
                bytes = ee.get_bytes_by_range(executable=stripped_executable, func_range=func_range)
                disas = ee.get_disassembly_by_range(executable=stripped_executable, func_range=func_range)
                row[f"stripped_ref_bytes_{optimization_level}"] = bytes
                row[f"stripped_ref_disas_{optimization_level}"] = disas
            except Exception as e:
                logger.error(f"Failed to extract stripped ref bytes for {row['fname']} at {optimization_level}: {e}")
                
    ## 2. extract bytes + disas (FAST: only object compilation, no evaluate_byte_dist)
    
    new_results = {}
    for idx, result_dict in row["results"].items():
        new_result = copy.deepcopy(result_dict)
        
        extracted_decompiled_func = new_result["generated_func"]
        matching_generation = row[config.generations_column][int(idx)]
        assert extracted_decompiled_func in matching_generation, f"Extracted decompiled function {extracted_decompiled_func} is not in matching generation {matching_generation}"
        
        for optimization_level in config.optimization_levels:
            try:
                if config.use_ref_deps:
                    eval_result = ee.evaluate_byte_dist(
                        data_type=config.data_type,
                        decompiled_func=extracted_decompiled_func,
                        eval_stripped_bytes=True,
                        use_exebench_deps=True,
                        compiler_flags=f"{config.compiler_flags} {optimization_level}",
                        object_compiler_type=config.compiler_type,
                        return_disassembly=True,
                        override_func_name=row["fname"]
                    )
                else:
                    # use the full matching generation which should contain the deps
                    eval_result = ee.evaluate_byte_dist(
                        data_type=config.data_type,
                        decompiled_func=matching_generation,
                        eval_stripped_bytes=True,
                        use_exebench_deps=False,
                        compiler_flags=f"{config.compiler_flags} {optimization_level}",
                        object_compiler_type=config.compiler_type,
                        return_disassembly=True,
                        override_func_name=row["fname"]
                    )
                
                # Extract all fields from evaluate_byte_dist result
                new_result[f"{config.compiler_type}_object_compilation_failed_{optimization_level}"] = eval_result["compilation_failed"]
                new_result[f"{config.compiler_type}_object_compilation_errors_{optimization_level}"] = eval_result["compilation_errors"]
                
                # Distance metrics
                new_result[f"{config.compiler_type}_reloc_edit_distance_{optimization_level}"] = eval_result["reloc_edit_distance"]
                new_result[f"{config.compiler_type}_object_edit_distance_{optimization_level}"] = eval_result["object_edit_distance"]
                new_result[f"{config.compiler_type}_reloc_norm_dist_{optimization_level}"] = eval_result["reloc_norm_dist"]
                new_result[f"{config.compiler_type}_object_norm_dist_{optimization_level}"] = eval_result["object_norm_dist"]
                new_result[f"{config.compiler_type}_reloc_exact_match_{optimization_level}"] = eval_result["reloc_exact_match"]
                new_result[f"{config.compiler_type}_object_exact_match_{optimization_level}"] = eval_result["object_exact_match"]
                
                # Stripped distance metrics
                new_result[f"{config.compiler_type}_stripped_object_edit_distance_{optimization_level}"] = eval_result["stripped_object_edit_distance"]
                new_result[f"{config.compiler_type}_stripped_norm_dist_{optimization_level}"] = eval_result["stripped_norm_dist"]
                new_result[f"{config.compiler_type}_stripped_reloc_edit_distance_{optimization_level}"] = eval_result["stripped_reloc_edit_distance"]
                new_result[f"{config.compiler_type}_stripped_reloc_norm_dist_{optimization_level}"] = eval_result["stripped_reloc_norm_dist"]
                new_result[f"{config.compiler_type}_stripped_reloc_exact_match_{optimization_level}"] = eval_result["stripped_reloc_exact_match"]
                new_result[f"{config.compiler_type}_stripped_object_exact_match_{optimization_level}"] = eval_result["stripped_object_exact_match"]
                
                # Hexdump bytes
                new_result[f"{config.compiler_type}_hexdump_decompiled_object_bytes_{optimization_level}"] = eval_result["hexdump_decompiled_object_bytes"]
                new_result[f"{config.compiler_type}_hexdump_stripped_decompiled_object_bytes_{optimization_level}"] = eval_result["hexdump_stripped_decompiled_object_bytes"]
                
                # Disassembly
                new_result[f"{config.compiler_type}_decompiled_object_disassembly_{optimization_level}"] = eval_result["decompiled_object_disassembly"]
                new_result[f"{config.compiler_type}_stripped_decompiled_object_disassembly_{optimization_level}"] = eval_result["stripped_decompiled_object_disassembly"]
                
                # Raw bytes and reloc_dict
                new_result[f"{config.compiler_type}_decompiled_object_bytes_{optimization_level}"] = eval_result["decompiled_object_bytes"]
                new_result[f"{config.compiler_type}_decompiled_object_reloc_dict_{optimization_level}"] = eval_result["decompiled_object_reloc_dict"]
                
            except Exception as e:
                logger.error(f"Failed to evaluate byte dist for {row['fname']} idx={idx} at {optimization_level}: {e}")
                new_result[f"{config.compiler_type}_object_compilation_failed_{optimization_level}"] = True
                new_result[f"{config.compiler_type}_object_compilation_errors_{optimization_level}"] = str(e)
            
            
        new_results[idx] = new_result
    
    row["results"] = new_results
        
    try: 
        ee.clear_cache()
    except Exception as e:
        logger.error(f"Failed to clear cache for {row['fname']}: {e}")
        
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_path", type=str, default="config.yaml")
    args = parser.parse_args()
    config_path = args.config_path
    if not os.path.exists(config_path):
        print("Config file 'config.yaml' not found. Please create it. Example config:\n")
        print("""input_jsonl: "results.jsonl"
output_jsonl: "results_byte_asm.jsonl"
debug: false
""")
        return
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)      
        
    config = Config(**config)
    
    input_files = config.get_input_jsonl()
    
    for i, (input_jsonl, data_type, output_jsonl) in enumerate(zip(input_files, config.get_data_type(), config.get_output_jsonl())):
        
        df_to_process = pd.read_json(input_jsonl, lines=True)
        df_to_process = df_to_process[df_to_process["results"] != {}]
        rows = df_to_process.to_dict(orient="records")
        # cut off with limit / start_from
        if config.limit:
            rows = rows[:config.limit]
        if config.start_from:
            rows = rows[config.start_from:]
        
        with tqdm_joblib(tqdm(total=len(rows), desc=f"Processing df {i+1} of {len(input_files)}", file=sys.stderr)) as pbar:
            for result in Parallel(n_jobs=config.n_jobs, prefer="processes", return_as="generator_unordered")(delayed(process_row)(row, config) for row in rows):
                if result is not None:
                    with open(output_jsonl, "a") as f:
                        f.write(json.dumps(result, default=str) + "\n")
                sys.stderr.flush()
                    
    logger.info(f"Processing completed!")
    
    
if __name__ == "__main__":
    main()
