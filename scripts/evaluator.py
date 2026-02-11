#!/usr/bin/env python
"""
Evaluator Script for LLM-generated C Functions

This script evaluates LLM-generated C functions from inference.py using the ExeBench
evaluation framework to test functional correctness.

# Example config.yaml:
# input_jsonl: "my_results.jsonl"
# output_dir: "eval_out"
# generations_column: "generations"
# data_type: "synthetic"
# compiler_flags: "-fno-inline -fkeep-static-functions -fno-builtin -lm -pipe"
# limit: null
# start_from: 0
# debug: false
# n_jobs: 4
"""

import json
import logging
import os
import sys
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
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
from src.utils.prompt import split_header_source_pair, add_psyche_c_deps, build_header_source_target
from src.utils.idioms_process import parse_idioms_prediction

# Add the src directory to the path to import ExebenchEvaluator
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from src.utils.exebench import ExebenchEvaluator

def setup_logging(debug=False, log_file=None):
    level = logging.DEBUG if debug else logging.INFO
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    root_logger.handlers.clear()
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)
    if log_file:
        file_handler = logging.FileHandler(log_file, mode='w')
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)

def load_jsonl(input_path: str) -> List[Dict[str, Any]]:
    """Load a JSONL file into a list of dicts."""
    rows = []
    with open(input_path, 'r') as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows

@dataclass
class EvalConfig:
    input_jsonl: str
    output_dir: str
    generations_column: str
    data_type: str = "synthetic"
    compiler_flags: str = "-fno-inline -fkeep-static-functions -fno-builtin -lm -pipe"
    limit: Optional[int] = None
    start_from: int = 0
    debug: bool = False
    n_jobs: int = 4
    shuffle: bool = False
    save_filtered_results: bool = False
    store_decompiled_output: bool = False
    max_generations: Optional[int] = None
    save_cache: bool = False
    c: bool = False
    skip_execution: bool = False 
    eval_stripped_bytes: bool = True 
    function_name_strategy: str = "reference"
    extract_deps_strategy: str = None
    # use the following for all no_redundant stripped models (we removed these redundant psyche-c deps)
    add_psyche_c_deps: bool = False
    # use the following flag for stripped {valid/test}_real evaluation to use the reference function name for execution
    # this is because we need to paste-in the ref func name into the function name for linkage for execution 
    exec_use_ref_func_name: bool = False
    eval_stripped_bytes: bool = False
    use_exebench_deps: bool = True 
    parse_idioms_prediction: bool = False
    
def process_row(row, args: EvalConfig):
    reference_output = row.get("reference_output")
    
    if "decompile" in args.generations_column and ".source" in args.generations_column:
        generations_column = args.generations_column.replace(".source", "")
        ghidra_no_header = True 
    else: 
        generations_column = args.generations_column
        ghidra_no_header = False
        
    generations = row.get(generations_column, [])
    
    # Handle ghidra decompilation format (dict with header/source) - wrap in list
    if "decompile" in args.generations_column:
        if isinstance(generations, dict) and 'header' in generations and 'source' in generations:
            generations = [generations]  # Wrap single ghidra result in a list
        elif generations is None:
            logging.warning(f"Row has None in ghidra column {args.generations_column}")
            return {}
    
    if isinstance(generations, str):
        generations = [generations]
    if not isinstance(generations, list):
        logging.warning(f"Row has no list in column {args.generations_column}")
        return {}
    
    if args.max_generations:
        generations = generations[:args.max_generations]
        
    row_results = {}
    # row_results["number_of_generations"] = len(generations)
    for gen_idx, gen in enumerate(generations):
        idx_result = {}
        try:
            # import pdb; pdb.set_trace()
            evaluator = ExebenchEvaluator(row, save_cache=args.save_cache)
            # this is for ghidra evals only
            if "decompile" in args.generations_column: 
                if ghidra_no_header:
                    deps = None
                    gen = gen['source']
                else:
                    deps = gen['header']
                    gen = gen['source']
            elif args.parse_idioms_prediction:
                # gen = parse_idioms_prediction(gen, deps_strategy=args.extract_deps_strategy)
                idioms_dict = parse_idioms_prediction(gen)
                deps = idioms_dict['header']
                gen = idioms_dict['source']
            elif args.extract_deps_strategy:
                deps, gen = split_header_source_pair(gen, args.extract_deps_strategy, verbose=args.debug)
            else: 
                deps = None
            if args.add_psyche_c_deps:
                deps = add_psyche_c_deps(deps)
            
            eval_result = evaluator.evaluate(
                decompiled_func=gen,
                reference_output=reference_output,
                data_type=args.data_type,
                compiler_flags=args.compiler_flags, 
                skip_execution=args.skip_execution,
                eval_stripped_bytes=args.eval_stripped_bytes,
                function_name_strategy=args.function_name_strategy,
                # override_deps=deps,
                decompiled_deps=deps, 
                use_exebench_deps=args.use_exebench_deps,
                exec_use_ref_func_name=args.exec_use_ref_func_name,
            )
            compilation_failed = eval_result.get("compilation_failed", False)
            run_failed = eval_result.get("run_failed", False)
            io_correct = eval_result.get("io_correct", False)
            io_percentage = eval_result.get("io_percentage", 0.0)
            asm_distance = eval_result.get("asm_dist", float('inf'))
            c_distance = eval_result.get("c_dist", float('inf'))
            
            reloc_norm_dist = eval_result.get("reloc_norm_dist", float('inf'))
            object_norm_dist = eval_result.get("object_norm_dist", float('inf'))
            reloc_norm_stripped_dist = eval_result.get("stripped_reloc_norm_dist", float('inf'))
            object_norm_stripped_dist = eval_result.get("stripped_norm_dist", float('inf'))
            
            # Raw edit distances (no relocation masking)
            raw_norm_dist = eval_result.get("raw_norm_dist", float('inf'))
            raw_exact_match = eval_result.get("raw_exact_match", False)
            stripped_raw_norm_dist = eval_result.get("stripped_raw_norm_dist", float('inf'))
            stripped_raw_exact_match = eval_result.get("stripped_raw_exact_match", False)
            
            reloc_exact_match = eval_result.get("reloc_exact_match", False)
            object_exact_match = eval_result.get("object_exact_match", False)
            reloc_exact_match_stripped = eval_result.get("stripped_reloc_exact_match", False)
            object_exact_match_stripped = eval_result.get("stripped_object_exact_match", False)
            
            
            error_type = None
            if compilation_failed:
                error_type = "compilation_failed"
            elif run_failed:
                error_type = "run_failed"
            elif not io_correct:
                error_type = "functional_incorrect"
            else:
                error_type = "success"
            idx_result["error_type"] = error_type
            idx_result["compilation_failed"] = compilation_failed
            idx_result["run_failed"] = run_failed
            idx_result["io_correct"] = io_correct
            idx_result["io_percentage"] = io_percentage
            idx_result["asm_dist"] = asm_distance
            idx_result["c_dist"] = c_distance
            idx_result["asm_dist_exact_match"] = asm_distance == 0
            idx_result["reference_func_asm"] = eval_result.get("reference_func_asm")
            idx_result["generated_func_asm"] = eval_result.get("decompiled_func_asm")
            idx_result["reference_func"] = eval_result.get("reference_func")
            idx_result["generated_func"] = eval_result.get("decompiled_func")
            idx_result["compilation_errors"] = eval_result.get("compilation_errors")
            idx_result["runtime_errors"] = eval_result.get("runtime_errors")
            idx_result["reloc_norm_dist"] = reloc_norm_dist
            idx_result["object_norm_dist"] = object_norm_dist
            idx_result["reloc_norm_stripped_dist"] = reloc_norm_stripped_dist
            idx_result["object_norm_stripped_dist"] = object_norm_stripped_dist
            idx_result["raw_norm_dist"] = raw_norm_dist
            idx_result["raw_exact_match"] = raw_exact_match
            idx_result["stripped_raw_norm_dist"] = stripped_raw_norm_dist
            idx_result["stripped_raw_exact_match"] = stripped_raw_exact_match
            idx_result["reloc_exact_match"] = reloc_exact_match
            idx_result["object_exact_match"] = object_exact_match
            idx_result["reloc_exact_match_stripped"] = reloc_exact_match_stripped
            idx_result["object_exact_match_stripped"] = object_exact_match_stripped
            
            idx_result["compile_and_link_failed"] = eval_result.get("compile_and_link_failed")
            idx_result["compile_and_link_errors"] = eval_result.get("compile_and_link_errors")
            idx_result["run_failed"] = eval_result.get("run_failed")
            idx_result["runtime_errors"] = eval_result.get("runtime_errors")
            idx_result["reexecute_failed"] = eval_result.get("reexecute_failed")
            
            idx_result["hexdump_ref_bytes"] = eval_result.get("hexdump_ref_bytes")
            idx_result["hexdump_decompiled_object_bytes"] = eval_result.get("hexdump_decompiled_object_bytes")
            idx_result["hexdump_ref_object_bytes"] = eval_result.get("hexdump_ref_object_bytes")
            idx_result["hexdump_stripped_ref_object_bytes"] = eval_result.get("hexdump_stripped_ref_object_bytes")
            idx_result["hexdump_stripped_decompiled_object_bytes"] = eval_result.get("hexdump_stripped_decompiled_object_bytes")
            
            # Stripped reference binary fields
            idx_result["stripped_ref_hexdump_bytes"] = eval_result.get("stripped_ref_hexdump_bytes")
            
            # Disassembly fields
            idx_result["decompiled_object_disassembly"] = eval_result.get("decompiled_object_disassembly")
            idx_result["stripped_ref_disassembly"] = eval_result.get("stripped_ref_disassembly")
            idx_result["stripped_decompiled_object_disassembly"] = eval_result.get("stripped_decompiled_object_disassembly")
            
            
            if args.store_decompiled_output:
                idx_result["decompiled_output"] = eval_result.get("decompiled_output")
                # Assert that we're actually storing the decompiled_output
                assert "decompiled_output" in idx_result, f"decompiled_output not stored in idx_result for {row.get('fname', 'unknown')}"
            ## Let's not include the output to save space, but we could always modify if desired for feedback
            # idx_result["reference_output"] = eval_result.get("reference_output")
            # idx_result["decompiled_output"] = eval_result.get("decompiled_output")
            row_results[gen_idx] = idx_result
        except Exception as e:
            # if args.debug:
            #     traceback.print_exc()
            # else:
            logging.error(f"Error evaluating {row['fname']}: {e} with traceback: {traceback.format_exc()}")
            continue
        finally:
            try:
                evaluator.clear_cache()
            except Exception as e:
                logging.error(f"Failed to clear cache for {row['fname']}: {e}")
    return row_results

def compute_best_of_n_stats(all_results, output_dir):
    """Compute best-of-N statistics for compilation, runtime, io_correct, and io_percentage."""
    # all_results: list of row_results dicts (each maps gen_idx to result dict)
    max_generations = 0
    n_empty_results = 0
    n_invalid_results = 0
    for row_results in all_results:
        if not isinstance(row_results, dict):
            logging.critical(f"Row results is not a dict: {row_results}")
            n_invalid_results += 1
            continue
        if not row_results:
            n_empty_results += 1
            continue
        max_idx = max((int(k) for k in row_results.keys() if str(k).isdigit()), default=-1)
        if max_idx + 1 > max_generations:
            max_generations = max_idx + 1
    
    if n_empty_results > 0:
        logging.warning(f"Skipping {n_empty_results} rows with empty results (no generations evaluated)")
    if n_invalid_results > 0:
        logging.warning(f"Skipping {n_invalid_results} rows with invalid (non-dict) results")

    best_of_n_stats = {}
    for N in range(1, max_generations + 1):
        n_rows = 0
        n_compile = 0
        n_compile_and_link = 0
        n_runtime = 0
        n_io = 0
        n_found_asm_zero = 0
        n_found_reloc_exact_match = 0
        n_found_object_exact_match = 0
        n_found_stripped_reloc_exact_match = 0
        n_found_stripped_object_exact_match = 0
        n_found_raw_exact_match = 0
        n_found_stripped_raw_exact_match = 0
        io_percentages = []
        asm_distances = []
        c_distances = []
        reloc_distances = []
        object_distances = []
        stripped_reloc_distances = []
        stripped_object_distances = []
        raw_distances = []
        stripped_raw_distances = []
        for row_results in all_results:
            if not isinstance(row_results, dict):
                logging.critical(f"Row results is not a dict: {row_results}")
                continue
            n_rows += 1
            found_compile = False
            found_compile_and_link = False
            found_runtime = False
            found_io = False
            found_asm_zero = False 
            found_reloc_exact_match = False
            found_object_exact_match = False
            found_stripped_reloc_exact_match = False
            found_stripped_object_exact_match = False
            found_raw_exact_match = False
            found_stripped_raw_exact_match = False
            best_io_percentage = 0.0
            best_asm_distance = float('inf')
            best_c_distance = float('inf')
            best_reloc_distance = float('inf')
            best_object_distance = float('inf')
            best_stripped_reloc_distance = float('inf')
            best_stripped_object_distance = float('inf')
            best_raw_distance = float('inf')
            best_stripped_raw_distance = float('inf')
            # Sort keys to ensure consistent "first N" selection (handle both string and int keys)
            available_keys = sorted(row_results.keys(), key=lambda x: int(x) if str(x).isdigit() else float('inf'))
            for i, key in enumerate(available_keys[:N]):
                res = row_results.get(key)
                if res is None:
                    continue
                if not res.get("compilation_failed", True):
                    found_compile = True
                if not res.get("compile_and_link_failed", True):
                    found_compile_and_link = True
                if not res.get("run_failed", True):
                    found_runtime = True
                if res.get("io_correct", False):
                    found_io = True
                if res.get("asm_dist", float('inf')) == 0:
                    found_asm_zero = True
                if res.get("reloc_exact_match", False):
                    found_reloc_exact_match = True
                if res.get("object_exact_match", False):
                    found_object_exact_match = True
                if res.get("reloc_exact_match_stripped", False):
                    found_stripped_reloc_exact_match = True
                if res.get("object_exact_match_stripped", False):
                    found_stripped_object_exact_match = True
                if res.get("raw_exact_match", False):
                    found_raw_exact_match = True
                if res.get("stripped_raw_exact_match", False):
                    found_stripped_raw_exact_match = True
                best_io_percentage = max(best_io_percentage, res.get("io_percentage", 0.0))
                best_asm_distance = min(best_asm_distance, res.get("asm_dist", float('inf')))
                best_c_distance = min(best_c_distance, res.get("c_dist", float('inf')))
                best_reloc_distance = min(best_reloc_distance, res.get("reloc_norm_dist", float('inf')))
                best_object_distance = min(best_object_distance, res.get("object_norm_dist", float('inf')))
                best_stripped_reloc_distance = min(best_stripped_reloc_distance, res.get("reloc_norm_stripped_dist", float('inf')))
                best_stripped_object_distance = min(best_stripped_object_distance, res.get("object_norm_stripped_dist", float('inf')))
                best_raw_distance = min(best_raw_distance, res.get("raw_norm_dist", float('inf')))
                best_stripped_raw_distance = min(best_stripped_raw_distance, res.get("stripped_raw_norm_dist", float('inf')))
            if found_compile:
                n_compile += 1
            if found_compile_and_link:
                n_compile_and_link += 1
            if found_runtime:
                n_runtime += 1
            if found_io:
                n_io += 1
            if found_asm_zero:
                n_found_asm_zero += 1
            if found_reloc_exact_match:
                n_found_reloc_exact_match += 1
            if found_object_exact_match:
                n_found_object_exact_match += 1
            if found_stripped_reloc_exact_match:
                n_found_stripped_reloc_exact_match += 1
            if found_stripped_object_exact_match:
                n_found_stripped_object_exact_match += 1
            if found_raw_exact_match:
                n_found_raw_exact_match += 1
            if found_stripped_raw_exact_match:
                n_found_stripped_raw_exact_match += 1
            io_percentages.append(best_io_percentage)
            asm_distances.append(best_asm_distance)
            c_distances.append(best_c_distance)
            reloc_distances.append(best_reloc_distance)
            object_distances.append(best_object_distance)
            stripped_reloc_distances.append(best_stripped_reloc_distance)
            stripped_object_distances.append(best_stripped_object_distance)
            raw_distances.append(best_raw_distance)
            stripped_raw_distances.append(best_stripped_raw_distance)
        best_of_n_stats[N] = {
            "n_rows": n_rows,
            "compile_success_rate": n_compile / n_rows if n_rows else 0,
            "compile_and_link_success_rate": n_compile_and_link / n_rows if n_rows else 0,
            "runtime_success_rate": n_runtime / n_rows if n_rows else 0,
            "io_success_rate": n_io / n_rows if n_rows else 0,
            "asm_zero_success_rate": n_found_asm_zero / n_rows if n_rows else 0,
            "reloc_exact_match_success_rate": n_found_reloc_exact_match / n_rows if n_rows else 0,
            "object_exact_match_success_rate": n_found_object_exact_match / n_rows if n_rows else 0,
            "stripped_reloc_exact_match_success_rate": n_found_stripped_reloc_exact_match / n_rows if n_rows else 0,
            "stripped_object_exact_match_success_rate": n_found_stripped_object_exact_match / n_rows if n_rows else 0,
            "raw_exact_match_success_rate": n_found_raw_exact_match / n_rows if n_rows else 0,
            "stripped_raw_exact_match_success_rate": n_found_stripped_raw_exact_match / n_rows if n_rows else 0,
            "mean_best_io_percentage": sum(io_percentages) / len(io_percentages) if io_percentages else 0,
            "mean_best_asm_distance": sum(asm_distances) / len(asm_distances) if asm_distances else 0,
            "mean_best_c_distance": sum(c_distances) / len(c_distances) if c_distances else 0, 
            "mean_best_reloc_distance": sum(reloc_distances) / len(reloc_distances) if reloc_distances else 0,
            "mean_best_object_distance": sum(object_distances) / len(object_distances) if object_distances else 0,
            "mean_best_stripped_reloc_distance": sum(stripped_reloc_distances) / len(stripped_reloc_distances) if stripped_reloc_distances else 0,
            "mean_best_stripped_object_distance": sum(stripped_object_distances) / len(stripped_object_distances) if stripped_object_distances else 0,
            "mean_best_raw_distance": sum(raw_distances) / len(raw_distances) if raw_distances else 0,
            "mean_best_stripped_raw_distance": sum(stripped_raw_distances) / len(stripped_raw_distances) if stripped_raw_distances else 0,
        }
    # Save to JSON
    out_json = os.path.join(output_dir, "best_of_n_stats.json")
    with open(out_json, 'w') as f:
        json.dump(best_of_n_stats, f, indent=2)
    # Save to CSV
    df = pd.DataFrame.from_dict(best_of_n_stats, orient='index')
    out_csv = os.path.join(output_dir, "best_of_n_stats.csv")
    df.to_csv(out_csv)
    # Save to YAML
    out_yaml = os.path.join(output_dir, "best_of_n_stats.yaml")
    with open(out_yaml, 'w') as f:
        yaml.safe_dump(best_of_n_stats, f)
    print("\nBest-of-N statistics (first 5 N):")
    for N in range(1, min(6, max_generations + 1)):
        stats = best_of_n_stats[N]
        print(f"N={N}: compile={stats['compile_success_rate']:.2%}, runtime={stats['runtime_success_rate']:.2%}, io={stats['io_success_rate']:.2%}, mean_io%={stats['mean_best_io_percentage']:.1f}")
    print(f"Full best-of-N stats saved to: {out_json}, {out_csv}, {out_yaml}")

# tqdm_joblib context manager for joblib+progress bar integration
@contextlib.contextmanager
def tqdm_joblib(tqdm_object):
    import joblib
    class TqdmBatchCompletionCallback(joblib.parallel.BatchCompletionCallBack):
        def __call__(self, *args, **kwargs):
            tqdm_object.update(n=self.batch_size)
            return super().__call__(*args, **kwargs)

    old_batch_callback = joblib.parallel.BatchCompletionCallBack
    joblib.parallel.BatchCompletionCallBack = TqdmBatchCompletionCallback
    try:
        yield tqdm_object
    finally:
        joblib.parallel.BatchCompletionCallBack = old_batch_callback
        tqdm_object.close()

import argparse
def main():
    # Read config from YAML
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_path", type=str, default="config.yaml")
    parser.add_argument("--best_of_n_stats_only", action="store_true", default=False)
    
    parser_args = parser.parse_args()
    
    config_path = parser_args.config_path
    if not os.path.exists(config_path):
        print("Config file 'config.yaml' not found. Please create it. Example config:\n")
        print("""input_jsonl: "my_results.jsonl"
output_dir: "eval_out"
generations_column: "generations"
data_type: "synthetic"
compiler_flags: "-fno-inline -fkeep-static-functions -fno-builtin -lm -pipe"
limit: null
start_from: 0
debug: false
n_jobs: 4
save_filtered_results: false
""")
        return
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    args = EvalConfig(**config)
    
    if "decompile" in args.generations_column: 
        logging.warning("If 'decompile' is in the generations column, we assume it is ghidra decompilation!!!!!!")
    
    if not parser_args.best_of_n_stats_only:
    

        os.makedirs(args.output_dir, exist_ok=True)
        log_file = os.path.join(args.output_dir, "evaluation.log")
        setup_logging(debug=getattr(args, 'debug', False), log_file=log_file)
        logger = logging.getLogger(__name__)
        logger.info(f"Starting evaluation of input {args.input_jsonl}")
        logger.info(f"Output directory: {args.output_dir}")
        logger.info(f"Generations column: {args.generations_column}")
        logger.info(f"Compiler flags: {args.compiler_flags}")
        logger.info(f"Data type: {args.data_type}")
        logger.info(f"n_jobs: {args.n_jobs}")
        logger.info(f"shuffle: {args.shuffle}")
        logger.info(f"skip_execution: {args.skip_execution}")
        logger.info(f"eval_stripped_bytes: {args.eval_stripped_bytes}")
        logger.info(f"extract_deps_strategy: {args.extract_deps_strategy}")

        # Load input JSONL
        logger.info("Loading input JSONL...")
        rows = load_jsonl(args.input_jsonl)
        if "decompile" in args.generations_column:
            assert isinstance(rows[0], dict), "Rows should be a dictionary if decompile is in the generations column (Ghidra decompilation)!"
        if args.shuffle:
            random.seed(42)
            random.shuffle(rows)
        if args.limit:
            rows = rows[args.start_from:args.start_from + args.limit]
        else:
            rows = rows[args.start_from:]
        logger.info(f"Loaded {len(rows)} rows from input JSONL")
        if not rows:
            logger.error("No rows found in input JSONL")
            return

        # Save evaluation configuration
        config_save = dict(config)
        config_save["start_time"] = datetime.now().isoformat()
        with open(os.path.join(args.output_dir, "evaluation_config.yaml"), 'w') as f:
            yaml.dump(config_save, f)

        # Evaluate each row/generation in parallel with tqdm_joblib progress bar
        logger.info("Starting parallel evaluation...")
        with tqdm_joblib(tqdm(total=len(rows), desc="Evaluating rows")) as progress_bar:
            # all_results = Parallel(n_jobs=args.n_jobs, prefer="threads", return_as="generator")(
                all_results = Parallel(n_jobs=args.n_jobs, prefer="processes")(
                delayed(process_row)(row, args) for row in rows
            )
            
        for result, row in zip(all_results, rows):
            row["results"] = result
            
        if args.save_filtered_results:
            new_rows = []
            for row in rows:
                _results = row["results"]
                if any(r.get("error_type") == "success" for r in _results.values()):
                    new_rows.append(row)
            with open(os.path.join(args.output_dir, "filtered_results.jsonl"), 'w') as f:
                for row in new_rows:
                    f.write(json.dumps(row) + "\n")
            logger.info(f"Saved filtered {len(new_rows)} results to {os.path.join(args.output_dir, 'filtered_results.jsonl')}")

        # Save all results as JSONL
        output_jsonl = os.path.join(args.output_dir, "detailed_results.jsonl")
        with open(output_jsonl, 'w') as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        logger.info(f"Saved all evaluation results to {output_jsonl}")
        
        all_results = [r["results"] for r in rows]
        # import pdb; pdb.set_trace()

        # # calculate summary statistics
        # n_eval = sum(len(r) for r in all_results if isinstance(r, dict))
        # n_compiled_success = sum(
        #     1 for r in all_results if isinstance(r, dict) and any(not v.get("compilation_failed", True) for v in r.values())
        # )
        # n_runtime_success = sum(
        #     1 for r in all_results if isinstance(r, dict) and any(not v.get("run_failed", True) for v in r.values())
        # )
        # n_io_success = sum(
        #     1 for r in all_results if isinstance(r, dict) and any(v.get("io_correct", False) for v in r.values())
        # )
        # summary_stats = {
        #     "n_eval": n_eval,
        #     "n_compiled_success": n_compiled_success,
        #     "n_runtime_success": n_runtime_success,
        #     "n_io_success": n_io_success,
        # }
        # with open(os.path.join(args.output_dir, "summary_stats.json"), 'w') as f:
        #     json.dump(summary_stats, f, indent=2)
        # logger.info(f"Saved summary statistics to {os.path.join(args.output_dir, 'summary_stats.json')}")
        
    else: 
        logger = logging.getLogger(__name__)
        logger.info(f"Computing best-of-N statistics only for {args.output_dir}")
        all_rows = [] 
        with open(os.path.join(args.output_dir, "detailed_results.jsonl"), 'r') as f:
            for line in f:
                all_rows.append(json.loads(line))
        all_results = [r["results"] for r in all_rows]
        
    # calculate summary statistics
    n_eval = sum(len(r) for r in all_results if isinstance(r, dict))
    n_compiled_success = sum(
        1 for r in all_results if isinstance(r, dict) and any(not v.get("compilation_failed", True) for v in r.values())
    )
    n_runtime_success = sum(
        1 for r in all_results if isinstance(r, dict) and any(not v.get("run_failed", True) for v in r.values())
    )
    n_io_success = sum(
        1 for r in all_results if isinstance(r, dict) and any(v.get("io_correct", False) for v in r.values())
    )
    summary_stats = {
        "n_eval": n_eval,
        "n_compiled_success": n_compiled_success,
        "n_runtime_success": n_runtime_success,
        "n_io_success": n_io_success,
    }
    with open(os.path.join(args.output_dir, "summary_stats.json"), 'w') as f:
        json.dump(summary_stats, f, indent=2)
    logger.info(f"Saved summary statistics to {os.path.join(args.output_dir, 'summary_stats.json')}")
    
    # Compute and save best-of-N statistics
    compute_best_of_n_stats(all_results, args.output_dir)

if __name__ == "__main__":
    main() 