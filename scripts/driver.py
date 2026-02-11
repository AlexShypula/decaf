#!/usr/bin/env python
from datasets import load_dataset
from src.utils.exebench import ExebenchEvaluator
import json
import pprint
import argparse
import logging
import time
import traceback
import multiprocessing as mp
from multiprocessing import Pool
import pandas as pd
from functools import partial
import sys
import threading
import os
import contextlib
import joblib
from tqdm import tqdm
import functools
import copy
from datasets import Dataset

# DECOMPILE_BINARY_FLAGS = ["-O0", "-O2"]
# DECOMPILE_STRIP_BINARY_FLAGS = [] ## CURRENTLY NOT DECOMPILING STRIPPED BINARIES


def check_no_space(s: str) -> bool:
    if s is None:
        return False
    return "no space" in s.lower()


def setup_logging(debug=False, log_file=None):
    """Setup logging configuration based on debug flag"""
    level = logging.DEBUG if debug else logging.INFO
    
    # Create formatters
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    
    # Get root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    
    # Clear any existing handlers
    root_logger.handlers.clear()
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)
    
    # File handler (if log_file is provided)
    if log_file:
        file_handler = logging.FileHandler(log_file, mode='w')
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)
    
    # Also configure the exebench logger specifically
    exebench_logger = logging.getLogger('src.utils.exebench')
    exebench_logger.setLevel(level)
    
    
def process_single_row(row_data, decompile_opt_flags, strip_decompile_opt_flags, get_reference_outputs=True):
    row, idx = row_data
    all_results = copy.deepcopy(row)
    all_results.update({
        "row_index": idx,
        "constructor_time": 0,
        "constructor_success": False,
        "constructor_error": None,
        "fname": row.get("fname", "unknown"),
        "func_signature": row.get("func_signature", None),
        "processed_at": time.time(),
        "overall_success": False,
        "total_test_cases": 0,
        "total_exe_cache_hits": 0,
        "total_storage_cache_hits": 0,
        "pct_exe_cache_hits": 0,
        "pct_storage_cache_hits": 0,
        "reference_output_compilation_time": 0,
        "reference_output_run_time": 0,
        "reference_output_total_time": 0,
        "reference_output_success": False,
        "reference_output_error": None,
        "reference_output": None,
        "reexecute_success": False,
    })
    # Prepopulate per-optimization-level fields
    for opt in ["-O0", "-O1", "-O2", "-O3"]:
        all_results[f"compile_for_decompile_time_{opt}"] = 0
        all_results[f"compile_for_decompile_success_{opt}"] = False
        all_results[f"compile_for_decompile_error_{opt}"] = None
        all_results[f"function_range_{opt}"] = None
        all_results[f"decompile_time_{opt}"] = 0
        all_results[f"decompile_{opt}"] = None
        all_results[f"decompile_success_{opt}"] = False
        all_results[f"decompile_error_{opt}"] = None
        all_results[f"disassembly_time_{opt}"] = 0
        all_results[f"disassembly_{opt}"] = None
        all_results[f"disassembly_success_{opt}"] = False
        all_results[f"disassembly_error_{opt}"] = None
        all_results[f"function_code_bytes_{opt}"] = None
        
        all_results[f"strip_compile_for_decompile_time_{opt}"] = 0
        all_results[f"strip_compile_for_decompile_success_{opt}"] = False
        all_results[f"strip_compile_for_decompile_error_{opt}"] = None
        all_results[f"strip_disassembly_time_{opt}"] = 0
        all_results[f"strip_disassembly_{opt}"] = None
        all_results[f"strip_disassembly_success_{opt}"] = False
        all_results[f"strip_disassembly_error_{opt}"] = None
        all_results[f"strip_decompile_time_{opt}"] = 0
        all_results[f"strip_decompile_{opt}"] = None
        all_results[f"strip_decompile_success_{opt}"] = False
        all_results[f"strip_decompile_error_{opt}"] = None

    logger = logging.getLogger(f"worker_{mp.current_process().name}")
    try:
        ee = None
        try:
            start_time = time.perf_counter()
            ee = ExebenchEvaluator(row)
            end_time = time.perf_counter()
            all_results["constructor_time"] = end_time - start_time
            all_results["constructor_success"] = True
            logger.debug(f"Constructor succeeded for {all_results['fname']}")
        except Exception as e:
            all_results["constructor_error"] = str(e)
            logger.error(f"Constructor failed for {all_results['fname']}: {e}")
            return all_results
        # unstripped binary
        binary_path = None
        for optimize_level in ["-O0", "-O1", "-O2", "-O3"]:
            try:
                start_time = time.perf_counter()
                binary_path = ee.compile_for_decompilation(optimize_level=optimize_level, compiler_flags="-lm -pipe")
                end_time = time.perf_counter()
                all_results[f"compile_for_decompile_time_{optimize_level}"] = end_time - start_time
                all_results[f"compile_for_decompile_success_{optimize_level}"] = True
                try:
                    all_results[f"function_range_{optimize_level}"] = ee.get_range(binary_path=binary_path)
                except Exception as e:
                    all_results[f"function_range_{optimize_level}"] = None
                    all_results[f"compile_for_decompile_error_{optimize_level}"] = f"Failed to get function range: {e}"
                    logger.debug(f"Failed to get function range for {all_results['fname']} at {optimize_level}: {e}")
                logger.debug(f"Compile for decompilation succeeded for {all_results['fname']}")
            except Exception as e:
                all_results[f"compile_for_decompile_error_{optimize_level}"] = str(e)
                logger.debug(f"Compile for decompilation failed for {all_results['fname']}: {e}")
            ## Only Decompile O0 and O2
            func_range = all_results.get(f"function_range_{optimize_level}")
            if binary_path is not None and optimize_level in decompile_opt_flags:
                if func_range is None:
                    all_results[f"decompile_error_{optimize_level}"] = "Function range is None, cannot decompile."
                    logger.debug(f"Decompilation failed for {all_results['fname']} at {optimize_level}: Function range is None.")
                else:
                    try:
                        start_time = time.perf_counter()
                        decompile = ee.decompile_exebench_function(binary_path, function_address=func_range['start'])
                        end_time = time.perf_counter()
                        all_results[f"decompile_time_{optimize_level}"] = end_time - start_time
                        all_results[f"decompile_{optimize_level}"] = decompile
                        assert len(decompile["source"]) > 3, "Decompiled source is too short"
                        all_results[f"decompile_success_{optimize_level}"] = True
                        logger.debug(f"Decompilation succeeded for {all_results['fname']}")
                    except Exception as e:
                        all_results[f"decompile_error_{optimize_level}"] = str(e)
                        logger.debug(f"Decompilation failed for {all_results['fname']}: {e}")
            ## Get Disassembly over all flags
            if binary_path is not None and func_range:
                try:
                    start_time = time.perf_counter()
                    disassembly = ee.get_disassembly_by_range(executable=binary_path, func_range=func_range)
                    end_time = time.perf_counter()
                    all_results[f"disassembly_time_{optimize_level}"] = end_time - start_time
                    all_results[f"disassembly_{optimize_level}"] = disassembly
                    # Get raw bytes and convert to JSON-serializable format
                    raw_bytes = ee.get_bytes_by_range(executable=binary_path, func_range=func_range)
                    all_results[f"function_code_bytes_{optimize_level}"] = list(raw_bytes)
                    all_results[f"disassembly_success_{optimize_level}"] = True
                    logger.debug(f"Disassembly succeeded for {all_results['fname']}")
                except Exception as e:
                    all_results[f"disassembly_error_{optimize_level}"] = str(e)
                    logger.debug(f"Disassembly failed for {all_results['fname']}: {e}")
            # stripped binary
            stripped_binary_path = None
            try:
                start_time = time.perf_counter()
                stripped_binary_path = ee.compile_for_decompilation(optimize_level=optimize_level, compiler_flags="-lm -pipe", strip=True)
                end_time = time.perf_counter()
                all_results[f"strip_compile_for_decompile_time_{optimize_level}"] = end_time - start_time
                all_results[f"strip_compile_for_decompile_success_{optimize_level}"] = True
                logger.debug(f"Strip compile for decompilation succeeded for {all_results['fname']}")
            except Exception as e:
                all_results[f"strip_compile_for_decompile_error_{optimize_level}"] = str(e)
                logger.debug(f"Strip compile for decompilation failed for {all_results['fname']}: {e}")
            if stripped_binary_path is not None:
                if func_range is None:
                    all_results[f"strip_disassembly_error_{optimize_level}"] = "Function range is None, cannot disassemble stripped binary."
                    logger.debug(f"Strip disassembly failed for {all_results['fname']} at {optimize_level}: Function range is None.")
                else:
                    try:
                        start_time = time.perf_counter()
                        disassembly = ee.get_disassembly_by_range(executable=stripped_binary_path, func_range=func_range)
                        end_time = time.perf_counter()
                        all_results[f"strip_disassembly_time_{optimize_level}"] = end_time - start_time
                        all_results[f"strip_disassembly_{optimize_level}"] = disassembly
                        all_results[f"strip_disassembly_success_{optimize_level}"] = True
                        logger.debug(f"Strip disassembly succeeded for {all_results['fname']}")
                    except Exception as e:
                        all_results[f"strip_disassembly_error_{optimize_level}"] = str(e)
                        logger.debug(f"Strip disassembly failed for {all_results['fname']}: {e}")
            if stripped_binary_path is not None and optimize_level in strip_decompile_opt_flags:
                if func_range is None:
                    all_results[f"strip_decompile_error_{optimize_level}"] = "Function range is None, cannot decompile stripped binary."
                    logger.debug(f"Strip decompilation failed for {all_results['fname']} at {optimize_level}: Function range is None.")
                else:
                    try:
                        start_time = time.perf_counter()
                        decompile = ee.decompile_exebench_function(stripped_binary_path, function_address=func_range['start'])
                        end_time = time.perf_counter()
                        all_results[f"strip_decompile_time_{optimize_level}"] = end_time - start_time
                        all_results[f"strip_decompile_{optimize_level}"] = decompile
                        assert len(decompile["source"]) > 3, "Strip decompiled source is too short"
                        all_results[f"strip_decompile_success_{optimize_level}"] = True
                        logger.debug(f"Strip decompilation succeeded for {all_results['fname']}")
                    except Exception as e:
                        all_results[f"strip_decompile_error_{optimize_level}"] = str(e)
                        logger.debug(f"Strip decompilation failed for {all_results['fname']}: {e}")
        # reference outputs
        if get_reference_outputs:
            try:
                start_time = time.perf_counter()
                reference_outputs = ee.get_reference_outputs(compiler_flags="-fno-inline -fkeep-static-functions -fno-builtin -lm -pipe", check=True, reexecute=True)
                end_time = time.perf_counter()
                all_results["reference_output_total_time"] = end_time - start_time
                compilation_time = reference_outputs.get("compilation_time", 0)
                run_time = reference_outputs.get("run_time", 0)
                all_results["reference_output_compilation_time"] = compilation_time
                all_results["reference_output_run_time"] = run_time
                all_results["reference_output"] = reference_outputs
                all_results["reference_output_success"] = True
                all_results["reexecute_success"] = not reference_outputs.get("reexecute_failed", True)
            except Exception as e:
                all_results["reference_output_error"] = str(e)
                logger.debug(f"Reference outputs failed for {all_results['fname']}: {e}")
        else:
            # Explicitly record that reference outputs were skipped (optional)
            all_results["reference_output_success"] = False
            all_results["reference_output_error"] = "skipped (optional)"
            all_results["reference_output_total_time"] = 0
            all_results["reference_output_compilation_time"] = 0
            all_results["reference_output_run_time"] = 0
            all_results["reference_output"] = None
            all_results["reexecute_success"] = False
        # For compile_for_decompile, require all compile_for_decompile_success_{opt} for all 4 flags
        all_compile_success = all(all_results.get(f"compile_for_decompile_success_{opt}", False) for opt in ["-O0", "-O1", "-O2", "-O3"])
        normal_disassembly_success = all(all_results.get(f"disassembly_success_{opt}", False) for opt in ["-O0", "-O1", "-O2", "-O3"])
        
        # For decompile/disassembly, require all decompile_success/disassembly_success for decompile_opt_flags (CLI),
        # and do NOT penalize if lists are empty
        normal_decompile_success = all(all_results.get(f"decompile_success_{opt}", False) for opt in decompile_opt_flags) if decompile_opt_flags else True
        # For stripped, require any strip_decompile_success_{opt} and strip_disassembly_success_{opt} for DECOMPILE_STRIP_BINARY_FLAGS
        strip_compile_success = all(all_results.get(f"strip_compile_for_decompile_success_{opt}", False) for opt in ["-O0", "-O1", "-O2", "-O3"])
        strip_disassembly_success = all(all_results.get(f"strip_disassembly_success_{opt}", False) for opt in ["-O0", "-O1", "-O2", "-O3"])
        strip_decompile_success = all(all_results.get(f"strip_decompile_success_{opt}", False) for opt in strip_decompile_opt_flags) if strip_decompile_opt_flags else True
        reference_output_success = all_results.get("reference_output_success", False)
        reexecute_success = all_results.get("reexecute_success", False)
        
        all_results["all_compile_for_decompile"] = all_compile_success
        all_results["all_decompile"] = normal_decompile_success
        all_results["all_disassembly"] = normal_disassembly_success
        all_results["all_strip_compile_for_decompile"] = strip_compile_success
        all_results["all_strip_disassembly"] = strip_disassembly_success
        all_results["all_strip_decompile"] = strip_decompile_success
        
        # Also record standardized *_success aggregate keys so summaries pick them up automatically
        all_results["all_compile_for_decompile_success"] = all_compile_success
        all_results["all_decompile_success"] = normal_decompile_success
        all_results["all_disassembly_success"] = normal_disassembly_success
        all_results["all_strip_compile_for_decompile_success"] = strip_compile_success
        all_results["all_strip_disassembly_success"] = strip_disassembly_success
        all_results["all_strip_decompile_success"] = strip_decompile_success

        all_results["overall_success"] = all([
            all_compile_success,
            normal_decompile_success,
            normal_disassembly_success,
            strip_compile_success,
            strip_decompile_success,
            strip_disassembly_success,
        ])
        if get_reference_outputs:
            all_results["overall_success"] = all_results["overall_success"] and reference_output_success and reexecute_success 
        return all_results
    except Exception as e:
        logger.error(f"Unexpected error processing row {idx}: {e}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        all_results["fatal_error"] = str(e)
        return all_results
    finally:
        if ee is not None:
            try: 
                ee.clear_cache()
            except Exception as e:
                logger.error(f"Failed to clear cache for {all_results['fname']}: {e}")


def analyze_and_print_results(results):
    """Analyze results and print summary"""
    total_jobs = len(results)
    success_counts = {
        'constructor_success': 0,
        'reference_output_success': 0,
        'all_steps': 0,  # All steps successful
        "all_compile_for_decompile_success": 0,
        "all_decompile_success": 0,
        "all_disassembly_success": 0,
        "all_strip_compile_for_decompile_success": 0,
        "all_strip_decompile_success": 0,
        "all_strip_disassembly_success": 0,
    }
    
    # keys_mapping = {
    #     "constructor_success": "constructor",
    #     "reference_output_success": "reference_output",
    #     "all_compile_for_decompile": "all_compile_for_decompile",
    #     "all_decompile": "all_decompile",
    #     "all_disassembly": "all_disassembly",
    #     "all_strip_compile_for_decompile": "all_strip_compile_for_decompile",
    #     "all_strip_decompile": "all_strip_decompile",
    #     "all_strip_disassembly": "all_strip_disassembly",
    # }
    # for opt in ["-O0", "-O1", "-O2", "-O3"]:
    #     keys_mapping[f"compile_for_decompile_success_{opt}"] = f"compile_for_decompile_{opt}"
    #     keys_mapping[f"decompile_success_{opt}"] = f"decompile_{opt}"
    #     keys_mapping[f"disassembly_success_{opt}"] = f"disassembly_{opt}"
    #     keys_mapping[f"strip_compile_for_decompile_success_{opt}"] = f"strip_compile_for_decompile_{opt}"
    #     keys_mapping[f"strip_decompile_success_{opt}"] = f"strip_decompile_{opt}"
    #     keys_mapping[f"strip_disassembly_success_{opt}"] = f"strip_disassembly_{opt}"
    
    error_counts = {
        "constructor_error": {}, 
        "reference_output_error": {},
    }
    for opt in ["-O0", "-O1", "-O2", "-O3"]:
        error_counts[f"compile_for_decompile_error_{opt}"] = {}
        error_counts[f"decompile_error_{opt}"] = {}
        error_counts[f"disassembly_error_{opt}"] = {}
        error_counts[f"strip_compile_for_decompile_error_{opt}"] = {}
        error_counts[f"strip_decompile_error_{opt}"] = {}
        error_counts[f"strip_disassembly_error_{opt}"] = {}
        
    failed_cases = []
    successful_cases = []
    
    for result in results:
        
        for k in success_counts.keys():
            if result.get(k, False):
                success_counts[k] += 1
                
        all_successful = all([
            result.get('constructor_success', False),
            result.get('all_compile_for_decompile_success', False),
            result.get('all_disassembly_success', False),
            # Include strip aggregates in overall success
            result.get('all_strip_compile_for_decompile_success', False),
            result.get('all_strip_disassembly_success', False),
            # Decompilation is optional; do not penalize if not applicable
            result.get('all_decompile_success', True),
            result.get('all_strip_decompile_success', True),
            # Do NOT require reference outputs for overall success
        ])
        if all_successful:
            success_counts['all_steps'] += 1
            successful_cases.append(result)
        
        # Count errors and collect failed cases
        has_error = False
        error_info = {}
        
        for error_key in error_counts.keys():
            if result.get(error_key):
                error_msg = str(result[error_key])[:100]  # Truncate long error messages
                
                # Count error types
                if error_key not in error_counts:
                    error_counts[error_key] = {}
                if error_msg not in error_counts[error_key]:
                    error_counts[error_key][error_msg] = 0
                error_counts[error_key][error_msg] += 1
                
                error_info[error_key] = result[error_key]
                has_error = True
        
        # Check for fatal errors
        if result.get('fatal_error'):
            error_info['fatal_error'] = result['fatal_error']
            has_error = True
            if 'fatal_error' not in error_counts:
                error_counts['fatal_error'] = {}
            fatal_msg = str(result['fatal_error'])[:100]
            if fatal_msg not in error_counts['fatal_error']:
                error_counts['fatal_error'][fatal_msg] = 0
            error_counts['fatal_error'][fatal_msg] += 1
        
        if has_error:
            failed_case = {
                'fname': result.get('fname', 'unknown'),
                'row_index': result.get('row_index', -1),
                'errors': error_info,
                'success_flags': {
                    'constructor_success': result.get('constructor_success', False),
                    'compile_for_decompile_success': result.get('compile_for_decompile_success', False),
                    'decompile_success': result.get('decompile_success', False),
                    'disassembly_success': result.get('disassembly_success', False),
                    'reference_output_success': result.get('reference_output_success', False),
                }
            }
            failed_cases.append(failed_case)

    # Print summary
    print("\n" + "="*60)
    print("EXECUTION SUMMARY")
    print("="*60)
    print(f"Total jobs processed: {total_jobs}")
    print(f"Fully successful jobs: {success_counts['all_steps']} ({success_counts['all_steps']/total_jobs*100:.1f}%)")
    print()
    
    print("Success rates by step:")
    for step, count in success_counts.items():
        if step != 'all_steps':
            percentage = count/total_jobs*100 if total_jobs > 0 else 0
            print(f"  {step.replace('_', ' ').title()}: {count}/{total_jobs} ({percentage:.1f}%)")
    
    print(f"\nFailed jobs: {len(failed_cases)} ({len(failed_cases)/total_jobs*100:.1f}%)")
    
    if error_counts:
        print("\nError distribution:")
        for error_type, error_msgs in error_counts.items():
            print(f"  {error_type.replace('_', ' ').title()}:")
            for msg, count in sorted(error_msgs.items(), key=lambda x: x[1], reverse=True):
                print(f"    {count}x: {msg}")
    
    print("="*60 + "\n")
    
    return failed_cases, successful_cases


@contextlib.contextmanager
def tqdm_joblib(tqdm_object):
    """Context manager to patch joblib to report into tqdm progress bar given as argument"""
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
        
        
from joblib import Parallel, delayed

# with tqdm_joblib(tqdm(desc="My calculation", total=10)) as progress_bar:
#     Parallel(n_jobs=16)(delayed(sqrt)(i**2) for i in range(10))

def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='ExeBench decompilation driver script')
    parser.add_argument('--debug', action='store_true', 
                        help='Enable debug logging')
    parser.add_argument('--split', default='test_synth', 
                        help='Dataset split to use (default: test_synth)')
    parser.add_argument('-n', '--num-samples', type=int, default=-1,
                        help='Number of samples to process (default: -1)')
    parser.add_argument('-o', '--output-prefix',
                        help='Output file to save results (optional)')
    parser.add_argument('--shuffle', action='store_true',
                        help='Shuffle the dataset before processing')
    parser.add_argument('--num-proc', type=int, default=1,
                        help='Number of processes to use for multiprocessing (default: 1)')
    parser.add_argument('--csv-file',
                        help='Output file to save results as CSV (optional)')
    parser.add_argument('--resume', action='store_true',
                        help='Resume processing from existing results')
    parser.add_argument('--skip', type=int, default=0,
                        help='Number of samples to skip from the beginning (default: 0)')
    # Comma-separated inputs for simplicity
    parser.add_argument('--decompile-opt-flags', type=str,
                        default='',
                        help='Comma-separated decompile optimization flags (e.g., "-O0,-O2")')
    parser.add_argument('--strip-decompile-opt-flags', type=str,
                        default='',
                        help='Comma-separated strip decompile optimization flags (e.g., "-O0,-O2")')
    # Required boolean (True/False) for reference outputs
    def _str2bool(v: str) -> bool:
        if isinstance(v, bool):
            return v
        val = v.strip().lower()
        if val in ('true', 't', '1', 'yes', 'y'):
            return True
        if val in ('false', 'f', '0', 'no', 'n'):
            return False
        raise argparse.ArgumentTypeError('Boolean value expected (True/False)')

    parser.add_argument('--get-reference-outputs', type=_str2bool, required=True, metavar='True|False',
                        help='Whether to compute reference outputs (True/False)')
    
    args = parser.parse_args()

    # Normalize comma-separated flags to lists
    def _parse_csv_flags(s: str):
        return [part.strip() for part in s.split(',') if part.strip()]
    args.decompile_opt_flags = _parse_csv_flags(args.decompile_opt_flags)
    args.strip_decompile_opt_flags = _parse_csv_flags(args.strip_decompile_opt_flags)
    
    # Setup logging based on debug flag
    log_file_path = f"{args.output_prefix}_log.txt" if args.output_prefix else None
    setup_logging(debug=args.debug, log_file=log_file_path)
    
    logger = logging.getLogger(__name__)
    logger.info(f"Starting driver with split={args.split}, n={args.num_samples}, debug={args.debug}, shuffle={args.shuffle}, num_proc={args.num_proc}, skip={args.skip}")

    split = args.split
    n = args.num_samples
    
    if args.output_prefix:
        jsonl_file = f"{args.output_prefix}.jsonl"
        successful_file = f"{args.output_prefix}_successful.jsonl"
        failed_file = f"{args.output_prefix}_failed.jsonl"
    else:
        jsonl_file = "results.jsonl"
        successful_file = "successful.jsonl"
        failed_file = "failed.jsonl"
    
    # Load dataset
    dataset = load_dataset("jordiae/exebench", split=split, trust_remote_code=True)
    
    ### Temporary fix because of no space error while processing train_synth_rich_io
    if split == "train_synth_rich_io":
        orig_results = pd.read_json("/workspaces/decompile_search/data/exebench_mining/train_synth_rich_io/results_asm_compile_caching_no_strip.jsonl", lines=True)
        df_no_space = orig_results[orig_results["reference_output_error"].apply(check_no_space)]
        remaining_results = orig_results[~orig_results["reference_output_error"].apply(check_no_space)]
        logging.info(f"Number of samples with no space: {len(df_no_space)}")
        logging.info(f"Number of samples previously processed: {len(remaining_results)}")
        keys = []
        keys_set = set()
        pbar = tqdm(total=len(df_no_space), desc="Processing samples")
        for _, row in df_no_space.iterrows():
            func_def = row["func_def"]
            row_index = row["row_index"]
            path = row["path"]
            key = (func_def, row_index, path)
            keys.append(key)
            keys_set.add(key)
            pbar.update(1)
        pbar.close()
        
        orig_len = len(dataset)
        new_dataset = []
        pbar = tqdm(total=len(dataset), desc="Processing samples")
        for i, row in enumerate(dataset):
            func_def = row["func_def"]
            path = row["path"]
            key = (func_def, i, path)
            if key in keys_set:
                new_dataset.append(row)
            pbar.update(1)
        pbar.close()
        dataset = Dataset.from_list(new_dataset)
        if not len(new_dataset) + len(remaining_results) == orig_len:
            logging.critical(f"Number of samples in new dataset ({len(new_dataset)}) + number of samples previously processed ({len(remaining_results)}) does not equal original length ({orig_len})")
            raise ValueError("Number of samples in new dataset + number of samples in orig_results does not equal original length")
    
    # Shuffle the dataset if requested
    seed = 42
    if args.shuffle:
        logger.info("Shuffling dataset")
        dataset = dataset.shuffle(seed=seed)
    
    # Apply skip first, then select n samples
    if args.skip > 0:
        logger.info(f"Skipping first {args.skip} samples")
        dataset = dataset.select(range(args.skip, len(dataset)))
        
    if n is not None and n > 0:
        dataset = dataset.select(range(n))
    
    # Convert to list of tuples (row, index)
    data_to_process = [(dataset[i], i) for i in range(len(dataset))]
    
    logger.info("Starting multiprocessing")
    
    if args.resume and os.path.exists(jsonl_file):
        logger.info(f"Resuming from existing results file: {jsonl_file}")
        with open(jsonl_file, "r") as fin:
            row_indices = set(ri for line in fin if (ri := json.loads(line).get('row_index')) is not None)
        data_to_process = [row for row in data_to_process if row[1] not in row_indices]
        logger.info(f"Filtered out {len(row_indices)} items from {jsonl_file}")
        logger.info(f"Remaining items to process: {len(data_to_process)}")
    
    # Remove any previous results file if not resuming
    if not args.resume and os.path.exists(jsonl_file):
        os.remove(jsonl_file)
    
    if not data_to_process:
        logger.info("All items already processed! Reading existing results...")
    else:
        logger.info(f"Processing {len(data_to_process)} items")
        _process_single_row = functools.partial(
            process_single_row, 
            decompile_opt_flags=args.decompile_opt_flags, 
            strip_decompile_opt_flags=args.strip_decompile_opt_flags, 
            get_reference_outputs=args.get_reference_outputs
            )
        n_success = 0 
        n_processed = 0
        with tqdm_joblib(tqdm(total=len(data_to_process), desc=f"Processing samples (success: {n_success}, processed: {n_processed})", file=sys.stderr)) as pbar, \
             open(jsonl_file, "a") as fout:
            # for result in Parallel(n_jobs=args.num_proc, prefer="threads", return_as="generator_unordered")(delayed(_process_single_row)(row) for row in data_to_process):
            for result in Parallel(n_jobs=args.num_proc, prefer="processes", return_as="generator_unordered")(delayed(_process_single_row)(row) for row in data_to_process):
                if result is not None:
                    fout.write(json.dumps(result) + "\n")
                # Extra flush for visibility
                sys.stderr.flush()
                n_processed += 1
                if result.get("overall_success", False):
                    n_success += 1
                pbar.set_description(f"Processing samples (success: {n_success}, processed: {n_processed}) pct: {n_success / n_processed * 100:.2f}%")
        print(f"\nProcessing completed!", file=sys.stderr)

    # Post-processing: read results.jsonl line by line and write to successful/failed files
    success_count = 0
    fail_count = 0
    # Dynamically collect all *_success keys
    success_key_counts = {}
    with open(jsonl_file, "r") as fin, \
         open(successful_file, "w") as fout_success, \
         open(failed_file, "w") as fout_fail:
        for line in fin:
            if not line.strip():
                continue
            result = json.loads(line)
            # Count all *_success keys
            for k, v in result.items():
                if k.endswith("_success"):
                    if k not in success_key_counts:
                        success_key_counts[k] = 0
                    if v:
                        success_key_counts[k] += 1
            if result.get("overall_success", False):
                fout_success.write(json.dumps(result) + "\n")
                success_count += 1
            else:
                fout_fail.write(json.dumps(result) + "\n")
                fail_count += 1
    print(f"Total: {success_count + fail_count}")
    print(f"Successful: {success_count}")
    print(f"Failed: {fail_count}")
    print(f"Success rate: {success_count / (success_count + fail_count) * 100:.2f}%")
    print("\nSuccess rates for all *_success keys:")
    for k, count in sorted(success_key_counts.items()):
        percent = count / (success_count + fail_count) * 100 if (success_count + fail_count) > 0 else 0
        print(f"  {k}: {count}/{success_count + fail_count} ({percent:.2f}%)")

    # Optionally, call analyze_and_print_results for a richer summary (can be commented out)
    # Uncomment the following block to use:
    # with open(jsonl_file, "r") as fin:
    #     results = [json.loads(line) for line in fin if line.strip()]
    # analyze_and_print_results(results)

    # # Save results to CSV if specified
    # if csv_file:
    #     logger.info(f"Saving results to CSV: {csv_file}")
    #     # Flatten the results for CSV (excluding complex nested data)
    #     csv_data = []
    #     for result in successful_cases:
    #         csv_row = {
    #             'row_index': result.get('row_index', -1),
    #             'fname': result.get('fname', 'unknown'),
    #             'constructor_success': result.get('constructor_success', False),
    #             'compile_for_decompile_success': result.get('compile_for_decompile_success', False),
    #             'decompile_success': result.get('decompile_success', False),
    #             'disassembly_success': result.get('disassembly_success', False),
    #             'reference_output_success': result.get('reference_output_success', False),
    #             'constructor_time': result.get('constructor_time', 0),
    #             'compile_for_decompile_time': result.get('compile_for_decompile_time', 0),
    #             'decompile_time': result.get('decompile_time', 0),
    #             'disassembly_time': result.get('disassembly_time', 0),
    #             'reference_output_total_time': result.get('reference_output_total_time', 0),
    #             'has_error': any(result.get(f'{step}_error') for step in ['constructor', 'compile_for_decompile', 'decompile', 'disassembly', 'reference_output']) or result.get('fatal_error'),
    #             'all_steps_successful': all([
    #                 result.get('constructor_success', False),
    #                 result.get('compile_for_decompile_success', False),
    #                 result.get('decompile_success', False),
    #                 result.get('disassembly_success', False),
    #                 result.get('reference_output_success', False)
    #             ])
    #         }
    #         csv_data.append(csv_row)
        
    #     df = pd.DataFrame(csv_data)
    #     df.to_csv(csv_file, index=False)
        
    return None 


    # # Print sample results (first few)
    # logger.info("Sample results:")
    # for idx, r in enumerate(successful_cases[:3]):
    #     print(f"\nRow {r.get('row_index', idx)} {r['fname']}:")
    #     print(f"  All steps successful: {all([r.get('constructor_success', False), r.get('compile_for_decompile_success', False), r.get('decompile_success', False), r.get('disassembly_success', False), r.get('reference_output_success', False)])}")
    #     if r.get('decompile'):
    #         print(f"  Decompilation result: {type(r['decompile'])}")

    # logger.info("Driver completed successfully")
    # return successful_cases


if __name__ == "__main__":
    main()
