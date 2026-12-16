#!/usr/bin/env python
"""
LLM Inference Script for ExeBench Decompilation

This script takes successful results from driver.py and runs LLM inference to regenerate
C functions from either decompiled source code or disassembly using vLLM for efficient inference.

# Example config.yaml:
# input_file: "results_asm_compile_successful.json"
# output_dir: "inference_out"
# input_column: "decompile.source"
# model_name: "huggingface/model"
# tensor_parallel_size: 1
# max_model_len: 4096
# gpu_memory_utilization: 0.9
# trust_remote_code: true
# temperature: 0.7
# top_p: 0.9
# top_k: -1
# num_samples: 1
# max_tokens: 512
# stop_sequences: ['#', '\n\n\n']
# debug: false
# limit: null
# start_from: 0
"""

# Fix MKL threading layer compatibility with libgomp
import os
os.environ["MKL_THREADING_LAYER"] = "GNU"

import json
import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, Any, List, Optional
import re
import time
from datetime import datetime
import traceback
import copy
import yaml
from dataclasses import dataclass, field
from src.utils.prompt import (edit_create_prompt, clean_redundant_deps, clean_decompiled_source, 
                              clean_decompiled_header, decomp_header_source_prompt, 
                              build_header_source_target, decomp_create_prompt, 
                              extract_c_function, decomp_create_idioms_prompt, 
                              )
from scripts.create_base_training_pairs import extract_input_data_and_header

from src.models.vllm_sampler import VLLMSampler, VLLMSamplerRemoteEndpoint, clean_vllm_output_text
from tqdm import tqdm

logger = logging.getLogger(__name__)

def process_generation_for_logprobs(output): 
    
    # token_ids = deepcopy(outputs[0].outputs[0].token_ids)
    # log_probs = outputs[0].outputs[0].logprobs
    token_ids = output.token_ids
    log_probs = output.logprobs
    token_log_probs = []
    for gen_logprob in log_probs:
        actual_token_id = token_ids.pop(0)
        for token_id, logprob in gen_logprob.items():
            if token_id == actual_token_id:
                token_log_probs.append((logprob.logprob, logprob.decoded_token))
    cumulative_logprob = output.cumulative_logprob
    token_length = len(token_log_probs)
    if sum([e[0] for e in token_log_probs]) != cumulative_logprob:
        logger.warning(f"Cumulative logprob {cumulative_logprob} does not match the sum of token logprobs {sum([e[0] for e in token_log_probs])}")
    average_logprob = cumulative_logprob / token_length
    return {"token_log_probs": token_log_probs, "cumulative_logprob": cumulative_logprob, "token_length": token_length, "average_logprob": average_logprob}


def setup_logging(debug=False, log_file=None):
    """Setup logging configuration"""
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



def prepare_batch_inputs(
    samples: List[Dict[str, Any]], 
    input_column: str, 
    opt_level: str = "O0", 
    do_edit_prompt: bool = False,
    input_generation_column: str = "generations"
) -> List[Dict[str, Any]]:
    """Prepare all inputs for batch processing"""
    
    logger = logging.getLogger(__name__)
    batch_inputs = []
    
    for i, sample in enumerate(samples):
        header = None
        try:
            # Extract input data based on column specification
            input_data = None
            input_type = None
            # opt_level = "O0"  # Default optimization level
            
            # if input_column == "decompile.source":
            if "decompile" in input_column:
                input_type = "decompiled_source"
                colname = input_column.split(".")[0]
                sample_data = sample.get(colname, {})
                if isinstance(sample_data, dict):
                    input_data = sample_data.get("source", "")
                    input_data = clean_decompiled_source(input_data)
                    
                    header = sample_data.get("header", "")
                    if isinstance(header, str) and header != "":
                        header = clean_decompiled_header(header)
                    else: 
                        header = ""
                        
            # elif input_column == "hex-rays": 
            elif "hex-rays" in input_column:
                input_data = sample.get(input_column, "")
                input_type = "hex-rays"
                if input_data is None or input_data == "":
                    logger.warning(f"Could not extract input data from sample {i} column '{input_column}'")
                    input_data = ""
                
            elif input_column == "disassembly":
                input_data = sample.get("disassembly", "")
                input_type = "disassembly"
                # Extract opt level for assembly
                opt_level = sample.get("opt_level", opt_level)
            else:
                # Try to parse as nested key
                raise NotImplementedError(f"Unsupported input column: {input_column}, only decompile.source and disassembly are supported")
            
            if not input_data:
                logger.warning(f"Could not extract input data from sample {i} column '{input_column}'")
                continue
            
            if do_edit_prompt:
                assert input_generation_column is not None and input_generation_column in sample.keys(), f"Input generation column {input_generation_column} not found in sample"
                generated_decompiled_source = sample[input_generation_column]
                if isinstance(generated_decompiled_source, list):
                    generated_decompiled_source = generated_decompiled_source[0]
                elif isinstance(generated_decompiled_source, str):
                    pass
                else:
                    raise ValueError(f"Generated decompiled source is not a string or list")
                
            else: 
                generated_decompiled_source = None
            
            # prompt formatting is done in the VLLM sampler
            # input_data = decomp_create_prompt(input_data, input_type, opt_level)
            
            # Get function info
            func_name = sample.get("fname", "unknown")
            func_signature = sample.get("func_signature", "")
            
            # Create prompt with optimization level
            # prompt = create_prompt(input_data, input_type, opt_level, func_name, func_signature)
            new_batch_input = copy.deepcopy(sample)
            
            new_batch_input.update({
                "sample_index": i,
                "sample": sample,
                "input_data": input_data,
                "header": header,
                "input_type": input_type,
                "opt_level": opt_level,
                "func_name": func_name,
                "func_signature": func_signature, 
                "generated_decompiled_source": generated_decompiled_source
            })
            
            batch_inputs.append(new_batch_input)
            
        except Exception as e:
            logger.warning(f"Failed to prepare input for sample {i}: {e}")
    
    return batch_inputs


def run_batch_inference_iterative(
    llm: VLLMSampler,
    batch_inputs: List[Dict[str, Any]],
    input_type: str,
    opt_level: str,
    stop_sequences: List[str] = None,
    num_samples: int = None,
    max_batch_size: int = None,
    add_header_to_prompt: bool = False,
    do_edit_prompt: bool = False,
    do_stripped_edit_prompt: bool = False,
    output_column: str = "generations",
    cleaned_output_column: str = "cleaned_generations",
    do_idioms_prompt: bool = False,
) -> List[Dict[str, Any]]:
    """Run batch inference using vLLM with iterative batching to avoid OOM"""
    
    logger = logging.getLogger(__name__)
    
    if do_idioms_prompt:
        assert do_stripped_edit_prompt == False, "do_stripped_edit_prompt and do_idioms_prompt cannot be True at the same time"
        assert add_header_to_prompt == False, "add_header_to_prompt and do_idioms_prompt cannot be True at the same time"
        assert do_edit_prompt == False, "do_edit_prompt and do_idioms_prompt cannot be True at the same time"
    
    # Create prompts for batch processing
    prompts = []
    for batch_input in batch_inputs:
        if do_edit_prompt:
            if do_stripped_edit_prompt or add_header_to_prompt:
                ghidra_header_source = decomp_header_source_prompt(batch_input["header"], batch_input["input_data"])
                cleaned_generation = clean_redundant_deps(batch_input["generated_decompiled_source"])
                prompt = edit_create_prompt(decompiled_input = cleaned_generation, 
                    ghidra_input=ghidra_header_source)
            else:
                prompt = edit_create_prompt(decompiled_input = batch_input["generated_decompiled_source"], 
                    ghidra_input=batch_input["input_data"])
        else: 
            if add_header_to_prompt:
                prompt = decomp_header_source_prompt(batch_input["header"], batch_input["input_data"])
            elif do_idioms_prompt:
                prompt = decomp_create_idioms_prompt(batch_input["input_data"])
            else:
                prompt = decomp_create_prompt(batch_input["input_data"], input_type, opt_level)
        prompts.append(prompt)
    
    logger.info(f"Running batch inference on {len(prompts)} prompts ({len(batch_inputs)} samples)")
    
    # Run inference
    iters = num_samples // max_batch_size
    batched_outputs_list = []
    
    # Run inference in iterations
    for iter_idx in tqdm(range(iters), desc="Running batch inference"):
        # Calculate how many samples to generate in this iteration
        remaining_samples = num_samples - (iter_idx * max_batch_size)
        current_batch_size = min(max_batch_size, remaining_samples)
        
        batched_outputs = llm.sample_batch(prompts, n=current_batch_size)
        batched_outputs_list.append(batched_outputs)
    
    # Process results
    results = []
    
    for prompt_idx, input_dict in enumerate(batch_inputs):
        generations = []
        extracted_functions = []
        logprobs = []
        final_dict = copy.deepcopy(input_dict)
        
        # Collect outputs from all iterations for this prompt
        for iter_idx in range(iters):
            prompt_output = batched_outputs_list[iter_idx][prompt_idx]
            
            if iter_idx == 0:
                final_dict["prompt"] = prompt_output.prompt

            # Fix variable name collision: use output_idx instead of i
            _generations = [clean_vllm_output_text(prompt_output.outputs[output_idx].text) for output_idx in range(len(prompt_output.outputs))]
            _extracted_functions = [extract_c_function(generation, stop_sequences) for generation in _generations]
            _logprobs = [process_generation_for_logprobs(output) for output in prompt_output.outputs]
            
            generations.extend(_generations)
            extracted_functions.extend(_extracted_functions)
            logprobs.extend(_logprobs)
        # final_dict["generations"] = generations
        final_dict[output_column] = generations
        final_dict["number_of_generations"] = len(generations)
        # final_dict["extracted_functions"] = extracted_functions
        final_dict[cleaned_output_column] = extracted_functions
        final_dict["logprobs"] = logprobs
        final_dict["timestamp"] = datetime.now().isoformat()    
        results.append(final_dict)
    
    return results


def run_batch_inference(
    llm: VLLMSampler,
    batch_inputs: List[Dict[str, Any]],
    input_type: str,
    opt_level: str,
    stop_sequences: List[str] = None,
    num_samples: int = None,
    max_batch_size: int = None,
    add_header_to_prompt: bool = False,
    do_edit_prompt: bool = False,
    do_stripped_edit_prompt: bool = False,
    do_idioms_prompt: bool = False,
    output_column: str = "generations",
    cleaned_output_column: str = "cleaned_generations",
) -> List[Dict[str, Any]]:
    """Run batch inference using vLLM"""
    
    logger = logging.getLogger(__name__)
    
    if do_idioms_prompt:
        assert do_stripped_edit_prompt == False, "do_stripped_edit_prompt and do_idioms_prompt cannot be True at the same time"
        assert add_header_to_prompt == False, "add_header_to_prompt and do_idioms_prompt cannot be True at the same time"
        assert do_edit_prompt == False, "do_edit_prompt and do_idioms_prompt cannot be True at the same time"
    
    # Create prompts for batch processing
    prompts = []
    for batch_input in batch_inputs:
        if do_edit_prompt:
            if do_stripped_edit_prompt or add_header_to_prompt:
                ghidra_header_source = decomp_header_source_prompt(batch_input["header"], batch_input["input_data"])
                cleaned_generation = clean_redundant_deps(batch_input["generated_decompiled_source"])
                prompt = edit_create_prompt(decompiled_input = cleaned_generation, 
                    ghidra_input=ghidra_header_source)
            else:
                prompt = edit_create_prompt(decompiled_input = batch_input["generated_decompiled_source"], 
                    ghidra_input=batch_input["input_data"])
        else: 
            if add_header_to_prompt:
                prompt = decomp_header_source_prompt(batch_input["header"], batch_input["input_data"])
            elif do_idioms_prompt:
                prompt = decomp_create_idioms_prompt(batch_input["input_data"])
            else:
                prompt = decomp_create_prompt(batch_input["input_data"], input_type, opt_level)
        prompts.append(prompt)
    
    logger.info(f"Running batch inference on {len(prompts)} prompts ({len(batch_inputs)} samples)")
    
    # Run inference
    batched_outputs = llm.sample_batch(prompts)
    
    # Process results
    results = []
    
    for prompt_output, input_dict in zip(batched_outputs, batch_inputs):
        
        _prompt = prompt_output.prompt
        generations = [clean_vllm_output_text(prompt_output.outputs[i].text) for i in range(len(prompt_output.outputs))]
        extracted_functions = [extract_c_function(generation, stop_sequences) for generation in generations
                               ]
        _logprobs = [process_generation_for_logprobs(output) for output in prompt_output.outputs]
        final_dict = copy.deepcopy(input_dict)
        final_dict["prompt"] = _prompt
        # final_dict["generations"] = generations
        final_dict[output_column] = generations
        final_dict["number_of_generations"] = len(generations)
        # final_dict["extracted_functions"] = extracted_functions
        final_dict[cleaned_output_column] = extracted_functions
        final_dict["logprobs"] = _logprobs
        final_dict["timestamp"] = datetime.now().isoformat()
        results.append(final_dict)
    
    return results

@dataclass
class InferenceConfig:
    input_file: Optional[List[str]] 
    output_dir: str
    input_column: str # decompile.source or disassembly
    model_name: str
    opt_level: str = "O0"
    tensor_parallel_size: int = 1
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.9
    trust_remote_code: bool = True
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = -1
    num_samples: int = 1
    max_tokens: int = 512
    stop_sequences: list = field(default_factory=lambda: ['#', '\n\n\n'])
    debug: bool = False
    limit: int = None
    start_from: int = 0
    devices: str = "0,1,2,3,4,5,6,7"
    max_batch_size: int = None
    add_header_to_prompt: bool = False
    output_column: str = "generations"
    cleaned_output_column: str = "extracted_functions"
    
    do_edit_prompt: bool = False 
    input_generation_column: str = "generations"
    do_stripped_edit_prompt: bool = False 
    do_idioms_prompt: bool = False 
    remote_endpoint: Optional[str] = None  # added for artifact evaluation: OpenAI-compatible URL of a hosted vLLM server
    single_bos_truncation: bool = False  # added for artifact evaluation: False = paper prompt truncation (double BOS), True = one BOS
    
    def process_input_file(self):
        if self.input_file is None:
            return
        if isinstance(self.input_file, str):
            self.input_file = [self.input_file]
        


def main():
    parser = argparse.ArgumentParser(description='Run LLM inference on ExeBench results using vLLM')
    parser.add_argument('--config_path', type=str, default='config.yaml', help='Path to YAML config file')
    args = parser.parse_args()
    config_path = args.config_path
    if not os.path.exists(config_path):
        print("Config file 'config.yaml' not found. Please create it. Example config:\n")
        print("""input_file: "results_asm_compile_successful.json"
output_dir: "inference_out"
input_column: "decompile.source"
opt_level: "O0"
model_name: "huggingface/model"
tensor_parallel_size: 1
max_model_len: 4096
gpu_memory_utilization: 0.9
trust_remote_code: true
temperature: 0.7
top_p: 0.9
top_k: -1
num_samples: 1
max_tokens: 512
stop_sequences: ['#', '\n\n\n']
debug: false
limit: null
start_from: 0
""")
        return
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    cfg = InferenceConfig(**config)
    cfg.process_input_file()
    # Setup logging
    logging.basicConfig(level=logging.DEBUG if cfg.debug else logging.INFO)
    logger = logging.getLogger(__name__)
    logger.info(f"Loaded config from {config_path}")
    logger.info(f"Model: {cfg.model_name}")
    logger.info(f"Input file: {cfg.input_file}")
    logger.info(f"Output dir: {cfg.output_dir}")
    logger.info(f"Input column: {cfg.input_column}")
    logger.info(f"Opt level: {cfg.opt_level}")
    logger.info(f"Num samples: {cfg.num_samples}")
    logger.info(f"Temperature: {cfg.temperature}")
    logger.info(f"Top-p: {cfg.top_p}")
    logger.info(f"Top-k: {cfg.top_k}")
    logger.info(f"Max tokens: {cfg.max_tokens}")
    logger.info(f"Stop sequences: {cfg.stop_sequences}")
    logger.info(f"Limit: {cfg.limit}")
    logger.info(f"Start from: {cfg.start_from}")
    logger.info(f"Add header to prompt: {cfg.add_header_to_prompt}")
    
    os.environ["CUDA_VISIBLE_DEVICES"] = cfg.devices
    
    if not os.path.exists(cfg.output_dir):
        os.makedirs(cfg.output_dir, exist_ok=True)  
        
    logger.info(f"Output dir: {cfg.output_dir}")

    # Load input data
    logger.info("Loading input data...")
    
    # with open(cfg.input_file, 'r') as f:
    #     samples = json.load(f)
    
    # load in jsonl 
    if cfg.max_batch_size is not None:
        assert cfg.num_samples / cfg.max_batch_size == int(cfg.num_samples / cfg.max_batch_size), f"num_samples {cfg.num_samples} must be divisible by max_batch_size {cfg.max_batch_size}"
        batch_inference_function = run_batch_inference_iterative
    else:
        batch_inference_function = run_batch_inference
    
    
    
    
    samples = []
    for file in cfg.input_file:
        with open(file, 'r') as f:
            for line in f:
                samples.append(json.loads(line))
    
    if cfg.limit:
        samples = samples[cfg.start_from:cfg.start_from + cfg.limit]
    else:
        samples = samples[cfg.start_from:]
    
    logger.info(f"Loaded {len(samples)} samples")
    
    # Load vLLM model
    sampler_kwargs = dict(
        model_name=cfg.model_name,
        tensor_parallel_size=cfg.tensor_parallel_size,
        max_model_len=cfg.max_model_len,
        gpu_memory_utilization=cfg.gpu_memory_utilization,
        trust_remote_code=cfg.trust_remote_code,
        n=cfg.num_samples,
        top_p=cfg.top_p,
        temperature=cfg.temperature,
        stop_sequences=cfg.stop_sequences,
        max_tokens=cfg.max_tokens,
    )
    if cfg.remote_endpoint:
        llm = VLLMSamplerRemoteEndpoint(remote_endpoint=cfg.remote_endpoint, **sampler_kwargs)
    else:
        llm = VLLMSampler(**sampler_kwargs)
    llm.single_bos_truncation = cfg.single_bos_truncation
    
    
    # Save configuration
    config = {
        "model_name": cfg.model_name,
        "input_file": cfg.input_file,
        "input_column": cfg.input_column,
        "opt_level": cfg.opt_level,
        "stop_sequences": cfg.stop_sequences,
        "tensor_parallel_size": cfg.tensor_parallel_size,
        "max_model_len": cfg.max_model_len,
        "gpu_memory_utilization": cfg.gpu_memory_utilization,
        "n": cfg.num_samples,
        "top_p": cfg.top_p,
        "temperature": cfg.temperature,
        "stop_sequences": cfg.stop_sequences,
        "num_samples": cfg.num_samples,
        "timestamp": datetime.now().isoformat(),
        "total_samples": len(samples), 
        "do_edit_prompt": cfg.do_edit_prompt,
        "input_generation_column": cfg.input_generation_column,
        "do_stripped_edit_prompt": cfg.do_stripped_edit_prompt,
        "do_idioms_prompt": cfg.do_idioms_prompt,
        "output_column": cfg.output_column,
        "cleaned_output_column": cfg.cleaned_output_column,
    }
    
    with open(os.path.join(cfg.output_dir, "config.yaml"), 'w') as f:
        yaml.dump(config, f)
    
    # Prepare batch inputs
    logger.info("Preparing batch inputs...")
    batch_inputs = prepare_batch_inputs(
        samples, 
        cfg.input_column, 
        cfg.opt_level, 
        cfg.do_edit_prompt, 
        cfg.input_generation_column
    )
    logger.info(f"Prepared {len(batch_inputs)} valid inputs")
    
    if not batch_inputs:
        logger.error("No valid inputs found")
        return
    
    input_type = batch_inputs[0]["input_type"]
    # Run batch inference
    logger.info("Starting batch inference...")
    try:
        results = batch_inference_function(llm, 
                                      batch_inputs, 
                                      input_type=input_type,
                                      opt_level=cfg.opt_level,
                                      num_samples=cfg.num_samples, 
                                      max_batch_size=cfg.max_batch_size,
                                      add_header_to_prompt=cfg.add_header_to_prompt,
                                      do_edit_prompt=cfg.do_edit_prompt,
                                      do_stripped_edit_prompt=cfg.do_stripped_edit_prompt,
                                      stop_sequences=cfg.stop_sequences,
                                      output_column=cfg.output_column,
                                      cleaned_output_column=cfg.cleaned_output_column,
                                      do_idioms_prompt=cfg.do_idioms_prompt)
                                    #   max_tokens=cfg.max_tokens)
        logger.info(f"Successfully completed inference on {len(results)} samples")
        
        # Save results
        results_dir = os.path.join(cfg.output_dir, "results")
        os.makedirs(results_dir, exist_ok=True)
        
        results_path = os.path.join(cfg.output_dir, "results.jsonl")
        
        for i, result in enumerate(results):
            with open(results_path, 'a') as f:
                f.write(json.dumps(result) + "\n")
        
        # Save summary
        summary = {
            "total_samples": len(samples),
            "successful": len(results),
            "failed": len(samples) - len(results),
            "success_rate": len(results) / len(samples) if samples else 0,
            "config": config,
            "completion_time": datetime.now().isoformat()
        }
        
        with open(os.path.join(cfg.output_dir, "summary.json"), 'w') as f:
            json.dump(summary, f, indent=2)
        
        logger.info(f"Inference completed. Success: {len(results)}, Failed: {len(samples) - len(results)}")
        logger.info(f"Results saved to {results_path}")
        
    except Exception as e:
        logger.error(f"Batch inference failed: {e}")
        logger.debug(f"Traceback: {traceback.format_exc()}")
        raise


if __name__ == "__main__":
    main() 