import argparse
import atexit
import contextlib
import json
import os
import logging
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import List, Optional
import copy
import numpy as np
import pandas as pd
from tqdm import tqdm
import yaml
from transformers import AutoTokenizer


from src.utils.prompt import asm_diff_prompt


os.environ["TOKENIZERS_PARALLELISM"] = "false"


@dataclass
class SearchConfig:
    results_file: str
    verifier_model_path: str
    output_dir: str
    split: str # "synthetic" or "real"
    verifier_tokenizer_path: str = "Qwen/Qwen3-32B"
    verifier_devices: List[str] = field(default_factory=lambda: ["0", "1"])
    asm_prompt_format: str = "basic_asm_diff"
    verification_strategy: str = "vanilla"
    stop_if_equiv_asm: bool = True
    top_k: int = 8
    max_samples: int = 32
    diversity_alpha: float = 1.0
    double_sided_verification: bool = False
    limit: Optional[int] = None
    ref_asm_column: str = None
    ref_asm_field: str = "reference_func_asm" # or stripped_ref_disassembly
    use_ref_from_results: bool = True
    gen_asm_field: str = "decompiled_object_disassembly" # or stripped_decompiled_object_disassembly
    dist_field: str = "asm_dist"
    exact_match_field: str = None  # If None, will use reloc_exact_match
    stripped_exact_match_field: str = None  # If None, will use reloc_exact_match_stripped
    generations_column: str = "generations"
    logprob_lp_alpha: float = 0.6
    resummarize_results: bool = False
    early_return_on_exact: bool = True  # vanilla: return only the first sample with asm distance 0; false ranks all samples (was eval_rerank_comprehensive.py)
    count_object_exact_match_as_correct: bool = False  # false: correct = io_correct (paper); true: io_correct or object_exact_match
    verifier_remote_endpoint: Optional[str] = None  # added for artifact evaluation: Runpod worker-vllm endpoint URL (https://api.runpod.ai/v2/<ID>); unset = local vLLM
    
    
    def __post_init__(self) -> None:
        if self.asm_prompt_format not in {"basic_asm_diff", "basic_asm_no_diff"}:
            raise ValueError(
                f"Invalid asm_prompt_format '{self.asm_prompt_format}'. "
                "Expected 'basic_asm_diff' or 'basic_asm_no_diff'."
            )
        if self.verification_strategy not in {"vanilla", "heuristic_pairwise", "asm_dist", "logprob_lp"}:
            raise ValueError(
                f"Invalid verification_strategy '{self.verification_strategy}'. "
                "Expected 'vanilla' or 'heuristic_pairwise' or 'asm_dist'."
            )
        if self.top_k <= 0:
            raise ValueError("top_k must be positive.")
        if self.limit is not None and self.limit <= 0:
            raise ValueError("limit, if provided, must be positive.")
        if not self.output_dir:
            raise ValueError("output_dir must be provided and non-empty.")
    
    
class ClassifierVerifier:
    def __init__(self, cfg: SearchConfig):
        self.cfg = cfg
        self.model_path = cfg.verifier_model_path
        self.tokenizer_path = cfg.verifier_tokenizer_path
        self.devices = cfg.verifier_devices
        self.asm_prompt_format = cfg.asm_prompt_format
        assert self.asm_prompt_format in ["basic_asm_diff", "basic_asm_no_diff"], f"Invalid asm prompt format, got {self.asm_prompt_format} but expected 'basic_asm_diff' or 'basic_asm_no_diff'"
        self.max_prompt_tokens = 4000
        self.prompt_tokenizer = AutoTokenizer.from_pretrained(
            self.tokenizer_path, trust_remote_code=True
        )
        self._devnull = open(os.devnull, "w", encoding="utf-8")
        atexit.register(self._devnull.close)
        self.load_model()

    def load_model(self):
        from vllm import LLM  # imported here so byte-dist and log-prob reranking run without vllm
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(self.devices)
        self.llm = LLM(model=self.model_path,
                       tokenizer=self.tokenizer_path, 
                       enforce_eager=True, 
                       tensor_parallel_size=len(self.devices),
                       runner="pooling")

    def _classify(self, prompts):
        # returns the class probabilities of each prompt
        with self._suppress_vllm_output():
            outputs = self.llm.classify(prompts)
        return [output.outputs.probs for output in outputs]
        
    def make_prompt(self, reference_asm, generated_asm, split):
        assert split in {"synthetic", "real"}, f"Invalid split '{split}'. Expected 'synthetic' or 'real'."
        prompt = asm_diff_prompt(reference_asm, generated_asm, use_diff=self.asm_prompt_format == "basic_asm_diff", split=split)
        return self._truncate_prompt(prompt)

    def _truncate_prompt(self, prompt: str) -> str:
        tokenized = self.prompt_tokenizer(
            prompt,
            add_special_tokens=False,
            truncation=False,
        )
        token_ids = tokenized["input_ids"]
        if token_ids and isinstance(token_ids[0], list):
            token_ids = token_ids[0]
        if len(token_ids) <= self.max_prompt_tokens:
            return prompt
        truncated_ids = token_ids[: self.max_prompt_tokens]
        return self.prompt_tokenizer.decode(
            truncated_ids,
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )

    @contextlib.contextmanager
    def _suppress_vllm_output(self):
        with contextlib.redirect_stdout(self._devnull), contextlib.redirect_stderr(self._devnull):
            yield
            
    def predict_individual(self, reference_asm, generated_asm, split):
        prompt = self.make_prompt(reference_asm, generated_asm, split)
        with self._suppress_vllm_output():
            output = self.llm.classify(prompt)
        probs = output.outputs.probs
        positive_prob = probs[1]
        return positive_prob
    
    def predict_batch(self, reference_asm_list, generated_asm_list, split):
        prompts = [self.make_prompt(reference_asm, generated_asm, split) for reference_asm, generated_asm in zip(reference_asm_list, generated_asm_list)]
        positive_probs = [probs[1] for probs in self._classify(prompts)]
        return positive_probs
    
    def predict_pairwise_matrix(self, generated_asm_list, split, reverse=True): 
        prompts = [] 
        for i in range(len(generated_asm_list)):
            for j in range(i+1, len(generated_asm_list)):
                gen_i = generated_asm_list[i]
                gen_j = generated_asm_list[j]
                prompt = self.make_prompt(gen_i, gen_j, split)
                prompts.append((i, j, prompt))
                if reverse:
                    prompt = self.make_prompt(gen_j, gen_i, split)
                    prompts.append((j, i, prompt))
        
        _prompts = [prompt for _, _, prompt in prompts]
        probs = [probs[1] for probs in self._classify(_prompts)]
        mtx = np.zeros((len(generated_asm_list), len(generated_asm_list)))
        for (i, j, prompt), prob in zip(prompts, probs):
            mtx[i, j] = prob
            # if reverse was set to True, we already filled in the other triangle of the matrix
            # but if it was not set, we can fill it in by copying the values from the other triangle
            if not reverse:
                mtx[j, i] = prob 
        # fill in diagonal elements
        for i in range(len(generated_asm_list)):
            mtx[i, i] = 1.0
        return mtx


class ClassifierVerifierRemoteEndpoint(ClassifierVerifier):
    # Added for artifact evaluation: send classification to a hosted Runpod worker-vllm endpoint
    # (started with RUNNER=pooling) so no local GPU is needed. Key from env REMOTE_ENDPOINT_API_KEY.
    def load_model(self):
        import requests
        self.session = requests.Session()
        self.session.headers["Authorization"] = "Bearer " + os.environ["REMOTE_ENDPOINT_API_KEY"]
        self.endpoint = self.cfg.verifier_remote_endpoint.rstrip("/")

    def _classify(self, prompts):
        import time
        job = {"input": {"route": "/classify", "body": {"input": prompts}}}
        resp = self.session.post(self.endpoint + "/runsync", json=job, timeout=600).json()
        # a cold worker can take minutes; runsync then returns the job id and we poll
        while resp.get("status") in ("IN_QUEUE", "IN_PROGRESS"):
            time.sleep(5)
            resp = self.session.get(self.endpoint + "/status/" + resp["id"], timeout=600).json()
        if resp.get("status") != "COMPLETED":
            raise RuntimeError(f"Remote classify failed: {resp}")
        output = resp["output"]
        if isinstance(output, list):  # the worker's handler yields its result
            output = output[0]
        return [d["probs"] for d in sorted(output["data"], key=lambda d: d["index"])]


def logprob_lp_rerank(cumulative_logprob: float, token_length: int, alpha: float = 0.6):     
    lp = np.power((5 + token_length), alpha) / np.power(6, alpha)
    cumulative_logprob_lp = cumulative_logprob / lp 
    return cumulative_logprob_lp
    
def get_row_verification_scores(row, verifier: ClassifierVerifier, cfg: SearchConfig):
    results = row["results"]
    generations = row[cfg.generations_column]
    results = first_n_results(results, cfg.max_samples)
    generations = generations[:cfg.max_samples]
    ambiguous_results = {}
    final_results = {}
    equiv_asm = False
    if not cfg.use_ref_from_results:
        ref_asm = row[cfg.ref_asm_column]
    else:
        if not results:
            return {}
        # Get first result - handle both string and int keys
        first_key = list(results.keys())[0]
        ref_asm = results[first_key][cfg.ref_asm_field]
    if ref_asm is None or ref_asm == "":
        raise ValueError(f"Reference assembly is None or empty for row {row['fname']} func def is {row['func_def']}")
    for index, generation in enumerate(generations):
        # result = results[str(index)]
        result = results.get(str(index), None)
        if result is None:
            logging.warning(f"Result is None for index {index} for row {row['fname']}")
            final_results[str(index)] = {
                "is_ambiguous": False,
                "verification_score": 0.0,
                "generation": generation,
                "reference_asm": None,
                "generated_asm": None,
            }
            continue
        generated_asm = result[cfg.gen_asm_field]
        if result["compilation_failed"] or generated_asm is None or generated_asm == "":
            final_results[str(index)] = {
                "is_ambiguous": False,
                "verification_score": 0.0,
                "generation": generation,
                "reference_asm": None,
                "generated_asm": None,
            }
        elif result[cfg.dist_field] == 0.0: 
            equiv_asm = True
            final_results[str(index)] = {
                "is_ambiguous": False,
                "verification_score": 1.0,
                "generation": generation,
                "reference_asm": None,
                "generated_asm": None,
            }
        else: 
            ambiguous_results[str(index)] = {
                "reference_asm": ref_asm,
                "generated_asm": generated_asm,
                "generation": generations[index],
            }

    if cfg.stop_if_equiv_asm and equiv_asm:
        return final_results

    if not ambiguous_results:
        return final_results

    reference_asm_list = [value["reference_asm"] for value in ambiguous_results.values()]
    generated_asm_list = [value["generated_asm"] for value in ambiguous_results.values()]
    if any(reference_asm is None for reference_asm in reference_asm_list): 
        raise ValueError(f"Reference assembly is None for row {row['fname']} func def is {row['func_def']}")
    if any(generated_asm is None for generated_asm in generated_asm_list):
        raise ValueError(f"Generated assembly is None for row {row['fname']} func def is {row['func_def']}")
    probs = verifier.predict_batch(reference_asm_list, generated_asm_list, cfg.split)

    for (index, value), prob in zip(ambiguous_results.items(), probs):
        final_results[index] = {
            "is_ambiguous": True,
            "verification_score": prob,
            "reference_asm": value["reference_asm"],
            "generated_asm": value["generated_asm"],
            "generation": value["generation"],
        }
    
    return final_results


def get_pariwise_scores(results_dict: dict, verifier: ClassifierVerifier, cfg: SearchConfig):
    generated_asm_list = [result["generated_asm"] for result in results_dict.values()]
    mtx = verifier.predict_pairwise_matrix(generated_asm_list, cfg.split, reverse=cfg.double_sided_verification)
    return mtx


def first_n_results(results_dict: dict, n: int):
    keys = list(results_dict.keys())
    return {key: results_dict[key] for key in keys[:n]}


def process_row_vanilla_verification(row, verifier: ClassifierVerifier, cfg: SearchConfig):
    # return the index with the highest verification score
    verification_scores = get_row_verification_scores(row, verifier, cfg)
    clear_results = {
        index: result
        for index, result in verification_scores.items()
        if not result["is_ambiguous"]
    }
    if cfg.early_return_on_exact and clear_results:
        sorted_clear = sorted(
            clear_results.items(),
            key=lambda item: item[1]["verification_score"],
            reverse=True,
        )
        if sorted_clear[0][1]["verification_score"] == 1.0:
            return [sorted_clear[0][0]], verification_scores
    
    # if no clear results, just return the top k results based on verification score
    sorted_results = sorted(
        verification_scores.items(),
        key=lambda item: item[1]["verification_score"],
        reverse=True,
    )
    return [key for key, _ in sorted_results[: cfg.top_k]], verification_scores


def process_row_heuristic_pairwise_verification(row, verifier: ClassifierVerifier, cfg: SearchConfig):
    ## get verification scores 
    verification_scores = get_row_verification_scores(row, verifier, cfg)
    clear_results = {
        index: result
        for index, result in verification_scores.items()
        if not result["is_ambiguous"]
    }
    if clear_results:
        sorted_clear = sorted(
            clear_results.items(),
            key=lambda item: item[1]["verification_score"],
            reverse=True,
        )
        if sorted_clear[0][1]["verification_score"] == 1.0:
            return [sorted_clear[0][0]], verification_scores

    ambiguous_results = {
        index: result
        for index, result in verification_scores.items()
        if result["is_ambiguous"]
    }
    if not ambiguous_results:
        sorted_results = sorted(
            verification_scores.items(),
            key=lambda item: item[1]["verification_score"],
            reverse=True,
        )
        return [key for key, _ in sorted_results[: cfg.top_k]], verification_scores

    sorted_ambiguous_results = sorted(
        ambiguous_results.items(),
        key=lambda item: item[1]["verification_score"],
        reverse=True,
    )
    if len(sorted_ambiguous_results) == 1:
        return [sorted_ambiguous_results[0][0]]
    # then get pairwise scores 
    generated_asm_list = [result["generated_asm"] for _, result in sorted_ambiguous_results]
    mtx = verifier.predict_pairwise_matrix(generated_asm_list, cfg.split, reverse=cfg.double_sided_verification)
    # then do the heuristic selection
    k = min(cfg.top_k, len(sorted_ambiguous_results))  # or however you want to set k
    alpha = cfg.diversity_alpha 
    
    selected_indices = []  # indices into sorted_ambiguous_results
    selected = []  # final selected keys
    remaining_indices = list(range(len(sorted_ambiguous_results)))
    
    for _ in range(k):
        best_score = float('-inf')
        best_idx = None
        
        for idx in remaining_indices:
            # Quality score: P(prog == ref)
            quality = sorted_ambiguous_results[idx][1]["verification_score"]
            
            # Diversity penalty: sum of similarities to already selected programs
            similarity_penalty = 0
            # alternatives: we could take the max over all the similarities 
            
            for selected_idx in selected_indices:
                # mtx[idx, selected_idx] gives P(prog_idx == prog_selected_idx)
                similarity_penalty += mtx[idx, selected_idx]
                # similarity_penalty += mtx[selected_idx, idx]
                
            # normalize the similarity penalty by the number of selected indices
            similarity_penalty /= (len(selected_indices) + 1) 
            # Marginal gain
            marginal_gain = quality - alpha * similarity_penalty
            
            if marginal_gain > best_score:
                best_score = marginal_gain
                best_idx = idx
        if best_idx is None:
            best_idx = remaining_indices[0]
        elif best_idx not in remaining_indices:
            logging.critical(f"Best index {best_idx} not in remaining indices {remaining_indices}")
            best_idx = remaining_indices[0]
        # Add best program to selected set
        selected_indices.append(best_idx)
        remaining_indices.remove(best_idx)
        selected.append(sorted_ambiguous_results[best_idx][0])  # append the original key
    
    return selected, verification_scores


def process_row_asm_dist_verification(row, verifier: ClassifierVerifier, cfg: SearchConfig):
    results = row["results"]
    results = first_n_results(results, cfg.max_samples)
    sorted_results = sorted(
        results.items(),
        key=lambda item: item[1][cfg.dist_field],
        reverse=False,
    )
    indices = [key for key, _ in sorted_results[: cfg.top_k]] if len(sorted_results) > cfg.top_k else [key for key, _ in sorted_results]
    return indices, None


def process_row_logprob_lp_rerank(row, verifier: ClassifierVerifier, cfg: SearchConfig):
    log_probs = row["logprobs"]
    results_keys = list(row["results"].keys())  # Get actual keys from results dict
    results_keys_set = set(results_keys)
    log_probs_lp = [logprob_lp_rerank(log_prob["cumulative_logprob"], log_prob["token_length"], cfg.logprob_lp_alpha) for log_prob in log_probs]
    ascending_indices = np.argsort(log_probs_lp)
    descending_indices = ascending_indices[::-1]
    # Return keys matching the results dict key type, only for indices that exist in results
    # Results keys might be strings or ints, so check both
    reranked_keys = []
    for index in descending_indices:
        # Try both string and int versions of the index
        if str(index) in results_keys_set:
            reranked_keys.append(str(index))
        elif index in results_keys_set:
            reranked_keys.append(index)
        if len(reranked_keys) >= cfg.top_k:
            break
    return reranked_keys, None
        
# def check_best_of_n_results(results_dict: dict, indices: list):
#     is_correct = False 
#     for index in indices:
#         result = results_dict[index]
#         if result["io_correct"]:
#             is_correct = True
#             break
#     return is_correct

def check_best_of_n_results(results_dict: dict, indices: list, exact_match_field: str = None, stripped_exact_match_field: str = None, count_object_exact_match_as_correct: bool = False):
    is_correct = False 
    c_dist = float('inf')
    runtime_ok = False 
    compile_ok = False 
    io_percentage = 0.0
    reloc_exact_match = False 
    stripped_reloc_exact_match = False 
    
    # Use provided field or fall back to default
    _exact_match_field = exact_match_field or "reloc_exact_match"
    _stripped_exact_match_field = stripped_exact_match_field or "reloc_exact_match_stripped"
    
    for index in indices:
        result = results_dict[index]
        # optional (off by default, the paper counts io_correct only): object_exact_match implies io_correct — apply the same override here
        # so that already-evaluated results on disk benefit without re-running
        # the evaluator (reloc_exact_match is intentionally excluded because it
        # requires correct symbol-name alignment, which we can't assume for
        # stripped binaries).
        sample_correct = result["io_correct"] or (count_object_exact_match_as_correct and result.get("object_exact_match", False))
        is_correct |= sample_correct
        c_dist = min(c_dist, result["c_dist"])
        runtime_ok |= not result["run_failed"] and not result["compilation_failed"]
        compile_ok |= not result["compilation_failed"]
        io_percentage = max(io_percentage, result["io_percentage"])
        reloc_exact_match |= result.get(_exact_match_field, False)
        stripped_reloc_exact_match |= result.get(_stripped_exact_match_field, False)
    # Cap inf (compilation failed for all selected samples) at 1.0 so the mean stays finite
    if c_dist == float('inf'):
        c_dist = 1.0
    return is_correct, c_dist, runtime_ok, compile_ok, io_percentage, reloc_exact_match, stripped_reloc_exact_match


reranking_strategy_to_function = {
    "vanilla": process_row_vanilla_verification,
    "heuristic_pairwise": process_row_heuristic_pairwise_verification,
    "asm_dist": process_row_asm_dist_verification,
    "logprob_lp": process_row_logprob_lp_rerank,
}
    

def _json_default(obj):
    if obj is pd.NaT:
        return None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (pd.Timestamp, datetime, date)):
        return obj.isoformat()
    if isinstance(obj, (pd.Timedelta, np.timedelta64)):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if hasattr(obj, "item"):
        try:
            return obj.item()
        except Exception:
            pass
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def main(args: SearchConfig):
    results_df = pd.read_json(args.results_file, lines=True)
    # generations = results_df[args.generations_column]
    # results = results_df[args.results_column]
    
    if args.limit is not None:
        results_df = results_df.head(args.limit)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    ## make verifier pipe, this is the re-ranker 
    verifier_class = ClassifierVerifierRemoteEndpoint if args.verifier_remote_endpoint else ClassifierVerifier
    verifier = verifier_class(args) if args.verification_strategy not in ["asm_dist", "logprob_lp"] else None
    n_total = 0 
    max_k = args.top_k
    
    best_of_n_correct = {n: 0 for n in range(max_k + 1)}
    best_of_n_c_distinct = {n: [] for n in range(max_k + 1)}
    best_of_n_executed = {n: [] for n in range(max_k + 1)}
    best_of_n_compiles = {n: [] for n in range(max_k + 1)}
    best_of_n_io_percentage = {n: [] for n in range(max_k + 1)}
    best_of_n_reloc_exact_match = {n: [] for n in range(max_k + 1)}
    best_of_n_stripped_reloc_exact_match = {n: [] for n in range(max_k + 1)}
    
    reranked_rows = []

    pbar = tqdm(
        total=len(results_df),
        desc=f"Processing rows (correct: 0, total: {n_total}, accuracy: 0.00%)",
    )
    reranking_function = reranking_strategy_to_function[args.verification_strategy]
    for _, row in results_df.iterrows():
        indices, verification_scores = reranking_function(row, verifier, args)
        # Filter out indices that don't exist in results (can happen if result was None)
        indices = [key for key in indices if key in row["results"]]
        reranked_results = {key: copy.deepcopy(row["results"][key]) for key in indices}
        
        # Merge verification scores into reranked_results
        if verification_scores is not None:
            for key in reranked_results:
                if key in verification_scores:
                    reranked_results[key]["verification_score"] = verification_scores[key]["verification_score"]
                    reranked_results[key]["is_ambiguous"] = verification_scores[key]["is_ambiguous"]

        row_dict = row.to_dict()
        row_dict["reranked_indices"] = indices
        row_dict["reranked_results"] = reranked_results
        reranked_rows.append(row_dict)

        # is_correct = check_best_of_n_results(row["results"], indices)
        
        for n in range(max_k + 1):
            is_correct, c_dist, runtime_ok, compile_ok, io_percentage, reloc_exact_match, stripped_reloc_exact_match = check_best_of_n_results(
                row["results"], indices[:n], 
                exact_match_field=args.exact_match_field,
                stripped_exact_match_field=args.stripped_exact_match_field,
                count_object_exact_match_as_correct=args.count_object_exact_match_as_correct
            )
            best_of_n_correct[n] += is_correct
            best_of_n_c_distinct[n].append(c_dist)
            best_of_n_executed[n].append(runtime_ok)
            best_of_n_compiles[n].append(compile_ok)
            best_of_n_io_percentage[n].append(io_percentage)
            best_of_n_reloc_exact_match[n].append(reloc_exact_match)
            best_of_n_stripped_reloc_exact_match[n].append(stripped_reloc_exact_match)
        n_total += 1
        pct_correct_at_1 = best_of_n_correct[1] / n_total if n_total else 0.0
        pct_c_dist_at_1 = np.mean(best_of_n_c_distinct[1]) if best_of_n_c_distinct[1] else 1.0
        pct_runtime_ok_at_1 = np.mean(best_of_n_executed[1]) if best_of_n_executed[1] else 0.0
        pct_compile_ok_at_1 = np.mean(best_of_n_compiles[1]) if best_of_n_compiles[1] else 0.0
        pct_io_percentage_at_1 = np.mean(best_of_n_io_percentage[1]) if best_of_n_io_percentage[1] else 0.0
        pct_reloc_exact_match_at_1 = np.mean(best_of_n_reloc_exact_match[1]) if best_of_n_reloc_exact_match[1] else 0.0
        pct_stripped_reloc_exact_match_at_1 = np.mean(best_of_n_stripped_reloc_exact_match[1]) if best_of_n_stripped_reloc_exact_match[1] else 0.0
        pbar.set_description(
            f"Processing rows (@1: total: {n_total}, accuracy: {100 * pct_correct_at_1:.2f}%, c_dist: {100 * pct_c_dist_at_1:.2f}%, runtime_ok: {100 * pct_runtime_ok_at_1:.2f}%, compile_ok: {100 * pct_compile_ok_at_1:.2f}%, io_percentage: {pct_io_percentage_at_1:.2f}%)"
        )
        pbar.update(1)
    pbar.close()
    final_accuracy = (best_of_n_correct[1] / n_total * 100) if n_total else 0.0
    print(f"Accuracy @1: {final_accuracy:.2f}%")

    reranked_path = output_dir / "reranked_results.jsonl"
    with reranked_path.open("w") as f:
        for row_dict in reranked_rows:
            f.write(json.dumps(row_dict, default=_json_default))
            f.write("\n")

    best_of_n_stats = {
        str(n): {
            "correct": best_of_n_correct[n],
            "accuracy": (best_of_n_correct[n] / n_total) if n_total else 0.0,
            "c_dist": np.mean(best_of_n_c_distinct[n]) if best_of_n_c_distinct[n] else 1.0,
            "runtime_ok": np.mean(best_of_n_executed[n]) if best_of_n_executed[n] else 0.0,
            "compile_ok": np.mean(best_of_n_compiles[n]) if best_of_n_compiles[n] else 0.0,
            "io_percentage": np.mean(best_of_n_io_percentage[n]) if best_of_n_io_percentage[n] else 0.0,
            "reloc_exact_match": np.mean(best_of_n_reloc_exact_match[n]) if best_of_n_reloc_exact_match[n] else 0.0,
            "stripped_reloc_exact_match": np.mean(best_of_n_stripped_reloc_exact_match[n]) if best_of_n_stripped_reloc_exact_match[n] else 0.0,
        }
        for n in range(max_k + 1)
    }
    stats = {
        "total_rows": n_total,
        "overall_accuracy_pct": final_accuracy,
        "best_of_n": best_of_n_stats,
    }
    stats_path = output_dir / "best_of_n_stats.json"
    with stats_path.open("w") as f:
        json.dump(stats, f, indent=2, default=_json_default)
    
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()
    config = yaml.load(open(args.config, "r"), Loader=yaml.FullLoader)
    cfg = SearchConfig(**config)
    main(cfg)
    
    
    
    
    
    
    
    