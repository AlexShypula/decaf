from src.utils.prompt import clean_decompiled_source, clean_decompiled_header, decomp_header_source_prompt, build_header_source_target

from dataclasses import dataclass
from typing import List, Union, Optional
import argparse
import os
import logging
import yaml
import pandas as pd
from tqdm import tqdm
import joblib 
import contextlib
from joblib import Parallel, delayed
import sys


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
        

def setup_logging(debug: bool = False):
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    if debug:
        logger.setLevel(logging.DEBUG)
    return logger

def extract_input_data_and_header(item: dict, input_column: str) -> tuple[str, str]:
    """Extract input data from item based on column specification"""
    input_data = ""
    header = ""
    if "decompile" in input_column:
        # Handle decompile.source format like in inference.py
        colname = input_column.split(".")[0]  # Extract "decompile" from "decompile.source"
        sample_data = item[colname]
        if isinstance(sample_data, dict):
            header = sample_data["header"]
            header = clean_decompiled_header(header)
            input_data = sample_data["source"]
            input_data = clean_decompiled_source(input_data)
        else:
            raise ValueError(f"Sample data is not a dictionary: {sample_data}")
    else:
        # Handle direct column access
        raise ValueError(f"Unsupported input column: {input_column}, only decompile.source is supported")
    
    return input_data, header


## Huggingface Prompt-Completion Format
# {"prompt": "The sky is",
#  "completion": " blue."}


@dataclass
class Config:
    # Support both single file and list of files
    input_jsonl: Union[str, List[str]]
    input_columns: Union[str, List[str]]
    data_type: Union[str, List[str]]
    output_directory: str
    n_jobs: int = 1
    start_from: Optional[int] = None
    limit: Optional[int] = None
    debug: bool = False
    clean_redundant_deps: bool = False
    
    def _resolve_unions(self, value: Union[str, List[str]]) -> List[str]:
        if isinstance(value, str):
            return [value]
        return value
    
    def get_input_columns(self) -> List[str]:
        return self._resolve_unions(self.input_columns)
    
    def get_data_type(self) -> List[str]:
        return self._resolve_unions(self.data_type)
    
    def get_input_jsonl(self) -> List[str]:
        return self._resolve_unions(self.input_jsonl)


## anything important to note: 
## we need to know what datatype for each df
## for synth we will go to synth_deps, for real we will go to real_deps

def process_row(row: dict, config: Config) -> dict:
    """Process a single row and generate training examples."""
    data_type = row["_data_type"]
    deps_col = "synth_deps" if data_type == "synthetic" else "real_deps"
    deps = row[deps_col]
    func_def = row["func_def"]
    
    deps_first_examples = []
    source_first_examples = []
    serialize_dict_examples = []
    
    for input_column in config.get_input_columns():
    
        # decompiled_header, decompiled_source = extract_input_data_and_header(row, input_column)
        decompiled_source, decompiled_header = extract_input_data_and_header(row, input_column)
        prompt = decomp_header_source_prompt(decompiled_header, decompiled_source)
        
        deps_first_target = build_header_source_target(deps, func_def, "deps_first", config.clean_redundant_deps)
        source_first_target = build_header_source_target(deps, func_def, "source_first", config.clean_redundant_deps)
        serialize_dict_target = build_header_source_target(deps, func_def, "serialize_dict", config.clean_redundant_deps)
        
        deps_first_examples.append({
            "prompt": prompt,
            "completion": deps_first_target,
        })
        source_first_examples.append({
            "prompt": prompt,
            "completion": source_first_target,
        })
        serialize_dict_examples.append({
            "prompt": prompt,
            "completion": serialize_dict_target,
        })
    return {
        "deps_first": deps_first_examples,
        "source_first": source_first_examples,
        "serialize_dict": serialize_dict_examples,
    }


def main(config: Config):
    logger = setup_logging(config.debug)
    logger.info(f"Creating base training pairs for {config.input_jsonl}")
    
    # create output directory 
    os.makedirs(config.output_directory, exist_ok=True)
    
    input_files = config.get_input_jsonl()
    data_types = config.get_data_type()
    input_dfs = []
    for input_file, data_type in zip(input_files, data_types):
        df = pd.read_json(input_file, lines=True)
        df["_data_type"] = data_type
        input_dfs.append(df)
    input_df = pd.concat(input_dfs)
    
    rows = input_df.to_dict(orient="records")
    if config.start_from:
        rows = rows[config.start_from:]
    if config.limit:
        rows = rows[:config.limit]
    with tqdm_joblib(tqdm(total=len(rows), desc="Processing samples", file=sys.stderr)) as pbar:
        results = Parallel(n_jobs=config.n_jobs, prefer="threads")(delayed(process_row)(row, config) for row in rows)
    
    deps_first_examples = []
    source_first_examples = []
    serialize_dict_examples = []
    for result in results:
        deps_first_examples.extend(result["deps_first"])
        source_first_examples.extend(result["source_first"])
        serialize_dict_examples.extend(result["serialize_dict"])
    
    deps_first_df = pd.DataFrame(deps_first_examples)
    source_first_df = pd.DataFrame(source_first_examples)
    serialize_dict_df = pd.DataFrame(serialize_dict_examples)
    
    deps_first_df.to_json(os.path.join(config.output_directory, "deps_first.jsonl"), orient="records", lines=True)
    source_first_df.to_json(os.path.join(config.output_directory, "source_first.jsonl"), orient="records", lines=True)
    serialize_dict_df.to_json(os.path.join(config.output_directory, "serialize_dict.jsonl"), orient="records", lines=True)
    
    logger.info(f"Saved {len(deps_first_df)} deps_first examples")
    logger.info(f"Saved {len(source_first_df)} source_first examples")
    logger.info(f"Saved {len(serialize_dict_df)} serialize_dict examples")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create base training pairs from decompiled code")
    parser.add_argument("--config", type=str, required=True,
                        help="Path to YAML config file")
    
    args = parser.parse_args()
    
    with open(args.config, "r") as f:
        config_dict = yaml.safe_load(f)
    
    config = Config(**config_dict)
    
    main(config)