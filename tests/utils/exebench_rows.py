"""First rows of the ExeBench splits the tests use, stored in tests/data/exebench_rows/.

load_dataset('jordiae/exebench', split=...) builds every split of the dataset (hours, >100 GB) even when one split
is asked for, so the tests read these rows instead. They are exactly what load_dataset returns for the first rows
of each split (valid_synth rows 0-2, test_synth row 0, test_real row 0). Set EXEBENCH_FULL_DATASET=1 to load the
real dataset instead.
"""
import json
import os
from pathlib import Path

ROWS_DIR = Path(__file__).parent.parent / "data" / "exebench_rows"


def load_exebench_split(split):
    if os.environ.get("EXEBENCH_FULL_DATASET") == "1":
        from datasets import load_dataset
        return load_dataset('jordiae/exebench', split=split, trust_remote_code=True)
    with open(ROWS_DIR / f"{split}_head.jsonl") as f:
        return [json.loads(line) for line in f]
