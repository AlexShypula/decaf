#!/usr/bin/env python
"""
Batch pipeline for decompiling many binaries in parallel.

Differences from decaf_e2e_pipeline.py (single-binary):
  - Stage 1 (prepare): Ghidra runs in parallel across all matching binaries;
    results are merged into one combined prepared.jsonl.
  - Stages 2–4 (infer / evaluate / rerank): operate on the combined JSONL,
    reusing the e2e stage functions directly (vLLM spun up once).
  - Stage 5 (merge): rows are grouped by binary_path, then merge_binary()
    from the e2e pipeline is called per binary, writing output into a
    mirrored directory tree under source_output_dir_{strategy}/.

Usage:
  python scripts/decaf_batch_pipeline.py --config configs/decaf_batch_juliet_subset2.yaml
  python scripts/decaf_batch_pipeline.py --config configs/decaf_batch_juliet_subset2.yaml \\
      --stage prepare
"""

import os
os.environ["MKL_THREADING_LAYER"] = "GNU"

import argparse
import dataclasses
import json
import logging
import sys
import time
import traceback
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml
from tqdm import tqdm

logger = logging.getLogger(__name__)

# Maps strategy_short used internally to the suffix appended to source_output_dir.
STRATEGY_DIR_SUFFIX: Dict[str, str] = {
    "logprob": "logprob",
    "byte_dist": "bytewise",
    "vanilla": "vanilla",
}


# ── Config ───────────────────────────────────────────────────────────────────

@dataclass
class BatchPipelineConfig:
    # ── Batch-specific ────────────────────────────────────────────────────────
    bin_dir: str = ""
    binary_suffix: str = "-stripped"
    ghidra_workers: int = 50
    # Base name for the per-strategy output dirs.  If empty, auto-derived from
    # bin_dir: "bin_subset_2" → "source_subset_2" at the same parent level.
    source_output_dir: str = ""

    # ── Stage 1: prepare ─────────────────────────────────────────────────────
    output_dir: str = "batch_pipeline_output"
    stripped: Optional[bool] = None          # None = auto-detect per binary
    decompile_column: str = "strip_decompile_-O0"
    extract_original_bytes: bool = True
    ghidra_address_set: Optional[str] = None

    # ── Stage 2: infer ────────────────────────────────────────────────────────
    model_name: str = ""
    inference_devices: str = "0"
    tensor_parallel_size: int = 1
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.9
    num_samples: int = 8
    temperature: float = 0.7
    top_p: float = 0.9
    max_tokens: int = 1024
    stop_sequences: List[str] = field(default_factory=lambda: ["#", "\n\n\n"])
    max_batch_size: Optional[int] = None
    add_header_to_prompt: bool = True
    opt_level: str = "O2"
    output_column: str = "generations"
    cleaned_output_column: str = "cleaned_generations"

    # ── Stage 3: evaluate ────────────────────────────────────────────────────
    compiler_flags: str = "-O2 -fno-inline -fno-builtin -lm"
    eval_stripped_bytes: bool = True
    n_jobs: int = 4
    max_generations: Optional[int] = None

    # ── Stage 4: rerank ──────────────────────────────────────────────────────
    logprob_alpha: float = 0.6
    verifier_model_path: Optional[str] = None
    verifier_devices: str = "0,1"

    # ── Stage 5: merge ───────────────────────────────────────────────────────
    merge_model: str = "gpt-4o-mini"

    # ── General ──────────────────────────────────────────────────────────────
    base_name: Optional[str] = None         # unused in batch; kept for e2e compat
    binary_path: str = ""                   # unused in batch; kept for e2e compat
    limit: Optional[int] = None
    debug: bool = False
    stages: List[str] = field(
        default_factory=lambda: ["prepare", "infer", "evaluate", "rerank", "merge"]
    )


def _resolve_source_output_dir(cfg: BatchPipelineConfig) -> Path:
    """Return the base Path for source output dirs (without strategy suffix)."""
    if cfg.source_output_dir:
        return Path(cfg.source_output_dir)
    stem = Path(cfg.bin_dir).name
    if stem.startswith("bin_"):
        source_stem = "source_" + stem[4:]
    else:
        source_stem = "source_" + stem
    return Path(cfg.bin_dir).parent / source_stem


# ── Stage 1: BATCH PREPARE ──────────────────────────────────────────────────

def find_stripped_binaries(bin_dir: str, suffix: str) -> List[Path]:
    """Recursively find all files whose name ends with *suffix*."""
    return sorted(p for p in Path(bin_dir).rglob(f"*{suffix}") if p.is_file())


def _prepare_one_binary(
    args: Tuple[str, str, str, Dict[str, Any]],
) -> Tuple[str, Optional[List[Dict[str, Any]]], Optional[str]]:
    """Worker: run prepare stage for a single binary (top-level for pickling).

    Returns (binary_path_str, rows_or_None, error_or_None).
    """
    binary_path_str, bin_dir_str, batch_output_dir_str, base_cfg_dict = args

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(process)d] %(levelname)s %(message)s",
    )

    from scripts.decaf_e2e_pipeline import stage_prepare, PipelineConfig

    binary_path = Path(binary_path_str)
    bin_dir = Path(bin_dir_str)
    batch_output_dir = Path(batch_output_dir_str)

    # Per-binary working dir mirrors the source tree under per_binary/
    rel = binary_path.relative_to(bin_dir)          # e.g. CWE121/good/name-stripped
    per_binary_dir = batch_output_dir / "per_binary" / rel.parent / binary_path.stem

    # Resume: if prepared.jsonl already exists for this binary, reuse it.
    prepared_jsonl = per_binary_dir / "prepared.jsonl"
    if prepared_jsonl.exists():
        rows: List[Dict[str, Any]] = []
        with open(prepared_jsonl) as fh:
            for line in fh:
                if line.strip():
                    rows.append(json.loads(line))
        return binary_path_str, rows, None

    # Build a PipelineConfig for this binary, inheriting shared settings.
    per_cfg = PipelineConfig(**{
        k: v for k, v in base_cfg_dict.items()
        if k in PipelineConfig.__dataclass_fields__
    })
    per_cfg.binary_path = str(binary_path)
    per_cfg.output_dir = str(per_binary_dir)
    per_cfg.base_name = binary_path.stem

    try:
        jsonl_path = stage_prepare(per_cfg)
        rows = []
        with open(jsonl_path) as fh:
            for line in fh:
                if line.strip():
                    rows.append(json.loads(line))
        return binary_path_str, rows, None
    except Exception as exc:
        return binary_path_str, None, f"{exc}\n{traceback.format_exc()}"


def batch_stage_prepare(cfg: BatchPipelineConfig) -> Path:
    """Parallel Ghidra decompilation → single combined prepared.jsonl."""
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    combined_jsonl = output_dir / "prepared.jsonl"
    if combined_jsonl.exists():
        logger.info(f"Skipping prepare: {combined_jsonl} already exists")
        return combined_jsonl

    binaries = find_stripped_binaries(cfg.bin_dir, cfg.binary_suffix)
    logger.info(
        f"Found {len(binaries)} binaries in {cfg.bin_dir} "
        f"matching suffix '{cfg.binary_suffix}'"
    )
    if not binaries:
        raise RuntimeError(
            f"No binaries found under {cfg.bin_dir} with suffix '{cfg.binary_suffix}'"
        )

    base_cfg_dict = dataclasses.asdict(cfg)

    worker_args = [
        (str(b), cfg.bin_dir, str(output_dir), base_cfg_dict)
        for b in binaries
    ]

    all_rows: List[Dict[str, Any]] = []
    failed: List[str] = []

    logger.info(f"Launching parallel Ghidra decompilation (workers={cfg.ghidra_workers})...")
    with ProcessPoolExecutor(max_workers=cfg.ghidra_workers) as executor:
        futures = {
            executor.submit(_prepare_one_binary, args): args[0]
            for args in worker_args
        }
        for future in tqdm(
            as_completed(futures), total=len(futures), desc="Preparing binaries"
        ):
            binary_path_str, rows, error = future.result()
            name = Path(binary_path_str).name
            if error:
                logger.error(f"FAILED {name}: {error}")
                failed.append(binary_path_str)
            elif not rows:
                logger.warning(f"  {name}: 0 functions extracted")
            else:
                logger.debug(f"  {name}: {len(rows)} functions")
                all_rows.extend(rows)

    if failed:
        logger.warning(f"{len(failed)}/{len(binaries)} binaries failed preparation:")
        for bp in failed:
            logger.warning(f"  {bp}")

    logger.info(f"Total rows across all binaries: {len(all_rows)}")

    with open(combined_jsonl, "w") as fh:
        for row in all_rows:
            fh.write(json.dumps(row) + "\n")

    logger.info(f"Saved combined prepared.jsonl → {combined_jsonl}")
    return combined_jsonl


# ── Stages 2–4: delegate to e2e ─────────────────────────────────────────────

def batch_stage_infer(cfg: BatchPipelineConfig) -> Path:
    """Batch inference: delegate to e2e stage_infer on combined prepared.jsonl."""
    from scripts.decaf_e2e_pipeline import stage_infer
    return stage_infer(cfg)  # type: ignore[arg-type]


def batch_stage_evaluate(cfg: BatchPipelineConfig) -> Path:
    """Batch evaluate: delegate to e2e stage_evaluate."""
    from scripts.decaf_e2e_pipeline import stage_evaluate
    return stage_evaluate(cfg)  # type: ignore[arg-type]


def batch_stage_rerank(cfg: BatchPipelineConfig) -> Path:
    """Batch rerank: delegate to e2e stage_rerank."""
    from scripts.decaf_e2e_pipeline import stage_rerank
    return stage_rerank(cfg)  # type: ignore[arg-type]


# ── Stage 5: BATCH MERGE ────────────────────────────────────────────────────

def batch_stage_merge(cfg: BatchPipelineConfig) -> List[str]:
    """Group reranked rows by source binary and write one .c per binary per strategy.

    Output layout (example for bin_subset_2 → source_subset_2):
      source_subset_2_logprob/CWE121/good/CWE121_...-bad-stripped.c
      source_subset_2_bytewise/CWE121/good/CWE121_...-bad-stripped.c
      source_subset_2_vanilla/CWE121/good/CWE121_...-bad-stripped.c
    """
    from scripts.decaf_e2e_pipeline import merge_binary, _load_callee_cache

    output_dir = Path(cfg.output_dir)
    _load_callee_cache(output_dir)
    reranked_path = output_dir / "reranked_results.jsonl"

    if not reranked_path.exists():
        raise FileNotFoundError(
            f"{reranked_path} not found. Run 'rerank' stage first."
        )

    source_base = _resolve_source_output_dir(cfg)
    bin_dir = Path(cfg.bin_dir)
    logger.info(f"Source output base: {source_base}")

    with open(reranked_path) as fh:
        all_rows = [json.loads(l) for l in fh if l.strip()]
    logger.info(f"Loaded {len(all_rows)} total rows")

    # Group rows by binary_path
    rows_by_binary: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in all_rows:
        bp = row.get("binary_path", "")
        rows_by_binary[bp].append(row)
    logger.info(f"Found {len(rows_by_binary)} distinct binaries in reranked results")

    # Detect which strategies are present across any row
    available_strategy_shorts = [
        s.replace("ranking_", "")
        for s in ["ranking_logprob", "ranking_byte_dist", "ranking_vanilla"]
        if any(s in r for r in all_rows)
    ]
    logger.info(f"Available strategies: {available_strategy_shorts}")

    all_written: List[str] = []

    for binary_path_str, rows in tqdm(rows_by_binary.items(), desc="Merging binaries"):
        if not binary_path_str:
            logger.warning("Skipping rows with empty binary_path")
            continue

        binary_path = Path(binary_path_str)

        # Compute relative path from bin_dir to reconstruct output tree
        try:
            rel_parent = binary_path.relative_to(bin_dir).parent  # e.g. CWE121/good
        except ValueError:
            rel_parent = Path("unknown")
            logger.warning(
                f"{binary_path.name}: not under bin_dir {bin_dir}, "
                f"placing under 'unknown/'"
            )

        # Per-binary Ghidra output lives under per_binary/
        per_binary_dir = (
            output_dir / "per_binary" / rel_parent / binary_path.stem
        )
        ghidra_dir = per_binary_dir / "ghidra_output"
        ghidra_c_path = ghidra_dir / f"{binary_path.stem}.c"
        ghidra_h_path = ghidra_dir / f"{binary_path.stem}.h"

        if not ghidra_c_path.exists():
            logger.warning(
                f"Ghidra .c missing for {binary_path.name}: {ghidra_c_path} — skipping"
            )
            continue

        # Build {strategy_short: output_path} for this binary
        strategy_output_paths: Dict[str, Path] = {}
        for strategy_short in available_strategy_shorts:
            dir_suffix = STRATEGY_DIR_SUFFIX.get(strategy_short, strategy_short)
            out_dir = source_base.parent / f"{source_base.name}_{dir_suffix}" / rel_parent
            strategy_output_paths[strategy_short] = out_dir / f"{binary_path.stem}.c"

        try:
            written = merge_binary(rows, ghidra_c_path, ghidra_h_path,
                                   strategy_output_paths, opt_level=cfg.opt_level)
            all_written.extend(written)
        except Exception as exc:
            logger.error(f"Merge failed for {binary_path.name}: {exc}")
            logger.debug(traceback.format_exc())

    logger.info(f"Merge complete: wrote {len(all_written)} .c files")
    return all_written


# ── Logging ──────────────────────────────────────────────────────────────────

def setup_logging(debug: bool = False, log_file: Optional[str] = None) -> None:
    level = logging.DEBUG if debug else logging.INFO
    fmt = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    root = logging.getLogger()
    root.setLevel(level)
    root.handlers.clear()
    ch = logging.StreamHandler()
    ch.setLevel(level)
    ch.setFormatter(fmt)
    root.addHandler(ch)
    if log_file:
        fh = logging.FileHandler(log_file, mode="w")
        fh.setLevel(level)
        fh.setFormatter(fmt)
        root.addHandler(fh)


# ── CLI ──────────────────────────────────────────────────────────────────────

STAGE_MAP = {
    "prepare": batch_stage_prepare,
    "infer": batch_stage_infer,
    "evaluate": batch_stage_evaluate,
    "rerank": batch_stage_rerank,
    "merge": batch_stage_merge,
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Batch decompilation pipeline across many binaries"
    )
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    parser.add_argument(
        "--stage",
        choices=list(STAGE_MAP),
        default=None,
        help="Run only a specific stage (default: run all configured stages)",
    )
    args = parser.parse_args()

    with open(args.config) as fh:
        raw_cfg = yaml.safe_load(fh)

    cfg = BatchPipelineConfig(**{
        k: v for k, v in raw_cfg.items()
        if k in BatchPipelineConfig.__dataclass_fields__
    })

    if args.stage:
        cfg.stages = [args.stage]

    Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)
    setup_logging(
        debug=cfg.debug,
        log_file=str(Path(cfg.output_dir) / "batch_pipeline.log"),
    )

    logger.info("=" * 60)
    logger.info("DECAF Batch Pipeline")
    logger.info("=" * 60)
    logger.info(f"bin_dir  : {cfg.bin_dir}")
    logger.info(f"suffix   : {cfg.binary_suffix}")
    logger.info(f"output   : {cfg.output_dir}")
    logger.info(f"stages   : {cfg.stages}")
    logger.info(f"model    : {cfg.model_name}")

    for stage_name in cfg.stages:
        logger.info(f"\n{'='*60}")
        logger.info(f"Stage: {stage_name.upper()}")
        logger.info(f"{'='*60}")
        start = time.time()
        try:
            result = STAGE_MAP[stage_name](cfg)
            elapsed = time.time() - start
            logger.info(f"Stage {stage_name} completed in {elapsed:.1f}s → {result}")
        except Exception as exc:
            logger.error(f"Stage {stage_name} failed: {exc}")
            logger.debug(traceback.format_exc())
            sys.exit(1)

    logger.info("\nBatch pipeline complete!")


if __name__ == "__main__":
    main()
