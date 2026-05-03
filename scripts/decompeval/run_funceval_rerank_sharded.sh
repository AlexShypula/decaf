#!/usr/bin/env bash
# Sharded rerank for Juliet O2 funceval — 4 workers × 2 GPUs each.
#
# Splits batch_output_ceiling_O2_funceval/evaluated_results.jsonl into 4
# round-robin shards, runs `decaf_batch_pipeline.py --stage rerank` against
# each shard in parallel (GPUs 0,1 / 2,3 / 4,5 / 6,7), then concatenates
# the per-shard reranked_results.jsonl back into the canonical location.
#
# Why: the unsharded rerank uses a single 4-GPU verifier on the whole
# dataset (~9841 funcs × 32 samples = ~315k vanilla verifier calls). Splitting
# into 4 parallel 2-GPU workers gives roughly 4× throughput at the cost of
# 4× more vLLM memory. Per-shard verifier loads are independent.
#
# Doesn't touch decaf_batch_pipeline.py or decaf_e2e_pipeline.py — pure
# config-and-data sharding wrapper.
#
# Usage:
#   bash scripts/decompeval/run_funceval_rerank_sharded.sh
#   bash scripts/decompeval/run_funceval_rerank_sharded.sh split   # just split, don't run
#   bash scripts/decompeval/run_funceval_rerank_sharded.sh merge   # just merge, don't run
#   bash scripts/decompeval/run_funceval_rerank_sharded.sh run     # just run (assumes split already done)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

JULIET="$REPO_ROOT/data/downstream/juliet-test-suite-c"
ROOT_OUT="$JULIET/batch_output_ceiling_O2_funceval"
CFG="$REPO_ROOT/configs/decaf_batch_juliet_ceiling_O2_funceval.yaml"
NUM_SHARDS=4

MODE="${1:-all}"

split_eval_jsonl() {
    echo "[shard] splitting $ROOT_OUT/evaluated_results.jsonl into $NUM_SHARDS shards (round-robin)"
    python3 - <<PY
import json, os, shutil, yaml
from pathlib import Path

JULIET = Path("$JULIET")
ROOT = Path("$ROOT_OUT")
NUM = $NUM_SHARDS
CFG_PATH = Path("$CFG")
src = ROOT / "evaluated_results.jsonl"
assert src.exists(), f"missing {src}"

base_cfg = yaml.safe_load(CFG_PATH.read_text())

shard_dirs = []
for i in range(NUM):
    shard_dir = ROOT.parent / f"batch_output_ceiling_O2_funceval_rerank_shard{i}"
    shard_dir.mkdir(parents=True, exist_ok=True)
    shard_dirs.append(shard_dir)
    # Per-shard config: point output_dir at the shard dir, set verifier_devices
    # to a 2-GPU pair. CUDA_VISIBLE_DEVICES is set at the shell level too
    # (defense in depth — eval_rerank.py also re-sets it from the cfg).
    cfg = dict(base_cfg)
    cfg["output_dir"] = str(shard_dir)
    cfg["verifier_devices"] = f"{2*i},{2*i+1}"
    shard_cfg_path = shard_dir / "shard_config.yaml"
    shard_cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))

# Round-robin split
shard_files = [open(sd / "evaluated_results.jsonl", "w") for sd in shard_dirs]
counts = [0]*NUM
with open(src) as f:
    for idx, line in enumerate(f):
        s = idx % NUM
        shard_files[s].write(line)
        counts[s] += 1
for fh in shard_files:
    fh.close()

# Also share the callee mapping cache (read-only during rerank? actually
# stage_rerank doesn't use it; the merge step does. Sharing is harmless.)
src_cache = ROOT / "callee_mapping_cache.json"
if src_cache.exists():
    for sd in shard_dirs:
        dst = sd / "callee_mapping_cache.json"
        if not dst.exists():
            shutil.copy(src_cache, dst)

print(f"[split] rows per shard: {counts}")
print(f"[split] shard dirs:")
for sd in shard_dirs:
    print(f"  {sd}")
PY
}

run_shards() {
    echo "[shard] launching $NUM_SHARDS rerank workers in parallel"
    pids=()
    for i in $(seq 0 $((NUM_SHARDS-1))); do
        gpus="$((i*2)),$((i*2+1))"
        shard_dir="$JULIET/batch_output_ceiling_O2_funceval_rerank_shard$i"
        log="$shard_dir/rerank_shard.log"
        echo "  shard $i  GPUs=$gpus  log=$log"
        CUDA_VISIBLE_DEVICES=$gpus \
            python3 scripts/decaf_batch_pipeline.py \
                --config "$shard_dir/shard_config.yaml" \
                --stage rerank \
            > "$log" 2>&1 &
        pids+=($!)
    done
    echo "[shard] waiting for $NUM_SHARDS workers (PIDs: ${pids[*]})..."
    fail=0
    for i in $(seq 0 $((NUM_SHARDS-1))); do
        pid=${pids[$i]}
        if ! wait $pid; then
            echo "[shard] worker $i (PID $pid) FAILED — see $JULIET/batch_output_ceiling_O2_funceval_rerank_shard$i/rerank_shard.log"
            fail=1
        else
            echo "[shard] worker $i (PID $pid) ok"
        fi
    done
    [[ $fail -eq 0 ]] || { echo "[shard] one or more workers failed"; exit 1; }
}

merge_shards() {
    echo "[shard] merging shard reranked_results.jsonl -> $ROOT_OUT/reranked_results.jsonl"
    out="$ROOT_OUT/reranked_results.jsonl"
    if [[ -f "$out" ]]; then
        cp "$out" "$out.pre_shard_merge_backup"
        echo "  backed up existing -> $out.pre_shard_merge_backup"
    fi
    : > "$out"
    total=0
    for i in $(seq 0 $((NUM_SHARDS-1))); do
        shard_out="$JULIET/batch_output_ceiling_O2_funceval_rerank_shard$i/reranked_results.jsonl"
        if [[ ! -f "$shard_out" ]]; then
            echo "  ERROR: missing $shard_out"; exit 1
        fi
        n=$(wc -l < "$shard_out")
        cat "$shard_out" >> "$out"
        total=$((total + n))
        echo "  shard $i: $n rows"
    done
    echo "  merged $total rows -> $out"

    # Also union the callee_mapping_cache.json files (each shard may have
    # added new entries during rerank — though stage_rerank typically doesn't
    # touch the cache, that's a merge-stage concern. Be conservative.)
    python3 - <<PY
import json
from pathlib import Path
ROOT = Path("$ROOT_OUT")
JULIET = Path("$JULIET")
NUM = $NUM_SHARDS
out_cache = ROOT / "callee_mapping_cache.json"
merged = {}
if out_cache.exists():
    merged = json.loads(out_cache.read_text())
for i in range(NUM):
    p = JULIET / f"batch_output_ceiling_O2_funceval_rerank_shard{i}" / "callee_mapping_cache.json"
    if p.exists():
        merged.update(json.loads(p.read_text()))
out_cache.write_text(json.dumps(merged, indent=1))
print(f"  merged cache -> {out_cache} ({len(merged)} entries)")
PY
}

case "$MODE" in
    all)
        split_eval_jsonl
        run_shards
        merge_shards
        ;;
    split) split_eval_jsonl ;;
    run)   run_shards ;;
    merge) merge_shards ;;
    *)
        echo "Usage: $0 [all|split|run|merge]" >&2
        exit 1
        ;;
esac

echo "[shard] done."
