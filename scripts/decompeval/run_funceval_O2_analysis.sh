#!/usr/bin/env bash
# Juliet O2 funceval — rerank → merge → CodeQL analysis pipeline.
#
# Skips vanilla reranking (clears verifier_model_path in the funceval config),
# producing only logprob and byte_dist rerank outputs. Then runs the
# analyzability evaluation on four conditions:
#   _reference     — original Juliet sources (after unifdef)
#   ghidra/O2      — Ghidra baseline (.c + .h, #include patched)
#   neural_logprob/O2
#   neural_bytewise/O2
#
# Assumes evaluate stage is already done (evaluated_results.jsonl present).
#
# Usage:
#   bash data/downstream/juliet-test-suite-c/run_funceval_O2_analysis.sh
#   bash .../run_funceval_O2_analysis.sh rerank   # just rerank
#   bash .../run_funceval_O2_analysis.sh merge    # just merge
#   bash .../run_funceval_O2_analysis.sh analyze  # just populate + analyze + compare
#   bash .../run_funceval_O2_analysis.sh ghidra-sanitize   # populate ghidra with --sanitize, re-analyze

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

JULIET_DIR="$REPO_ROOT/data/downstream/juliet-test-suite-c"
MANIFEST="$JULIET_DIR/manifest_ceiling_O2_funceval.json"
EXPERIMENTS="$JULIET_DIR/funceval_O2_experiments"
CFG="$REPO_ROOT/configs/decaf_batch_juliet_ceiling_O2_funceval.yaml"

MODE="${1:-all}"

echo "[runbook] REPO_ROOT=$REPO_ROOT"
echo "[runbook] CFG=$CFG"
echo "[runbook] MANIFEST=$MANIFEST"
echo "[runbook] EXPERIMENTS=$EXPERIMENTS"
echo "[runbook] MODE=$MODE"

clear_vanilla() {
    python3 - <<PY
import yaml
p = "$CFG"
with open(p) as f: c = yaml.safe_load(f)
if c.get("verifier_model_path"):
    c["verifier_model_path"] = None
    with open(p, "w") as f: yaml.safe_dump(c, f, sort_keys=False)
    print(f"[clear_vanilla] cleared verifier_model_path in {p}")
else:
    print(f"[clear_vanilla] verifier_model_path already null in {p}")
PY
}

stage_rerank() {
    # NOTE: previously this called clear_vanilla to skip the vanilla rerank
    # (cost+time savings). Now we want vanilla rerank, so we leave the
    # config as-is. Pass --skip-vanilla as the runbook arg if you want the
    # old behavior.
    if [[ "${SKIP_VANILLA:-0}" == "1" ]]; then
        clear_vanilla
    fi
    echo "== Stage rerank =="
    python3 scripts/decaf_batch_pipeline.py --config "$CFG" --stage rerank
}

stage_merge() {
    echo "== Stage merge =="
    python3 scripts/decaf_batch_pipeline.py --config "$CFG" --stage merge
}

build_manifest() {
    echo "== Building funceval manifest =="
    # NOTE: _build_subset_manifest expects juliet_dir = parent of testcases/
    # (it appends `testcases` itself). Don't pass `testcases/` directly here.
    python3 - <<PY
from pathlib import Path
from scripts.decompeval.ceiling_pipeline import _build_subset_manifest
j = Path("$JULIET_DIR")
_build_subset_manifest(
    bin_dir    = j / "bin_subset_ceiling_O2",
    juliet_dir = j,
    per_binary = j / "batch_output_ceiling_O2_funceval" / "per_binary",
    source_roots = {
        "logprob":  j / "source_subset_ceiling_O2_funceval_logprob",
        "bytewise": j / "source_subset_ceiling_O2_funceval_bytewise",
    },
    output = Path("$MANIFEST"),
)
print(f"[build_manifest] wrote $MANIFEST")
PY
}

populate_all() {
    echo "== Populating conditions (no vanilla) =="
    python3 scripts/decompeval/populate_reference.py \
        --juliet-dir "$JULIET_DIR/testcases" \
        --manifest   "$MANIFEST" \
        --output-root "$EXPERIMENTS/_reference"

    # Default ghidra populate: .c + .h + #include patch (no sanitize yet)
    python3 scripts/decompeval/populate_ghidra.py \
        --juliet-dir "$JULIET_DIR" \
        --manifest   "$MANIFEST" \
        --opt-level  O2 \
        --experiments-root "$EXPERIMENTS"

    for method in logprob bytewise; do
        python3 scripts/decompeval/populate_neural.py \
            --juliet-dir "$JULIET_DIR" \
            --manifest   "$MANIFEST" \
            --method     "$method" --opt-level O2 \
            --experiments-root "$EXPERIMENTS"
    done
}

populate_ghidra_sanitized() {
    echo "== Repopulating ghidra with --sanitize =="
    python3 scripts/decompeval/populate_ghidra.py \
        --juliet-dir "$JULIET_DIR" \
        --manifest   "$MANIFEST" \
        --opt-level  O2 \
        --sanitize \
        --experiments-root "$EXPERIMENTS"
}

analyze_all() {
    echo "== CodeQL analysis on each condition =="
    for cond in _reference ghidra/O2 neural_logprob/O2 neural_bytewise/O2; do
        d="$EXPERIMENTS/$cond"
        if [[ ! -d "$d/src" ]]; then
            echo "  skipping $cond (no src/)"
            continue
        fi
        echo "  -> analyze $cond"
        bash scripts/decompeval/analyze.sh "$d" --manifest "$MANIFEST"
    done
}

compare() {
    echo "== Comparison table =="
    python3 scripts/decompeval/compare.py \
        --experiments-root "$EXPERIMENTS" \
        --output "$EXPERIMENTS/comparison_file_level.md"
    cat "$EXPERIMENTS/comparison_file_level.md"
}

case "$MODE" in
    all)
        stage_rerank
        stage_merge
        build_manifest
        populate_all
        analyze_all
        compare
        ;;
    rerank) stage_rerank ;;
    merge)  stage_merge ;;
    manifest) build_manifest ;;
    populate) populate_all ;;
    analyze)
        # idempotent re-run of populate + analyze + compare (no rerank/merge)
        build_manifest
        populate_all
        analyze_all
        compare
        ;;
    ghidra-sanitize)
        # Iterate on ghidra: re-populate with sanitize, re-analyze ghidra only
        populate_ghidra_sanitized
        bash scripts/decompeval/analyze.sh "$EXPERIMENTS/ghidra/O2" --manifest "$MANIFEST"
        compare
        ;;
    *)
        echo "Usage: $0 [all|rerank|merge|manifest|populate|analyze|ghidra-sanitize]" >&2
        exit 1
        ;;
esac

echo
echo "== Done =="
echo "  manifest    : $MANIFEST"
echo "  experiments : $EXPERIMENTS"
echo "  comparison  : $EXPERIMENTS/comparison_file_level.md"
