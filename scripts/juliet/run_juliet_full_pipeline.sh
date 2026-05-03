#!/usr/bin/env bash
# Juliet O2 — full reproduction pipeline.
#
# Runs the GPU-heavy stages on top of the prebuilt artifacts shipped in
# Decaf-Juliet-Funceval (binaries + per-binary Ghidra outputs), then chains
# into run_juliet_analysis_pipeline.sh for CodeQL + summarize.
#
# Stages:
#   prepare    Ghidra decompile (skipped if per_binary/.../ghidra_output is present)
#   infer      vLLM inference, 32 candidates per function
#   evaluate   compile/exec each candidate, compute byte distances
#   rerank     vanilla / log-prob / byte-dist reranking — emits reranked_results.jsonl
#   analysis   populate per-function src/ + analyze.sh + summarize_juliet
#   all        prepare -> infer -> evaluate -> rerank -> analysis  (default)
#
# Usage:
#   bash scripts/juliet/run_juliet_full_pipeline.sh                # all
#   bash scripts/juliet/run_juliet_full_pipeline.sh prepare        # just Ghidra
#   bash scripts/juliet/run_juliet_full_pipeline.sh infer          # just inference
#   bash scripts/juliet/run_juliet_full_pipeline.sh evaluate       # just evaluate
#   bash scripts/juliet/run_juliet_full_pipeline.sh rerank         # just rerank
#   bash scripts/juliet/run_juliet_full_pipeline.sh analysis       # just analysis
#
# Edit the config first if your model paths or GPU topology differ:
#   configs/decaf_batch_juliet_ceiling_O2_funceval.yaml
# Default model is Decaf-Gen-22b. To swap to 1.3b/6.7b, change `model_name`.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

JULIET="$REPO_ROOT/data/downstream/juliet-test-suite-c"
CFG="$REPO_ROOT/configs/decaf_batch_juliet_ceiling_O2_funceval.yaml"
PER_BINARY="$JULIET/batch_output_ceiling_O2_funceval/per_binary"

MODE="${1:-all}"

echo "[full] REPO_ROOT=$REPO_ROOT"
echo "[full] CFG=$CFG"
echo "[full] MODE=$MODE"

run_stage() {
    local stage="$1"
    echo "== Stage $stage =="
    python3 scripts/decaf_batch_pipeline.py --config "$CFG" --stage "$stage"
}

stage_prepare() {
    if [[ -d "$PER_BINARY" && -n "$(find "$PER_BINARY" -maxdepth 6 -name '*.c' -print -quit 2>/dev/null)" ]]; then
        echo "[prepare] per_binary ghidra outputs already present — skipping Ghidra decompile."
        echo "          (delete $PER_BINARY to force a clean re-prepare)"
        return 0
    fi
    run_stage prepare
}

stage_infer()    { run_stage infer; }
stage_evaluate() { run_stage evaluate; }
stage_rerank()   { run_stage rerank; }

stage_analysis() {
    bash "$SCRIPT_DIR/run_juliet_analysis_pipeline.sh" all
}

case "$MODE" in
    prepare)  stage_prepare ;;
    infer)    stage_infer ;;
    evaluate) stage_evaluate ;;
    rerank)   stage_rerank ;;
    analysis) stage_analysis ;;
    all)
        stage_prepare
        stage_infer
        stage_evaluate
        stage_rerank
        stage_analysis
        ;;
    *)
        echo "Usage: $0 [all|prepare|infer|evaluate|rerank|analysis]" >&2
        exit 1
        ;;
esac

echo
echo "[full] done."
