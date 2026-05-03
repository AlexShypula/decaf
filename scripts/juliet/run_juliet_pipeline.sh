#!/usr/bin/env bash
# Juliet O2 — vulnerability-recovery reproduction pipeline.
#
# Default (no arg, or "all") runs end-to-end: Ghidra prepare -> LLM inference
# -> evaluate -> rerank -> per-function populate -> CodeQL -> summarize. The
# GPU-heavy stages (infer, rerank) read configs/decaf_batch_juliet_ceiling_O2_funceval.yaml.
#
# Pass "analyze" to skip the GPU stages and re-run just the analysis side
# (populate from a pre-existing reranked_results.jsonl, CodeQL, summarize).
# This is the supported flow when you've downloaded the Decaf-Juliet-Funceval
# dataset (which ships reranked_results.jsonl).
#
# Stages:
#   all (default) prepare -> infer -> evaluate -> rerank -> analyze
#   analyze       populate -> codeql -> summarize  (paper-promised re-run flow)
#   prepare       Ghidra decompile (skipped if per_binary outputs are present)
#   infer         vLLM inference, 32 candidates per function
#   evaluate      compile/exec each candidate, compute byte distances
#   rerank        vanilla / log-prob / byte-dist reranking
#   populate      build per-function src/ tree per condition
#   codeql        run analyze.sh (CMake build + CodeQL queries + SARIF) per condition
#   summarize     emit the headline F1*/R* table from eval_ceiling.json files
#
# Usage:
#   bash scripts/juliet/run_juliet_pipeline.sh                # full end-to-end
#   bash scripts/juliet/run_juliet_pipeline.sh analyze        # paper-promised
#   bash scripts/juliet/run_juliet_pipeline.sh populate       # individual stage
#   ...

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

JULIET="$REPO_ROOT/data/downstream/juliet-test-suite-c"
EXP="$JULIET/funceval_O2_experiments"
RERANKED="$JULIET/batch_output_ceiling_O2_funceval/reranked_results.jsonl"
ALIGNMENTS="$EXP/_alignments"
MANIFEST_296="$JULIET/function_manifest.json"
MANIFEST_238="$JULIET/function_manifest_ceiling100.json"
PER_BINARY="$JULIET/batch_output_ceiling_O2_funceval/per_binary"
CFG="$REPO_ROOT/configs/decaf_batch_juliet_ceiling_O2_funceval.yaml"

# Per-function conditions to populate, in (name, populator-args) form.
# Each name -> "$EXP/<name>/src/". Paper-headline conditions: ghidra +
# the 3 reranking strategies (vanilla / byte_dist / logprob), all with
# system headers stripped to match the published table.
declare -a CONDS=(
    "ghidra_per_function|ghidra"
    "neural_no_headers_byte_dist_per_function|neural --method byte_dist --no-system-headers"
    "neural_no_headers_logprob_per_function|neural --method logprob  --no-system-headers"
    "neural_no_headers_vanilla_per_function|neural --method vanilla  --no-system-headers"
)

# ── batch-pipeline stages (GPU) ─────────────────────────────────────────────

run_batch_stage() {
    local stage="$1"
    echo "== Stage $stage =="
    python3 scripts/decaf_batch_pipeline.py --config "$CFG" --stage "$stage"
}

stage_prepare() {
    if [[ -d "$PER_BINARY" && -n "$(find "$PER_BINARY" -maxdepth 6 -name '*.c' -print -quit 2>/dev/null)" ]]; then
        echo "[prepare] per_binary ghidra outputs already present — skipping."
        echo "          (delete $PER_BINARY to force a clean re-prepare)"
        return 0
    fi
    run_batch_stage prepare
}

stage_infer()    { run_batch_stage infer; }
stage_evaluate() { run_batch_stage evaluate; }
stage_rerank()   { run_batch_stage rerank; }

# ── analysis stages (CPU) ───────────────────────────────────────────────────

stage_populate() {
    [[ -f "$RERANKED" ]] || { echo "ERROR: missing $RERANKED — run download.sh --juliet-only first."; exit 1; }
    [[ -d "$ALIGNMENTS" ]] || { echo "ERROR: missing $ALIGNMENTS"; exit 1; }
    [[ -f "$MANIFEST_296" ]] || { echo "ERROR: missing $MANIFEST_296"; exit 1; }
    for entry in "${CONDS[@]}"; do
        cond="${entry%%|*}"
        spec="${entry##*|}"
        kind="${spec%% *}"
        rest="${spec#* }"; [[ "$rest" == "$spec" ]] && rest=""
        out="$EXP/$cond/src"
        echo "== Populate $cond =="
        rm -rf "$out"
        if [[ "$kind" == "ghidra" ]]; then
            python3 -m scripts.decompeval.populate_per_function_ghidra \
                --function-manifest "$MANIFEST_296" \
                --alignments-dir   "$ALIGNMENTS" \
                --output-root      "$out" \
                $rest
        elif [[ "$kind" == "neural" ]]; then
            python3 -m scripts.decompeval.populate_per_function_neural \
                --function-manifest "$MANIFEST_296" \
                --alignments-dir   "$ALIGNMENTS" \
                --reranked         "$RERANKED" \
                --output-root      "$out" \
                $rest
        fi
    done
}

stage_codeql() {
    for entry in "${CONDS[@]}"; do
        cond="${entry%%|*}"
        d="$EXP/$cond"
        [[ -d "$d/src" ]] || { echo "  (skip $cond — no src/)"; continue; }
        echo "== CodeQL $cond =="
        bash scripts/decompeval/analyze.sh "$d" --manifest "$MANIFEST_296"
        # Aggregate against both manifests (296 + 238-ceiling-balanced)
        python3 -m scripts.decompeval.sarif_function_level \
            --sarif "$d/codeql_results.sarif" \
            --src-root "$d/src" \
            --function-manifest "$MANIFEST_296" \
            --build-failures "$d/build/build_failures.txt" \
            --json-out "$d/eval.json" > /dev/null
        python3 -m scripts.decompeval.sarif_function_level \
            --sarif "$d/codeql_results.sarif" \
            --src-root "$d/src" \
            --function-manifest "$MANIFEST_238" \
            --build-failures "$d/build/build_failures.txt" \
            --json-out "$d/eval_ceiling.json" > /dev/null
    done
}

stage_summarize() {
    python3 -m scripts.juliet.summarize_juliet
}

# Composite: paper-promised "analyze" mode (populate + codeql + summarize).
stage_analyze() {
    stage_populate
    stage_codeql
    stage_summarize
}

# ── dispatch ────────────────────────────────────────────────────────────────

MODE="${1:-all}"
case "$MODE" in
    all)
        stage_prepare
        stage_infer
        stage_evaluate
        stage_rerank
        stage_analyze
        ;;
    prepare)   stage_prepare ;;
    infer)     stage_infer ;;
    evaluate)  stage_evaluate ;;
    rerank)    stage_rerank ;;
    analyze)   stage_analyze ;;
    populate)  stage_populate ;;
    codeql)    stage_codeql ;;
    summarize) stage_summarize ;;
    *)
        echo "Usage: $0 [all|prepare|infer|evaluate|rerank|analyze|populate|codeql|summarize]" >&2
        exit 1
        ;;
esac

echo
echo "== Done =="
