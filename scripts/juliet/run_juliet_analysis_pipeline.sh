#!/usr/bin/env bash
# Juliet O2 function-level reproduction pipeline.
#
# Pulls from the shipped reranked outputs and produces every per-function
# condition reported in the paper, then runs CodeQL on each, then prints
# the headline comparison table.
#
# Stages:
#   populate    populate every per-function src/ tree from reranked_results.jsonl
#   analyze     run analyze.sh (cmake build + CodeQL queries + SARIF) per condition
#   summarize   emit comparison table from eval_ceiling.json files
#   all         populate -> analyze -> summarize  (default)
#
# Usage:
#   bash scripts/juliet/run_juliet_pipeline.sh                 # all stages
#   bash scripts/juliet/run_juliet_pipeline.sh populate
#   bash scripts/juliet/run_juliet_pipeline.sh analyze
#   bash scripts/juliet/run_juliet_pipeline.sh summarize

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

# Conditions to populate, in (name, populator-args) form.
# Each name → "$EXP/<name>/src/"
# Paper-table conditions plus a vanilla-ranking variant. All neural
# conditions strip system headers to match the paper. Ghidra stays no-headers.
declare -a CONDS=(
    "ghidra_per_function|ghidra"
    "neural_no_headers_byte_dist_per_function|neural --method byte_dist --no-system-headers"
    "neural_no_headers_logprob_per_function|neural --method logprob  --no-system-headers"
    "neural_no_headers_vanilla_per_function|neural --method vanilla  --no-system-headers"
)

stage_populate() {
    [[ -f "$RERANKED" ]] || { echo "ERROR: missing $RERANKED — run download script first."; exit 1; }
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

stage_analyze() {
    for entry in "${CONDS[@]}"; do
        cond="${entry%%|*}"
        d="$EXP/$cond"
        [[ -d "$d/src" ]] || { echo "  (skip $cond — no src/)"; continue; }
        echo "== Analyze $cond =="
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

MODE="${1:-all}"
case "$MODE" in
    populate)  stage_populate ;;
    analyze)   stage_analyze ;;
    summarize) stage_summarize ;;
    all)       stage_populate; stage_analyze; stage_summarize ;;
    *) echo "Usage: $0 [populate|analyze|summarize|all]" >&2; exit 1 ;;
esac
