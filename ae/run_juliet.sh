#!/usr/bin/env bash
# Reproduces Table V of the paper: how many known bugs the CodeQL bug finder catches in decompiled code.
# CPU only, no GPU, no hosted models.
#
#   ae/run_juliet.sh                 all 238 functions; ends with "MATCHES the paper" (~9 min)
#   ae/run_juliet.sh --subset 20     first 20 functions only; a quick test, the numbers will NOT match the paper
#
# The functions come from Juliet, a set of small C programs with known bugs. We compare 4 versions of each function:
#   Ghidra          what the Ghidra decompiler produced
#   Byte Dist       what Decaf-22B produced, best of its 32 tries picked by Byte Dist
#   Log Prob        the same, picked by Log Prob
#   Decaf ReRanker  the same, picked by the Decaf ReRanker
# For each version it (1) writes every function to its own .c file, (2) runs CodeQL on them, (3) counts how many of
# the known bugs CodeQL found (F1, precision, recall), and prints the table next to the paper's numbers.
#
# What it reads (put there by ae/download_data.sh, under data/downstream/juliet-test-suite-c/):
#   function_manifest.json               the list of functions
#   function_manifest_ceiling100.json    the 238 of them that are scored
#   funceval_O2_experiments/_alignments/ Ghidra names functions FUN_<address>; these files say which real function
#                                        each FUN_ name is
#   batch_output_ceiling_O2_funceval/    Decaf-22B's 32 tries per function and which one each method picked
#                                        (reranked_results.jsonl), and Ghidra's output (per_binary/)
# Output: one folder per version under ae_runs/juliet_<time>/, and a log per step there (look in it if a step fails).
# Needs cmake, gcc, python3 and CodeQL (all in the container).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
JULIET_DIR="${JULIET_DIR:-$ROOT/data/downstream/juliet-test-suite-c}"
OUT="${OUT:-$ROOT/ae_runs/juliet_$(date +%Y%m%d_%H%M%S)}"
CPUS="${CPUS:-16}"
CODEQL="${CODEQL:-}"          # empty: use `gh codeql`; else path to a codeql executable
SUBSET=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --subset) SUBSET="$2"; shift 2 ;;
        *) echo "Usage: $0 [--subset N]" >&2; exit 1 ;;
    esac
done

cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
GHIDRA_NAME_MAPS="$JULIET_DIR/funceval_O2_experiments/_alignments"
DECAF_TRIES="$JULIET_DIR/batch_output_ceiling_O2_funceval/reranked_results.jsonl"
FUNCTIONS="$JULIET_DIR/function_manifest.json"
FUNCTIONS_SCORED="$JULIET_DIR/function_manifest_ceiling100.json"
mkdir -p "$OUT"

if (( SUBSET > 0 )); then
    python3 - "$FUNCTIONS_SCORED" "$OUT/functions_subset.json" "$SUBSET" <<'PY'
import json, sys
json.dump(json.load(open(sys.argv[1]))[:int(sys.argv[3])], open(sys.argv[2], "w"), indent=1)
PY
    FUNCTIONS="$OUT/functions_subset.json"; FUNCTIONS_SCORED="$OUT/functions_subset.json"
    echo "*** --subset $SUBSET: first $SUBSET of the 238 functions; results are NOT comparable to the paper numbers ***"
fi

if [[ -n "$CODEQL" ]]; then   # analyze.sh calls `gh codeql`; point it at the given binary
    mkdir -p "$OUT/bin"
    printf '#!/usr/bin/env bash\n[[ "${1:-}" == codeql ]] && { shift; exec "%s" "$@"; }\nexec /usr/bin/gh "$@"\n' "$CODEQL" > "$OUT/bin/gh"
    chmod +x "$OUT/bin/gh"; export PATH="$OUT/bin:$PATH"
fi
RUN=(nice -n 10 taskset -c "0-$((CPUS - 1))")

# the 4 versions: folder name -> name in the table, and how the Decaf-22B ones pick their try
CONDS=(ghidra neural_byte_dist neural_log_prob neural_reranker)
declare -A NAME=([ghidra]="Ghidra" [neural_byte_dist]="Byte Dist" [neural_log_prob]="Log Prob" [neural_reranker]="Decaf ReRanker")
declare -A METHOD=([neural_byte_dist]=byte_dist [neural_log_prob]=logprob [neural_reranker]=vanilla)

for c in "${CONDS[@]}"; do
    d="$OUT/$c"
    echo "== ${NAME[$c]}: extracting the functions"
    if [[ "$c" == ghidra ]]; then
        "${RUN[@]}" python3 -m scripts.decompeval.populate_per_function_ghidra \
            --function-manifest "$FUNCTIONS" --alignments-dir "$GHIDRA_NAME_MAPS" --output-root "$d/src" \
            > "$OUT/$c.extract.log" 2>&1
        grep -q "^Populated [1-9]" "$OUT/$c.extract.log" || \
            { echo "no Ghidra functions extracted (is the Juliet data complete?), see $OUT/$c.extract.log" >&2; exit 1; }
    else
        "${RUN[@]}" python3 -m scripts.decompeval.populate_per_function_neural \
            --function-manifest "$FUNCTIONS" --alignments-dir "$GHIDRA_NAME_MAPS" \
            --reranked "$DECAF_TRIES" --method "${METHOD[$c]}" --output-root "$d/src" \
            > "$OUT/$c.extract.log" 2>&1
    fi || { echo "extraction failed, see $OUT/$c.extract.log" >&2; exit 1; }

    echo "== ${NAME[$c]}: CodeQL"
    "${RUN[@]}" bash scripts/decompeval/analyze.sh "$d" --manifest "$FUNCTIONS" > "$OUT/$c.codeql.log" 2>&1 \
        || { echo "CodeQL failed, see $OUT/$c.codeql.log" >&2; exit 1; }
    [[ -f "$d/codeql_results.sarif" ]] || { echo "CodeQL wrote no results, see $OUT/$c.codeql.log" >&2; exit 1; }
    python3 -m scripts.decompeval.sarif_function_level --sarif "$d/codeql_results.sarif" --src-root "$d/src" \
        --function-manifest "$FUNCTIONS_SCORED" --build-failures "$d/build/build_failures.txt" \
        --json-out "$d/eval_ceiling.json" > /dev/null
done

python3 - "$OUT" "$SUBSET" <<'PY'
import json, sys
out, subset = sys.argv[1], int(sys.argv[2])
paper = {  # Table V (ae/paper_cells.csv): F1, P, R
    "ghidra": ("Ghidra", 1.7, 100.0, 0.8),
    "neural_byte_dist": ("Byte Dist", 25.0, 100.0, 14.3),
    "neural_log_prob": ("Log Prob", 29.6, 91.3, 17.6),
    "neural_reranker": ("Decaf ReRanker", 29.8, 95.5, 17.6)}
print("\nTable V, Juliet (CodeQL)" + (f"  [SUBSET of {subset} functions: NOT comparable to the paper]" if subset else ""))
print(f"{'':16}{'F1':>7}{'P':>8}{'R':>8}   |{'paper F1':>9}{'P':>8}{'R':>8}")
ok = True
for c, (name, *p) in paper.items():
    o = json.load(open(f"{out}/{c}/eval_ceiling.json"))["overall"]
    v = [round(100 * o[k], 1) for k in ("f1_all", "precision_all", "recall_all")]
    ok &= v == p
    print(f"{name:16}{v[0]:7.1f}{v[1]:8.1f}{v[2]:8.1f}   |{p[0]:9.1f}{p[1]:8.1f}{p[2]:8.1f}")
if not subset:
    print("MATCHES the paper" if ok else "DIFFERS from the paper")
PY
