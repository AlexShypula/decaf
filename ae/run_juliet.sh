#!/usr/bin/env bash
# Reproduce Table V (Juliet, CodeQL F1/P/R) from the shipped per-function inputs. CPU only, no GPU, no network
# beyond what CodeQL needs to have its cpp-queries pack installed.
#
#   ae/run_juliet.sh                 # all 238 functions x 4 conditions (the paper numbers)
#   ae/run_juliet.sh --subset 20     # first 20 functions only: quick check, NOT comparable to the paper numbers
#
# Inputs (all under $JULIET_DIR = <repo>/data/downstream/juliet-test-suite-c, from the artifact data download):
#   function_manifest.json                                   148 KB  296 Juliet functions (populate)
#   function_manifest_ceiling100.json                        120 KB  238 functions that are scored (Table V)
#   funceval_O2_experiments/_alignments/                     1.7 MB  function-name alignments per binary
#   batch_output_ceiling_O2_funceval/reranked_results.jsonl  3.2 GB  32 Decaf candidates per function with all rankings
# Needs cmake, gcc, python3 and CodeQL (the `gh codeql` extension, or a codeql binary via CODEQL=/path/to/codeql).
# Writes $OUT/<condition>/{src,build,codeql_results.sarif,eval_ceiling.json}. Run it from the repo root of the
# container (data/ must be under the repo; the candidate rows store /workspaces/decompile_search/... paths).
# Full run: ~9 min on 16 cores (one CodeQL database per condition).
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
EXP="$JULIET_DIR/funceval_O2_experiments"
RERANKED="$JULIET_DIR/batch_output_ceiling_O2_funceval/reranked_results.jsonl"
MANIFEST_296="$JULIET_DIR/function_manifest.json"
MANIFEST_238="$JULIET_DIR/function_manifest_ceiling100.json"
mkdir -p "$OUT"

if (( SUBSET > 0 )); then
    python3 - "$MANIFEST_238" "$OUT/manifest_subset.json" "$SUBSET" <<'PY'
import json, sys
json.dump(json.load(open(sys.argv[1]))[:int(sys.argv[3])], open(sys.argv[2], "w"), indent=1)
PY
    MANIFEST_296="$OUT/manifest_subset.json"; MANIFEST_238="$OUT/manifest_subset.json"
    echo "*** --subset $SUBSET: first $SUBSET of the 238 functions; results are NOT comparable to the paper numbers ***"
fi

if [[ -n "$CODEQL" ]]; then   # analyze.sh calls `gh codeql`; point it at the given binary
    mkdir -p "$OUT/bin"
    printf '#!/usr/bin/env bash\n[[ "${1:-}" == codeql ]] && { shift; exec "%s" "$@"; }\nexec /usr/bin/gh "$@"\n' "$CODEQL" > "$OUT/bin/gh"
    chmod +x "$OUT/bin/gh"; export PATH="$OUT/bin:$PATH"
fi
RUN=(nice -n 10 taskset -c "0-$((CPUS - 1))")

CONDS=(ghidra_per_function neural_no_headers_byte_dist_per_function neural_no_headers_logprob_per_function neural_no_headers_vanilla_per_function)
declare -A NAME=([ghidra_per_function]="Ghidra" [neural_no_headers_byte_dist_per_function]="Byte Dist"
                 [neural_no_headers_logprob_per_function]="Log Prob" [neural_no_headers_vanilla_per_function]="Decaf ReRanker")
for c in "${CONDS[@]}"; do
    d="$OUT/$c"; echo "== ${NAME[$c]}: extracting the functions"
    case "$c" in
        ghidra_per_function)
            "${RUN[@]}" python3 -m scripts.decompeval.populate_per_function_ghidra \
                --function-manifest "$MANIFEST_296" --alignments-dir "$EXP/_alignments" --output-root "$d/src" ;;
        *)
            m="${c#neural_no_headers_}"; m="${m%_per_function}"
            "${RUN[@]}" python3 -m scripts.decompeval.populate_per_function_neural \
                --function-manifest "$MANIFEST_296" --alignments-dir "$EXP/_alignments" \
                --reranked "$RERANKED" --method "$m" --output-root "$d/src" ;;
    esac > "$OUT/$c.populate.log" 2>&1 || { echo "extraction failed, see $OUT/$c.populate.log" >&2; exit 1; }
    [[ "$c" == ghidra_per_function ]] && ! grep -q "^Populated [1-9]" "$OUT/$c.populate.log" && \
        { echo "no Ghidra functions extracted (is the Juliet data complete?), see $OUT/$c.populate.log" >&2; exit 1; }
    echo "== ${NAME[$c]}: CodeQL"
    "${RUN[@]}" bash scripts/decompeval/analyze.sh "$d" --manifest "$MANIFEST_296" > "$OUT/$c.analyze.log" 2>&1 \
        || { echo "analyze.sh failed, see $OUT/$c.analyze.log" >&2; exit 1; }
    python3 -m scripts.decompeval.sarif_function_level --sarif "$d/codeql_results.sarif" --src-root "$d/src" \
        --function-manifest "$MANIFEST_238" --build-failures "$d/build/build_failures.txt" \
        --json-out "$d/eval_ceiling.json" > /dev/null
done

python3 - "$OUT" "$SUBSET" <<'PY'
import json, sys
out, subset = sys.argv[1], int(sys.argv[2])
paper = {  # Table V (ae/paper_cells.csv): F1, P, R
    "ghidra_per_function": ("Ghidra", 1.7, 100.0, 0.8),
    "neural_no_headers_byte_dist_per_function": ("Byte Dist", 25.0, 100.0, 14.3),
    "neural_no_headers_logprob_per_function": ("Log Prob", 29.6, 91.3, 17.6),
    "neural_no_headers_vanilla_per_function": ("Decaf ReRanker", 29.8, 95.5, 17.6)}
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
