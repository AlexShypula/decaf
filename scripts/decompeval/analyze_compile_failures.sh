#!/usr/bin/env bash
# analyze_compile_failures.sh — quick per-condition compile-failure breakdown.
#
# Compiles every bad.c / good.c under <experiment_dir>/src/ with the same
# flags analyze.sh uses, then:
#   - reports overall compile rate
#   - lists the top error patterns (count of distinct first-error lines)
#   - dumps full error logs for the first N failing files (for inspection)
#
# Usage:
#   bash analyze_compile_failures.sh <experiment_dir> [num_samples]
#
# Examples:
#   bash analyze_compile_failures.sh \
#       data/downstream/juliet-test-suite-c/funceval_O2_experiments/neural_logprob/O2
#   bash analyze_compile_failures.sh \
#       data/downstream/juliet-test-suite-c/funceval_O2_experiments/ghidra/O2 10

set -uo pipefail

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <experiment_dir> [num_samples=5]" >&2
    exit 1
fi

EXP_DIR="$1"
N_SAMPLES="${2:-5}"

if [[ ! -d "$EXP_DIR/src" ]]; then
    echo "ERROR: no src/ under $EXP_DIR" >&2
    exit 1
fi

# Same flags analyze.sh / shared/CMakeLists.txt use
CFLAGS=(-w -fno-strict-aliasing -fcommon -fno-builtin -g)

OUT_DIR="$(mktemp -d)"
trap 'rm -rf "$OUT_DIR"' EXIT

ALL_C=$(find "$EXP_DIR/src" -name 'bad.c' -o -name 'good.c' | sort)
TOTAL=$(echo "$ALL_C" | wc -l)
PASS=0
FAILS=()

# Compile each file; record stderr per-file
mkdir -p "$OUT_DIR/errs"
for f in $ALL_C; do
    rel="${f#$EXP_DIR/src/}"
    err="$OUT_DIR/errs/${rel//\//__}.err"
    if gcc "${CFLAGS[@]}" -c "$f" -o "$OUT_DIR/_obj.o" 2>"$err"; then
        PASS=$((PASS+1))
        rm -f "$err"
    else
        FAILS+=("$f")
    fi
done
rm -f "$OUT_DIR/_obj.o"

FAILED=$((TOTAL - PASS))
RATE=$(python3 -c "print(f'{$PASS/$TOTAL*100:.1f}%')")

echo "=================================================================="
echo "Condition: $EXP_DIR"
echo "  Total:   $TOTAL  (bad.c + good.c)"
echo "  Pass:    $PASS"
echo "  Fail:    $FAILED"
echo "  Rate:    $RATE"
echo "=================================================================="
echo
echo "=== Top error patterns (first 'error:' line per failing file) ==="
for err_file in "$OUT_DIR"/errs/*.err; do
    [[ -f "$err_file" ]] || continue
    head -200 "$err_file" | grep -m1 "error:" | sed 's|^[^:]*:[0-9]*:[0-9]*: error:|error:|'
done | sort | uniq -c | sort -rn | head -20
echo
echo "=== Sample full error logs ($N_SAMPLES files) ==="
i=0
for f in "${FAILS[@]}"; do
    [[ $i -ge $N_SAMPLES ]] && break
    rel="${f#$EXP_DIR/src/}"
    err="$OUT_DIR/errs/${rel//\//__}.err"
    echo
    echo "--- [$((i+1))/$N_SAMPLES] $rel ---"
    head -25 "$err"
    i=$((i+1))
done
echo
echo "=== Test cases that pass on bad.c but fail good.c (or vice versa) ==="
for d in $(find "$EXP_DIR/src" -mindepth 1 -maxdepth 1 -type d | sort); do
    tc=$(basename "$d")
    bad_ok=0; good_ok=0
    [[ -f "$d/bad.c" ]] && gcc "${CFLAGS[@]}" -c "$d/bad.c" -o "$OUT_DIR/_obj.o" 2>/dev/null && bad_ok=1
    [[ -f "$d/good.c" ]] && gcc "${CFLAGS[@]}" -c "$d/good.c" -o "$OUT_DIR/_obj.o" 2>/dev/null && good_ok=1
    if [[ $bad_ok -ne $good_ok ]]; then
        echo "  $tc: bad=$bad_ok good=$good_ok"
    fi
done | head -10
rm -f "$OUT_DIR/_obj.o"
