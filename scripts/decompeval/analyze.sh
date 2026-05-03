#!/usr/bin/env bash
# Analyze one experiment directory end-to-end.
#
# Usage: analyze.sh <experiment_dir> [--manifest PATH] [--common-headers] [--juliet-helpers] [--no-juliet-support]
#
# For _reference conditions, the real Juliet testcasesupport/ is added via
# -DJULIET_SUPPORT_DIR so that #include "std_testcase.h" resolves correctly.
# Pass --no-juliet-support to disable this (not recommended for _reference).
#
# --manifest PATH    explicit manifest JSON (default: auto-detect from experiments dir name)
# --common-headers   force-include common_headers.h (opt-in fallback for decompiled)
# --juliet-helpers   force-include juliet_helpers.h stubs (rarely needed)

set -uo pipefail

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <experiment_dir> [--common-headers] [--juliet-helpers] [--no-juliet-support]" >&2
    exit 1
fi

EXP_DIR="$(realpath "$1")"; shift
REPO_ROOT="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
SHARED_DIR="$REPO_ROOT/shared"
SCRIPTS_DIR="$REPO_ROOT/scripts/decompeval"
JULIET_DIR="$REPO_ROOT/data/downstream/juliet-test-suite-c"

# Auto-detect manifest from experiments dir name:
#   bin_subset_ceiling_O0_stripped_experiments → manifest_bin_subset_ceiling_O0_stripped.json
#   bin_subset_ceiling_O2_O2_stripped_experiments → manifest_bin_subset_ceiling_O2_O2_stripped.json
#   bin_subset_2_O0_stripped_experiments → manifest_bin_subset_2_O0_stripped.json
EXP_BASENAME="$(basename "$(dirname "$EXP_DIR")" 2>/dev/null || basename "$EXP_DIR")"
# If EXP_DIR is e.g. .../bin_subset_ceiling_O0_stripped_experiments/ghidra/O0,
# walk up to find the *_experiments dir
_walk="$EXP_DIR"
while [[ -n "$_walk" && "$_walk" != "/" ]]; do
    _base="$(basename "$_walk")"
    if [[ "$_base" == *_experiments ]]; then
        EXP_BASENAME="$_base"
        break
    fi
    _walk="$(dirname "$_walk")"
done
MANIFEST_STEM="${EXP_BASENAME%_experiments}"
MANIFEST="$JULIET_DIR/manifest_${MANIFEST_STEM}.json"
if [[ ! -f "$MANIFEST" ]]; then
    echo "WARNING: auto-detected manifest not found: $MANIFEST"
    echo "         falling back to manifest_bin_subset_2_O0_stripped.json"
    MANIFEST="$JULIET_DIR/manifest_bin_subset_2_O0_stripped.json"
fi

USE_COMMON=OFF
USE_HELPERS=OFF
USE_JULIET_SUPPORT=OFF
MANIFEST_OVERRIDE=""

# Default: add real testcasesupport/ include for _reference conditions
if [[ "$EXP_DIR" == *"/_reference"* ]]; then
    USE_JULIET_SUPPORT=ON
fi

while [[ $# -gt 0 ]]; do
    case "$1" in
        --manifest)           MANIFEST_OVERRIDE="$2"; shift 2 ;;
        --common-headers)     USE_COMMON=ON;          shift ;;
        --juliet-helpers)     USE_HELPERS=ON;         shift ;;
        --no-juliet-support)  USE_JULIET_SUPPORT=OFF; shift ;;
        *) echo "Unknown arg: $1" >&2; exit 1 ;;
    esac
done

if [[ -n "$MANIFEST_OVERRIDE" ]]; then
    MANIFEST="$MANIFEST_OVERRIDE"
fi

if [[ ! -d "$EXP_DIR/src" ]]; then
    echo "ERROR: $EXP_DIR/src does not exist" >&2
    exit 1
fi

echo "=== Analyzing $EXP_DIR ==="
echo "    MANIFEST=$MANIFEST"
echo "    USE_COMMON_HEADERS=$USE_COMMON"
echo "    USE_JULIET_HELPERS=$USE_HELPERS"
echo "    USE_JULIET_SUPPORT=$USE_JULIET_SUPPORT"
cd "$EXP_DIR"

ln -sf "$SHARED_DIR/CMakeLists.txt"   .
ln -sf "$SHARED_DIR/common_headers.h" .
ln -sf "$SHARED_DIR/juliet_helpers.h" .

rm -rf build db codeql_results.sarif eval.json
mkdir -p build

JULIET_SUPPORT_ARG=""
if [[ "$USE_JULIET_SUPPORT" == "ON" ]]; then
    JULIET_SUPPORT_ARG="-DJULIET_SUPPORT_DIR=$JULIET_DIR/testcasesupport"
fi

echo "--- CMake configure ---"
cmake -S . -B build \
    -DSOURCE_DIR="$EXP_DIR/src" \
    -DSHARED_DIR="$EXP_DIR" \
    -DUSE_COMMON_HEADERS=$USE_COMMON \
    -DUSE_JULIET_HELPERS=$USE_HELPERS \
    ${JULIET_SUPPORT_ARG:+"$JULIET_SUPPORT_ARG"} \
    2>&1 | tee build/configure.log

JOBS="$(nproc)"
echo "--- CodeQL database create ---"
gh codeql database create db \
    --language=cpp \
    --source-root=. \
    --command="cmake --build build --parallel $JOBS" \
    --overwrite 2>&1 | tee build/codeql_create.log

if [[ ! -d db ]]; then
    echo "ERROR: CodeQL database creation failed" >&2
    exit 1
fi

echo "--- CodeQL analyze ---"
gh codeql database analyze db \
    codeql/cpp-queries:codeql-suites/cpp-security-extended.qls \
    --format=sarif-latest \
    --output=codeql_results.sarif \
    --threads=0 2>&1 | tee build/codeql_analyze.log

echo "--- File-level evaluation ---"
python3 "$SCRIPTS_DIR/sarif_file_level.py" \
    codeql_results.sarif \
    --source-root=src \
    --manifest="$MANIFEST" \
    --build-failures=build/build_failures.txt \
    --by-cwe \
    --json-out=eval.json \
    | tee build/eval.log

echo "=== Done: $EXP_DIR ==="
echo "    SARIF: $EXP_DIR/codeql_results.sarif"
echo "    Eval:  $EXP_DIR/eval.json"
