#!/usr/bin/env bash
# Authors only: build the three data archives that ae/download_data.sh fetches, plus SHA256SUMS.
#
#   ae/pack_data.sh OUT_DIR [DATA_ROOT] [SLIM_ROOT]
#
#   DATA_ROOT  full data tree (default /workspaces/decompile_search/data): test sets and Juliet inputs
#   SLIM_ROOT  output of ae/slim_results.py (default /data1/shypula/decaf_ae_slim): stored outputs of all paper runs
#
# Writes OUT_DIR/{decaf_testsets.tar.gz, decaf_results_slim.tar.gz, decaf_juliet.tar.gz, SHA256SUMS}.
# Upload the four files to one Zenodo record, then put the record id into ae/download_data.sh (RECORD=).
set -euo pipefail

OUT="${1:?usage: ae/pack_data.sh OUT_DIR [DATA_ROOT] [SLIM_ROOT]}"
DATA="${2:-/workspaces/decompile_search/data}"
SLIM="${3:-/data1/shypula/decaf_ae_slim}"
GZ="gzip"; command -v pigz >/dev/null && GZ="pigz -p ${PACK_THREADS:-8}"
mkdir -p "$OUT"

pack() {  # name, root, paths...
    local name="$1" root="$2"; shift 2
    for p in "$@"; do [[ -e "$root/$p" ]] || { echo "missing: $root/$p" >&2; exit 1; }; done
    echo "packing $name"
    tar -C "$root" -cf - "$@" | $GZ > "$OUT/$name"
}

pack decaf_testsets.tar.gz "$DATA" \
    exebench_mining/merged_test_sets/merged_test_real_with_stripped_and_hexrays_1000.jsonl \
    exebench_mining/merged_test_sets/merged_test_synth_with_stripped_and_hexrays_1000.jsonl

pack decaf_results_slim.tar.gz "$SLIM" exebench_mining downstream slim_manifest.json

J=downstream/juliet-test-suite-c
# the Ghidra condition of Table V reads Ghidra's per-binary output (ghidra_output/*.c, *.h; 832 files, 13 MB)
JG=$(cd "$DATA" && find $J/batch_output_ceiling_O2_funceval/per_binary -path '*ghidra_output*' \( -name '*.c' -o -name '*.h' \) | sort)
pack decaf_juliet.tar.gz "$DATA" \
    $J/function_manifest.json $J/function_manifest_ceiling100.json \
    $J/funceval_O2_experiments/_alignments $J/batch_output_ceiling_O2_funceval/reranked_results.jsonl $JG

(cd "$OUT" && sha256sum decaf_testsets.tar.gz decaf_results_slim.tar.gz decaf_juliet.tar.gz > SHA256SUMS)
ls -l "$OUT"
cat "$OUT/SHA256SUMS"
