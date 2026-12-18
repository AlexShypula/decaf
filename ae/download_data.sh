#!/usr/bin/env bash
# Download and unpack the artifact data (1.8 GB download, 15 GB unpacked) into one data directory.
#
#   ae/download_data.sh DATA_DIR
#
# DATA_DIR is the directory you mount at /workspaces/decompile_search/data in the container (README: "Download the data", "Start the container").
# Already downloaded the archives by hand? Put them in one directory and pass DECAF_DATA_ARCHIVES=/that/dir.
# Each archive is checked against SHA256SUMS before it is unpacked.
set -euo pipefail

BASE="${DECAF_DATA_URL:-https://huggingface.co/datasets/Decaf-Decompile/decaf-ae-data/resolve/main}"
FILES=(decaf_testsets.tar.gz decaf_results_slim.tar.gz decaf_juliet.tar.gz)

DATA="${1:?usage: ae/download_data.sh DATA_DIR}"
ARCH="${DECAF_DATA_ARCHIVES:-$DATA/_archives}"
mkdir -p "$DATA" "$ARCH"

fetch() {  # name
    local f="$1"
    [[ -s "$ARCH/$f" ]] && { echo "have $f"; return; }
        echo "downloading $f"
    if command -v curl >/dev/null; then
        curl -fL --retry 5 --retry-delay 10 -C - -o "$ARCH/$f" "$BASE/$f"
    else
        wget -c -O "$ARCH/$f" "$BASE/$f"
    fi
}

fetch SHA256SUMS
for f in "${FILES[@]}"; do fetch "$f"; done

echo "checking SHA-256"
(cd "$ARCH" && sha256sum -c SHA256SUMS)

for f in "${FILES[@]}"; do
    echo "unpacking $f"
    tar -C "$DATA" -xzf "$ARCH/$f"
done

ok=1
for p in exebench_mining/merged_test_sets/merged_test_real_with_stripped_and_hexrays_1000.jsonl \
         exebench_mining/test_experiments exebench_mining/post_rebuttal_experiments \
         downstream/juliet-test-suite-c/batch_output_ceiling_O2_funceval/reranked_results.jsonl; do
    [[ -e "$DATA/$p" ]] || { echo "missing after unpack: $p" >&2; ok=0; }
done
# Table V's Ghidra condition reads Ghidra's per-binary output (416 .c files)
n=$(find "$DATA/downstream/juliet-test-suite-c/batch_output_ceiling_O2_funceval/per_binary" -path '*ghidra_output*' -name '*.c' 2>/dev/null | wc -l)
[[ "$n" -ge 416 ]] || { echo "missing after unpack: Juliet Ghidra outputs ($n of 416 .c files)" >&2; ok=0; }
[[ $ok == 1 ]] || exit 1
du -sh "$DATA"
echo "DATA OK: $DATA (the archives in $ARCH can be deleted)"
