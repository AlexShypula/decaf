#!/usr/bin/env bash
# Download Decaf models and datasets from HuggingFace.
#
# Usage:
#   ./scripts/download.sh                       # default = --all
#   ./scripts/download.sh --models-only         # all generators + rerankers
#   ./scripts/download.sh --data-only           # ExeBench test sets + Juliet dataset
#   ./scripts/download.sh --juliet-only         # just Decaf-Juliet-Funceval (~707 MB)
#   ./scripts/download.sh --gen-1.3b            # just the 1.3b generator
#   ./scripts/download.sh --gen-6.7b            # just the 6.7b generator
#   ./scripts/download.sh --gen-22b             # just the 22b generator
#
# Auth: set HF_TOKEN in your env or in .dotenv. Public repos work without one.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

HF_ORG="decaf-usenix"

# Load HF_TOKEN from .dotenv if not already in env
if [[ -z "${HF_TOKEN:-}" && -f "${PROJECT_ROOT}/.dotenv" ]]; then
    set -a; source "${PROJECT_ROOT}/.dotenv"; set +a
fi

# === Model mappings (HF repo -> local path relative to project root) ===
GEN_22B_REPO="${HF_ORG}/Decaf-Gen-22b"
GEN_22B_DIR="data/models/jan_experiments/stripped_unstripped_22b_unstripped_stop/checkpoint-4170"

GEN_6_7B_REPO="${HF_ORG}/Decaf-Gen-6.7b"
GEN_6_7B_DIR="data/models/jan_experiments/stripped_unstripped_6.7b_stripped_stop/checkpoint-12960"

GEN_1_3B_REPO="${HF_ORG}/Decaf-Gen-1.3b"
GEN_1_3B_DIR="data/models/jan_experiments/stripped_unstripped_1.3b_stripped_stop/checkpoint-16110"

RERANKER_STRIPPED_REPO="${HF_ORG}/Decaf-ReRanker-32b-stripped"
RERANKER_STRIPPED_DIR="data/models/verifier-late-december/O0_O2_32b_classifier_big_object_corrected_stripped/checkpoint-9200"

RERANKER_UNSTRIPPED_REPO="${HF_ORG}/Decaf-ReRanker-32b-unstripped"
RERANKER_UNSTRIPPED_DIR="data/models/verifier-late-december/O0_O2_32b_classifier_big_object_corrected_unstripped/checkpoint-7600"

# === Dataset mappings ===
TEST_SETS_REPO="${HF_ORG}/Decaf-Test-Sets"
TEST_SETS_DIR="data/exebench_mining/merged_test_sets"
TEST_REAL_LOCAL="merged_test_real_with_stripped_and_hexrays_1000.jsonl"
TEST_SYNTH_LOCAL="merged_test_synth_with_stripped_and_hexrays_1000.jsonl"

JULIET_REPO="${HF_ORG}/Decaf-Juliet-Funceval"
JULIET_DIR="data/downstream/juliet-test-suite-c"
JULIET_TARBALL="juliet_funceval.tar.gz"

# Use Python API for downloads (works regardless of `hf` / `huggingface-cli` version skew).
hf_snapshot() {
    local repo="$1" repo_type="$2" out_dir="$3"
    mkdir -p "${out_dir}"
    python3 - "$repo" "$repo_type" "$out_dir" <<'PY'
import os, sys
from huggingface_hub import snapshot_download
repo, rtype, out = sys.argv[1], sys.argv[2], sys.argv[3]
print(f"  -> {repo} ({rtype}) -> {out}")
snapshot_download(repo_id=repo, repo_type=rtype, local_dir=out,
                  token=os.environ.get("HF_TOKEN"))
PY
}

# Download a single dataset file (used for the Juliet tarball).
hf_file() {
    local repo="$1" filename="$2" out_dir="$3"
    mkdir -p "${out_dir}"
    python3 - "$repo" "$filename" "$out_dir" <<'PY'
import os, sys, shutil
from huggingface_hub import hf_hub_download
repo, filename, out = sys.argv[1], sys.argv[2], sys.argv[3]
p = hf_hub_download(repo_id=repo, repo_type="dataset", filename=filename,
                    token=os.environ.get("HF_TOKEN"))
dst = os.path.join(out, filename)
shutil.copy(p, dst)
print(f"  -> {repo}:{filename} -> {dst}")
PY
}

download_gen_1_3b() {
    echo "=== Decaf-Gen-1.3b ==="
    hf_snapshot "${GEN_1_3B_REPO}" model "${PROJECT_ROOT}/${GEN_1_3B_DIR}"
}

download_gen_6_7b() {
    echo "=== Decaf-Gen-6.7b ==="
    hf_snapshot "${GEN_6_7B_REPO}" model "${PROJECT_ROOT}/${GEN_6_7B_DIR}"
}

download_gen_22b() {
    echo "=== Decaf-Gen-22b ==="
    hf_snapshot "${GEN_22B_REPO}" model "${PROJECT_ROOT}/${GEN_22B_DIR}"
}

download_rerankers() {
    echo "=== Decaf-ReRanker-32b-stripped ==="
    hf_snapshot "${RERANKER_STRIPPED_REPO}"   model "${PROJECT_ROOT}/${RERANKER_STRIPPED_DIR}"
    echo "=== Decaf-ReRanker-32b-unstripped ==="
    hf_snapshot "${RERANKER_UNSTRIPPED_REPO}" model "${PROJECT_ROOT}/${RERANKER_UNSTRIPPED_DIR}"
}

download_models() {
    download_gen_1_3b
    download_gen_6_7b
    download_gen_22b
    download_rerankers
}

download_test_sets() {
    echo "=== Decaf-Test-Sets ==="
    local tmp; tmp=$(mktemp -d)
    hf_snapshot "${TEST_SETS_REPO}" dataset "${tmp}"
    mkdir -p "${PROJECT_ROOT}/${TEST_SETS_DIR}"
    cp "${tmp}/test_real.jsonl"  "${PROJECT_ROOT}/${TEST_SETS_DIR}/${TEST_REAL_LOCAL}"
    cp "${tmp}/test_synth.jsonl" "${PROJECT_ROOT}/${TEST_SETS_DIR}/${TEST_SYNTH_LOCAL}"
    rm -rf "${tmp}"
    echo "  Real:  ${TEST_SETS_DIR}/${TEST_REAL_LOCAL}"
    echo "  Synth: ${TEST_SETS_DIR}/${TEST_SYNTH_LOCAL}"
}

download_juliet() {
    echo "=== Decaf-Juliet-Funceval ==="
    local tmp; tmp=$(mktemp -d)
    hf_file "${JULIET_REPO}" "${JULIET_TARBALL}" "${tmp}"
    mkdir -p "${PROJECT_ROOT}/${JULIET_DIR}"
    echo "  extracting ${JULIET_TARBALL} -> ${JULIET_DIR}/"
    tar -xzf "${tmp}/${JULIET_TARBALL}" -C "${PROJECT_ROOT}/${JULIET_DIR}"
    rm -rf "${tmp}"
    echo "  done. (${PROJECT_ROOT}/${JULIET_DIR})"
}

download_data() {
    download_test_sets
    download_juliet
}

print_usage() {
    cat <<USAGE
Usage: $0 [option]

  --all           Download everything (default).
  --models-only   Download all 3 generators + 2 rerankers.
  --data-only     Download Decaf-Test-Sets and Decaf-Juliet-Funceval.
  --juliet-only   Just the Juliet dataset (~707 MB).
  --gen-1.3b      Just the 1.3b generator.
  --gen-6.7b      Just the 6.7b generator.
  --gen-22b       Just the 22b generator.

Models go under ${PROJECT_ROOT}/data/models/...
Datasets go under ${PROJECT_ROOT}/data/...

Set HF_TOKEN in env or .dotenv to avoid rate limits.
USAGE
}

case "${1:---all}" in
    --all)            download_models; download_data ;;
    --models-only)    download_models ;;
    --data-only)      download_data ;;
    --juliet-only)    download_juliet ;;
    --gen-1.3b)       download_gen_1_3b ;;
    --gen-6.7b)       download_gen_6_7b ;;
    --gen-22b)        download_gen_22b ;;
    -h|--help)        print_usage ;;
    *)                print_usage; exit 1 ;;
esac
