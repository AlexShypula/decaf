#!/bin/bash
# Download script for Decaf models and datasets from HuggingFace
# Usage: ./scripts/download.sh [--models-only | --data-only | --all]

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# HuggingFace organization
HF_ORG="decaf-usenix"

# === Model mappings ===
# HF repo -> local path (relative to project root)
GENERATOR_REPO="${HF_ORG}/Decaf-Gen-22b"
GENERATOR_DIR="data/models/jan_experiments/stripped_unstripped_22b_unstripped_stop/checkpoint-4170"

RERANKER_STRIPPED_REPO="${HF_ORG}/Decaf-ReRanker-32b-stripped"
RERANKER_STRIPPED_DIR="data/models/verifier-late-december/O0_O2_32b_classifier_big_object_corrected_stripped/checkpoint-9200"

RERANKER_UNSTRIPPED_REPO="${HF_ORG}/Decaf-ReRanker-32b-unstripped"
RERANKER_UNSTRIPPED_DIR="data/models/verifier-late-december/O0_O2_32b_classifier_big_object_corrected_unstripped/checkpoint-7600"

# === Dataset mappings ===
TEST_SETS_REPO="${HF_ORG}/Decaf-Test-Sets"
TEST_SETS_DIR="data/exebench_mining/merged_test_sets"
# HF filename -> local filename
TEST_REAL_HF="test_real.jsonl"
TEST_REAL_LOCAL="merged_test_real_with_stripped_and_hexrays_1000.jsonl"
TEST_SYNTH_HF="test_synth.jsonl"
TEST_SYNTH_LOCAL="merged_test_synth_with_stripped_and_hexrays_1000.jsonl"

download_models() {
    echo "=== Downloading Models ==="

    echo ""
    echo "[1/3] Downloading Decaf Generator (22b)..."
    mkdir -p "${PROJECT_ROOT}/${GENERATOR_DIR}"
    huggingface-cli download "${GENERATOR_REPO}" \
        --local-dir "${PROJECT_ROOT}/${GENERATOR_DIR}"

    echo ""
    echo "[2/3] Downloading Decaf ReRanker - Stripped (32b)..."
    mkdir -p "${PROJECT_ROOT}/${RERANKER_STRIPPED_DIR}"
    huggingface-cli download "${RERANKER_STRIPPED_REPO}" \
        --local-dir "${PROJECT_ROOT}/${RERANKER_STRIPPED_DIR}"

    echo ""
    echo "[3/3] Downloading Decaf ReRanker - Unstripped (32b)..."
    mkdir -p "${PROJECT_ROOT}/${RERANKER_UNSTRIPPED_DIR}"
    huggingface-cli download "${RERANKER_UNSTRIPPED_REPO}" \
        --local-dir "${PROJECT_ROOT}/${RERANKER_UNSTRIPPED_DIR}"

    echo ""
    echo "Models downloaded successfully."
    echo "  Generator:            ${GENERATOR_DIR}"
    echo "  ReRanker (stripped):  ${RERANKER_STRIPPED_DIR}"
    echo "  ReRanker (unstripped): ${RERANKER_UNSTRIPPED_DIR}"
}

download_data() {
    echo "=== Downloading Test Sets ==="

    mkdir -p "${PROJECT_ROOT}/${TEST_SETS_DIR}"

    # Download to a temp dir, then rename files to match expected local names
    local TMPDIR
    TMPDIR=$(mktemp -d)

    echo ""
    echo "Downloading test sets from ${TEST_SETS_REPO}..."
    huggingface-cli download "${TEST_SETS_REPO}" \
        --repo-type dataset \
        --local-dir "${TMPDIR}"

    echo ""
    echo "Copying test_real.jsonl -> ${TEST_REAL_LOCAL}"
    cp "${TMPDIR}/${TEST_REAL_HF}" "${PROJECT_ROOT}/${TEST_SETS_DIR}/${TEST_REAL_LOCAL}"

    echo "Copying test_synth.jsonl -> ${TEST_SYNTH_LOCAL}"
    cp "${TMPDIR}/${TEST_SYNTH_HF}" "${PROJECT_ROOT}/${TEST_SETS_DIR}/${TEST_SYNTH_LOCAL}"

    rm -rf "${TMPDIR}"

    echo ""
    echo "Test sets downloaded successfully."
    echo "  Real:  ${TEST_SETS_DIR}/${TEST_REAL_LOCAL}"
    echo "  Synth: ${TEST_SETS_DIR}/${TEST_SYNTH_LOCAL}"
}

print_usage() {
    echo "Usage: $0 [--models-only | --data-only | --all]"
    echo ""
    echo "Downloads Decaf models and datasets from HuggingFace."
    echo ""
    echo "Options:"
    echo "  --models-only    Download only the trained models"
    echo "  --data-only      Download only the test datasets"
    echo "  --all            Download both models and datasets (default)"
    echo ""
    echo "Prerequisites:"
    echo "  - huggingface-cli installed (pip install huggingface_hub)"
    echo "  - Logged in to HuggingFace (huggingface-cli login)"
    echo ""
    echo "Models:"
    echo "  ${GENERATOR_REPO}          -> ${GENERATOR_DIR}"
    echo "  ${RERANKER_STRIPPED_REPO}   -> ${RERANKER_STRIPPED_DIR}"
    echo "  ${RERANKER_UNSTRIPPED_REPO} -> ${RERANKER_UNSTRIPPED_DIR}"
    echo ""
    echo "Datasets:"
    echo "  ${TEST_SETS_REPO} -> ${TEST_SETS_DIR}/"
}

# Parse arguments
case "${1:-}" in
    --models-only)
        download_models
        ;;
    --data-only)
        download_data
        ;;
    --all|"")
        download_models
        download_data
        ;;
    --help|-h)
        print_usage
        exit 0
        ;;
    *)
        echo "Unknown option: $1"
        print_usage
        exit 1
        ;;
esac

echo ""
echo "=== Download Complete ==="
echo "You can now run experiments using the downloaded models and datasets."
echo "See configs/test_experiments/ for example configurations."
