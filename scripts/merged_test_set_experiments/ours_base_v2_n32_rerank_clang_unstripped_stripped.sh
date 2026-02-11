#!/bin/bash
# Ours Base Merged V2 N=32 Clang Reranking - Unstripped data with Stripped reranking
# 
# Uses unstripped test data but applies stripped fields for VANILLA (neural) reranking only
# byte_dist and log_prob don't need this since they don't use the verifier model
# Only O2 configs with clang -O2 and -Os compilation

CONFIG_DIR="/workspaces/decompile_search/configs/test_experiments/ours_base_merged_v2/rerank_clang/unstripped_clang_stripped_rerank"

echo "=========================================="
echo "Vanilla rerankers only (GPU required)"
echo "GPUs: 0,1 / 2,3 / 4,5 / 6,7"
echo "=========================================="

# All vanilla jobs (4 jobs on GPUs 0,1 / 2,3 / 4,5 / 6,7)
echo "Running 4 vanilla jobs in parallel..."

# real clang_O2 (GPUs 0,1)
python scripts/eval_rerank.py --config "${CONFIG_DIR}/rerank_real_O2_32_unstripped_vanilla_clang_O2.yaml" &

# real clang_Os (GPUs 2,3)
python scripts/eval_rerank.py --config "${CONFIG_DIR}/rerank_real_O2_32_unstripped_vanilla_clang_Os.yaml" &

# synth clang_O2 (GPUs 4,5)
python scripts/eval_rerank.py --config "${CONFIG_DIR}/rerank_synth_O2_32_unstripped_vanilla_clang_O2.yaml" &

# synth clang_Os (GPUs 6,7)
python scripts/eval_rerank.py --config "${CONFIG_DIR}/rerank_synth_O2_32_unstripped_vanilla_clang_Os.yaml" &

wait
echo "All unstripped clang stripped vanilla reranking completed!"
