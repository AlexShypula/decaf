#!/bin/bash
# Ours Base Merged V2 N=32 Clang Reranking
# 
# Only O2 configs with clang -O2 and -Os compilation
# Stripped: real + synth
# Unstripped: real + synth

CONFIG_DIR="/workspaces/decompile_search/configs/test_experiments/ours_base_merged_v2/rerank_clang"

echo "=========================================="
echo "Phase 1: Fast rerankers (byte_dist + log_prob) - No GPU needed"
echo "=========================================="

# Stripped byte_dist (real + synth) x (clang_O2 + clang_Os)
python scripts/eval_rerank.py --config "${CONFIG_DIR}/stripped/rerank_real_O2_32_stripped_byte_dist_clang_O2.yaml" &
python scripts/eval_rerank.py --config "${CONFIG_DIR}/stripped/rerank_real_O2_32_stripped_byte_dist_clang_Os.yaml" &
python scripts/eval_rerank.py --config "${CONFIG_DIR}/stripped/rerank_synth_O2_32_stripped_byte_dist_clang_O2.yaml" &
python scripts/eval_rerank.py --config "${CONFIG_DIR}/stripped/rerank_synth_O2_32_stripped_byte_dist_clang_Os.yaml" &

# Stripped log_prob (real + synth) x (clang_O2 + clang_Os)
python scripts/eval_rerank.py --config "${CONFIG_DIR}/stripped/rerank_real_O2_32_stripped_log_prob_clang_O2.yaml" &
python scripts/eval_rerank.py --config "${CONFIG_DIR}/stripped/rerank_real_O2_32_stripped_log_prob_clang_Os.yaml" &
python scripts/eval_rerank.py --config "${CONFIG_DIR}/stripped/rerank_synth_O2_32_stripped_log_prob_clang_O2.yaml" &
python scripts/eval_rerank.py --config "${CONFIG_DIR}/stripped/rerank_synth_O2_32_stripped_log_prob_clang_Os.yaml" &

# Unstripped byte_dist (real + synth) x (clang_O2 + clang_Os)
python scripts/eval_rerank.py --config "${CONFIG_DIR}/unstripped/rerank_real_O2_32_unstripped_byte_dist_clang_O2.yaml" &
python scripts/eval_rerank.py --config "${CONFIG_DIR}/unstripped/rerank_real_O2_32_unstripped_byte_dist_clang_Os.yaml" &
python scripts/eval_rerank.py --config "${CONFIG_DIR}/unstripped/rerank_synth_O2_32_unstripped_byte_dist_clang_O2.yaml" &
python scripts/eval_rerank.py --config "${CONFIG_DIR}/unstripped/rerank_synth_O2_32_unstripped_byte_dist_clang_Os.yaml" &

# Unstripped log_prob (real + synth) x (clang_O2 + clang_Os)
python scripts/eval_rerank.py --config "${CONFIG_DIR}/unstripped/rerank_real_O2_32_unstripped_log_prob_clang_O2.yaml" &
python scripts/eval_rerank.py --config "${CONFIG_DIR}/unstripped/rerank_real_O2_32_unstripped_log_prob_clang_Os.yaml" &
python scripts/eval_rerank.py --config "${CONFIG_DIR}/unstripped/rerank_synth_O2_32_unstripped_log_prob_clang_O2.yaml" &
python scripts/eval_rerank.py --config "${CONFIG_DIR}/unstripped/rerank_synth_O2_32_unstripped_log_prob_clang_Os.yaml" &

wait
echo "Phase 1 complete!"

echo "=========================================="
echo "Phase 2: Vanilla rerankers (GPU required)"
echo "GPUs hardcoded in configs: 0,1 / 2,3 / 4,5 / 6,7"
echo "=========================================="

# Batch 1: All stripped vanilla jobs (4 jobs on GPUs 0,1 / 2,3 / 4,5 / 6,7 - hardcoded in configs)
echo "Batch 1: Running 4 stripped vanilla jobs in parallel..."

# stripped real clang_O2 (GPUs 0,1)
python scripts/eval_rerank.py --config "${CONFIG_DIR}/stripped/rerank_real_O2_32_stripped_vanilla_clang_O2.yaml" &

# stripped real clang_Os (GPUs 2,3)
python scripts/eval_rerank.py --config "${CONFIG_DIR}/stripped/rerank_real_O2_32_stripped_vanilla_clang_Os.yaml" &

# stripped synth clang_O2 (GPUs 4,5)
python scripts/eval_rerank.py --config "${CONFIG_DIR}/stripped/rerank_synth_O2_32_stripped_vanilla_clang_O2.yaml" &

# stripped synth clang_Os (GPUs 6,7)
python scripts/eval_rerank.py --config "${CONFIG_DIR}/stripped/rerank_synth_O2_32_stripped_vanilla_clang_Os.yaml" &

wait
echo "Batch 1 complete!"

# Batch 2: All unstripped vanilla jobs (4 jobs on GPUs 0,1 / 2,3 / 4,5 / 6,7 - hardcoded in configs)
echo "Batch 2: Running 4 unstripped vanilla jobs in parallel..."

# unstripped real clang_O2 (GPUs 0,1)
python scripts/eval_rerank.py --config "${CONFIG_DIR}/unstripped/rerank_real_O2_32_unstripped_vanilla_clang_O2.yaml" &

# unstripped real clang_Os (GPUs 2,3)
python scripts/eval_rerank.py --config "${CONFIG_DIR}/unstripped/rerank_real_O2_32_unstripped_vanilla_clang_Os.yaml" &

# unstripped synth clang_O2 (GPUs 4,5)
python scripts/eval_rerank.py --config "${CONFIG_DIR}/unstripped/rerank_synth_O2_32_unstripped_vanilla_clang_O2.yaml" &

# unstripped synth clang_Os (GPUs 6,7)
python scripts/eval_rerank.py --config "${CONFIG_DIR}/unstripped/rerank_synth_O2_32_unstripped_vanilla_clang_Os.yaml" &

wait
echo "Batch 2 complete!"

echo "=========================================="
echo "All ours_base_merged_v2 N=32 clang reranking completed!"
echo "=========================================="
