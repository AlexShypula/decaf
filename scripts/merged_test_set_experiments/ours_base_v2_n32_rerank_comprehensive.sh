#!/bin/bash
# Ours Base Merged V2 N=32 Reranking Comprehensive
# 
# Uses eval_rerank_comprehensive.py with top_k=32 and stop_if_equiv_asm=False
# Returns all results with verification scores
#
# Stripped: real + synth
# Unstripped: real + synth

CONFIG_DIR="/workspaces/decompile_search/configs/test_experiments/ours_base_merged_v2/rerank_comprehensive"

echo "=========================================="
echo "Phase 1: Fast rerankers (byte_dist + log_prob) - No GPU needed"
echo "=========================================="

# Stripped byte_dist (real + synth)
python scripts/eval_rerank_comprehensive.py --config "${CONFIG_DIR}/stripped/rerank_real_O0_32_stripped_byte_dist.yaml" &
python scripts/eval_rerank_comprehensive.py --config "${CONFIG_DIR}/stripped/rerank_real_O2_32_stripped_byte_dist.yaml" &
python scripts/eval_rerank_comprehensive.py --config "${CONFIG_DIR}/stripped/rerank_synth_O0_32_stripped_byte_dist.yaml" &
python scripts/eval_rerank_comprehensive.py --config "${CONFIG_DIR}/stripped/rerank_synth_O2_32_stripped_byte_dist.yaml" &

# Stripped log_prob (real + synth)
python scripts/eval_rerank_comprehensive.py --config "${CONFIG_DIR}/stripped/rerank_real_O0_32_stripped_log_prob.yaml" &
python scripts/eval_rerank_comprehensive.py --config "${CONFIG_DIR}/stripped/rerank_real_O2_32_stripped_log_prob.yaml" &
python scripts/eval_rerank_comprehensive.py --config "${CONFIG_DIR}/stripped/rerank_synth_O0_32_stripped_log_prob.yaml" &
python scripts/eval_rerank_comprehensive.py --config "${CONFIG_DIR}/stripped/rerank_synth_O2_32_stripped_log_prob.yaml" &

# Unstripped byte_dist (real + synth)
python scripts/eval_rerank_comprehensive.py --config "${CONFIG_DIR}/unstripped/rerank_real_O0_32_unstripped_byte_dist.yaml" &
python scripts/eval_rerank_comprehensive.py --config "${CONFIG_DIR}/unstripped/rerank_real_O2_32_unstripped_byte_dist.yaml" &
python scripts/eval_rerank_comprehensive.py --config "${CONFIG_DIR}/unstripped/rerank_synth_O0_32_unstripped_byte_dist.yaml" &
python scripts/eval_rerank_comprehensive.py --config "${CONFIG_DIR}/unstripped/rerank_synth_O2_32_unstripped_byte_dist.yaml" &

# Unstripped log_prob (real + synth)
python scripts/eval_rerank_comprehensive.py --config "${CONFIG_DIR}/unstripped/rerank_real_O0_32_unstripped_log_prob.yaml" &
python scripts/eval_rerank_comprehensive.py --config "${CONFIG_DIR}/unstripped/rerank_real_O2_32_unstripped_log_prob.yaml" &
python scripts/eval_rerank_comprehensive.py --config "${CONFIG_DIR}/unstripped/rerank_synth_O0_32_unstripped_log_prob.yaml" &
python scripts/eval_rerank_comprehensive.py --config "${CONFIG_DIR}/unstripped/rerank_synth_O2_32_unstripped_log_prob.yaml" &

wait
echo "Phase 1 complete!"

echo "=========================================="
echo "Phase 2: Vanilla rerankers (GPU required)"
echo "GPUs hardcoded in configs: 0,1 / 2,3 / 4,5 / 6,7"
echo "=========================================="

# Batch 1: All O0 jobs (4 jobs on GPUs 0,1 / 2,3 / 4,5 / 6,7 - hardcoded in configs)
echo "Batch 1: Running 4 vanilla O2 jobs in parallel..."

# stripped real_O2 (GPUs 0,1)
python scripts/eval_rerank_comprehensive.py --config "${CONFIG_DIR}/stripped/rerank_real_O2_32_stripped_vanilla.yaml" &

# unstripped real_O2 (GPUs 2,3)
python scripts/eval_rerank_comprehensive.py --config "${CONFIG_DIR}/unstripped/rerank_real_O2_32_unstripped_vanilla.yaml" &

# unstripped synth_O2 (GPUs 4,5)
python scripts/eval_rerank_comprehensive.py --config "${CONFIG_DIR}/unstripped/rerank_synth_O2_32_unstripped_vanilla.yaml" &

# stripped synth_O2 (GPUs 6,7)
python scripts/eval_rerank_comprehensive.py --config "${CONFIG_DIR}/stripped/rerank_synth_O2_32_stripped_vanilla.yaml" &


wait
echo "Batch 1 complete!"

# Batch 2: All O2 jobs (4 jobs on GPUs 0,1 / 2,3 / 4,5 / 6,7 - hardcoded in configs)
echo "Batch 2: Running 4 vanilla O0 jobs in parallel..."


# stripped real_O0 (GPUs 0,1)
python scripts/eval_rerank_comprehensive.py --config "${CONFIG_DIR}/stripped/rerank_real_O0_32_stripped_vanilla.yaml" &

# unstripped real_O0 (GPUs 2,3)
python scripts/eval_rerank_comprehensive.py --config "${CONFIG_DIR}/unstripped/rerank_real_O0_32_unstripped_vanilla.yaml" &

# unstripped synth_O0 (GPUs 4,5)
python scripts/eval_rerank_comprehensive.py --config "${CONFIG_DIR}/unstripped/rerank_synth_O0_32_unstripped_vanilla.yaml" &

# stripped synth_O0 (GPUs 6,7)
python scripts/eval_rerank_comprehensive.py --config "${CONFIG_DIR}/stripped/rerank_synth_O0_32_stripped_vanilla.yaml" &


wait
echo "Batch 2 complete!"

echo "=========================================="
echo "All ours_base_merged_v2 N=32 comprehensive reranking completed!"
echo "=========================================="
