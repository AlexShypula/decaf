#!/bin/bash
# Post-rebuttal: ours_base_1.3b reranking

CONFIG_DIR="configs/post_rebuttal_experiments/ours_base_1.3b/rerank"

echo "=========================================="
echo "Phase 1: Fast rerankers (byte_dist + log_prob)"
echo "=========================================="

python scripts/eval_rerank.py --config "${CONFIG_DIR}/stripped/rerank_real_O0_32_stripped_byte_dist.yaml" &
python scripts/eval_rerank.py --config "${CONFIG_DIR}/stripped/rerank_real_O2_32_stripped_byte_dist.yaml" &
python scripts/eval_rerank.py --config "${CONFIG_DIR}/stripped/rerank_synth_O0_32_stripped_byte_dist.yaml" &
python scripts/eval_rerank.py --config "${CONFIG_DIR}/stripped/rerank_synth_O2_32_stripped_byte_dist.yaml" &
python scripts/eval_rerank.py --config "${CONFIG_DIR}/stripped/rerank_real_O0_32_stripped_log_prob.yaml" &
python scripts/eval_rerank.py --config "${CONFIG_DIR}/stripped/rerank_real_O2_32_stripped_log_prob.yaml" &
python scripts/eval_rerank.py --config "${CONFIG_DIR}/stripped/rerank_synth_O0_32_stripped_log_prob.yaml" &
python scripts/eval_rerank.py --config "${CONFIG_DIR}/stripped/rerank_synth_O2_32_stripped_log_prob.yaml" &
python scripts/eval_rerank.py --config "${CONFIG_DIR}/unstripped/rerank_real_O0_32_unstripped_byte_dist.yaml" &
python scripts/eval_rerank.py --config "${CONFIG_DIR}/unstripped/rerank_real_O2_32_unstripped_byte_dist.yaml" &
python scripts/eval_rerank.py --config "${CONFIG_DIR}/unstripped/rerank_synth_O0_32_unstripped_byte_dist.yaml" &
python scripts/eval_rerank.py --config "${CONFIG_DIR}/unstripped/rerank_synth_O2_32_unstripped_byte_dist.yaml" &
python scripts/eval_rerank.py --config "${CONFIG_DIR}/unstripped/rerank_real_O0_32_unstripped_log_prob.yaml" &
python scripts/eval_rerank.py --config "${CONFIG_DIR}/unstripped/rerank_real_O2_32_unstripped_log_prob.yaml" &
python scripts/eval_rerank.py --config "${CONFIG_DIR}/unstripped/rerank_synth_O0_32_unstripped_log_prob.yaml" &
python scripts/eval_rerank.py --config "${CONFIG_DIR}/unstripped/rerank_synth_O2_32_unstripped_log_prob.yaml" &

wait
echo "Phase 1 complete!"

echo "=========================================="
echo "Phase 2: Vanilla rerankers (GPU required)"
echo "=========================================="

echo "Batch 1: Running vanilla O0 jobs..."
python scripts/eval_rerank.py --config "${CONFIG_DIR}/stripped/rerank_real_O0_32_stripped_vanilla.yaml" &
python scripts/eval_rerank.py --config "${CONFIG_DIR}/stripped/rerank_synth_O0_32_stripped_vanilla.yaml" &
python scripts/eval_rerank.py --config "${CONFIG_DIR}/unstripped/rerank_real_O0_32_unstripped_vanilla.yaml" &
python scripts/eval_rerank.py --config "${CONFIG_DIR}/unstripped/rerank_synth_O0_32_unstripped_vanilla.yaml" &

wait
echo "Batch 1 complete!"

echo "Batch 2: Running vanilla O2 jobs..."
python scripts/eval_rerank.py --config "${CONFIG_DIR}/stripped/rerank_real_O2_32_stripped_vanilla.yaml" &
python scripts/eval_rerank.py --config "${CONFIG_DIR}/stripped/rerank_synth_O2_32_stripped_vanilla.yaml" &
python scripts/eval_rerank.py --config "${CONFIG_DIR}/unstripped/rerank_real_O2_32_unstripped_vanilla.yaml" &
python scripts/eval_rerank.py --config "${CONFIG_DIR}/unstripped/rerank_synth_O2_32_unstripped_vanilla.yaml" &

wait
echo "Batch 2 complete!"

echo "=========================================="
echo "All ours_base_1.3b reranking complete!"
echo "=========================================="
