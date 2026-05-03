#!/bin/bash
# Post-rebuttal: ours_base_1.3b inference
# N=1 first (all 8 GPUs), then N=32

CONFIG_DIR="configs/post_rebuttal_experiments/ours_base_1.3b/inference"

echo "Starting ours_base_1.3b N=1 inference..."
python scripts/inference.py --config_path "${CONFIG_DIR}/stripped/test_real_O0_1.yaml" &
python scripts/inference.py --config_path "${CONFIG_DIR}/stripped/test_real_O2_1.yaml" &
python scripts/inference.py --config_path "${CONFIG_DIR}/stripped/test_synth_O0_1.yaml" &
python scripts/inference.py --config_path "${CONFIG_DIR}/stripped/test_synth_O2_1.yaml" &
python scripts/inference.py --config_path "${CONFIG_DIR}/unstripped/test_real_O0_1.yaml" &
python scripts/inference.py --config_path "${CONFIG_DIR}/unstripped/test_real_O2_1.yaml" &
python scripts/inference.py --config_path "${CONFIG_DIR}/unstripped/test_synth_O0_1.yaml" &
python scripts/inference.py --config_path "${CONFIG_DIR}/unstripped/test_synth_O2_1.yaml" &

wait
echo "ours_base_1.3b N=1 inference complete!"

echo "Starting ours_base_1.3b N=32 inference..."
python scripts/inference.py --config_path "${CONFIG_DIR}/stripped/test_real_O0_32.yaml" &
python scripts/inference.py --config_path "${CONFIG_DIR}/stripped/test_real_O2_32.yaml" &
python scripts/inference.py --config_path "${CONFIG_DIR}/stripped/test_synth_O0_32.yaml" &
python scripts/inference.py --config_path "${CONFIG_DIR}/stripped/test_synth_O2_32.yaml" &
python scripts/inference.py --config_path "${CONFIG_DIR}/unstripped/test_real_O0_32.yaml" &
python scripts/inference.py --config_path "${CONFIG_DIR}/unstripped/test_real_O2_32.yaml" &
python scripts/inference.py --config_path "${CONFIG_DIR}/unstripped/test_synth_O0_32.yaml" &
python scripts/inference.py --config_path "${CONFIG_DIR}/unstripped/test_synth_O2_32.yaml" &

wait
echo "ours_base_1.3b N=32 inference complete!"
echo "All ours_base_1.3b inference done!"
