#!/bin/bash
# Ours Base Merged V2 N=32 Inference - All configs launched in parallel

CONFIG_DIR="/workspaces/decompile_search/configs/test_experiments/ours_base_merged_v2/inference"

# Launch all N=32 inference jobs in parallel
python scripts/inference.py --config_path "${CONFIG_DIR}/stripped/test_real_O0_32.yaml" &
python scripts/inference.py --config_path "${CONFIG_DIR}/stripped/test_real_O2_32.yaml" &
python scripts/inference.py --config_path "${CONFIG_DIR}/stripped/test_synth_O0_32.yaml" &
python scripts/inference.py --config_path "${CONFIG_DIR}/stripped/test_synth_O2_32.yaml" &
python scripts/inference.py --config_path "${CONFIG_DIR}/unstripped/test_real_O0_32.yaml" &
python scripts/inference.py --config_path "${CONFIG_DIR}/unstripped/test_real_O2_32.yaml" &
python scripts/inference.py --config_path "${CONFIG_DIR}/unstripped/test_synth_O0_32.yaml" &
python scripts/inference.py --config_path "${CONFIG_DIR}/unstripped/test_synth_O2_32.yaml" &

wait
echo "All ours_base_merged_v2 N=32 inference jobs completed"
