#!/bin/bash
# Idioms Gemma N=32 Inference - All configs launched in parallel

CONFIG_DIR="/workspaces/decompile_search/configs/test_experiments/idioms_gemma/inference"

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
echo "All idioms_gemma N=32 inference jobs completed"
