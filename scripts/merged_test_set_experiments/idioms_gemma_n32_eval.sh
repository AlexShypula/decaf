#!/bin/bash
# Idioms Gemma N=32 Evaluation - Run sequentially

CONFIG_DIR="/workspaces/decompile_search/configs/test_experiments/idioms_gemma/eval"

# Stripped
python scripts/evaluator.py --config_path "${CONFIG_DIR}/stripped/eval_test_real_O0_32.yaml"
python scripts/evaluator.py --config_path "${CONFIG_DIR}/stripped/eval_test_real_O2_32.yaml"
python scripts/evaluator.py --config_path "${CONFIG_DIR}/stripped/eval_test_synth_O0_32.yaml"
python scripts/evaluator.py --config_path "${CONFIG_DIR}/stripped/eval_test_synth_O2_32.yaml"

# Unstripped
python scripts/evaluator.py --config_path "${CONFIG_DIR}/unstripped/eval_test_real_O0_32.yaml"
python scripts/evaluator.py --config_path "${CONFIG_DIR}/unstripped/eval_test_real_O2_32.yaml"
python scripts/evaluator.py --config_path "${CONFIG_DIR}/unstripped/eval_test_synth_O0_32.yaml"
python scripts/evaluator.py --config_path "${CONFIG_DIR}/unstripped/eval_test_synth_O2_32.yaml"

echo "All idioms_gemma N=32 evaluations completed"
