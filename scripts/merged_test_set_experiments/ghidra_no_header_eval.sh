#!/bin/bash
# Ghidra No Header Evaluation - Run sequentially (eval only, no inference needed)

CONFIG_DIR="/workspaces/decompile_search/configs/test_experiments/ghidra_no_header/eval"

# Stripped
python scripts/evaluator.py --config_path "${CONFIG_DIR}/stripped/eval_test_real_O0.yaml"
python scripts/evaluator.py --config_path "${CONFIG_DIR}/stripped/eval_test_real_O2.yaml"
python scripts/evaluator.py --config_path "${CONFIG_DIR}/stripped/eval_test_synth_O0.yaml"
python scripts/evaluator.py --config_path "${CONFIG_DIR}/stripped/eval_test_synth_O2.yaml"

# Unstripped
python scripts/evaluator.py --config_path "${CONFIG_DIR}/unstripped/eval_test_real_O0.yaml"
python scripts/evaluator.py --config_path "${CONFIG_DIR}/unstripped/eval_test_real_O2.yaml"
python scripts/evaluator.py --config_path "${CONFIG_DIR}/unstripped/eval_test_synth_O0.yaml"
python scripts/evaluator.py --config_path "${CONFIG_DIR}/unstripped/eval_test_synth_O2.yaml"

echo "All ghidra_no_header evaluations completed"
