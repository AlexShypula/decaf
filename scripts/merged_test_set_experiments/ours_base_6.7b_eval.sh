#!/bin/bash
# Post-rebuttal: ours_base_6.7b evaluation (sequential, 70 workers)

CONFIG_DIR="configs/post_rebuttal_experiments/ours_base_6.7b/eval"

echo "Starting ours_base_6.7b evaluation..."

# Stripped
python scripts/evaluator.py --config_path "${CONFIG_DIR}/stripped/eval_test_real_O0_1.yaml"
python scripts/evaluator.py --config_path "${CONFIG_DIR}/stripped/eval_test_real_O0_32.yaml"
python scripts/evaluator.py --config_path "${CONFIG_DIR}/stripped/eval_test_real_O2_1.yaml"
python scripts/evaluator.py --config_path "${CONFIG_DIR}/stripped/eval_test_real_O2_32.yaml"
python scripts/evaluator.py --config_path "${CONFIG_DIR}/stripped/eval_test_synth_O0_1.yaml"
python scripts/evaluator.py --config_path "${CONFIG_DIR}/stripped/eval_test_synth_O0_32.yaml"
python scripts/evaluator.py --config_path "${CONFIG_DIR}/stripped/eval_test_synth_O2_1.yaml"
python scripts/evaluator.py --config_path "${CONFIG_DIR}/stripped/eval_test_synth_O2_32.yaml"

# Unstripped
python scripts/evaluator.py --config_path "${CONFIG_DIR}/unstripped/eval_test_real_O0_1.yaml"
python scripts/evaluator.py --config_path "${CONFIG_DIR}/unstripped/eval_test_real_O0_32.yaml"
python scripts/evaluator.py --config_path "${CONFIG_DIR}/unstripped/eval_test_real_O2_1.yaml"
python scripts/evaluator.py --config_path "${CONFIG_DIR}/unstripped/eval_test_real_O2_32.yaml"
python scripts/evaluator.py --config_path "${CONFIG_DIR}/unstripped/eval_test_synth_O0_1.yaml"
python scripts/evaluator.py --config_path "${CONFIG_DIR}/unstripped/eval_test_synth_O0_32.yaml"
python scripts/evaluator.py --config_path "${CONFIG_DIR}/unstripped/eval_test_synth_O2_1.yaml"
python scripts/evaluator.py --config_path "${CONFIG_DIR}/unstripped/eval_test_synth_O2_32.yaml"

echo "All ours_base_6.7b evaluations complete!"
