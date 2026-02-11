#!/bin/bash
# Run all clang reprocessing configs sequentially

set -e  # Exit on error

CONFIG_DIR="/workspaces/decompile_search/configs/test_experiments/ours_base_merged_v2/clang_reprocess"
SCRIPT="/workspaces/decompile_search/scripts/reprocess_byte_asm_fast.py"

echo "Starting clang reprocessing for all configs..."
echo "=============================================="

# echo ""
# echo "Processing: stripped_test_real_O2_32.yaml"
# echo "----------------------------------------------"
# python "$SCRIPT" --config_path "$CONFIG_DIR/stripped_test_real_O2_32.yaml"
# echo "Completed: stripped_test_real_O2_32.yaml"

echo ""
echo "Processing: stripped_test_synth_O2_32.yaml"
echo "----------------------------------------------"
python "$SCRIPT" --config_path "$CONFIG_DIR/stripped_test_synth_O2_32.yaml"
echo "Completed: stripped_test_synth_O2_32.yaml"

echo ""
echo "Processing: unstripped_test_real_O2_32.yaml"
echo "----------------------------------------------"
python "$SCRIPT" --config_path "$CONFIG_DIR/unstripped_test_real_O2_32.yaml"
echo "Completed: unstripped_test_real_O2_32.yaml"

echo ""
echo "Processing: unstripped_test_synth_O2_32.yaml"
echo "----------------------------------------------"
python "$SCRIPT" --config_path "$CONFIG_DIR/unstripped_test_synth_O2_32.yaml"
echo "Completed: unstripped_test_synth_O2_32.yaml"

echo ""
echo "=============================================="
echo "All clang reprocessing completed!"
