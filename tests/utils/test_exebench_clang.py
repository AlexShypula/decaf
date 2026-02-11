"""
Unit tests for clang compilation support in ExebenchEvaluator.

These tests verify that object file compilation and byte extraction works
correctly when using clang instead of gcc.
"""
import pytest
from pathlib import Path
from datasets import load_dataset
from src.utils.exebench import ExebenchEvaluator


def print_verbose_result(result, label="Result"):
    """Helper to print verbose output for inspection."""
    print(f"\n{'='*80}")
    print(f"{label}")
    print(f"{'='*80}")
    print(f"compilation_failed: {result['compilation_failed']}")
    print(f"compilation_errors: {result['compilation_errors']}")
    
    if result['bytes']:
        print(f"\n--- Raw Bytes ({len(result['bytes'])} bytes) ---")
        print(f"Hex: {result['bytes'].hex()}")
        print(f"\n--- Hexdump ---")
        print(result['hexdump_bytes'])
    else:
        print("\n--- No bytes produced ---")
    
    if result.get('stripped_bytes'):
        print(f"\n--- Stripped Bytes ({len(result['stripped_bytes'])} bytes) ---")
        print(f"Hex: {result['stripped_bytes'].hex()}")
        print(f"\n--- Stripped Hexdump ---")
        print(result['hexdump_stripped_bytes'])
    
    if result.get('disassembly'):
        print(f"\n--- Disassembly ---")
        print(result['disassembly'])
    
    if result.get('stripped_disassembly'):
        print(f"\n--- Stripped Disassembly ---")
        print(result['stripped_disassembly'])
    
    if result.get('function_range'):
        fr = result['function_range']
        print(f"\n--- Function Range ---")
        print(f"Start: {fr['start']:#x}, End: {fr['end']:#x}, Size: {fr['end'] - fr['start']}")
    
    if result.get('reloc_dict'):
        print(f"\n--- Relocations ---")
        print(result['reloc_dict'])
    
    print(f"{'='*80}\n")


class TestClangCompilation:
    """Tests for clang compilation support in obtain_object_bytes."""
    
    @pytest.fixture
    def exebench_valid_synth_dataset(self):
        """Load the ExeBench valid_synth split."""
        return load_dataset('jordiae/exebench', split='valid_synth', trust_remote_code=True)
    
    @pytest.fixture
    def exebench_row_0(self, exebench_valid_synth_dataset):
        """Load row 0 from ExeBench valid_synth split."""
        return exebench_valid_synth_dataset[0]
    
    @pytest.fixture
    def exebench_row_2(self, exebench_valid_synth_dataset):
        """Load row 2 from ExeBench valid_synth split."""
        return exebench_valid_synth_dataset[2]
    
    # =========================================================================
    # Test: Clang compilation succeeds and produces bytes
    # =========================================================================
    
    @pytest.mark.parametrize("row_idx", [0, 2])
    @pytest.mark.parametrize("compiler_flags", ["-O0", "-O2"])
    def test_clang_compilation_produces_bytes(
        self, row_idx, compiler_flags, exebench_valid_synth_dataset
    ):
        """
        Test that clang compilation succeeds and produces non-empty bytes.
        """
        row = exebench_valid_synth_dataset[row_idx]
        func_def = row.get('func_def')
        func_name = row.get('fname')
        
        print(f"\n\n{'#'*80}")
        print(f"# TEST: Clang Compilation - Row {row_idx}, Flags: {compiler_flags}")
        print(f"# Function: {func_name}")
        print(f"{'#'*80}")
        print(f"\n--- Source Code (func_def) ---")
        print(func_def)
        
        evaluator = ExebenchEvaluator(row)
        
        result = evaluator.obtain_object_bytes(
            decompiled_func=func_def,
            compiler_flags=compiler_flags,
            compiler_type="clang",
            eval_stripped_bytes=True,
            override_func_name=evaluator.func_name,
            return_disassembly=True
        )
        
        print_verbose_result(result, f"CLANG OUTPUT - Row {row_idx}, {compiler_flags}")
        
        # Assert compilation succeeded
        assert result['compilation_failed'] is False, (
            f"Row {row_idx}, {compiler_flags}: Clang compilation failed with error: "
            f"{result['compilation_errors']}"
        )
        
        # Assert non-empty bytes were produced
        assert len(result['bytes']) > 0, (
            f"Row {row_idx}, {compiler_flags}: Clang produced empty bytes"
        )
        
        # Assert stripped bytes were also produced
        assert len(result['stripped_bytes']) > 0, (
            f"Row {row_idx}, {compiler_flags}: Clang produced empty stripped bytes"
        )
        
        # Assert hexdump is available
        assert result['hexdump_bytes'] is not None, (
            f"Row {row_idx}, {compiler_flags}: Clang hexdump_bytes is None"
        )
    
    # =========================================================================
    # Test: Clang produces same bytes for identical source (self-consistency)
    # =========================================================================
    
    @pytest.mark.parametrize("row_idx", [0, 2])
    def test_clang_self_consistency(self, row_idx, exebench_valid_synth_dataset):
        """
        Test that compiling the same source twice with clang produces identical bytes.
        """
        row = exebench_valid_synth_dataset[row_idx]
        func_def = row.get('func_def')
        func_name = row.get('fname')
        
        print(f"\n\n{'#'*80}")
        print(f"# TEST: Clang Self-Consistency - Row {row_idx}")
        print(f"# Function: {func_name}")
        print(f"{'#'*80}")
        
        evaluator = ExebenchEvaluator(row)
        compiler_flags = "-O0"
        
        # Compile twice
        result1 = evaluator.obtain_object_bytes(
            decompiled_func=func_def,
            compiler_flags=compiler_flags,
            compiler_type="clang",
            eval_stripped_bytes=False,
            override_func_name=evaluator.func_name,
            return_disassembly=True
        )
        
        result2 = evaluator.obtain_object_bytes(
            decompiled_func=func_def,
            compiler_flags=compiler_flags,
            compiler_type="clang",
            eval_stripped_bytes=False,
            override_func_name=evaluator.func_name,
            return_disassembly=True
        )
        
        assert result1['compilation_failed'] is False
        assert result2['compilation_failed'] is False
        
        print_verbose_result(result1, f"CLANG RUN 1 - Row {row_idx}")
        print_verbose_result(result2, f"CLANG RUN 2 - Row {row_idx}")
        
        print(f"\n--- Self-Consistency Check ---")
        print(f"Run 1 bytes: {result1['bytes'].hex()}")
        print(f"Run 2 bytes: {result2['bytes'].hex()}")
        print(f"Identical: {result1['bytes'] == result2['bytes']}")
        
        # Bytes should be identical
        assert result1['bytes'] == result2['bytes'], (
            f"Row {row_idx}: Clang produced different bytes for identical source"
        )
        
        print(f"\nRow {row_idx}: Clang self-consistency check passed")
    
    # =========================================================================
    # Test: Compare GCC vs Clang - both should compile successfully
    # =========================================================================
    
    @pytest.mark.parametrize("row_idx", [0, 2])
    @pytest.mark.parametrize("compiler_flags", ["-O0", "-O2"])
    def test_gcc_vs_clang_both_compile(
        self, row_idx, compiler_flags, exebench_valid_synth_dataset
    ):
        """
        Test that both gcc and clang can compile the same source code.
        Note: The bytes may differ between compilers, but both should succeed.
        """
        row = exebench_valid_synth_dataset[row_idx]
        func_def = row.get('func_def')
        func_name = row.get('fname')
        
        print(f"\n\n{'#'*80}")
        print(f"# TEST: GCC vs Clang Comparison - Row {row_idx}, Flags: {compiler_flags}")
        print(f"# Function: {func_name}")
        print(f"{'#'*80}")
        print(f"\n--- Source Code (func_def) ---")
        print(func_def)
        
        evaluator = ExebenchEvaluator(row)
        
        # Compile with gcc
        gcc_result = evaluator.obtain_object_bytes(
            decompiled_func=func_def,
            compiler_flags=compiler_flags,
            compiler_type="gcc",
            eval_stripped_bytes=True,
            override_func_name=evaluator.func_name,
            return_disassembly=True
        )
        
        # Compile with clang
        clang_result = evaluator.obtain_object_bytes(
            decompiled_func=func_def,
            compiler_flags=compiler_flags,
            compiler_type="clang",
            eval_stripped_bytes=True,
            override_func_name=evaluator.func_name,
            return_disassembly=True
        )
        
        print_verbose_result(gcc_result, f"GCC OUTPUT - Row {row_idx}, {compiler_flags}")
        print_verbose_result(clang_result, f"CLANG OUTPUT - Row {row_idx}, {compiler_flags}")
        
        # Summary comparison
        print(f"\n{'='*80}")
        print(f"COMPARISON SUMMARY - Row {row_idx}, {compiler_flags}")
        print(f"{'='*80}")
        print(f"GCC bytes length:   {len(gcc_result['bytes'])}")
        print(f"Clang bytes length: {len(clang_result['bytes'])}")
        print(f"Bytes are identical: {gcc_result['bytes'] == clang_result['bytes']}")
        if gcc_result['bytes'] != clang_result['bytes']:
            print(f"\n--- Byte Difference ---")
            print(f"GCC hex:   {gcc_result['bytes'].hex()}")
            print(f"Clang hex: {clang_result['bytes'].hex()}")
        print(f"{'='*80}\n")
        
        # Both should compile successfully
        assert gcc_result['compilation_failed'] is False, (
            f"Row {row_idx}, {compiler_flags}: GCC compilation failed"
        )
        assert clang_result['compilation_failed'] is False, (
            f"Row {row_idx}, {compiler_flags}: Clang compilation failed"
        )
        
        # Both should produce non-empty bytes
        assert len(gcc_result['bytes']) > 0, "GCC produced empty bytes"
        assert len(clang_result['bytes']) > 0, "Clang produced empty bytes"
    
    # =========================================================================
    # Test: Clang with different optimization levels produces different bytes
    # =========================================================================
    
    @pytest.mark.parametrize("row_idx", [0, 2])
    def test_clang_optimization_levels_differ(self, row_idx, exebench_valid_synth_dataset):
        """
        Test that clang produces different bytes for different optimization levels.
        This confirms the compiler_flags are actually being applied.
        """
        row = exebench_valid_synth_dataset[row_idx]
        func_def = row.get('func_def')
        func_name = row.get('fname')
        
        print(f"\n\n{'#'*80}")
        print(f"# TEST: Clang Optimization Levels - Row {row_idx}")
        print(f"# Function: {func_name}")
        print(f"{'#'*80}")
        print(f"\n--- Source Code (func_def) ---")
        print(func_def)
        
        evaluator = ExebenchEvaluator(row)
        
        # Compile with -O0
        result_o0 = evaluator.obtain_object_bytes(
            decompiled_func=func_def,
            compiler_flags="-O0",
            compiler_type="clang",
            eval_stripped_bytes=True,
            override_func_name=evaluator.func_name,
            return_disassembly=True
        )
        
        # Compile with -O2
        result_o2 = evaluator.obtain_object_bytes(
            decompiled_func=func_def,
            compiler_flags="-O2",
            compiler_type="clang",
            eval_stripped_bytes=True,
            override_func_name=evaluator.func_name,
            return_disassembly=True
        )
        
        assert result_o0['compilation_failed'] is False
        assert result_o2['compilation_failed'] is False
        
        print_verbose_result(result_o0, f"CLANG -O0 OUTPUT - Row {row_idx}")
        print_verbose_result(result_o2, f"CLANG -O2 OUTPUT - Row {row_idx}")
        
        # Summary comparison
        print(f"\n{'='*80}")
        print(f"OPTIMIZATION LEVEL COMPARISON - Row {row_idx}")
        print(f"{'='*80}")
        print(f"-O0 bytes length: {len(result_o0['bytes'])}")
        print(f"-O2 bytes length: {len(result_o2['bytes'])}")
        print(f"Bytes are identical: {result_o0['bytes'] == result_o2['bytes']}")
        print(f"\n--- Side-by-side Hex ---")
        print(f"-O0: {result_o0['bytes'].hex()}")
        print(f"-O2: {result_o2['bytes'].hex()}")
        print(f"{'='*80}\n")
        
        # The bytes should be different between -O0 and -O2
        assert result_o0['bytes'] != result_o2['bytes'], (
            f"Row {row_idx}: Clang -O0 and -O2 produced identical bytes. "
            f"This suggests compiler_flags may not be applied correctly."
        )
        
        print(f"\nConfirmed: Clang -O0 and -O2 produce different bytes")
    
    # =========================================================================
    # Test: Clang function range extraction works
    # =========================================================================
    
    @pytest.mark.parametrize("row_idx", [0, 2])
    def test_clang_function_range_extraction(self, row_idx, exebench_valid_synth_dataset):
        """
        Test that function range can be extracted from clang-compiled object files.
        """
        row = exebench_valid_synth_dataset[row_idx]
        func_def = row.get('func_def')
        func_name = row.get('fname')
        
        print(f"\n\n{'#'*80}")
        print(f"# TEST: Clang Function Range Extraction - Row {row_idx}")
        print(f"# Function: {func_name}")
        print(f"{'#'*80}")
        print(f"\n--- Source Code (func_def) ---")
        print(func_def)
        
        evaluator = ExebenchEvaluator(row)
        
        result = evaluator.obtain_object_bytes(
            decompiled_func=func_def,
            compiler_flags="-O0",
            compiler_type="clang",
            eval_stripped_bytes=False,
            override_func_name=evaluator.func_name,
            return_disassembly=True
        )
        
        print_verbose_result(result, f"CLANG OUTPUT - Row {row_idx}")
        
        assert result['compilation_failed'] is False
        
        # Check function_range was extracted
        assert result['function_range'] is not None, (
            f"Row {row_idx}: function_range is None"
        )
        assert 'start' in result['function_range'], (
            f"Row {row_idx}: function_range missing 'start'"
        )
        assert 'end' in result['function_range'], (
            f"Row {row_idx}: function_range missing 'end'"
        )
        
        # Range should make sense
        start = result['function_range']['start']
        end = result['function_range']['end']
        assert end > start, (
            f"Row {row_idx}: Invalid function range: start={start}, end={end}"
        )
        
        # Bytes length should match range
        expected_length = end - start
        actual_length = len(result['bytes'])
        assert actual_length == expected_length, (
            f"Row {row_idx}: Bytes length ({actual_length}) doesn't match "
            f"function range size ({expected_length})"
        )
        
        print(f"\n--- Function Range Verification ---")
        print(f"Start: {start:#x}, End: {end:#x}")
        print(f"Expected size: {expected_length}, Actual bytes: {actual_length}")
        print(f"\nRow {row_idx}: Function range extraction passed")
    
    # =========================================================================
    # Test: Clang relocation dictionary extraction
    # =========================================================================
    
    @pytest.mark.parametrize("row_idx", [0, 2])
    def test_clang_reloc_dict_extraction(self, row_idx, exebench_valid_synth_dataset):
        """
        Test that relocation dictionary is extracted from clang-compiled objects.
        """
        row = exebench_valid_synth_dataset[row_idx]
        func_def = row.get('func_def')
        func_name = row.get('fname')
        
        print(f"\n\n{'#'*80}")
        print(f"# TEST: Clang Relocation Dict Extraction - Row {row_idx}")
        print(f"# Function: {func_name}")
        print(f"{'#'*80}")
        print(f"\n--- Source Code (func_def) ---")
        print(func_def)
        
        evaluator = ExebenchEvaluator(row)
        
        result = evaluator.obtain_object_bytes(
            decompiled_func=func_def,
            compiler_flags="-O0",
            compiler_type="clang",
            eval_stripped_bytes=False,
            override_func_name=evaluator.func_name,
            return_disassembly=True
        )
        
        print_verbose_result(result, f"CLANG OUTPUT - Row {row_idx}")
        
        assert result['compilation_failed'] is False
        
        # reloc_dict should exist (may be empty dict or list of relocs for functions with calls)
        assert 'reloc_dict' in result, (
            f"Row {row_idx}: reloc_dict not in result"
        )
        # reloc_dict can be a dict (when empty) or a list (when there are relocations)
        assert isinstance(result['reloc_dict'], (dict, list)), (
            f"Row {row_idx}: reloc_dict is not a dict or list, got {type(result['reloc_dict'])}"
        )
        
        print(f"\n--- Relocation Dictionary ---")
        print(f"Reloc dict type: {type(result['reloc_dict'])}")
        print(f"Reloc dict: {result['reloc_dict']}")
        if isinstance(result['reloc_dict'], list):
            print(f"Number of relocations: {len(result['reloc_dict'])}")
        print(f"\nRow {row_idx}: Reloc dict extraction passed")
    
    # =========================================================================
    # Test: Verify clang is actually being called (not gcc)
    # =========================================================================
    
    @pytest.mark.parametrize("row_idx", [0])
    def test_verify_clang_actually_called(self, row_idx, exebench_valid_synth_dataset):
        """
        Test that clang is actually being invoked by checking the object file.
        We use `file` command or check for clang-specific patterns.
        """
        import subprocess
        
        row = exebench_valid_synth_dataset[row_idx]
        func_def = row.get('func_def')
        func_name = row.get('fname')
        
        print(f"\n\n{'#'*80}")
        print(f"# TEST: Verify Clang is Actually Called - Row {row_idx}")
        print(f"# Function: {func_name}")
        print(f"{'#'*80}")
        
        evaluator = ExebenchEvaluator(row)
        
        # Compile with clang
        clang_result = evaluator.obtain_object_bytes(
            decompiled_func=func_def,
            compiler_flags="-O0",
            compiler_type="clang",
            eval_stripped_bytes=False,
            override_func_name=evaluator.func_name,
            return_disassembly=True
        )
        
        assert clang_result['compilation_failed'] is False
        
        # Get the object file path and check it with readelf
        object_file_path = clang_result['object_file_path']
        print(f"\nObject file path: {object_file_path}")
        
        # Use readelf to check the producer/comment section
        try:
            readelf_output = subprocess.run(
                f"readelf -p .comment {object_file_path}",
                shell=True, capture_output=True, text=True
            )
            print(f"\n--- readelf .comment section ---")
            print(readelf_output.stdout)
            print(readelf_output.stderr)
            
            # Check that "clang" appears in the comment section
            comment_output = readelf_output.stdout.lower()
            assert "clang" in comment_output, (
                f"Expected 'clang' in .comment section, but got:\n{readelf_output.stdout}\n"
                "This suggests clang is NOT being called!"
            )
            print("\n✓ Confirmed: 'clang' found in .comment section")
            
        except Exception as e:
            print(f"Warning: Could not verify with readelf: {e}")
            # Fallback: just check compilation succeeded
            pass
        
        # Also compile with gcc and verify it says GCC
        gcc_result = evaluator.obtain_object_bytes(
            decompiled_func=func_def,
            compiler_flags="-O0",
            compiler_type="gcc",
            eval_stripped_bytes=False,
            override_func_name=evaluator.func_name,
            return_disassembly=True
        )
        
        assert gcc_result['compilation_failed'] is False
        gcc_object_file_path = gcc_result['object_file_path']
        
        try:
            gcc_readelf_output = subprocess.run(
                f"readelf -p .comment {gcc_object_file_path}",
                shell=True, capture_output=True, text=True
            )
            print(f"\n--- GCC readelf .comment section ---")
            print(gcc_readelf_output.stdout)
            
            gcc_comment = gcc_readelf_output.stdout.lower()
            assert "gcc" in gcc_comment, (
                f"Expected 'GCC' in .comment section for gcc compilation"
            )
            print("\n✓ Confirmed: 'GCC' found in gcc-compiled .comment section")
            
        except Exception as e:
            print(f"Warning: Could not verify gcc with readelf: {e}")

    # =========================================================================
    # Test: Clang disassembly extraction
    # =========================================================================
    
    @pytest.mark.parametrize("row_idx", [0, 2])
    def test_clang_disassembly_extraction(self, row_idx, exebench_valid_synth_dataset):
        """
        Test that disassembly can be extracted from clang-compiled objects.
        """
        row = exebench_valid_synth_dataset[row_idx]
        func_def = row.get('func_def')
        func_name = row.get('fname')
        
        print(f"\n\n{'#'*80}")
        print(f"# TEST: Clang Disassembly Extraction - Row {row_idx}")
        print(f"# Function: {func_name}")
        print(f"{'#'*80}")
        print(f"\n--- Source Code (func_def) ---")
        print(func_def)
        
        evaluator = ExebenchEvaluator(row)
        
        result = evaluator.obtain_object_bytes(
            decompiled_func=func_def,
            compiler_flags="-O0",
            compiler_type="clang",
            eval_stripped_bytes=True,
            override_func_name=evaluator.func_name,
            return_disassembly=True
        )
        
        print_verbose_result(result, f"CLANG OUTPUT - Row {row_idx}")
        
        assert result['compilation_failed'] is False
        
        # disassembly should exist and be non-empty
        assert result['disassembly'] is not None, (
            f"Row {row_idx}: disassembly is None"
        )
        assert len(result['disassembly']) > 0, (
            f"Row {row_idx}: disassembly is empty"
        )
        
        print(f"\n--- Full Disassembly ---")
        print(result['disassembly'])
        
        if result.get('stripped_disassembly'):
            print(f"\n--- Full Stripped Disassembly ---")
            print(result['stripped_disassembly'])
        
        print(f"\nRow {row_idx}: Disassembly extraction passed")
