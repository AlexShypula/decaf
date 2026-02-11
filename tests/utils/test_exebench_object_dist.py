"""
Unit tests for the evaluate_byte_dist method in ExebenchEvaluator.

These tests verify compiled byte equivalence between different source code
representations (original vs canonicalized/anonymized).
"""
import pytest
import re
from pathlib import Path
from datasets import load_dataset
from src.utils.exebench import ExebenchEvaluator

# Test data directory
TEST_DATA_DIR = Path(__file__).parent.parent / "data" / "example_code"


def parse_c_file(file_path: Path) -> dict:
    """Parse a C file and split on the // FUNCDEF marker.
    
    Returns:
        dict with 'deps' (everything before // FUNCDEF) and 
        'funcdef' (everything after // FUNCDEF)
    """
    with open(file_path, 'r') as f:
        content = f.read()
    
    # Split on // FUNCDEF marker (with optional whitespace)
    parts = re.split(r'//\s*FUNCDEF\s*\n?', content, maxsplit=1)
    
    if len(parts) != 2:
        raise ValueError(f"Could not find '// FUNCDEF' marker in {file_path}")
    
    return {
        'deps': parts[0].strip(),
        'funcdef': parts[1].strip()
    }


class TestEvaluateByteDist:
    """Tests for evaluate_byte_dist method comparing object file bytes."""
    
    @pytest.fixture
    def exebench_valid_synth_dataset(self):
        """Load the ExeBench valid_synth split."""
        return load_dataset('jordiae/exebench', split='valid_synth', trust_remote_code=True)
    
    @pytest.fixture
    def exebench_valid_synth_row_0(self, exebench_valid_synth_dataset):
        """Load row 0 from ExeBench valid_synth split."""
        return exebench_valid_synth_dataset[0]
    
    @pytest.fixture
    def exebench_valid_synth_row_2(self, exebench_valid_synth_dataset):
        """Load row 2 from ExeBench valid_synth split."""
        return exebench_valid_synth_dataset[2]
    
    def get_row_fixture(self, row_idx: int, exebench_valid_synth_dataset):
        """Helper to get a specific row from the dataset."""
        return exebench_valid_synth_dataset[row_idx]
    
    def get_test_file_path(self, row_idx: int, canon: bool = False, corrupted: bool = False) -> Path:
        """Get the path to a test C file.
        
        Args:
            row_idx: The row index (0 or 2)
            canon: If True, return the canonicalized version
            corrupted: If True, return the corrupted version
        
        Returns:
            Path to the test file
        """
        if corrupted:
            suffix = "_corrupted"
        elif canon:
            suffix = "_canon"
        else:
            suffix = ""
        return TEST_DATA_DIR / f"byte_dist_ex_{row_idx}{suffix}.c"
    
    # =========================================================================
    # Test A: Sanity Check - Non-canon file matches dataset
    # =========================================================================
    
    @pytest.mark.parametrize("row_idx", [0, 2])
    @pytest.mark.parametrize("compiler_flags", ["-O0", "-O2"])
    def test_noncanon_file_matches_dataset_and_zero_distance(
        self, row_idx, compiler_flags, exebench_valid_synth_dataset
    ):
        """
        Test A: Verify that the non-canonicalized test file's funcdef matches
        the dataset's func_def and produces zero edit distance when compiled.
        
        This is a sanity check to ensure our test files are correct.
        """
        # Load dataset row
        row = self.get_row_fixture(row_idx, exebench_valid_synth_dataset)
        dataset_func_def = row.get('func_def')
        
        # Read the non-canon test file
        file_path = self.get_test_file_path(row_idx, canon=False)
        parsed = parse_c_file(file_path)
        funcdef_from_file = parsed['funcdef']
        
        # Sanity check: verify the file's funcdef matches the dataset's func_def
        # Normalize whitespace for comparison
        normalized_file_funcdef = re.sub(r'\s+', ' ', funcdef_from_file).strip()
        normalized_dataset_funcdef = re.sub(r'\s+', ' ', dataset_func_def).strip()
        
        assert normalized_file_funcdef == normalized_dataset_funcdef, (
            f"Row {row_idx}: Test file funcdef does not match dataset func_def.\n"
            f"File funcdef:\n{funcdef_from_file}\n\n"
            f"Dataset func_def:\n{dataset_func_def}"
        )
        
        # Create evaluator and evaluate byte distance
        evaluator = ExebenchEvaluator(row)
        
        result = evaluator.evaluate_byte_dist(
            data_type='synthetic',
            decompiled_func=funcdef_from_file,
            compiler_flags=compiler_flags
        )
        
        # Print hexdumps for debugging
        print(f"\n=== Row {row_idx}, Flags: {compiler_flags} (Non-canon) ===")
        print(f"reloc_edit_distance: {result['reloc_edit_distance']}")
        print(f"object_edit_distance: {result['object_edit_distance']}")
        print(f"\nReference bytes hexdump:\n{result['hexdump_ref_bytes']}")
        print(f"\nReference object bytes hexdump:\n{result['hexdump_ref_object_bytes']}")
        print(f"\nDecompiled object bytes hexdump:\n{result['hexdump_decompiled_object_bytes']}")
        
        # Assert both distances are 0
        assert result['reloc_edit_distance'] == 0, (
            f"Row {row_idx}, {compiler_flags}: reloc_edit_distance should be 0, "
            f"got {result['reloc_edit_distance']}"
        )
        assert result['object_edit_distance'] == 0, (
            f"Row {row_idx}, {compiler_flags}: object_edit_distance should be 0, "
            f"got {result['object_edit_distance']}"
        )
    
    # =========================================================================
    # Test B: Canon vs Reference - Canonicalized file produces zero distance
    # =========================================================================
    
    @pytest.mark.parametrize("row_idx", [0, 2])
    @pytest.mark.parametrize("compiler_flags", ["-O0", "-O2"])
    def test_canon_file_zero_distance(
        self, row_idx, compiler_flags, exebench_valid_synth_dataset
    ):
        """
        Test B: Verify that canonicalized (anonymized) source code produces
        identical compiled bytes to the reference implementation.
        
        Canonicalization changes variable/function names to generic forms like
        VAR_1, FUN_1, param_1, field_1 etc. but should produce identical 
        compiled object bytes.
        """
        # Load dataset row
        row = self.get_row_fixture(row_idx, exebench_valid_synth_dataset)
        
        # Read the canonicalized test file (includes both deps and funcdef)
        canon_file_path = self.get_test_file_path(row_idx, canon=True)
        parsed = parse_c_file(canon_file_path)
        canon_deps = parsed['deps']
        canon_funcdef = parsed['funcdef']
        
        # Create evaluator with the dataset row (contains reference)
        evaluator = ExebenchEvaluator(row)
        
        # Pass override_deps to use the anonymized deps from the canon file
        result = evaluator.evaluate_byte_dist(
            data_type='synthetic',
            decompiled_func=canon_funcdef,
            compiler_flags=compiler_flags,
            # override_deps=canon_deps, 
            decompiled_deps=canon_deps, use_exebench_deps=False,
            override_func_name="DECOMPILED_FUNC"
        )
        
        # Print hexdumps for debugging
        print(f"\n=== Row {row_idx}, Flags: {compiler_flags} (Canon) ===")
        print(f"reloc_edit_distance: {result['reloc_edit_distance']}")
        print(f"object_edit_distance: {result['object_edit_distance']}")
        print(f"\nReference bytes hexdump:\n{result['hexdump_ref_bytes']}")
        print(f"\nReference object bytes hexdump:\n{result['hexdump_ref_object_bytes']}")
        print(f"\nDecompiled (canon) object bytes hexdump:\n{result['hexdump_decompiled_object_bytes']}")
        
        # Assert both distances are 0
        assert result['reloc_edit_distance'] == 0, (
            f"Row {row_idx}, {compiler_flags}: Canon file reloc_edit_distance should be 0, "
            f"got {result['reloc_edit_distance']}"
        )
        assert result['object_edit_distance'] == 0, (
            f"Row {row_idx}, {compiler_flags}: Canon file object_edit_distance should be 0, "
            f"got {result['object_edit_distance']}"
        )
    
    # =========================================================================
    # Test C: Optimization Level Sanity Check
    # =========================================================================
    
    @pytest.mark.parametrize("row_idx", [0, 2])
    def test_optimization_levels_produce_different_bytes(
        self, row_idx, exebench_valid_synth_dataset
    ):
        """
        Test C: Verify that different optimization levels (-O0 vs -O2) produce
        different compiled bytes for the same source code.
        
        This confirms that the test framework can actually detect differences
        in compiled output, ensuring tests aren't trivially passing.
        """
        # Load dataset row
        row = self.get_row_fixture(row_idx, exebench_valid_synth_dataset)
        funcdef = row.get('func_def')
        
        # Create evaluator
        evaluator = ExebenchEvaluator(row)
        
        # Get results for -O0
        result_o0 = evaluator.evaluate_byte_dist(
            data_type='synthetic',
            decompiled_func=funcdef,
            compiler_flags="-O0"
        )
        
        # Get results for -O2
        result_o2 = evaluator.evaluate_byte_dist(
            data_type='synthetic',
            decompiled_func=funcdef,
            compiler_flags="-O2"
        )
        
        # Print hexdumps for comparison
        print(f"\n=== Row {row_idx}: Optimization Level Comparison ===")
        print(f"\n-O0 Reference object bytes:\n{result_o0['hexdump_ref_object_bytes']}")
        print(f"\n-O2 Reference object bytes:\n{result_o2['hexdump_ref_object_bytes']}")
        
        # The bytes should be DIFFERENT between -O0 and -O2
        # We compare the hexdumps since they represent the same data
        assert result_o0['hexdump_ref_object_bytes'] != result_o2['hexdump_ref_object_bytes'], (
            f"Row {row_idx}: -O0 and -O2 should produce different bytes, "
            f"but they are identical. This suggests the test may not be "
            f"properly detecting compilation differences."
        )
        
        print(f"\nConfirmed: -O0 and -O2 produce different bytes for row {row_idx}")
    
    # =========================================================================
    # Test D: Corrupted files should have non-zero distance
    # =========================================================================
    
    @pytest.mark.parametrize("row_idx", [0, 2])
    @pytest.mark.parametrize("compiler_flags", ["-O0", "-O2"])
    def test_corrupted_file_nonzero_distance(
        self, row_idx, compiler_flags, exebench_valid_synth_dataset
    ):
        """
        Test D: Verify that corrupted source code produces non-zero edit distance
        compared to the reference implementation.
        
        The corrupted files have small modifications (e.g., adding constants)
        that should result in different compiled bytes. This test ensures that
        the byte distance metric can actually detect semantic differences.
        """
        # Load dataset row
        row = self.get_row_fixture(row_idx, exebench_valid_synth_dataset)
        
        # Read the corrupted test file
        corrupted_file_path = self.get_test_file_path(row_idx, corrupted=True)
        parsed = parse_c_file(corrupted_file_path)
        corrupted_funcdef = parsed['funcdef']
        
        # Create evaluator with the dataset row (contains reference)
        evaluator = ExebenchEvaluator(row)
        
        result = evaluator.evaluate_byte_dist(
            data_type='synthetic',
            decompiled_func=corrupted_funcdef,
            compiler_flags=compiler_flags
        )
        
        # Print hexdumps for debugging
        print(f"\n=== Row {row_idx}, Flags: {compiler_flags} (Corrupted) ===")
        print(f"reloc_edit_distance: {result['reloc_edit_distance']}")
        print(f"object_edit_distance: {result['object_edit_distance']}")
        print(f"\nReference bytes hexdump:\n{result['hexdump_ref_bytes']}")
        print(f"\nReference object bytes hexdump:\n{result['hexdump_ref_object_bytes']}")
        print(f"\nCorrupted object bytes hexdump:\n{result['hexdump_decompiled_object_bytes']}")
        
        # Assert that at least one distance is non-zero
        # The corrupted code should produce different bytes
        assert result['reloc_edit_distance'] > 0 or result['object_edit_distance'] > 0, (
            f"Row {row_idx}, {compiler_flags}: Corrupted file should have non-zero distance, "
            f"but got reloc_edit_distance={result['reloc_edit_distance']}, "
            f"object_edit_distance={result['object_edit_distance']}. "
            f"This suggests the corruption was not detected."
        )
        
        print(f"\nConfirmed: Corrupted file produces non-zero distance "
              f"(reloc={result['reloc_edit_distance']}, object={result['object_edit_distance']})")
    
    # =========================================================================
    # Additional diagnostic test
    # =========================================================================
    
    @pytest.mark.parametrize("row_idx", [0, 2])
    def test_print_dataset_row_info(self, row_idx, exebench_valid_synth_dataset):
        """
        Diagnostic test: Print information about the dataset row for debugging.
        """
        row = self.get_row_fixture(row_idx, exebench_valid_synth_dataset)
        
        print(f"\n=== Dataset Row {row_idx} Info ===")
        print(f"Function name: {row.get('fname')}")
        print(f"Path: {row.get('path')}")
        print(f"\nfunc_def:\n{row.get('func_def')}")
        print(f"\nfunc_head_types:\n{row.get('func_head_types')}")
        
        # Also print what's in our test files
        noncanon_path = self.get_test_file_path(row_idx, canon=False)
        canon_path = self.get_test_file_path(row_idx, canon=True)
        
        if noncanon_path.exists():
            noncanon_parsed = parse_c_file(noncanon_path)
            print(f"\nNon-canon file funcdef:\n{noncanon_parsed['funcdef']}")
        else:
            print(f"\nWarning: Non-canon file not found: {noncanon_path}")
        
        if canon_path.exists():
            canon_parsed = parse_c_file(canon_path)
            print(f"\nCanon file funcdef:\n{canon_parsed['funcdef']}")
        else:
            print(f"\nWarning: Canon file not found: {canon_path}")

