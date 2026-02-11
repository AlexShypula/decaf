"""
Test module for ExebenchEvaluator execution I/O functionality.

This module tests the core comparison and evaluation methods of ExebenchEvaluator
using pre-defined test data rather than live dataset access.
"""

import pytest
import copy
import json
import multiprocessing
from src.utils.exebench import ExebenchEvaluator
from src.utils.byte_dist import replace_function_name

# Global macro for test indices
# TEST_DATA_INDICES = [0, 1, 2, 3, 4]  # Change this list to run specific indices, e.g., [1] or [0, 2]
TEST_DATA_INDICES = [2]

# Multiprocessing test parameters
MAX_WORKERS_VALUES = [
    None,  # Sequential (default)
    1,     # Explicitly sequential
    4,     # Small parallel
] 

class TestExebenchEvaluatorIO:
    """Test execution I/O functionality of ExebenchEvaluator."""

    @pytest.fixture
    def test_data(self):
        """Load test data from the pre-generated JSONL file."""
        test_data = []
        with open("tests/data/synth_testing_examples.jsonl", "r") as f:
            for line in f:
                # test_data.append(json.loads(line.strip()))
                data = json.loads(line.strip())
                data["reference_output"]["compilation_failed"] = False
                data["reference_output"]["run_failed"] = False
                test_data.append(data)
        return test_data

    @pytest.fixture
    def sample_evaluator(self, test_data):
        """Create a sample evaluator with the first test data entry."""
        return ExebenchEvaluator(test_data[0])

    def test_compare_single_output_identical(self, sample_evaluator):
        """Test that _compare_single_output returns True for identical outputs."""
        output1 = {"H": 103, "IX": 99, "MEMPTR": 107, "temp_byte": 8, "temp_byte_s": 8}
        output2 = {"H": 103, "IX": 99, "MEMPTR": 107, "temp_byte": 8, "temp_byte_s": 8}
        
        result = sample_evaluator._compare_single_output(output1, output2)
        assert result is True, "Identical outputs should be considered equal"

    def test_compare_single_output_different(self, sample_evaluator):
        """Test that _compare_single_output returns False for different outputs."""
        output1 = {"H": 103, "IX": 99, "MEMPTR": 107, "temp_byte": 8, "temp_byte_s": 8}
        output2 = {"H": 103, "IX": 99, "MEMPTR": 108, "temp_byte": 8, "temp_byte_s": 8}  # Different MEMPTR
        
        result = sample_evaluator._compare_single_output(output1, output2)
        assert result is False, "Different outputs should not be considered equal"

    @pytest.mark.parametrize("data_index", TEST_DATA_INDICES)
    def test_comprehensive_single_output_comparison_all_data(self, test_data, data_index):
        """Test single output comparison comprehensively across all test data."""
        data_dict = copy.deepcopy(test_data[data_index])
        evaluator = ExebenchEvaluator(data_dict)
        
        synthetic_outputs = data_dict["reference_output"]["synthetic"]
        
        # Test comparing same output to itself (should be True)
        if "0" in synthetic_outputs:
            result_true = evaluator._compare_single_output(
                synthetic_outputs["0"], synthetic_outputs["0"]
            )
            assert result_true is True, f"Data {data_index}: Self-comparison should be True"
        
        # Test comparing different outputs within same data (should be False if they differ)
        if "0" in synthetic_outputs and "1" in synthetic_outputs:
            result_false = evaluator._compare_single_output(
                synthetic_outputs["0"], synthetic_outputs["1"]
            )
            # This should be False unless the outputs happen to be identical
            # (which can happen in some test cases)
            if synthetic_outputs["0"] != synthetic_outputs["1"]:
                assert result_false is False, f"Data {data_index}: Different outputs should be False"

    @pytest.mark.parametrize("data_index", TEST_DATA_INDICES)
    def test_comprehensive_multiple_output_comparison_all_data(self, test_data, data_index):
        """Test multiple output comparison comprehensively across all test data (like notebook)."""
        data_dict = copy.deepcopy(test_data[data_index])
        evaluator = ExebenchEvaluator(data_dict)
        
        synthetic_outputs = data_dict["reference_output"]["synthetic"]
        
        # Test 1: Compare identical outputs (should be 100% success)
        success_true, percentage_true, comparison_data_true = evaluator._compare_outputs_io(
            synthetic_outputs, synthetic_outputs
        )
        assert success_true is True, f"Data {data_index}: Identical outputs should succeed"
        assert percentage_true == 100.0, f"Data {data_index}: Identical outputs should be 100%"
        
        # Test 2: Compare with modified output (should fail)
        modified_outputs = copy.deepcopy(synthetic_outputs)
        modified_outputs["0"] = {"this_is": "a_modified_output"}
        
        success_false, percentage_false, comparison_data_false = evaluator._compare_outputs_io(
            synthetic_outputs, modified_outputs
        )
        assert success_false is False, f"Data {data_index}: Modified outputs should fail"
        assert percentage_false < 100.0, f"Data {data_index}: Modified outputs should be <100%"
        
        # Test 3: Test with subset keys (like notebook code)
        if len(synthetic_outputs) > 2:
            subset_keys = [str(i) for i in range(2, min(30, len(synthetic_outputs)))]
            if subset_keys:  # Only test if there are valid subset keys
                success_subset, percentage_subset, comparison_data_subset = evaluator._compare_outputs_io(
                    synthetic_outputs, synthetic_outputs, subset_keys=subset_keys
                )
                assert success_subset is True, f"Data {data_index}: Subset comparison should succeed"
                assert percentage_subset == 100.0, f"Data {data_index}: Subset should be 100%"

    @pytest.mark.parametrize("data_index", TEST_DATA_INDICES)
    def test_comprehensive_compare_outputs_method_all_data(self, test_data, data_index):
        """Test the compare_outputs method comprehensively across all test data."""
        data_dict = copy.deepcopy(test_data[data_index])
        evaluator = ExebenchEvaluator(data_dict)
        
        reference_output = data_dict["reference_output"]
        
        # Test compare_outputs method with identical data
        success, percentage, comparison_data = evaluator.compare_outputs(
            reference_output, reference_output, data_type="synthetic"
        )
        
        assert success is True, f"Data {data_index}: compare_outputs should succeed for identical data"
        assert percentage == 100.0, f"Data {data_index}: compare_outputs should be 100%"
        assert comparison_data["correct"] > 0, f"Data {data_index}: Should have correct comparisons"
        assert comparison_data["incorrect"] == 0, f"Data {data_index}: Should have no incorrect comparisons"

    @pytest.mark.parametrize("data_index", TEST_DATA_INDICES)
    def test_comprehensive_evaluate_method_all_data(self, test_data, data_index):
        """Test the evaluate method comprehensively across all test data."""
        data_dict = copy.deepcopy(test_data[data_index])
        evaluator = ExebenchEvaluator(data_dict)
        
        # Test evaluation using the reference function (should be perfect match)
        eval_result = evaluator.evaluate(
            decompiled_func=data_dict["func_def"],
            reference_output=data_dict["reference_output"],
            data_type="synthetic"
        )
        
        assert eval_result["io_correct"] is True, f"Data {data_index}: Reference function should be IO correct"
        assert eval_result["io_percentage"] == 100.0, f"Data {data_index}: Reference function should be 100% correct"
        assert "c_dist" in eval_result, f"Data {data_index}: Should include C code distance"
        assert "asm_dist" in eval_result, f"Data {data_index}: Should include assembly distance"
        assert eval_result["c_dist"] == 0.0, f"Data {data_index}: C distance should be 0 for identical code"
        
        # Print eval results like notebook (but only for pytest -s)
        print(f"\nData {data_index} eval result: {eval_result}")

    def test_compare_outputs_io_identical(self, sample_evaluator):
        """Test _compare_outputs_io with identical output dictionaries."""
        outputs1 = {
            "0": {"H": 103, "IX": 99, "MEMPTR": 107, "temp_byte": 8, "temp_byte_s": 8},
            "1": {"H": 38, "IX": 92, "MEMPTR": 100, "temp_byte": 8, "temp_byte_s": 8},
        }
        outputs2 = {
            "0": {"H": 103, "IX": 99, "MEMPTR": 107, "temp_byte": 8, "temp_byte_s": 8},
            "1": {"H": 38, "IX": 92, "MEMPTR": 100, "temp_byte": 8, "temp_byte_s": 8},
        }
        
        success, percentage, comparison_data = sample_evaluator._compare_outputs_io(outputs1, outputs2)
        
        assert success is True, "Identical outputs should result in success"
        assert percentage == 100.0, "Percentage should be 100% for identical outputs"
        assert comparison_data["correct"] == 2, "Should have 2 correct comparisons"
        assert comparison_data["incorrect"] == 0, "Should have 0 incorrect comparisons"
        assert comparison_data["total"] == 2, "Should have 2 total comparisons"

    def test_compare_outputs_io_partially_different(self, sample_evaluator):
        """Test _compare_outputs_io with partially different output dictionaries."""
        outputs1 = {
            "0": {"H": 103, "IX": 99, "MEMPTR": 107, "temp_byte": 8, "temp_byte_s": 8},
            "1": {"H": 38, "IX": 92, "MEMPTR": 100, "temp_byte": 8, "temp_byte_s": 8},
        }
        outputs2 = {
            "0": {"H": 103, "IX": 99, "MEMPTR": 107, "temp_byte": 8, "temp_byte_s": 8},  # Same
            "1": {"H": 38, "IX": 92, "MEMPTR": 999, "temp_byte": 8, "temp_byte_s": 8},  # Different MEMPTR
        }
        
        success, percentage, comparison_data = sample_evaluator._compare_outputs_io(outputs1, outputs2)
        
        assert success is False, "Partially different outputs should not result in success"
        assert percentage == 50.0, "Percentage should be 50% for half correct outputs"
        assert comparison_data["correct"] == 1, "Should have 1 correct comparison"
        assert comparison_data["incorrect"] == 1, "Should have 1 incorrect comparison"
        assert comparison_data["total"] == 2, "Should have 2 total comparisons"

    def test_compare_outputs_io_subset_keys(self, sample_evaluator):
        """Test _compare_outputs_io with subset_keys parameter."""
        outputs1 = {
            "0": {"H": 103, "IX": 99, "MEMPTR": 107, "temp_byte": 8, "temp_byte_s": 8},
            "1": {"H": 38, "IX": 92, "MEMPTR": 100, "temp_byte": 8, "temp_byte_s": 8},
            "2": {"H": 2, "IX": 8, "MEMPTR": 16, "temp_byte": 8, "temp_byte_s": 8},
        }
        outputs2 = {
            "0": {"H": 103, "IX": 99, "MEMPTR": 107, "temp_byte": 8, "temp_byte_s": 8},
            "1": {"H": 38, "IX": 92, "MEMPTR": 100, "temp_byte": 8, "temp_byte_s": 8},
            "2": {"H": 999, "IX": 999, "MEMPTR": 999, "temp_byte": 999, "temp_byte_s": 999},  # Different
        }
        
        # Test with subset that excludes the different entry
        subset_keys = ["0", "1"]
        success, percentage, comparison_data = sample_evaluator._compare_outputs_io(
            outputs1, outputs2, subset_keys=subset_keys
        )
        
        assert success is True, "Should succeed when subset excludes different entries"
        assert percentage == 100.0, "Percentage should be 100% for subset"
        assert comparison_data["correct"] == 2, "Should have 2 correct comparisons"
        assert comparison_data["total"] == 2, "Should have 2 total comparisons"

    def test_cross_data_comparison(self, test_data):
        """Test comparing outputs between different data entries (should mostly fail)."""
        if len(test_data) >= 2:
            evaluator1 = ExebenchEvaluator(test_data[0])
            
            # Compare outputs from different data entries
            outputs1 = test_data[0]["reference_output"]["synthetic"]
            outputs2 = test_data[1]["reference_output"]["synthetic"]
            
            success, percentage, comparison_data = evaluator1._compare_outputs_io(outputs1, outputs2)
            
            # This will likely fail unless outputs are coincidentally identical
            # We're mainly testing that the comparison works across different data
            assert isinstance(success, bool), "Should return boolean success"
            assert isinstance(percentage, float), "Should return float percentage"
            assert "correct" in comparison_data, "Should have correct count"
            assert "incorrect" in comparison_data, "Should have incorrect count"
            assert "total" in comparison_data, "Should have total count"

    def test_real_world_data_structure_validation(self, test_data):
        """Test that the loaded test data has the expected structure."""
        for i, data_dict in enumerate(test_data):
            # Check required keys
            assert "reference_output" in data_dict, f"Data {i}: Missing reference_output"
            assert "func_def" in data_dict, f"Data {i}: Missing func_def"
            assert "fname" in data_dict, f"Data {i}: Missing function name"
            
            # Check synthetic data structure
            reference_output = data_dict["reference_output"]
            assert "synthetic" in reference_output, f"Data {i}: Missing synthetic output"
            
            synthetic_outputs = reference_output["synthetic"]
            assert isinstance(synthetic_outputs, dict), f"Data {i}: Synthetic outputs should be dict"
            assert len(synthetic_outputs) > 0, f"Data {i}: Should have at least one test case"
            
            # Check that test case keys are strings representing numbers
            for key in synthetic_outputs.keys():
                assert key.isdigit(), f"Data {i}: Test case key '{key}' should be numeric string"

    def test_different_test_case_values_within_data(self, test_data):
        """Test that different test cases within the same data can have different values."""
        for i, data_dict in enumerate(test_data):
            synthetic_outputs = data_dict["reference_output"]["synthetic"]
            
            if len(synthetic_outputs) >= 2:
                # Get first two test cases
                keys = sorted(synthetic_outputs.keys(), key=int)
                first_output = synthetic_outputs[keys[0]]
                second_output = synthetic_outputs[keys[1]]
                
                # They might be the same or different - both are valid
                # But let's test the comparison works
                evaluator = ExebenchEvaluator(data_dict)
                are_same = evaluator._compare_single_output(first_output, second_output)
                
                if first_output == second_output:
                    assert are_same is True, f"Data {i}: Identical outputs should compare as True"
                else:
                    assert are_same is False, f"Data {i}: Different outputs should compare as False"

    def test_compare_outputs_both_data_types(self, test_data):
        """Test compare_outputs method with both synthetic and real data types."""
        # Use first test data entry
        data_dict = copy.deepcopy(test_data[0])
        evaluator = ExebenchEvaluator(data_dict)
        
        # Test with identical outputs
        reference_output = data_dict["reference_output"]
        
        success, percentage, comparison_data = evaluator.compare_outputs(
            reference_output, reference_output, data_type="synthetic"
        )
        
        assert success is True, "Identical outputs should succeed"
        assert percentage == 100.0, "Percentage should be 100%"
        assert comparison_data["correct"] > 0, "Should have correct comparisons"
        assert comparison_data["incorrect"] == 0, "Should have no incorrect comparisons"

    @pytest.mark.parametrize("max_workers", MAX_WORKERS_VALUES)
    @pytest.mark.parametrize("data_index", TEST_DATA_INDICES)
    def test_evaluate_method_with_multiprocessing(self, test_data, data_index, max_workers):
        """Test the evaluate method with different max_workers values."""
        data_dict = copy.deepcopy(test_data[data_index])
        evaluator = ExebenchEvaluator(data_dict)
        
        # Test evaluation using the reference function (should be perfect match)
        eval_result = evaluator.evaluate(
            decompiled_func=data_dict["func_def"],
            reference_output=data_dict["reference_output"],
            data_type="synthetic",
            max_workers=max_workers
        )
        
        assert eval_result["io_correct"] is True, f"Reference function should be IO correct (max_workers={max_workers})"
        assert eval_result["io_percentage"] == 100.0, f"Reference function should be 100% correct (max_workers={max_workers})"
        assert "c_dist" in eval_result, f"Should include C code distance (max_workers={max_workers})"
        assert "asm_dist" in eval_result, f"Should include assembly distance (max_workers={max_workers})"
        assert eval_result["c_dist"] == 0.0, f"C distance should be 0 for identical code (max_workers={max_workers})"
        
        print(f"\nData {data_index} eval result (max_workers={max_workers}): {eval_result}")

    @pytest.mark.parametrize("max_workers", MAX_WORKERS_VALUES)
    def test_get_reference_outputs_multiprocessing(self, test_data, max_workers):
        """Test get_reference_outputs with different max_workers values."""
        data_dict = copy.deepcopy(test_data[0])
        evaluator = ExebenchEvaluator(data_dict)
        
        # Get reference outputs
        reference_output = evaluator.get_reference_outputs(
            data_type="synthetic",
            max_workers=max_workers
        )
        
        # Should have synthetic outputs
        assert "synthetic" in reference_output, f"Should have synthetic outputs (max_workers={max_workers})"
        assert len(reference_output["synthetic"]) > 0, f"Should have test cases (max_workers={max_workers})"
        assert reference_output["compilation_failed"] is False, f"Reference compilation should succeed (max_workers={max_workers})"

    @pytest.mark.parametrize("max_workers", MAX_WORKERS_VALUES)
    def test_get_decompiled_outputs_multiprocessing(self, test_data, max_workers):
        """Test get_decompiled_outputs with different max_workers values."""
        data_dict = copy.deepcopy(test_data[0])
        evaluator = ExebenchEvaluator(data_dict)
        
        # Use reference function as decompiled function
        decompiled_output = evaluator.get_decompiled_outputs(
            decompiled_func=data_dict["func_def"],
            data_type="synthetic",
            max_workers=max_workers
        )
        
        # Should have synthetic outputs
        assert "synthetic" in decompiled_output, f"Should have synthetic outputs (max_workers={max_workers})"
        assert len(decompiled_output["synthetic"]) > 0, f"Should have test cases (max_workers={max_workers})"
        assert decompiled_output["compilation_failed"] is False, f"Decompiled compilation should succeed (max_workers={max_workers})"

    def test_multiprocessing_consistency(self, test_data):
        """Test that multiprocessing produces consistent results with sequential execution."""
        data_dict = copy.deepcopy(test_data[0])
        evaluator = ExebenchEvaluator(data_dict)
        
        # Get sequential results
        sequential_result = evaluator.get_reference_outputs(
            data_type="synthetic",
            max_workers=None
        )
        
        # Get parallel results
        parallel_result = evaluator.get_reference_outputs(
            data_type="synthetic",
            max_workers=2
        )
        
        # Results should be identical (ignoring timing metadata)
        if "synthetic" in sequential_result and "synthetic" in parallel_result:
            assert sequential_result["synthetic"] == parallel_result["synthetic"], \
                "Sequential and parallel results should be identical"
        
        assert sequential_result["compilation_failed"] == parallel_result["compilation_failed"], \
            "Compilation status should be identical"
        assert sequential_result["run_failed"] == parallel_result["run_failed"], \
            "Run status should be identical"

    def test_compare_outputs_modified_data(self, test_data):
        """Test compare_outputs method with modified output data."""
        # Use first test data entry
        data_dict = copy.deepcopy(test_data[0])
        evaluator = ExebenchEvaluator(data_dict)
        
        reference_output = data_dict["reference_output"]
        modified_output = copy.deepcopy(reference_output)
        
        # Modify one output to be different
        modified_output["synthetic"]["0"] = {"this_is": "a_modified_output"}
        
        success, percentage, comparison_data = evaluator.compare_outputs(
            reference_output, modified_output, data_type="synthetic"
        )
        
        assert success is False, "Modified outputs should not succeed"
        assert percentage < 100.0, "Percentage should be less than 100%"
        assert comparison_data["incorrect"] > 0, "Should have incorrect comparisons"

    @pytest.mark.parametrize("test_index", TEST_DATA_INDICES)
    def test_multiple_examples_self_consistency(self, test_data, test_index):
        """Test self-consistency across multiple test examples."""
        data_dict = copy.deepcopy(test_data[test_index])
        evaluator = ExebenchEvaluator(data_dict)
        
        # Test that comparing reference output with itself is always successful
        reference_output = data_dict["reference_output"]
        
        if "synthetic" in reference_output:
            success, percentage, _ = evaluator._compare_outputs_io(
                reference_output["synthetic"], reference_output["synthetic"]
            )
            assert success is True, f"Test index {test_index}: Self-comparison should succeed"
            assert percentage == 100.0, f"Test index {test_index}: Self-comparison should be 100%"

    def test_compare_outputs_mismatched_keys(self, sample_evaluator):
        """Test _compare_outputs_io with mismatched number of outputs."""
        outputs1 = {
            "0": {"H": 103, "IX": 99, "MEMPTR": 107, "temp_byte": 8, "temp_byte_s": 8},
            "1": {"H": 38, "IX": 92, "MEMPTR": 100, "temp_byte": 8, "temp_byte_s": 8},
        }
        outputs2 = {
            "0": {"H": 103, "IX": 99, "MEMPTR": 107, "temp_byte": 8, "temp_byte_s": 8},
            # Missing "1" key
        }
        
        success, percentage, comparison_data = sample_evaluator._compare_outputs_io(outputs1, outputs2)
        
        assert success is False, "Mismatched outputs should not succeed"
        assert percentage == 0.0, "Percentage should be 0% for mismatched outputs"
        assert "error" in comparison_data, "Should contain error information"
        assert comparison_data["error"] == "Mismatched number of outputs", "Should have correct error message"

    def test_compare_outputs_invalid_subset_keys(self, sample_evaluator):
        """Test _compare_outputs_io with invalid subset_keys."""
        outputs1 = {
            "0": {"H": 103, "IX": 99, "MEMPTR": 107, "temp_byte": 8, "temp_byte_s": 8},
            "1": {"H": 38, "IX": 92, "MEMPTR": 100, "temp_byte": 8, "temp_byte_s": 8},
        }
        outputs2 = {
            "0": {"H": 103, "IX": 99, "MEMPTR": 107, "temp_byte": 8, "temp_byte_s": 8},
            "1": {"H": 38, "IX": 92, "MEMPTR": 100, "temp_byte": 8, "temp_byte_s": 8},
        }
        
        # Test with subset keys that don't exist
        subset_keys = ["0", "nonexistent_key"]
        
        with pytest.raises(ValueError, match="Subset keys .* not found"):
            sample_evaluator._compare_outputs_io(outputs1, outputs2, subset_keys=subset_keys)

    def test_compare_outputs_edge_cases(self, sample_evaluator):
        """Test edge cases for compare_outputs_io."""
        # Test with empty dictionaries
        empty_outputs1 = {}
        empty_outputs2 = {}
        
        success, percentage, comparison_data = sample_evaluator._compare_outputs_io(
            empty_outputs1, empty_outputs2
        )
        
        # Empty comparisons should technically be 100% successful (vacuous truth)
        assert success is True, "Empty outputs should be considered successful"
        assert percentage == 100.0, "Empty outputs should have 100% success rate"
        assert comparison_data["total"] == 0, "Should have 0 total comparisons"

    def test_function_names_and_metadata(self, test_data):
        """Test that we can access function names and other metadata from test data."""
        for i, data_dict in enumerate(test_data):
            fname = data_dict.get("fname")
            assert fname is not None, f"Data {i}: Should have function name"
            assert isinstance(fname, str), f"Data {i}: Function name should be string"
            assert len(fname) > 0, f"Data {i}: Function name should not be empty"
            
            # Test that we can create evaluator and access function name
            evaluator = ExebenchEvaluator(data_dict)
            assert evaluator.func_name == fname, f"Data {i}: Evaluator should have correct function name"

    def test_compile_decompiled_compilation_failure(self, test_data):
        """Test that compile_decompiled properly reports compilation failure for invalid code."""
        data_dict = copy.deepcopy(test_data[0])
        evaluator = ExebenchEvaluator(data_dict)
        # Intentionally break the function definition
        broken_func_def = "int this_is_not_valid_C_code("
        with pytest.raises(RuntimeError) as excinfo:
            evaluator.compile_decompiled(
                broken_func_def,
                data_type='synthetic',
                dummy_func_idx=0
            )
        # Optionally check the error message
        assert "compilation failed" in str(excinfo.value).lower() or "error" in str(excinfo.value).lower()

    def test_evaluate_compilation_failure(self, test_data):
        """Test that .evaluate reports compilation failure in the result dict."""
        data_dict = copy.deepcopy(test_data[0])
        evaluator = ExebenchEvaluator(data_dict)
        broken_func_def = "int this_is_not_valid_C_code("
        # This should not raise, but should return a result with compilation_failed True
        result = evaluator.evaluate(
            decompiled_func=broken_func_def,
            reference_output=data_dict["reference_output"],
            data_type="synthetic"
        )
        assert result["compilation_failed"] is True
        assert result["io_correct"] is False
        assert result["io_percentage"] < 100.0

    def test_compare_outputs_compilation_failed(self, test_data):
        """Test compare_outputs with a simulated compilation failure in decompiled output."""
        data_dict = copy.deepcopy(test_data[0])
        evaluator = ExebenchEvaluator(data_dict)
        reference_output = data_dict["reference_output"]
        # Simulate a failed decompiled output
        decompiled_output = {
            "synthetic": {},
            "compilation_failed": True,
            "run_failed": False,
            "compilation_time": 0,
            "run_time": 0,
        }
        success, percentage, details = evaluator.compare_outputs(
            reference_output, decompiled_output, data_type="synthetic"
        )
        assert not success
        assert details["compilation_failed"] is True
        assert percentage < 100.0 

    @pytest.mark.parametrize("data_index", TEST_DATA_INDICES)
    def test_exec_use_ref_func_name_corrupted_function_name(self, test_data, data_index):
        """Test that exec_use_ref_func_name=True fixes corrupted function names during evaluation.
        
        This test:
        1. Takes a row and corrupts the function name using replace_function_name
        2. Verifies that without exec_use_ref_func_name, evaluation fails (compilation/link failure)
        3. Verifies that with exec_use_ref_func_name=True, evaluation succeeds because it 
           replaces the corrupted function name back to the reference name
        """
        data_dict = copy.deepcopy(test_data[data_index])
        evaluator = ExebenchEvaluator(data_dict)
        
        # Get the original function definition and function name
        original_func_def = data_dict["func_def"]
        original_func_name = data_dict["fname"]
        
        # Corrupt the function name to something that won't link
        corrupted_name = "corrupted_test_func_name_xyz"
        corrupted_func_def, old_name = replace_function_name(
            original_func_def.encode('utf-8'), 
            corrupted_name
        )
        
        # Verbose printing of original and corrupted functions
        print(f"\n{'='*80}")
        print(f"Data {data_index}: Testing exec_use_ref_func_name with corrupted function name")
        print(f"{'='*80}")
        print(f"\nOriginal function name: {original_func_name}")
        print(f"Corrupted function name: {corrupted_name}")
        print(f"\n--- Original Function Definition ---")
        print(original_func_def)
        print(f"\n--- Corrupted Function Definition ---")
        print(corrupted_func_def)
        print(f"{'='*80}\n")
        
        # Verify the replacement worked
        assert old_name == original_func_name, f"Expected old name '{original_func_name}', got '{old_name}'"
        assert corrupted_name in corrupted_func_def, "Corrupted function name should be in the corrupted function def"
        assert original_func_name not in corrupted_func_def, "Original function name should NOT be in the corrupted function def"
        
        # Get reference output once
        reference_output = data_dict["reference_output"]
        
        # Test 1: Without exec_use_ref_func_name, the corrupted function should fail
        # (it won't link because the harness expects the original function name)
        print("Test 1: Evaluating WITHOUT exec_use_ref_func_name (should fail)...")
        result_without_fix = evaluator.evaluate(
            decompiled_func=corrupted_func_def,
            reference_output=reference_output,
            data_type="synthetic",
            exec_use_ref_func_name=False  # Don't fix the function name
        )
        
        print(f"  Result: compilation_failed={result_without_fix['compilation_failed']}, io_correct={result_without_fix['io_correct']}")
        if result_without_fix.get('compilation_errors'):
            print(f"  Compilation errors: {result_without_fix['compilation_errors'][:500]}...")
        
        # The evaluation should fail due to linking issues (the function name doesn't match)
        assert result_without_fix["io_correct"] is False, \
            "Corrupted function name without exec_use_ref_func_name should fail compilation/linking or IO correctness"
        
        # Test 2: With exec_use_ref_func_name=True, the corrupted function should be fixed and succeed
        print("\nTest 2: Evaluating WITH exec_use_ref_func_name=True (should succeed)...")
        result_with_fix = evaluator.evaluate(
            decompiled_func=corrupted_func_def,
            reference_output=reference_output,
            data_type="synthetic",
            exec_use_ref_func_name=True  # Fix the function name to reference name
        )
        
        print(f"  Result: compilation_failed={result_with_fix['compilation_failed']}, io_correct={result_with_fix['io_correct']}, io_percentage={result_with_fix['io_percentage']}%")
        
        # With the fix, it should succeed
        assert result_with_fix["compilation_failed"] is False, \
            f"With exec_use_ref_func_name=True, compilation should succeed. Got errors: {result_with_fix.get('compilation_errors')}"
        assert result_with_fix["io_correct"] is True, \
            f"With exec_use_ref_func_name=True, IO should be correct. Got {result_with_fix['io_percentage']}%"
        assert result_with_fix["io_percentage"] == 100.0, \
            f"With exec_use_ref_func_name=True, IO percentage should be 100%, got {result_with_fix['io_percentage']}%"
        
        print(f"\n{'='*80}")
        print(f"Data {data_index}: TEST PASSED")
        print(f"  Without fix - compilation_failed: {result_without_fix['compilation_failed']}, io_correct: {result_without_fix['io_correct']}")
        print(f"  With fix - compilation_failed: {result_with_fix['compilation_failed']}, io_correct: {result_with_fix['io_correct']}")
        print(f"{'='*80}\n")