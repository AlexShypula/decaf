"""
Test module for ExebenchEvaluator multiprocessing functionality.

This module tests that multiprocessing execution produces identical results
to sequential execution across all key methods.
"""

import pytest
import copy
import json
import multiprocessing
from src.utils.exebench import ExebenchEvaluator

# Global macro for test indices - using fewer for multiprocessing tests to avoid timeouts
TEST_DATA_INDICES = [2]  # Can be expanded: [0, 1, 2] but keep small for CI

class TestExebenchEvaluatorMultiprocessing:
    """Test multiprocessing functionality of ExebenchEvaluator."""

    @pytest.fixture
    def test_data(self):
        """Load test data from the pre-generated JSONL file."""
        test_data = []
        with open("tests/data/synth_testing_examples.jsonl", "r") as f:
            for line in f:
                data = json.loads(line.strip())
                data["reference_output"]["compilation_failed"] = False
                data["reference_output"]["run_failed"] = False
                test_data.append(data)
        return test_data

    @pytest.fixture
    def sample_evaluator(self, test_data):
        """Create a sample evaluator with the first test data entry."""
        return ExebenchEvaluator(test_data[0])

    @pytest.fixture
    def max_workers_values(self):
        """Different max_workers values to test."""
        cpu_count = multiprocessing.cpu_count()
        return [
            None,  # Sequential (default)
            1,     # Explicitly sequential
            2,     # Small parallel
            min(4, cpu_count),  # Medium parallel
            -1,    # All cores
        ]

    @pytest.mark.parametrize("data_index", TEST_DATA_INDICES)
    def test_get_reference_outputs_consistency_across_workers(self, test_data, data_index, max_workers_values):
        """Test that get_reference_outputs produces identical results regardless of max_workers."""
        data_dict = copy.deepcopy(test_data[data_index])
        evaluator = ExebenchEvaluator(data_dict)
        
        # Get baseline result (sequential)
        baseline_result = evaluator.get_reference_outputs(
            data_type="synthetic", 
            max_workers=None,
            verbose=0
        )
        
        # Test each max_workers value
        for max_workers in max_workers_values:
            if max_workers is None:
                continue  # Skip baseline
                
            result = evaluator.get_reference_outputs(
                data_type="synthetic",
                max_workers=max_workers,
                verbose=0
            )
            
            # Compare structural elements
            assert result.keys() == baseline_result.keys(), f"Keys differ for max_workers={max_workers}"
            
            # Compare synthetic outputs
            if "synthetic" in result and "synthetic" in baseline_result:
                assert result["synthetic"].keys() == baseline_result["synthetic"].keys(), \
                    f"Synthetic keys differ for max_workers={max_workers}"
                    
                # Compare each test case output
                for key in result["synthetic"]:
                    assert result["synthetic"][key] == baseline_result["synthetic"][key], \
                        f"Synthetic output differs for key {key} with max_workers={max_workers}"
            
            # Compare metadata (should be similar, allowing for small timing differences)
            assert result["compilation_failed"] == baseline_result["compilation_failed"], \
                f"compilation_failed differs for max_workers={max_workers}"
            assert result["run_failed"] == baseline_result["run_failed"], \
                f"run_failed differs for max_workers={max_workers}"
            
            # Timing may differ slightly, but should be in reasonable range
            assert result["total_test_cases"] == baseline_result["total_test_cases"], \
                f"total_test_cases differs for max_workers={max_workers}"

    @pytest.mark.parametrize("data_index", TEST_DATA_INDICES)
    def test_get_decompiled_outputs_consistency_across_workers(self, test_data, data_index, max_workers_values):
        """Test that get_decompiled_outputs produces identical results regardless of max_workers."""
        data_dict = copy.deepcopy(test_data[data_index])
        evaluator = ExebenchEvaluator(data_dict)
        
        # Use the reference function as "decompiled" function for testing
        decompiled_func = data_dict["func_def"]
        
        # Get baseline result (sequential)
        baseline_result = evaluator.get_decompiled_outputs(
            decompiled_func=decompiled_func,
            data_type="synthetic", 
            max_workers=None,
            verbose=0
        )
        
        # Test each max_workers value
        for max_workers in max_workers_values:
            if max_workers is None:
                continue  # Skip baseline
                
            result = evaluator.get_decompiled_outputs(
                decompiled_func=decompiled_func,
                data_type="synthetic",
                max_workers=max_workers,
                verbose=0
            )
            
            # Compare structural elements
            assert result.keys() == baseline_result.keys(), f"Keys differ for max_workers={max_workers}"
            
            # Compare synthetic outputs
            if "synthetic" in result and "synthetic" in baseline_result:
                assert result["synthetic"].keys() == baseline_result["synthetic"].keys(), \
                    f"Synthetic keys differ for max_workers={max_workers}"
                    
                # Compare each test case output
                for key in result["synthetic"]:
                    assert result["synthetic"][key] == baseline_result["synthetic"][key], \
                        f"Synthetic output differs for key {key} with max_workers={max_workers}"
            
            # Compare metadata
            assert result["compilation_failed"] == baseline_result["compilation_failed"], \
                f"compilation_failed differs for max_workers={max_workers}"
            assert result["run_failed"] == baseline_result["run_failed"], \
                f"run_failed differs for max_workers={max_workers}"

    @pytest.mark.parametrize("data_index", TEST_DATA_INDICES)
    def test_evaluate_consistency_across_workers(self, test_data, data_index, max_workers_values):
        """Test that evaluate produces identical results regardless of max_workers."""
        data_dict = copy.deepcopy(test_data[data_index])
        evaluator = ExebenchEvaluator(data_dict)
        
        # Use the reference function as "decompiled" function for testing
        decompiled_func = data_dict["func_def"]
        
        # Get baseline result (sequential)
        baseline_result = evaluator.evaluate(
            decompiled_func=decompiled_func,
            data_type="synthetic",
            max_workers=None,
            verbose=0
        )
        
        # Test each max_workers value
        for max_workers in max_workers_values:
            if max_workers is None:
                continue  # Skip baseline
                
            result = evaluator.evaluate(
                decompiled_func=decompiled_func,
                data_type="synthetic",
                max_workers=max_workers,
                verbose=0
            )
            
            # Compare key evaluation metrics
            assert result["io_correct"] == baseline_result["io_correct"], \
                f"io_correct differs for max_workers={max_workers}"
            assert result["io_percentage"] == baseline_result["io_percentage"], \
                f"io_percentage differs for max_workers={max_workers}"
            assert result["compilation_failed"] == baseline_result["compilation_failed"], \
                f"compilation_failed differs for max_workers={max_workers}"
            assert result["run_failed"] == baseline_result["run_failed"], \
                f"run_failed differs for max_workers={max_workers}"
            assert result["c_dist"] == baseline_result["c_dist"], \
                f"c_dist differs for max_workers={max_workers}"
            
            # Compare io_comparison_data structure
            assert result["io_comparison_data"].keys() == baseline_result["io_comparison_data"].keys(), \
                f"io_comparison_data keys differ for max_workers={max_workers}"
            
            for key in ["correct", "incorrect", "total", "percentage"]:
                if key in result["io_comparison_data"] and key in baseline_result["io_comparison_data"]:
                    assert result["io_comparison_data"][key] == baseline_result["io_comparison_data"][key], \
                        f"io_comparison_data[{key}] differs for max_workers={max_workers}"

    def test_specific_test_case_indices_consistency(self, test_data, max_workers_values):
        """Test that specific test case indices work correctly with multiprocessing."""
        data_dict = copy.deepcopy(test_data[0])
        evaluator = ExebenchEvaluator(data_dict)
        
        # Test with specific indices
        test_indices = [0, 1] if len(data_dict["reference_output"]["synthetic"]) > 1 else [0]
        
        # Get baseline result
        baseline_result = evaluator.get_reference_outputs(
            data_type="synthetic",
            test_case_idx=test_indices,
            max_workers=None
        )
        
        # Test with parallel execution
        for max_workers in [2, 4]:
            if max_workers > multiprocessing.cpu_count():
                continue
                
            result = evaluator.get_reference_outputs(
                data_type="synthetic",
                test_case_idx=test_indices,
                max_workers=max_workers
            )
            
            # Should have same keys as baseline
            if "synthetic" in baseline_result:
                assert "synthetic" in result
                for idx in test_indices:
                    idx_str = str(idx)
                    if idx_str in baseline_result["synthetic"]:
                        assert idx_str in result["synthetic"]
                        assert result["synthetic"][idx_str] == baseline_result["synthetic"][idx_str]

    def test_single_test_case_multiprocessing(self, test_data, max_workers_values):
        """Test that single test case execution works with multiprocessing."""
        data_dict = copy.deepcopy(test_data[0])
        evaluator = ExebenchEvaluator(data_dict)
        
        # Test single test case
        baseline_result = evaluator.get_reference_outputs(
            data_type="synthetic",
            test_case_idx=0,
            max_workers=None
        )
        
        # Test with parallel execution (should fall back to sequential for single test case)
        for max_workers in [2, 4]:
            if max_workers > multiprocessing.cpu_count():
                continue
                
            result = evaluator.get_reference_outputs(
                data_type="synthetic",
                test_case_idx=0,
                max_workers=max_workers
            )
            
            # Results should be identical
            if "synthetic" in baseline_result:
                assert "synthetic" in result
                assert result["synthetic"]["0"] == baseline_result["synthetic"]["0"]

    def test_error_handling_with_multiprocessing(self, test_data):
        """Test that errors are properly handled with multiprocessing."""
        data_dict = copy.deepcopy(test_data[0])
        evaluator = ExebenchEvaluator(data_dict)
        
        # Test with broken function definition
        broken_func_def = "int this_is_not_valid_C_code("
        
        # Test sequential
        sequential_result = evaluator.get_decompiled_outputs(
            decompiled_func=broken_func_def,
            data_type="synthetic",
            max_workers=None,
            check=False  # Don't raise errors
        )
        
        # Test parallel
        parallel_result = evaluator.get_decompiled_outputs(
            decompiled_func=broken_func_def,
            data_type="synthetic",
            max_workers=2,
            check=False  # Don't raise errors
        )
        
        # Both should fail in the same way
        assert sequential_result["compilation_failed"] == parallel_result["compilation_failed"]
        assert sequential_result["run_failed"] == parallel_result["run_failed"]

    def test_cache_behavior_with_multiprocessing(self, test_data):
        """Test that caching works correctly with multiprocessing."""
        data_dict = copy.deepcopy(test_data[0])
        evaluator = ExebenchEvaluator(data_dict)
        
        # First run (should populate cache)
        first_result = evaluator.get_reference_outputs(
            data_type="synthetic",
            max_workers=2
        )
        
        # Second run (should use cache)
        second_result = evaluator.get_reference_outputs(
            data_type="synthetic",
            max_workers=2
        )
        
        # Results should be identical
        if "synthetic" in first_result and "synthetic" in second_result:
            assert first_result["synthetic"] == second_result["synthetic"]

    def test_verbose_parameter_multiprocessing(self, test_data):
        """Test that verbose parameter works with multiprocessing."""
        data_dict = copy.deepcopy(test_data[0])
        evaluator = ExebenchEvaluator(data_dict)
        
        # Test different verbose levels (should not crash)
        for verbose in [0, 1]:  # Skip verbose=2 to avoid excessive output in tests
            result = evaluator.get_reference_outputs(
                data_type="synthetic",
                max_workers=2,
                verbose=verbose
            )
            
            # Should return valid results
            assert "synthetic" in result or "compilation_failed" in result

    def test_compare_outputs_with_multiprocessing_results(self, test_data):
        """Test that compare_outputs works correctly with multiprocessing results."""
        data_dict = copy.deepcopy(test_data[0])
        evaluator = ExebenchEvaluator(data_dict)
        
        # Get reference outputs using multiprocessing
        reference_output = evaluator.get_reference_outputs(
            data_type="synthetic",
            max_workers=2
        )
        
        # Get decompiled outputs using multiprocessing (using reference function)
        decompiled_output = evaluator.get_decompiled_outputs(
            decompiled_func=data_dict["func_def"],
            data_type="synthetic",
            max_workers=2
        )
        
        # Compare outputs
        success, percentage, comparison_data = evaluator.compare_outputs(
            reference_output, decompiled_output, data_type="synthetic"
        )
        
        # Should succeed since we're using the same function
        assert success is True
        assert percentage == 100.0
        assert comparison_data["correct"] > 0
        assert comparison_data["incorrect"] == 0

    @pytest.mark.parametrize("data_index", TEST_DATA_INDICES)
    def test_all_test_cases_multiprocessing(self, test_data, data_index):
        """Test running all test cases with multiprocessing."""
        data_dict = copy.deepcopy(test_data[data_index])
        evaluator = ExebenchEvaluator(data_dict)
        
        # Run all test cases (test_case_idx=None) with multiprocessing
        result = evaluator.get_reference_outputs(
            data_type="synthetic",
            test_case_idx=None,  # All test cases
            max_workers=2
        )
        
        # Should have results
        assert "synthetic" in result
        assert len(result["synthetic"]) > 0
        
        # All test cases should be represented
        synthetic_data = data_dict["reference_output"]["synthetic"]
        for key in synthetic_data.keys():
            assert key in result["synthetic"], f"Missing test case {key} in multiprocessing result"

    def test_resource_cleanup_multiprocessing(self, test_data):
        """Test that resources are properly cleaned up after multiprocessing."""
        data_dict = copy.deepcopy(test_data[0])
        evaluator = ExebenchEvaluator(data_dict)
        
        # Run with multiprocessing
        result = evaluator.get_reference_outputs(
            data_type="synthetic",
            max_workers=2
        )
        
        # Should complete without hanging or resource leaks
        assert "synthetic" in result or "compilation_failed" in result
        
        # Cleanup should work
        evaluator.clear_cache()

    def test_max_workers_edge_cases(self, test_data):
        """Test edge cases for max_workers parameter."""
        data_dict = copy.deepcopy(test_data[0])
        evaluator = ExebenchEvaluator(data_dict)
        
        # Test max_workers = 0 (should fall back to sequential)
        result_0 = evaluator.get_reference_outputs(
            data_type="synthetic",
            max_workers=0
        )
        
        # Test max_workers = -1 (all cores)
        result_neg1 = evaluator.get_reference_outputs(
            data_type="synthetic",
            max_workers=-1
        )
        
        # Both should work and produce valid results
        assert "synthetic" in result_0 or "compilation_failed" in result_0
        assert "synthetic" in result_neg1 or "compilation_failed" in result_neg1

    def test_timing_metadata_multiprocessing(self, test_data):
        """Test that timing metadata is properly aggregated in multiprocessing."""
        data_dict = copy.deepcopy(test_data[0])
        evaluator = ExebenchEvaluator(data_dict)
        
        result = evaluator.get_reference_outputs(
            data_type="synthetic",
            max_workers=2
        )
        
        # Should have timing information
        assert "compilation_time" in result
        assert "run_time" in result
        assert isinstance(result["compilation_time"], (int, float))
        assert isinstance(result["run_time"], (int, float))
        assert result["compilation_time"] >= 0
        assert result["run_time"] >= 0
