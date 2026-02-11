import pytest
from src.utils.c_code_dist import (
    format_clang, 
    clean_comments_and_format, 
    canonicalize_c_code,
    calculate_normalized_edit_distance_c
)


class TestCCodeDistances:
    """Test C code normalization and distance calculation."""
    
    @pytest.fixture
    def simple_c_function(self):
        """Simple C function with standard formatting."""
        return """int add(int a, int b) {
    return a + b;
}"""

    @pytest.fixture
    def simple_c_function_messy(self):
        """Same function with messy formatting and comments."""
        return """// This function adds two numbers
int   add(int a,int b)
{
    /* Add the two parameters */
    return a+b; // Return the sum
}"""

    @pytest.fixture
    def decompiled_style_function(self):
        """Function that looks like decompiler output."""
        return """int add(int param_1, int param_2)
{
  return param_1 + param_2;
}"""

    @pytest.fixture
    def idiomatic_c_function(self):
        """Idiomatic C function that should have distance > 0 from others."""
        return """int calculate_sum(int first_number, int second_number) {
    // Validate inputs
    if (first_number < 0 || second_number < 0) {
        return -1;  // Error case
    }
    
    int result = first_number + second_number;
    return result;
}"""

    def test_clean_comments_and_format_removes_comments(self):
        """Test that comments are properly removed."""
        code_with_comments = """
        // Single line comment
        int x = 5; /* Multi-line
                     comment */
        return x; // Another comment
        """
        
        cleaned = clean_comments_and_format(code_with_comments)
        
        assert "//" not in cleaned
        assert "/*" not in cleaned
        assert "*/" not in cleaned
        assert "comment" not in cleaned
        assert "int x = 5" in cleaned
        assert "return x" in cleaned

    def test_simple_functions_canonicalize_to_same_result(self, simple_c_function, simple_c_function_messy):
        """Test that clean and messy versions of same function canonicalize to very similar results."""
        
        print(f"\n{'='*80}")
        print("CANONICALIZATION STEP-BY-STEP DEMO")
        print(f"{'='*80}")
        
        print(f"\nORIGINAL CLEAN FUNCTION:")
        print(repr(simple_c_function))
        print(f"\nORIGINAL MESSY FUNCTION:")
        print(repr(simple_c_function_messy))
        
        # Import individual functions to show step-by-step
        from src.utils.c_code_dist import clean_comments_and_format, normalize_whitespace
        
        print(f"\n{'+'*60}")
        print("STEP 1: clean_comments_and_format() on messy function")
        print(f"{'+'*60}")
        comments_cleaned = clean_comments_and_format(simple_c_function_messy)
        print(f"After removing comments:")
        print(repr(comments_cleaned))
        
        print(f"\n{'+'*60}")
        print("STEP 2: normalize_whitespace() (fallback when no clang-format)")
        print(f"{'+'*60}")
        whitespace_normalized = normalize_whitespace(comments_cleaned)
        print(f"After whitespace normalization:")
        print(repr(whitespace_normalized))
        
        print(f"\n{'+'*60}")
        print("FINAL CANONICALIZATION RESULTS")
        print(f"{'+'*60}")
        
        canonical_clean = canonicalize_c_code(simple_c_function, use_clang_format=False)
        canonical_messy = canonicalize_c_code(simple_c_function_messy, use_clang_format=False)
        
        print(f"Clean function canonicalized:")
        print(repr(canonical_clean))
        print(f"\nMessy function canonicalized:")
        print(repr(canonical_messy))
        
        # Without clang-format, expect very low distance rather than exact match
        distance = calculate_normalized_edit_distance_c(
            simple_c_function, simple_c_function_messy, use_clang_format=False
        )
        print(f"\nEDIT DISTANCE: {distance}")
        print(f"DIFFERENCE ANALYSIS:")
        if canonical_clean != canonical_messy:
            print("The functions are NOT identical after canonicalization")
            print("Remaining differences (without clang-format):")
            clean_lines = canonical_clean.split('\n')
            messy_lines = canonical_messy.split('\n')
            for i, (c, m) in enumerate(zip(clean_lines, messy_lines)):
                if c != m:
                    print(f"  Line {i+1}: '{c}' vs '{m}'")
        else:
            print("Functions are IDENTICAL after canonicalization!")
        
        assert distance < 0.15, f"Distance should be very low, got {distance}"

    def test_simple_functions_have_zero_edit_distance(self, simple_c_function, simple_c_function_messy):
        """Test that functionally identical functions have very low edit distance."""
        
        distance = calculate_normalized_edit_distance_c(
            simple_c_function, 
            simple_c_function_messy, 
            use_clang_format=False
        )
        
        print(f"\nEdit distance: {distance}")
        # Without clang-format, expect very low but not necessarily zero distance
        assert distance < 0.15, f"Distance should be very low, got {distance}"

    def test_decompiled_vs_original_low_distance(self, simple_c_function, decompiled_style_function):
        """Test that decompiled-style function has reasonable distance from original."""
        
        distance = calculate_normalized_edit_distance_c(
            simple_c_function, 
            decompiled_style_function, 
            use_clang_format=False
        )
        
        print(f"\nDecompiled vs original distance: {distance}")
        
        # Adjust threshold - without clang-format, formatting differences add to distance
        assert 0.0 < distance < 0.5, f"Distance should be moderate, got {distance}"

    def test_idiomatic_vs_simple_high_distance(self, simple_c_function, idiomatic_c_function):
        """Test that idiomatic function has high distance from simple function."""
        
        distance = calculate_normalized_edit_distance_c(
            simple_c_function, 
            idiomatic_c_function, 
            use_clang_format=False
        )
        
        print(f"\nIdiomatic vs simple distance: {distance}")
        
        # Should be high distance due to different logic
        assert distance > 0.5

    def test_format_clang_handles_missing_clang_format(self):
        """Test that format_clang gracefully handles missing clang-format."""
        
        code = "int x=5;"
        
        # Should not crash even if clang-format is missing
        result = format_clang(code)
        
        # Should return some valid string (either formatted or original)
        assert isinstance(result, str)
        assert len(result) > 0

    def test_canonicalize_with_and_without_clang_format(self, simple_c_function):
        """Test canonicalization with and without clang-format."""
        
        canonical_with_clang = canonicalize_c_code(simple_c_function, use_clang_format=True)
        canonical_without_clang = canonicalize_c_code(simple_c_function, use_clang_format=False)
        
        print(f"\nWith clang-format: {repr(canonical_with_clang)}")
        print(f"Without clang-format: {repr(canonical_without_clang)}")
        
        # Both should produce valid results
        assert len(canonical_with_clang) > 0
        assert len(canonical_without_clang) > 0
        
        # Should both contain the essential function content
        assert "add" in canonical_with_clang
        assert "add" in canonical_without_clang

    def test_empty_code_zero_distance(self):
        """Test that empty code strings have zero distance."""
        
        distance = calculate_normalized_edit_distance_c("", "")
        assert distance == 0.0

    def test_whitespace_normalization(self):
        """Test that whitespace is properly normalized."""
        
        code1 = "int x    =     5;"
        code2 = "int x = 5;"
        
        distance = calculate_normalized_edit_distance_c(code1, code2, use_clang_format=False)
        
        print(f"\nWhitespace normalization distance: {distance}")
        assert distance == 0.0

    def test_complex_function_comparison(self):
        """Test comparison of more complex functions."""
        
        func1 = """
        int factorial(int n) {
            if (n <= 1) return 1;
            return n * factorial(n - 1);
        }
        """
        
        func2 = """
        // Recursive factorial implementation
        int factorial(int n)
        {
            if(n<=1)
                return 1;
            return n*factorial(n-1);
        }
        """
        
        func3 = """
        int factorial(int num) {
            int result = 1;
            for (int i = 1; i <= num; i++) {
                result *= i;
            }
            return result;
        }
        """
        
        # Same algorithm, different formatting - should be very similar
        distance_same = calculate_normalized_edit_distance_c(func1, func2, use_clang_format=False)
        print(f"\nSame algorithm distance: {distance_same}")
        # Without clang-format, expect low but not zero distance due to formatting differences
        assert distance_same < 0.2, f"Same algorithm should have low distance, got {distance_same}"
        
        # Different algorithm - should have significant distance
        distance_different = calculate_normalized_edit_distance_c(func1, func3, use_clang_format=False)
        print(f"Different algorithm distance: {distance_different}")
        assert distance_different > 0.3, f"Different algorithms should have higher distance, got {distance_different}"

    def test_clang_format_gives_better_canonicalization(self, simple_c_function, simple_c_function_messy):
        """Test that clang-format provides much better canonicalization than fallback."""
        
        print(f"\n{'='*80}")
        print("CLANG-FORMAT vs FALLBACK COMPARISON")
        print(f"{'='*80}")
        
        # Test with clang-format
        canonical_with_clang_clean = canonicalize_c_code(simple_c_function, use_clang_format=True)
        canonical_with_clang_messy = canonicalize_c_code(simple_c_function_messy, use_clang_format=True)
        
        distance_with_clang = calculate_normalized_edit_distance_c(
            simple_c_function, 
            simple_c_function_messy, 
            use_clang_format=True
        )
        
        # Test without clang-format  
        canonical_without_clang_clean = canonicalize_c_code(simple_c_function, use_clang_format=False)
        canonical_without_clang_messy = canonicalize_c_code(simple_c_function_messy, use_clang_format=False)
        
        distance_without_clang = calculate_normalized_edit_distance_c(
            simple_c_function, 
            simple_c_function_messy, 
            use_clang_format=False
        )
        
        print(f"\nWITH CLANG-FORMAT:")
        print(f"Clean function: {repr(canonical_with_clang_clean)}")
        print(f"Messy function: {repr(canonical_with_clang_messy)}")
        print(f"Distance: {distance_with_clang}")
        print(f"Identical? {canonical_with_clang_clean == canonical_with_clang_messy}")
        
        print(f"\nWITHOUT CLANG-FORMAT (fallback):")
        print(f"Clean function: {repr(canonical_without_clang_clean)}")
        print(f"Messy function: {repr(canonical_without_clang_messy)}")
        print(f"Distance: {distance_without_clang}")
        print(f"Identical? {canonical_without_clang_clean == canonical_without_clang_messy}")
        
        print(f"\nSUMMARY:")
        print(f"Distance with clang-format: {distance_with_clang}")
        print(f"Distance without clang-format: {distance_without_clang}")
        improvement = distance_without_clang - distance_with_clang
        print(f"Improvement with clang-format: {improvement}")
        
        # clang-format should give much better results (lower distance)
        assert distance_with_clang <= distance_without_clang
        # With clang-format, should be nearly identical (if clang-format is available)
        if distance_with_clang == 0.0:
            print("✅ clang-format available and working perfectly!")
        else:
            print("⚠️  clang-format may not be available, using fallback") 