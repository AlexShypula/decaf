"""
Unit tests for the get_full_function_name and replace_function_name functions in byte_dist.py.

These tests verify correct extraction and replacement of function names from C source code.
"""
import pytest
from pathlib import Path
from src.utils.byte_dist import get_full_function_name, replace_function_name

# Test data directory
TEST_DATA_DIR = Path(__file__).parent.parent / "data" / "example_code"


class TestGetFullFunctionName:
    """Tests for get_full_function_name function."""

    # =========================================================================
    # Test existing example files extract correct function names
    # =========================================================================

    def test_byte_dist_ex_0_extracts_pt1FilterApply3(self):
        """Test that byte_dist_ex_0.c extracts function name 'pt1FilterApply3'."""
        file_path = TEST_DATA_DIR / "byte_dist_ex_0.c"
        with open(file_path, 'rb') as f:
            source_code = f.read()
        
        result = get_full_function_name(source_code)
        assert result == "pt1FilterApply3", (
            f"Expected 'pt1FilterApply3', got '{result}'"
        )

    def test_byte_dist_ex_2_extracts_hpgs_reader_set_fixed_page(self):
        """Test that byte_dist_ex_2.c extracts function name 'hpgs_reader_set_fixed_page'."""
        file_path = TEST_DATA_DIR / "byte_dist_ex_2.c"
        with open(file_path, 'rb') as f:
            source_code = f.read()
        
        result = get_full_function_name(source_code)
        assert result == "hpgs_reader_set_fixed_page", (
            f"Expected 'hpgs_reader_set_fixed_page', got '{result}'"
        )

    def test_byte_dist_ex_0_canon_extracts_DECOMPILED_FUNC(self):
        """Test that byte_dist_ex_0_canon.c extracts function name 'DECOMPILED_FUNC'."""
        file_path = TEST_DATA_DIR / "byte_dist_ex_0_canon.c"
        with open(file_path, 'rb') as f:
            source_code = f.read()
        
        result = get_full_function_name(source_code)
        assert result == "DECOMPILED_FUNC", (
            f"Expected 'DECOMPILED_FUNC', got '{result}'"
        )

    def test_byte_dist_ex_2_canon_extracts_DECOMPILED_FUNC(self):
        """Test that byte_dist_ex_2_canon.c extracts function name 'DECOMPILED_FUNC'."""
        file_path = TEST_DATA_DIR / "byte_dist_ex_2_canon.c"
        with open(file_path, 'rb') as f:
            source_code = f.read()
        
        result = get_full_function_name(source_code)
        assert result == "DECOMPILED_FUNC", (
            f"Expected 'DECOMPILED_FUNC', got '{result}'"
        )

    # =========================================================================
    # Test simple valid function definitions
    # =========================================================================

    def test_simple_function_definition(self):
        """Test extraction from a simple function definition."""
        source_code = b"""
int add(int a, int b) {
    return a + b;
}
"""
        result = get_full_function_name(source_code)
        assert result == "add", f"Expected 'add', got '{result}'"

    def test_void_function(self):
        """Test extraction from a void function."""
        source_code = b"""
void do_nothing(void) {
    return;
}
"""
        result = get_full_function_name(source_code)
        assert result == "do_nothing", f"Expected 'do_nothing', got '{result}'"

    def test_pointer_return_type(self):
        """Test extraction from a function with pointer return type."""
        source_code = b"""
int *get_ptr(int *p) {
    return p;
}
"""
        result = get_full_function_name(source_code)
        assert result == "get_ptr", f"Expected 'get_ptr', got '{result}'"

    # =========================================================================
    # Test syntactically incorrect code returns None
    # =========================================================================

    def test_syntactically_incorrect_missing_brace(self):
        """Test that missing closing brace returns None in strict mode."""
        source_code = b"""
int broken_func(int x) {
    return x + 1;
// missing closing brace
"""
        result = get_full_function_name(source_code, strict=True)
        assert result is None, (
            f"Expected None for syntactically incorrect code in strict mode, got '{result}'"
        )

    def test_syntactically_incorrect_garbage(self):
        """Test that complete garbage returns None in strict mode."""
        source_code = b"this is not valid C code at all { {{ }} }"
        result = get_full_function_name(source_code, strict=True)
        assert result is None, (
            f"Expected None for garbage input in strict mode, got '{result}'"
        )

    def test_syntactically_incorrect_incomplete_function(self):
        """Test that incomplete function signature returns None in strict mode."""
        source_code = b"""
int incomplete_func(int a, 
"""
        result = get_full_function_name(source_code, strict=True)
        assert result is None, (
            f"Expected None for incomplete function signature in strict mode, got '{result}'"
        )

    # =========================================================================
    # Test no function definitions returns None
    # =========================================================================

    def test_no_function_definitions_empty(self):
        """Test that empty source returns None."""
        source_code = b""
        result = get_full_function_name(source_code)
        assert result is None, f"Expected None for empty source, got '{result}'"

    def test_no_function_definitions_only_declarations(self):
        """Test that only function declarations (no definitions) returns None."""
        source_code = b"""
int add(int a, int b);
void do_something(void);
int *get_pointer(int *p);
"""
        result = get_full_function_name(source_code)
        assert result is None, (
            f"Expected None for only function declarations, got '{result}'"
        )

    def test_no_function_definitions_only_types(self):
        """Test that only type definitions returns None."""
        source_code = b"""
typedef int MyInt;
struct Point { int x; int y; };
typedef struct Point Point_t;
#define MAX_SIZE 100
"""
        result = get_full_function_name(source_code)
        assert result is None, (
            f"Expected None for only type definitions, got '{result}'"
        )

    def test_no_function_definitions_only_variables(self):
        """Test that only variable declarations returns None."""
        source_code = b"""
int global_var = 42;
static const char *message = "hello";
"""
        result = get_full_function_name(source_code)
        assert result is None, (
            f"Expected None for only variable declarations, got '{result}'"
        )

    # =========================================================================
    # Test two function definitions returns the first one
    # =========================================================================

    def test_two_function_definitions_returns_first(self):
        """Test that with two function definitions, the first one is returned."""
        source_code = b"""
int first_function(int x) {
    return x * 2;
}

int second_function(int y) {
    return y + 1;
}
"""
        result = get_full_function_name(source_code)
        assert result == "first_function", (
            f"Expected 'first_function' (the first one), got '{result}'"
        )

    def test_three_function_definitions_returns_first(self):
        """Test that with three function definitions, the first one is returned."""
        source_code = b"""
void alpha(void) { }
int beta(int n) { return n; }
char *gamma(char *s) { return s; }
"""
        result = get_full_function_name(source_code)
        assert result == "alpha", (
            f"Expected 'alpha' (the first one), got '{result}'"
        )

    def test_multiple_functions_with_declarations_returns_first_definition(self):
        """Test that declarations are ignored and first definition is returned."""
        source_code = b"""
int forward_declared(int x);  // declaration only

int actual_first(int a) {
    return a;
}

int forward_declared(int x) {  // definition
    return x * x;
}
"""
        result = get_full_function_name(source_code)
        assert result == "actual_first", (
            f"Expected 'actual_first' (first definition, not declaration), got '{result}'"
        )

    # =========================================================================
    # Test edge cases
    # =========================================================================

    def test_function_with_static_modifier(self):
        """Test extraction from a static function."""
        source_code = b"""
static int helper(int x) {
    return x + 1;
}
"""
        result = get_full_function_name(source_code)
        assert result == "helper", f"Expected 'helper', got '{result}'"

    def test_function_with_inline_modifier(self):
        """Test extraction from an inline function."""
        source_code = b"""
inline int fast_add(int a, int b) {
    return a + b;
}
"""
        result = get_full_function_name(source_code)
        assert result == "fast_add", f"Expected 'fast_add', got '{result}'"

    def test_function_with_complex_return_type(self):
        """Test extraction from a function with complex return type."""
        source_code = b"""
struct Point *create_point(int x, int y) {
    return NULL;
}
"""
        result = get_full_function_name(source_code)
        assert result == "create_point", f"Expected 'create_point', got '{result}'"

    def test_function_with_underscore_name(self):
        """Test extraction from a function with underscores in name."""
        source_code = b"""
int __internal_helper__(int x) {
    return x;
}
"""
        result = get_full_function_name(source_code)
        assert result == "__internal_helper__", (
            f"Expected '__internal_helper__', got '{result}'"
        )

    def test_function_with_comments(self):
        """Test extraction ignores comments."""
        source_code = b"""
/* This is a comment */
// Another comment
int real_function(int x) {
    // comment inside
    return x;
}
"""
        result = get_full_function_name(source_code)
        assert result == "real_function", f"Expected 'real_function', got '{result}'"


class TestReplaceFunctionName:
    """Tests for replace_function_name function."""

    # =========================================================================
    # Test basic function name replacement
    # =========================================================================

    def test_simple_function_replacement(self):
        """Test replacing a simple function name."""
        source_code = b"""
int add(int a, int b) {
    return a + b;
}
"""
        result = replace_function_name(source_code, "new_add")
        assert result is not None, "Expected a result, got None"
        new_source, old_name = result
        assert old_name == "add", f"Expected old name 'add', got '{old_name}'"
        assert "new_add" in new_source, f"Expected 'new_add' in new source"
        assert "int new_add(int a, int b)" in new_source, (
            f"Expected proper function signature, got:\n{new_source}"
        )

    def test_void_function_replacement(self):
        """Test replacing a void function name."""
        source_code = b"""
void do_nothing(void) {
    return;
}
"""
        result = replace_function_name(source_code, "renamed_func")
        assert result is not None, "Expected a result, got None"
        new_source, old_name = result
        assert old_name == "do_nothing", f"Expected old name 'do_nothing', got '{old_name}'"
        assert "void renamed_func(void)" in new_source

    def test_pointer_return_type_replacement(self):
        """Test replacing a function with pointer return type."""
        source_code = b"""
int *get_ptr(int *p) {
    return p;
}
"""
        result = replace_function_name(source_code, "fetch_pointer")
        assert result is not None, "Expected a result, got None"
        new_source, old_name = result
        assert old_name == "get_ptr", f"Expected old name 'get_ptr', got '{old_name}'"
        assert "fetch_pointer" in new_source

    # =========================================================================
    # Test replacement with modifiers
    # =========================================================================

    def test_static_function_replacement(self):
        """Test replacing a static function name."""
        source_code = b"""
static int helper(int x) {
    return x + 1;
}
"""
        result = replace_function_name(source_code, "static_helper")
        assert result is not None, "Expected a result, got None"
        new_source, old_name = result
        assert old_name == "helper", f"Expected old name 'helper', got '{old_name}'"
        assert "static int static_helper(int x)" in new_source

    def test_inline_function_replacement(self):
        """Test replacing an inline function name."""
        source_code = b"""
inline int fast_add(int a, int b) {
    return a + b;
}
"""
        result = replace_function_name(source_code, "quick_add")
        assert result is not None, "Expected a result, got None"
        new_source, old_name = result
        assert old_name == "fast_add", f"Expected old name 'fast_add', got '{old_name}'"
        assert "quick_add" in new_source

    # =========================================================================
    # Test edge cases
    # =========================================================================

    def test_no_function_returns_source_and_none(self):
        """Test that replacing in source with no function returns (source, None)."""
        source_code = b"""
int global_var = 42;
typedef int MyInt;
"""
        result = replace_function_name(source_code, "any_name")
        assert result is not None, "Expected a tuple, got None"
        new_source, old_name = result
        assert old_name is None, f"Expected old_name to be None, got '{old_name}'"
        assert new_source == source_code.decode(), "Source should be unchanged"

    def test_empty_source_returns_empty_and_none(self):
        """Test that empty source returns ('', None)."""
        source_code = b""
        result = replace_function_name(source_code, "any_name")
        assert result is not None, "Expected a tuple, got None"
        new_source, old_name = result
        assert old_name is None, f"Expected old_name to be None, got '{old_name}'"
        assert new_source == "", "Source should be empty string"

    def test_only_declarations_returns_source_and_none(self):
        """Test that only function declarations (no definitions) returns (source, None)."""
        source_code = b"""
int add(int a, int b);
void do_something(void);
"""
        result = replace_function_name(source_code, "new_name")
        assert result is not None, "Expected a tuple, got None"
        new_source, old_name = result
        assert old_name is None, f"Expected old_name to be None, got '{old_name}'"
        assert new_source == source_code.decode(), "Source should be unchanged"

    def test_multiple_functions_replaces_first_only(self):
        """Test that with multiple functions, only the first is replaced."""
        source_code = b"""
int first_function(int x) {
    return x * 2;
}

int second_function(int y) {
    return y + 1;
}
"""
        result = replace_function_name(source_code, "replaced")
        assert result is not None, "Expected a result, got None"
        new_source, old_name = result
        assert old_name == "first_function", f"Expected old name 'first_function', got '{old_name}'"
        assert "replaced" in new_source
        assert "second_function" in new_source, "Second function should remain unchanged"
        assert "first_function" not in new_source, "First function name should be replaced"

    def test_replacement_preserves_body(self):
        """Test that function body is preserved after replacement."""
        source_code = b"""
int calculate(int x) {
    int result = x * 2;
    result += 10;
    return result;
}
"""
        result = replace_function_name(source_code, "compute")
        assert result is not None, "Expected a result, got None"
        new_source, old_name = result
        assert "int result = x * 2;" in new_source
        assert "result += 10;" in new_source
        assert "return result;" in new_source

    def test_replacement_with_complex_return_type(self):
        """Test replacing function with struct pointer return type."""
        source_code = b"""
struct Point *create_point(int x, int y) {
    return NULL;
}
"""
        result = replace_function_name(source_code, "make_point")
        assert result is not None, "Expected a result, got None"
        new_source, old_name = result
        assert old_name == "create_point", f"Expected old name 'create_point', got '{old_name}'"
        assert "make_point" in new_source

    def test_strict_mode_rejects_parse_errors(self):
        """Test that strict mode returns None for code with parse errors."""
        source_code = b"""
int broken_func(int x) {
    return x + 1;
// missing closing brace
"""
        result = replace_function_name(source_code, "new_name", strict=True)
        assert result is None, f"Expected None for parse errors in strict mode, got {result}"

    def test_roundtrip_get_then_replace(self):
        """Test that getting name then replacing creates valid code."""
        source_code = b"""
int original_name(int x) {
    return x * x;
}
"""
        # First get the name
        original_name = get_full_function_name(source_code)
        assert original_name == "original_name"
        
        # Then replace it
        result = replace_function_name(source_code, "DECOMPILED_FUNC")
        assert result is not None
        new_source, old_name = result
        assert old_name == "original_name"
        
        # Verify the new source has the correct function name
        new_name = get_full_function_name(new_source.encode())
        assert new_name == "DECOMPILED_FUNC", f"Expected 'DECOMPILED_FUNC', got '{new_name}'"


class TestReplaceFunctionNameVerbose:
    """Verbose tests that print before/after comparisons. Run with: pytest -s -k Verbose"""

    @staticmethod
    def print_side_by_side(original: str, replaced: str, old_name: str, new_name: str):
        """Print original and replaced code side by side."""
        print("\n" + "=" * 80)
        print(f"FUNCTION RENAME: '{old_name}' → '{new_name}'")
        print("=" * 80)
        
        orig_lines = original.strip().split('\n')
        repl_lines = replaced.strip().split('\n')
        
        # Pad to same length
        max_lines = max(len(orig_lines), len(repl_lines))
        orig_lines.extend([''] * (max_lines - len(orig_lines)))
        repl_lines.extend([''] * (max_lines - len(repl_lines)))
        
        # Find max width for original column
        max_orig_width = max(len(line) for line in orig_lines) if orig_lines else 0
        col_width = max(max_orig_width + 4, 40)
        
        print(f"{'ORIGINAL':<{col_width}} │ REPLACED")
        print(f"{'-' * col_width}-┼-{'-' * col_width}")
        
        for orig, repl in zip(orig_lines, repl_lines):
            print(f"{orig:<{col_width}} │ {repl}")
        
        print("=" * 80 + "\n")

    def test_verbose_simple_replacement(self):
        """Verbose: Simple function replacement."""
        source_code = b"""
int calculate_sum(int a, int b) {
    int result = a + b;
    return result;
}
"""
        result = replace_function_name(source_code, "DECOMPILED_FUNC")
        assert result is not None
        new_source, old_name = result
        self.print_side_by_side(source_code.decode(), new_source, old_name, "DECOMPILED_FUNC")

    def test_verbose_pointer_function(self):
        """Verbose: Pointer return type function replacement."""
        source_code = b"""
char *get_message(int code) {
    if (code == 0) return "OK";
    return "ERROR";
}
"""
        result = replace_function_name(source_code, "fetch_msg")
        assert result is not None
        new_source, old_name = result
        self.print_side_by_side(source_code.decode(), new_source, old_name, "fetch_msg")

    def test_verbose_static_inline(self):
        """Verbose: Static inline function replacement."""
        source_code = b"""
static inline int fast_multiply(int x, int y) {
    return x * y;
}
"""
        result = replace_function_name(source_code, "quick_mult")
        assert result is not None
        new_source, old_name = result
        self.print_side_by_side(source_code.decode(), new_source, old_name, "quick_mult")

    def test_verbose_complex_function(self):
        """Verbose: Complex function with multiple statements."""
        source_code = b"""
struct Node *create_node(int value, struct Node *next) {
    struct Node *node = malloc(sizeof(struct Node));
    if (node != NULL) {
        node->value = value;
        node->next = next;
    }
    return node;
}
"""
        result = replace_function_name(source_code, "make_node")
        assert result is not None
        new_source, old_name = result
        self.print_side_by_side(source_code.decode(), new_source, old_name, "make_node")

    def test_verbose_multiple_functions(self):
        """Verbose: Multiple functions - only first is replaced."""
        source_code = b"""
int first_func(int x) {
    return x * 2;
}

int second_func(int y) {
    return y + 1;
}

int third_func(int z) {
    return z - 1;
}
"""
        result = replace_function_name(source_code, "REPLACED")
        assert result is not None
        new_source, old_name = result
        self.print_side_by_side(source_code.decode(), new_source, old_name, "REPLACED")
        print("Note: Only the FIRST function was replaced!")

    def test_verbose_no_function(self):
        """Verbose: No function to replace."""
        source_code = b"""
int global_var = 42;
typedef struct { int x; int y; } Point;
"""
        result = replace_function_name(source_code, "any_name")
        assert result is not None
        new_source, old_name = result
        print("\n" + "=" * 80)
        print("NO FUNCTION FOUND - Source unchanged")
        print("=" * 80)
        print(f"old_name: {old_name}")
        print(f"Source:\n{new_source}")
        print("=" * 80 + "\n")

