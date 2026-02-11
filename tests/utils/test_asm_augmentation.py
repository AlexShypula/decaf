"""Tests for assembly augmentation functions in asm_dist.py"""
import random
from difflib import unified_diff, ndiff

# Add parent to path for imports
import sys
sys.path.insert(0, '/workspaces/decompile_search')

from src.utils.asm_dist import asm_permute_lines, asm_swap_lines, asm_delete_lines, get_body_indices, PROLOGUE_EPILOGUE


# Example assembly snippets (AT&T syntax)
ASM_EXAMPLE_1 = """pushq %rbp
movq %rsp, %rbp
subq $16, %rsp
movl %edi, -4(%rbp)
movl -4(%rbp), %eax
addl $1, %eax
leave
ret"""

ASM_EXAMPLE_2 = """pushq %rbx
movq %rdi, %rbx
call strlen
movq %rax, %rcx
xorl %eax, %eax
testq %rcx, %rcx
jz .done
movl $1, %eax
.done:
popq %rbx
ret"""


def print_side_by_side(original: str, modified: str, label: str = ""):
    """Print original and modified assembly side by side."""
    orig_lines = original.split('\n')
    mod_lines = modified.split('\n')
    max_len = max(len(orig_lines), len(mod_lines))
    
    # Pad shorter list
    orig_lines += [''] * (max_len - len(orig_lines))
    mod_lines += [''] * (max_len - len(mod_lines))
    
    print(f"\n{'=' * 60}")
    print(f"{label}")
    print(f"{'=' * 60}")
    print(f"{'ORIGINAL':<30} | {'MODIFIED':<30}")
    print(f"{'-' * 30} | {'-' * 30}")
    
    for i, (orig, mod) in enumerate(zip(orig_lines, mod_lines)):
        marker = " *" if orig != mod else ""
        print(f"{orig:<30} | {mod:<30}{marker}")


def print_diff(original: str, modified: str):
    """Print unified diff between original and modified."""
    orig_lines = original.splitlines(keepends=True)
    mod_lines = modified.splitlines(keepends=True)
    diff = unified_diff(orig_lines, mod_lines, fromfile='original', tofile='modified')
    print("".join(diff))


def is_protected_line(line: str) -> bool:
    """Check if a line should be protected from modification."""
    stripped = line.strip()
    if not stripped:
        return True
    if stripped in PROLOGUE_EPILOGUE:
        return True
    if stripped.startswith(('pushq', 'push ', 'popq', 'pop ')):
        return True
    if stripped.startswith(('subq $', 'sub $')) and '%rsp' in stripped:
        return True
    # Directives and labels
    if stripped.startswith('.') or stripped.endswith(':'):
        return True
    return False


def check_protected_lines_preserved(original: str, modified: str):
    """Check that protected lines stayed in their original positions."""
    orig_lines = original.split('\n')
    mod_lines = modified.split('\n')
    for i, (orig, mod) in enumerate(zip(orig_lines, mod_lines)):
        if is_protected_line(orig):
            assert orig == mod, f"Protected line {i} changed: '{orig}' -> '{mod}'"


def test_asm_swap_lines():
    """Test swap_lines function."""
    print("\n" + "=" * 60)
    print("TESTING swap_lines")
    print("=" * 60)
    
    random.seed(42)  # For reproducibility
    
    # Test with example 1
    result = asm_swap_lines(ASM_EXAMPLE_1, n_swaps=2)
    print_side_by_side(ASM_EXAMPLE_1, result, "swap_lines (n_swaps=2) - Example 1")
    print_diff(ASM_EXAMPLE_1, result)
    
    # Assertions
    orig_lines = set(ASM_EXAMPLE_1.split('\n'))
    result_lines = set(result.split('\n'))
    assert orig_lines == result_lines, "swap_lines should preserve all lines"
    assert len(ASM_EXAMPLE_1.split('\n')) == len(result.split('\n')), "Line count should stay same"
    check_protected_lines_preserved(ASM_EXAMPLE_1, result)
    
    # Test with example 2
    random.seed(123)
    result2 = asm_swap_lines(ASM_EXAMPLE_2, n_swaps=1)
    print_side_by_side(ASM_EXAMPLE_2, result2, "swap_lines (n_swaps=1) - Example 2")
    
    assert set(ASM_EXAMPLE_2.split('\n')) == set(result2.split('\n'))
    check_protected_lines_preserved(ASM_EXAMPLE_2, result2)
    print("✓ swap_lines assertions passed (protected lines preserved)")


def check_protected_lines_still_present(original: str, modified: str):
    """Check that all protected lines from original are still in modified."""
    orig_lines = original.split('\n')
    mod_lines = modified.split('\n')
    for line in orig_lines:
        if is_protected_line(line):
            assert line in mod_lines, f"Protected line was deleted: '{line}'"


def test_asm_delete_lines():
    """Test delete_lines function."""
    print("\n" + "=" * 60)
    print("TESTING delete_lines")
    print("=" * 60)
    
    random.seed(42)
    
    # Test with example 1
    result = asm_delete_lines(ASM_EXAMPLE_1, lines_to_delete=2)
    print_side_by_side(ASM_EXAMPLE_1, result, "delete_lines (lines_to_delete=2) - Example 1")
    print_diff(ASM_EXAMPLE_1, result)
    
    # Assertions
    orig_count = len(ASM_EXAMPLE_1.split('\n'))
    result_count = len(result.split('\n'))
    assert result_count == orig_count - 2, f"Expected {orig_count - 2} lines, got {result_count}"
    
    # All remaining lines should be from original
    for line in result.split('\n'):
        assert line in ASM_EXAMPLE_1, f"Line '{line}' not in original"
    
    # Prologue/epilogue should still be there
    check_protected_lines_still_present(ASM_EXAMPLE_1, result)
    
    # Test with example 2
    random.seed(123)
    result2 = asm_delete_lines(ASM_EXAMPLE_2, lines_to_delete=3)
    print_side_by_side(ASM_EXAMPLE_2, result2, "delete_lines (lines_to_delete=3) - Example 2")
    
    assert len(result2.split('\n')) == len(ASM_EXAMPLE_2.split('\n')) - 3
    check_protected_lines_still_present(ASM_EXAMPLE_2, result2)
    print("✓ delete_lines assertions passed (protected lines preserved)")


def test_asm_permute_lines():
    """Test permute_lines function."""
    print("\n" + "=" * 60)
    print("TESTING permute_lines")
    print("=" * 60)
    
    random.seed(42)
    
    # Test with example 1 (only 3 body lines available: movl, movl, addl)
    result = asm_permute_lines(ASM_EXAMPLE_1, lines_to_swap=3)
    print_side_by_side(ASM_EXAMPLE_1, result, "permute_lines (lines_to_swap=3) - Example 1")
    print_diff(ASM_EXAMPLE_1, result)
    
    # Assertions
    orig_lines = set(ASM_EXAMPLE_1.split('\n'))
    result_lines = set(result.split('\n'))
    assert orig_lines == result_lines, "permute_lines should preserve all lines"
    assert len(ASM_EXAMPLE_1.split('\n')) == len(result.split('\n'))
    check_protected_lines_preserved(ASM_EXAMPLE_1, result)
    
    # Test with example 2
    random.seed(123)
    result2 = asm_permute_lines(ASM_EXAMPLE_2, lines_to_swap=4)
    print_side_by_side(ASM_EXAMPLE_2, result2, "permute_lines (lines_to_swap=4) - Example 2")
    
    assert set(ASM_EXAMPLE_2.split('\n')) == set(result2.split('\n'))
    check_protected_lines_preserved(ASM_EXAMPLE_2, result2)
    print("✓ permute_lines assertions passed (protected lines preserved)")


if __name__ == "__main__":
    test_asm_swap_lines()
    test_asm_delete_lines()
    test_asm_permute_lines()
    print("\n" + "=" * 60)
    print("All tests passed!")
    print("=" * 60)

