import re
import subprocess
import editdistance


def format_clang(code, timeout=30):
    """Format C code using clang-format with LLVM style, with timeout"""
    try:
        result = subprocess.run(['clang-format', '--style=LLVM'], 
                              input=code, text=True, capture_output=True, timeout=timeout)
        if result.returncode == 0:
            return result.stdout
        else:
            # If clang-format fails, return original code
            return code
    except FileNotFoundError:
        # If clang-format is not available, return original code
        return code
    except subprocess.TimeoutExpired:
        # If clang-format times out, return original code
        return code


def clean_comments_and_format(code):
    """Remove comments and do basic cleanup - let clang-format handle the rest"""
    
    # Remove multi-line comment blocks (/* ... */)
    code = re.sub(r'/\*.*?\*/', '', code, flags=re.DOTALL)
    
    # Remove single-line comments (// ...)
    code = re.sub(r'//.*$', '', code, flags=re.MULTILINE)
    
    # Remove empty lines 
    lines = code.split('\n')
    cleaned_lines = []
    
    for line in lines:
        stripped = line.strip()
        if stripped:  # Only keep non-empty lines
            cleaned_lines.append(stripped)
    
    return '\n'.join(cleaned_lines)


def normalize_whitespace(code):
    """Minimal whitespace normalization - only if clang-format not available"""
    lines = code.split('\n')
    normalized_lines = []
    
    for line in lines:
        # Just normalize excessive whitespace within lines
        normalized = re.sub(r'\s+', ' ', line.strip())
        if normalized:
            normalized_lines.append(normalized)
    
    return '\n'.join(normalized_lines)


def canonicalize_c_code(code, use_clang_format=True, clang_format_timeout=10):
    """Canonicalize C code for comparison"""
    result = code
    
    # First clean comments - clang-format works better on comment-free code
    result = clean_comments_and_format(result)
    
    # Then let clang-format do the heavy lifting
    if use_clang_format:
        result = format_clang(result, timeout=clang_format_timeout)
    else:
        # Only do minimal whitespace normalization if clang-format not available
        result = normalize_whitespace(result)
    
    return result


def calculate_normalized_edit_distance_c(code1, code2, use_clang_format=True):
    """Calculate normalized edit distance between two C code strings"""
    code1_canonical = canonicalize_c_code(code1, use_clang_format)
    code2_canonical = canonicalize_c_code(code2, use_clang_format)
    
    max_len = max(len(code1_canonical), len(code2_canonical))
    if max_len == 0:
        return 0.0
    
    distance = editdistance.eval(code1_canonical, code2_canonical)
    return distance / max_len 