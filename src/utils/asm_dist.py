import re
import editdistance
import random

def extract_function(text, func_name):
    """Extract only the assembly for the specified function"""
    if not func_name:
        return text
        
    # Pattern for GCC assembly output
    gcc_pattern = rf'\.type\s+{re.escape(func_name)}\s*,.*?\.size\s+{re.escape(func_name)}'
    gcc_match = re.search(gcc_pattern, text, re.DOTALL)
    if gcc_match:
        return gcc_match.group(0)
        
    # Pattern for objdump disassembly  
    objdump_pattern = rf'[0-9a-f]+\s+<{re.escape(func_name)}>:(.*?)(?=\n[0-9a-f]+\s+<\w+>:|\nDisassembly|\Z)'
    objdump_match = re.search(objdump_pattern, text, re.DOTALL)
    if objdump_match:
        # Include the function header
        func_header = re.search(rf'[0-9a-f]+\s+<{re.escape(func_name)}>:', text)
        if func_header:
            return func_header.group(0) + '\n' + objdump_match.group(1)
        return objdump_match.group(1)
        
    return text

def remove_directives(text):
    """Remove assembler directives and metadata"""
    lines = text.split('\n')
    cleaned_lines = []
    
    for line in lines:
        stripped = line.strip()
        
        # Skip assembler directives
        if (stripped.startswith('.') or 
            stripped.startswith('#') or
            stripped.endswith(':') and not '>' in stripped or
            re.match(r'^\d+:', stripped) or
            stripped.startswith('Disassembly') or
            'file format' in stripped or
            # ADD THIS: Skip objdump function headers like "0000000000001129 <StateIdle>:"
            re.match(r'^[0-9a-f]+\s+<.*>:', stripped, re.IGNORECASE) or
            stripped == ''):
            continue
            
        cleaned_lines.append(line)
        
    return '\n'.join(cleaned_lines)

def remove_addresses_and_bytes(text):
    """Remove address prefixes and byte codes from objdump output"""
    lines = text.split('\n')
    cleaned_lines = []
    
    for line in lines:
        # Remove objdump address and byte code prefixes
        # Pattern: "1129: f3 0f 1e fa    endbr64" -> "endbr64"
        cleaned = re.sub(r'^\s*[0-9a-f]+:\s*([0-9a-f\s]+\s+)?', '', line)
        
        if cleaned.strip():
            cleaned_lines.append(cleaned)
            
    return '\n'.join(cleaned_lines)

def remove_comments(text):
    """Remove comments from assembly"""
    lines = text.split('\n')
    cleaned_lines = []
    
    for line in lines:
        # Remove comments that start with #
        cleaned = re.sub(r'\s*#.*$', '', line)
        if cleaned.strip():
            cleaned_lines.append(cleaned)
            
    return '\n'.join(cleaned_lines)


def normalize_whitespace(text):
    """Normalize whitespace and instruction formatting"""
    lines = text.split('\n')
    cleaned_lines = []
    
    for line in lines:
        # Normalize whitespace: multiple spaces/tabs to single space
        cleaned = re.sub(r'\s+', ' ', line.strip())
        if cleaned:
            cleaned_lines.append(cleaned)
            
    return '\n'.join(cleaned_lines)


def normalize_instructions(text):
    """Normalize instruction names and operand formatting"""
    lines = text.split('\n')
    normalized_lines = []
    
    for line in lines:
        if not line.strip():
            continue
            
        # Split into instruction and operands
        parts = line.strip().split(None, 1)
        if not parts:
            continue
            
        instruction = parts[0]
        operands = parts[1] if len(parts) > 1 else ""
        
        # Remove size suffixes from instructions (q, l, w, b)
        # This normalizes both GCC assembly (pushq, movq, movl) and objdump disassembly (push, mov)
        # to the same base instruction names (push, mov)
        base_instruction = re.sub(r'([a-z]+)[qlwb]$', r'\1', instruction)
        
        # Normalize operand spacing: remove spaces around commas, add single space after commas
        if operands:
            # First remove all spaces around commas
            operands = re.sub(r'\s*,\s*', ',', operands)
            # Then add single space after commas  
            operands = re.sub(r',', ', ', operands)
        
        if operands:
            normalized_lines.append(f"{base_instruction} {operands}")
        else:
            normalized_lines.append(base_instruction)
    
    return '\n'.join(normalized_lines)


def clean_hex_to_decimal(text):
    """Clean up hex to decimal"""
    lines = text.split('\n')
    result_lines = []
    
    for line in lines:
        tokens = line.split()
        new_tokens = []
        
        for token in tokens:
            if '0x' in token:
                # Find all hex patterns in this token
                def replace_hex(match):
                    sign = match.group(1) or ''
                    hex_val = match.group(2)
                    decimal_val = int(hex_val, 16)
                    return f"{sign}{decimal_val}"
                
                new_token = re.sub(r'(-?)0x([0-9a-f]+)', replace_hex, token, flags=re.IGNORECASE)
                new_tokens.append(new_token)
            else:
                new_tokens.append(token)
        
        result_lines.append(' '.join(new_tokens))
    
    return '\n'.join(result_lines)


def canonicalize_assembly(asm_text, func_name=None): 
    """Clean up assembly for comparison"""
    result = asm_text
    
    # Extract just the function we want
    if func_name:
        result = extract_function(result, func_name)
    
    # Clean it up step by step
    result = remove_addresses_and_bytes(result)
    result = remove_directives(result)
    result = remove_comments(result)
    result = clean_hex_to_decimal(result)
    result = normalize_whitespace(result)
    result = normalize_instructions(result)
    
    return result


def calculate_normalized_edit_distance_asm(asm1, asm2, func_name=None):
    """Calculate normalized edit distance between two assembly strings"""
    asm1 = canonicalize_assembly(asm1, func_name)
    asm2 = canonicalize_assembly(asm2, func_name)
    max_len = max(len(asm1), len(asm2))
    if max_len == 0:
        return 0.0
    return editdistance.eval(asm1, asm2) / max_len


PROLOGUE_EPILOGUE = {
    'movq %rsp, %rbp', 'mov %rsp, %rbp',
    'leave', 
    'ret', 'retq'
}

def get_body_indices(lines, exclude_prologue_epilogue=True):
    """Return indices of lines that can be modified.
    
    If exclude_prologue_epilogue is True, excludes common function 
    prologue/epilogue instructions (push/pop, leave, ret, stack setup),
    as well as directives, labels, and debug info.
    """
    if not exclude_prologue_epilogue:
        return list(range(len(lines)))
    
    body_indices = []
    for i, line in enumerate(lines):
        stripped = line.strip()
        # Skip empty lines
        if not stripped:
            continue
        # Skip prologue/epilogue instructions
        if stripped in PROLOGUE_EPILOGUE:
            continue
        # Skip any push/pop (callee-saved register saves)
        if stripped.startswith(('pushq', 'push ', 'popq', 'pop ')):
            continue
        # Skip stack allocation (subq $..., %rsp)
        if stripped.startswith(('subq $', 'sub $')) and '%rsp' in stripped:
            continue
        # Skip directives (.loc, .cfi_*, .p2align, .type, .size, etc.)
        if stripped.startswith('.'):
            continue
        # Skip labels (end with :)
        if stripped.endswith(':'):
            continue
        body_indices.append(i)
    return body_indices


def asm_permute_lines(asm_text, lines_to_swap, exclude_prologue_epilogue=True): 
    assert lines_to_swap > 1, "lines_to_swap must be greater than 1"
    lines = asm_text.split('\n')
    body_indices = get_body_indices(lines, exclude_prologue_epilogue)
    # Not enough body lines to permute
    if len(body_indices) < lines_to_swap:
        return asm_text
    # randomly sample indices for lines to swap 
    indices = random.sample(body_indices, lines_to_swap)
    # shuffle the indices for targets 
    for _ in range(20): 
        tgt_indices = indices.copy()
        random.shuffle(tgt_indices)
        if not all(src_idx == tgt_idx for src_idx, tgt_idx in zip(indices, tgt_indices)):
            break 
    # swap the lines 
    for src_idx, tgt_idx in zip(indices, tgt_indices):
        lines[src_idx], lines[tgt_idx] = lines[tgt_idx], lines[src_idx]
    return '\n'.join(lines)

def asm_swap_lines(asm_text, n_swaps, exclude_prologue_epilogue=True): 
    lines = asm_text.split('\n')
    body_indices = get_body_indices(lines, exclude_prologue_epilogue)
    # Need at least 2 body lines to swap
    if len(body_indices) < 2:
        return asm_text
    for _ in range(n_swaps):
        swap_indices = random.sample(body_indices, 2)
        lines[swap_indices[0]], lines[swap_indices[1]] = lines[swap_indices[1]], lines[swap_indices[0]]
    return '\n'.join(lines)

def asm_delete_lines(asm_text, lines_to_delete, exclude_prologue_epilogue=True): 
    lines = asm_text.split('\n')
    body_indices = get_body_indices(lines, exclude_prologue_epilogue)
    # Not enough body lines to delete
    if len(body_indices) < lines_to_delete:
        return asm_text
    # randomly sample indices for lines to delete 
    indices = random.sample(body_indices, lines_to_delete)
    # delete the lines 
    lines = [line for i, line in enumerate(lines) if i not in indices]
    return '\n'.join(lines)




import re
import sys

def canonicalize_asm_unlinked(asm_text):
    """
    Canonicalize function and global variable names in assembly code.
    Functions become f1, f2, f3, ...
    Globals become g1, g2, g3, ...
    """
    
    # Find all function definitions (labels that are marked as functions)
    # We look for .globl directives followed by function labels
    func_pattern = r'^\t\.globl\t([a-zA-Z_][a-zA-Z0-9_]*)\s*$'
    funcs = []
    func_set = set()
    
    lines = asm_text.split('\n')
    for i, line in enumerate(lines):
        match = re.match(func_pattern, line)
        if match:
            func_name = match.group(1)
            # Check if next few lines indicate this is a function (has .type directive)
            if i + 1 < len(lines) and '.type' in lines[i + 1] and '@function' in lines[i + 1]:
                if func_name not in func_set:
                    funcs.append(func_name)
                    func_set.add(func_name)
    
    # Find global variables (labels in data/bss sections with @object type)
    globals_pattern = r'^\t\.type\t([a-zA-Z_][a-zA-Z0-9_]*), @object'
    globals_list = []
    globals_set = set()
    
    for line in lines:
        match = re.match(globals_pattern, line)
        if match:
            global_name = match.group(1)
            if global_name not in globals_set:
                globals_list.append(global_name)
                globals_set.add(global_name)
    
    # Create mappings
    func_map = {}
    for i, func in enumerate(funcs, 1):
        func_map[func] = f'f{i}'
    
    global_map = {}
    for i, g in enumerate(globals_list, 1):
        global_map[g] = f'g{i}'
    
    # Replace all occurrences (functions first, then globals)
    result = asm_text
    
    # Replace functions - need to be careful to match whole words
    for old, new in func_map.items():
        # Replace in various contexts
        result = re.sub(rf'\b{re.escape(old)}\b', new, result)
    
    # Replace globals
    for old, new in global_map.items():
        result = re.sub(rf'\b{re.escape(old)}\b', new, result)
    
    return result, func_map, global_map

# **********************************************************
# **********************************************************
# **********************************************************
# ************* LLM Generated Strategies ******************
# **********************************************************
# **********************************************************

def strategy1_simple_regex(text):
    """Strategy 1: Simple regex replacement for hex->decimal"""
    def hex_to_dec(match):
        sign = match.group(1) or ''
        hex_val = match.group(2)
        suffix = match.group(3) or ''
        
        decimal_val = int(hex_val, 16)
        return f"{sign}{decimal_val}{suffix}"
    
    # Pattern: optional sign, 0x, hex digits, optional suffix
    pattern = r'(-?)0x([0-9a-f]+)(\(%[er][a-z0-9]+\)|(?=\s|$|,))?'
    result = re.sub(pattern, hex_to_dec, text, flags=re.IGNORECASE)
    
    return result


def strategy3_multipass(text):
    """Strategy 3: Multiple passes for different contexts"""
    result = text
    
    # Pass 1: Memory references like -0x10(%rbp)
    def convert_memory(match):
        sign = match.group(1) or ''
        hex_val = match.group(2)
        reg = match.group(3)
        decimal_val = int(hex_val, 16)
        return f"{sign}{decimal_val}({reg}"
    
    result = re.sub(r'(-?)0x([0-9a-f]+)(\(%[er][a-z0-9]+\))', convert_memory, result, flags=re.IGNORECASE)
    
    # Pass 2: Immediate values like $0x10
    def convert_immediate(match):
        sign = match.group(1) or ''
        hex_val = match.group(2)
        decimal_val = int(hex_val, 16)
        return f"${sign}{decimal_val}"
    
    result = re.sub(r'\$(-?)0x([0-9a-f]+)', convert_immediate, result, flags=re.IGNORECASE)
    
    # Pass 3: Standalone hex numbers
    def convert_standalone(match):
        sign = match.group(1) or ''
        hex_val = match.group(2)
        decimal_val = int(hex_val, 16)
        return f"{sign}{decimal_val}"
    
    result = re.sub(r'(?<!\$)(-?)0x([0-9a-f]+)(?!\()', convert_standalone, result, flags=re.IGNORECASE)
    
    return result

def strategy4_careful_contexts(text):
    """Strategy 4: Careful context-aware conversion"""
    lines = text.split('\n')
    result_lines = []
    
    for line in lines:
        # Skip function headers like "1129 <StateIdle>:"
        if re.match(r'^\s*[0-9a-f]+\s+<.*>:', line, re.IGNORECASE):
            result_lines.append(line)
            continue
        
        new_line = line
        
        # Convert hex in memory references
        def mem_convert(match):
            sign = match.group(1) or ''
            hex_val = match.group(2)
            reg_part = match.group(3)
            decimal_val = int(hex_val, 16)
            return f"{sign}{decimal_val}{reg_part}"
        
        new_line = re.sub(r'(-?)0x([0-9a-f]+)(\(%[a-z0-9]+\))', mem_convert, new_line, flags=re.IGNORECASE)
        
        # Convert hex immediates
        def imm_convert(match):
            dollar = match.group(1)
            sign = match.group(2) or ''
            hex_val = match.group(3)
            decimal_val = int(hex_val, 16)
            return f"{dollar}{sign}{decimal_val}"
        
        new_line = re.sub(r'(\$)(-?)0x([0-9a-f]+)', imm_convert, new_line, flags=re.IGNORECASE)
        
        result_lines.append(new_line)
    
    return '\n'.join(result_lines)

def strategy5_conservative(text):
    """Strategy 5: Very conservative - only convert obvious cases"""
    
    def safe_convert(match):
        try:
            sign = match.group(1) or ''
            hex_val = match.group(2)
            suffix = match.group(3) or ''
            
            # Only convert if it's a reasonable size (avoid huge numbers)
            if len(hex_val) <= 4:  # Max 4 hex digits = 65535 decimal
                decimal_val = int(hex_val, 16)
                return f"{sign}{decimal_val}{suffix}"
            else:
                return match.group(0)  # Keep original if too large
        except (ValueError, OverflowError):
            return match.group(0)  # Keep original if conversion fails
    
    # Only convert in very specific contexts
    patterns = [
        r'(-?)0x([0-9a-f]{1,4})(\(%[er][a-z0-9]+\))',  # Memory refs
        r'\$(-?)0x([0-9a-f]{1,4})(?=\s|$|,)',          # Immediates
    ]
    
    result = text
    for pattern in patterns:
        result = re.sub(pattern, safe_convert, result, flags=re.IGNORECASE)
    
    return result

# **********************************************************
# **********************************************************
# **********************************************************
# ************* LLM Generated Strategies ******************
# **********************************************************
# **********************************************************