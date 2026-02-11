import editdistance
import frontmatter
from hexdump2 import hexdump
import gradio as gr
import json
import shlex
import subprocess
import tempfile
import tree_sitter_c as tsc
from tree_sitter import Language, Parser, Node


C_LANGUAGE = Language(tsc.language())
parser = Parser(C_LANGUAGE)



def ensure_same_type(seq1, seq2):
    """
    Ensure both sequences are the same type (both str or both bytes).
    Args:
        seq1: First sequence (str or bytes)
        seq2: Second sequence (str or bytes)
    Returns:
        Tuple of (seq1, seq2) with consistent types
    """
    if isinstance(seq1, str) and isinstance(seq2, bytes):
        seq2 = seq2.decode("utf-8", errors="replace")
    elif isinstance(seq1, bytes) and isinstance(seq2, str):
        seq2 = seq2.encode("utf-8", errors="replace")
    return seq1, seq2


def to_bytes(s):
    """
    Convert a sequence to bytes if it's a string, otherwise return as is.
    Args:
        s: The sequence to convert (str or bytes)
    Returns:
        bytes: The input converted to bytes if it was a string
    """
    return s.encode("utf-8", errors="replace") if isinstance(s, str) else s


def to_str(s):
    """
    Convert a sequence to string if it's bytes, otherwise return as is.
    Args:
        s: The sequence to convert (str or bytes)
    Returns:
        str: The input converted to string if it was bytes
    """
    return s.decode("utf-8", errors="replace") if isinstance(s, bytes) else s


def get_element_repr(element):
    """
    Get a human-readable representation of a sequence element.
    Args:
        element: A single element from a sequence (byte or character)
    Returns:
        str: A printable representation of the element
    """
    if isinstance(element, int):  # For bytes objects
        if 32 <= element <= 126:  # Printable ASCII
            return repr(chr(element))
        return f"0x{element:02x}"
    return repr(element)  # For str objects


def levenshtein_with_wildcard(
    seq1, seq2, wildcard_offsets_seq1=None, wildcard_offsets_seq2=None, verbose=False
):
    """
    Calculate the Levenshtein distance between two sequences with support for wildcards.
    Works with both strings and bytes.
    Args:
        seq1: First sequence (str or bytes)
        seq2: Second sequence (str or bytes)
        wildcard_offsets_seq1 (iterable, optional): Indices in seq1 that are wildcards. Defaults to None.
        wildcard_offsets_seq2 (iterable, optional): Indices in seq2 that are wildcards. Defaults to None.
        verbose (bool, optional): If True, returns additional information about operations. Defaults to False.
    Returns:
        int: The Levenshtein distance between the two sequences.
        list: If verbose=True, also returns a list of operations performed.
    """
    # Initialize empty sets if None
    wildcard_offsets_seq1 = set(wildcard_offsets_seq1 or [])
    wildcard_offsets_seq2 = set(wildcard_offsets_seq2 or [])

    m, n = len(seq1), len(seq2)

    # Create a matrix of size (m+1) x (n+1)
    dp = [[0] * (n + 1) for _ in range(m + 1)]

    # Initialize the first row and column
    for i in range(m + 1):
        dp[i][0] = i

    for j in range(n + 1):
        dp[0][j] = j

    # Fill the dp matrix
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            # Check if either position is a wildcard
            is_seq1_wildcard = (i - 1) in wildcard_offsets_seq1
            is_seq2_wildcard = (j - 1) in wildcard_offsets_seq2

            # If either position is a wildcard, treat it as a match (cost = 0)
            if is_seq1_wildcard or is_seq2_wildcard:
                dp[i][j] = dp[i - 1][j - 1]  # No cost for wildcard matches
            else:
                cost = 0 if seq1[i - 1] == seq2[j - 1] else 1
                dp[i][j] = min(
                    dp[i - 1][j] + 1,  # deletion
                    dp[i][j - 1] + 1,  # insertion
                    dp[i - 1][j - 1] + cost,  # substitution
                )

    if verbose:
        operations = explain_match(
            seq1, seq2, dp, wildcard_offsets_seq1, wildcard_offsets_seq2
        )
        return dp[m][n], operations

    return dp[m][n]


def explain_match(seq1, seq2, dp, wildcard_offsets_seq1, wildcard_offsets_seq2):
    """
    Traces the optimal alignment path and explains each step of the matching process.
    Args:
        seq1: First sequence (str or bytes)
        seq2: Second sequence (str or bytes)
        dp (list): The dynamic programming matrix.
        wildcard_offsets_seq1 (set): Indices in seq1 that are wildcards.
        wildcard_offsets_seq2 (set): Indices in seq2 that are wildcards.
    Returns:
        list: A list of explanation strings for each operation performed.
    """
    m, n = len(seq1), len(seq2)
    operations = []

    # Find the optimal path
    i, j = m, n
    path = []

    while i > 0 or j > 0:
        path.append((i, j))

        if i == 0:
            j -= 1
        elif j == 0:
            i -= 1
        else:
            substitution_cost = dp[i - 1][j - 1]
            deletion_cost = dp[i - 1][j]
            insertion_cost = dp[i][j - 1]

            min_cost = min(substitution_cost, deletion_cost, insertion_cost)

            if min_cost == substitution_cost:
                i -= 1
                j -= 1
            elif min_cost == deletion_cost:
                i -= 1
            else:
                j -= 1

    path.append((0, 0))
    path.reverse()

    # Generate explanations for each step
    for idx in range(1, len(path)):
        prev_i, prev_j = path[idx - 1]
        curr_i, curr_j = path[idx]

        # Diagonal move (match or substitution)
        if curr_i > prev_i and curr_j > prev_j:
            char1_idx = curr_i - 1
            char2_idx = curr_j - 1
            char1 = seq1[char1_idx]
            char2 = seq2[char2_idx]

            is_seq1_wildcard = char1_idx in wildcard_offsets_seq1
            is_seq2_wildcard = char2_idx in wildcard_offsets_seq2

            char1_repr = get_element_repr(char1)
            char2_repr = get_element_repr(char2)

            if is_seq1_wildcard and is_seq2_wildcard:
                operations.append(
                    f"Double wildcard: Position {char1_idx} in seq1 and position {char2_idx} in seq2 are both wildcards"
                )
            elif is_seq1_wildcard:
                operations.append(
                    f"Wildcard match: Position {char1_idx} in seq1 is a wildcard, matches {char2_repr} at position {char2_idx} in seq2"
                )
            elif is_seq2_wildcard:
                operations.append(
                    f"Wildcard match: Position {char2_idx} in seq2 is a wildcard, matches {char1_repr} at position {char1_idx} in seq1"
                )
            elif char1 == char2:
                operations.append(
                    f"Match: {char1_repr} at position {char1_idx} matches {char2_repr} at position {char2_idx}"
                )
            else:
                operations.append(
                    f"Substitution: Replace {char1_repr} at position {char1_idx} with {char2_repr} at position {char2_idx}"
                )

        # Horizontal move (insertion)
        elif curr_i == prev_i and curr_j > prev_j:
            char_idx = curr_j - 1
            char_repr = get_element_repr(seq2[char_idx])
            operations.append(
                f"Insertion: Insert {char_repr} at position {char_idx} in seq2"
            )

        # Vertical move (deletion)
        elif curr_i > prev_i and curr_j == prev_j:
            char_idx = curr_i - 1
            char_repr = get_element_repr(seq1[char_idx])
            operations.append(
                f"Deletion: Delete {char_repr} at position {char_idx} in seq1"
            )

    return operations


def create_gap_element(sequence):
    """
    Create a gap element compatible with the sequence type.
    Args:
        sequence: The sequence (str or bytes) to create a gap for
    Returns:
        The appropriate gap element for the sequence type
    """
    if isinstance(sequence, bytes):
        return b"-"
    else:
        return "-"


def print_match_summary(
    seq1, seq2, wildcard_offsets_seq1=None, wildcard_offsets_seq2=None, 
    verbose=False
):
    """
    Prints a summary of the match between two sequences, highlighting wildcards by their offsets.
    Works with both strings and bytes.
    Args:
        seq1: First sequence (str or bytes)
        seq2: Second sequence (str or bytes)
        wildcard_offsets_seq1 (iterable, optional): Indices in seq1 that are wildcards. Defaults to None.
        wildcard_offsets_seq2 (iterable, optional): Indices in seq2 that are wildcards. Defaults to None.
    Returns:
        tuple: (distance, operations) The edit distance and list of operations
    """
    # Ensure sequences are of the same type for comparison
    seq1, seq2 = ensure_same_type(seq1, seq2)

    # Initialize empty sets if None
    wildcard_offsets_seq1 = set(wildcard_offsets_seq1 or [])
    wildcard_offsets_seq2 = set(wildcard_offsets_seq2 or [])

    distance, operations = levenshtein_with_wildcard(
        seq1, seq2, wildcard_offsets_seq1, wildcard_offsets_seq2, verbose=True
    )

    # For reporting, convert to a human-readable representation if needed
    seq1_repr = repr(seq1)
    seq2_repr = repr(seq2)
    
    if verbose:

        print(f"Comparing {seq1_repr} and {seq2_repr}")
        print(f"Wildcards in seq1: {sorted(wildcard_offsets_seq1)}")
        print(f"Wildcards in seq2: {sorted(wildcard_offsets_seq2)}")
        print(f"Edit distance: {distance}")
        print("\nMatch process:")

        for i, op in enumerate(operations):
            print(f"Step {i+1}: {op}")

    # Visual representation of the alignment
    i, j = 0, 0
    is_bytes = isinstance(seq1, bytes)

    if is_bytes:
        aligned_seq1 = bytearray()
        aligned_seq2 = bytearray()
        gap = ord("-")
    else:
        aligned_seq1 = ""
        aligned_seq2 = ""
        gap = "-"

    match_indicators = ""

    for op in operations:
        if (
            "Match:" in op
            or "Substitution:" in op
            or "Wildcard match:" in op
            or "Double wildcard:" in op
        ):
            if is_bytes:
                aligned_seq1.append(seq1[i])
                aligned_seq2.append(seq2[j])
            else:
                aligned_seq1 += seq1[i]
                aligned_seq2 += seq2[j]

            # Determine match indicator
            if "Wildcard match:" in op or "Double wildcard:" in op:
                match_indicators += "*"  # Wildcard match
            elif "Match:" in op:
                match_indicators += "|"  # Exact match
            else:
                match_indicators += "X"  # Substitution

            i += 1
            j += 1
        elif "Insertion:" in op:
            if is_bytes:
                aligned_seq1.append(gap)
                aligned_seq2.append(seq2[j])
            else:
                aligned_seq1 += gap
                aligned_seq2 += seq2[j]

            match_indicators += " "
            j += 1
        elif "Deletion:" in op:
            if is_bytes:
                aligned_seq1.append(seq1[i])
                aligned_seq2.append(gap)
            else:
                aligned_seq1 += seq1[i]
                aligned_seq2 += gap

            match_indicators += " "
            i += 1
            
    if verbose:

        print("\nAlignment:")
        if is_bytes:
            aligned_seq1 = bytes(aligned_seq1)
            aligned_seq2 = bytes(aligned_seq2)

        print(repr(aligned_seq1))
        print(match_indicators)
        print(repr(aligned_seq2))
        print("\nLegend:")
        print(
            "| = exact match, * = wildcard match, X = substitution, - = gap (insertion/deletion)"
        )

        # Summary of wildcard matches
        wildcard_matches = [
            op for op in operations if "Wildcard match:" in op or "Double wildcard:" in op
        ]
        if wildcard_matches:
            print("\nWildcard matches:")
            for match in wildcard_matches:
                print(f"- {match}")

    return distance, operations



def _get_relocs(object_file_path):
        # Relocs
        json_relocs = subprocess.run(
        [
            "llvm-readobj-19",
            "--elf-output-style=JSON",
            "--relocations",
            object_file_path
        ],
        capture_output=True,
        text=True,
        ).stdout
        json_relocs = json.loads(json_relocs)
        json_relocs = json_relocs[0]["Relocations"]
        json_relocs = [r["Relocation"] for d in json_relocs for r in d["Relocs"]]
        # Filter out .text
        json_relocs = [r for r in json_relocs if r["Symbol"]["Name"] != ".text"]
        return json_relocs

def trim(str, n):
    return "\n".join(str.splitlines()[n:])


def trim_objdump(str):
    return trim(str, 7)

def disassemble_bytes(byte_data, architecture, options):
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as temp_bin_file:
        temp_bin_file.write(byte_data)
        temp_bin_file_name = temp_bin_file.name

    disassembly = subprocess.run(
        [
            "objdump",
            "-D",
            "-b",
            "binary",
            "-m",
            architecture,
            "-M",
            options,
            temp_bin_file_name,
        ],
        capture_output=True,
        text=True,
    ).stdout
    disassembly = trim_objdump(disassembly)

    return disassembly

def _reloc_type2size(s):
    """Map x86_64 ELF relocation types to their byte sizes.
    
    Reference: x86-64 ELF ABI specification
    """
    # 1-byte relocations
    if s in ("R_X86_64_8", "R_X86_64_PC8"):
        return 1
    
    # 2-byte relocations
    if s in ("R_X86_64_16", "R_X86_64_PC16"):
        return 2
    
    # 4-byte relocations (most common)
    if s in (
        "R_X86_64_32",          # Direct 32-bit zero-extended
        "R_X86_64_32S",         # Direct 32-bit sign-extended
        "R_X86_64_PC32",        # PC-relative 32-bit
        "R_X86_64_PLT32",       # PLT 32-bit
        "R_X86_64_GOTPCREL",    # GOT PC-relative 32-bit
        "R_X86_64_GOTPCRELX",   # GOT PC-relative 32-bit (relaxable)
        "R_X86_64_REX_GOTPCRELX", # GOT PC-relative 32-bit (relaxable, REX prefix)
        "R_X86_64_GOTTPOFF",    # TLS GOT PC-relative 32-bit
        "R_X86_64_TPOFF32",     # TLS offset 32-bit
        "R_X86_64_DTPOFF32",    # TLS offset 32-bit (dynamic)
        "R_X86_64_TLSGD",       # TLS GD 32-bit
        "R_X86_64_TLSLD",       # TLS LD 32-bit
        "R_X86_64_GOTOFF64",    # Actually 4 bytes in practice for 32-bit offset
        "R_X86_64_GOT32",       # GOT entry 32-bit
        "R_X86_64_SIZE32",      # Size 32-bit
    ):
        return 4
    
    # 8-byte relocations
    if s in (
        "R_X86_64_64",          # Direct 64-bit
        "R_X86_64_PC64",        # PC-relative 64-bit
        "R_X86_64_GLOB_DAT",    # Global data (8 bytes)
        "R_X86_64_JUMP_SLOT",   # Jump slot (8 bytes)
        "R_X86_64_RELATIVE",    # Relative (8 bytes)
        "R_X86_64_IRELATIVE",   # Indirect relative (8 bytes)
        "R_X86_64_TPOFF64",     # TLS offset 64-bit
        "R_X86_64_DTPOFF64",    # TLS offset 64-bit (dynamic)
        "R_X86_64_DTPMOD64",    # TLS module ID 64-bit
        "R_X86_64_SIZE64",      # Size 64-bit
        "R_X86_64_GOT64",       # GOT entry 64-bit
        "R_X86_64_GOTPC64",     # GOT PC-relative 64-bit
        "R_X86_64_PLTOFF64",    # PLT offset 64-bit
    ):
        return 8
    
    # Unknown - log warning and default to 4 bytes (most common size)
    import logging
    logging.warning(f"Unknown reloc type '{s}', defaulting to 4 bytes")
    return 4


def _compute_relocs_byte_range(json_relocs):
    relocs_byte_range = [
        range(r["Offset"], r["Offset"] + _reloc_type2size(r["Type"]["Name"]))
        for r in json_relocs
    ]
    # Flatten relocs_byte_range
    relocs_byte_range = [i for r in relocs_byte_range for i in r]
    return relocs_byte_range


def predict(target_bytes, source, compiler, flags, disasm_arch, disasm_options):
    target_bytes = bytes.fromhex(target_bytes)
    compiled_relocs, compiled_bytes, compile_output, compiled_disassembly = compile(
        compiler, flags, source
    )
    target_disassembly = disassemble_bytes(target_bytes, disasm_arch, disasm_options)

    if compiled_bytes is not None:

        reloc_edit_distance, reloc_operations = print_match_summary(
            target_bytes,
            compiled_bytes,
            wildcard_offsets_seq2=_compute_relocs_byte_range(compiled_relocs),
        )
        print(f"reloc_edit_distance: {reloc_edit_distance}")
        print(f"reloc operations: {reloc_operations}")

        return (
            hexdump(compiled_bytes, result="return"),
            hexdump(target_bytes, result="return"),
            editdistance.eval(compiled_bytes, target_bytes),
            reloc_edit_distance,
            "\n".join(reloc_operations),
            compile_output,
            compiled_disassembly,
            compiled_relocs,
            target_disassembly,
        )
    else:
        return (
            "Compilation failed",
            hexdump(target_bytes, result="return"),
            -1,
            None,
            None,
            compile_output,
            compiled_disassembly,
            compiled_relocs,
            target_disassembly,
        )




def get_function_name_from_declarator(node, source: bytes) -> tuple[str, Node] | tuple[None, None]:
    """Recursively extract identifier from any declarator type."""
    if node is None:
        return None, None
    
    if node.type == "identifier":
        return source[node.start_byte:node.end_byte].decode(), node
    
    # Try the declarator field first (handles function_declarator, pointer_declarator, etc.)
    decl = node.child_by_field_name("declarator")
    if decl:
        return get_function_name_from_declarator(decl, source)
    
    # Fallback: search children for identifier
    for child in node.children:
        if child.type == "identifier":
            return source[child.start_byte:child.end_byte].decode(), child
    
    # Last resort: recurse into all children
    for child in node.children:
        result, found_node = get_function_name_from_declarator(child, source)
        if result:
            return result, found_node
    
    return None, None


def get_full_function_name(source_code: bytes, strict: bool = False) -> str | None:
    """
    Extract the name of the single full function definition in a C file.
    
    Args:
        source_code: C source code as bytes
        strict: If True, return None on any parse errors. If False, attempt recovery.
    
    Returns:
        Function name as string, or None if not found / parse failed
    """
    try:
        tree = parser.parse(source_code)
    except Exception as e:
        print(f"Parse failed: {e}")
        return None
    
    if tree is None or tree.root_node is None:
        return None
    
    if strict and tree.root_node.has_error:
        return None
    
    function_names = []
    
    for node in tree.root_node.children:
        if node.type == "ERROR":
            continue
        
        if node.type == "function_definition":
            declarator = node.child_by_field_name("declarator")
            
            # In strict mode, skip functions with any errors
            # In non-strict mode, only skip if the declarator itself has errors
            # (allows extracting names even if the function body has parse errors)
            if strict and node.has_error:
                continue
            if declarator is not None and declarator.has_error:
                continue
            
            name, _ = get_function_name_from_declarator(declarator, source_code)
            if name:
                function_names.append(name)
    
    if len(function_names) == 0:
        return None
    elif len(function_names) == 1:
        return function_names[0]
    else:
        # Multiple definitions found — return first, or raise, depending on your needs
        print(f"Warning: found {len(function_names)} function definitions: {function_names}")
        return function_names[0]



def replace_function_name(source_code: bytes, new_function_name: str, strict: bool = False) -> tuple[str, str | None]:
    """
    Replace the function name in a C source file with a new name.
    
    Args:
        source_code: C source code as bytes
        new_function_name: The new function name to use
        strict: If True, return None on any parse errors. If False, attempt recovery.
    
    Returns:
        Tuple of (new_source_code, old_function_name). If no function found, returns
        (original_source_code, None). Returns None only on parse failure.
    """
    try:
        tree = parser.parse(source_code)
    except Exception as e:
        print(f"Parse failed: {e}")
        return None
    
    if tree is None or tree.root_node is None:
        return None
    
    if strict and tree.root_node.has_error:
        return None

    function_names = []
    
    for node in tree.root_node.children:
        if node.type == "ERROR":
            continue
        
        if node.type == "function_definition":
            declarator = node.child_by_field_name("declarator")
            
            # In strict mode, skip functions with any errors
            # In non-strict mode, only skip if the declarator itself has errors
            # (allows extracting names even if the function body has parse errors)
            if node.has_error:
                continue
            if declarator is not None and declarator.has_error:
                continue
            
            name, declarator_node = get_function_name_from_declarator(declarator, source_code)
            if name:
                function_names.append((name, declarator_node))
    
    if len(function_names) == 0:
        return source_code.decode(), None
    else: 
        if len(function_names) > 1: 
            print(f"Warning: found {len(function_names)} function definitions, only replacing the first one")
        old_name, declarator_node = function_names[0]
        new_source_code = source_code[:declarator_node.start_byte] + new_function_name.encode() + source_code[declarator_node.end_byte:]
        return new_source_code.decode(), old_name
    