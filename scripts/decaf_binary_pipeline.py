"""
Pipeline for decompiling binaries with Ghidra and extracting useful functions.

Uses tree-sitter-c to robustly parse Ghidra's decompiled output (which includes
non-standard types like undefined8, ulong, etc.) and filters out boilerplate:
PLT stubs, runtime init/fini, libc wrappers, halt_baddata thunks, and empty
unreachable-block functions.

Supports both stripped and unstripped binaries:
  - Stripped: all user functions are named FUN_XXXXXXXX by Ghidra.
    We keep only FUN_* names and skip trivial ones.
  - Unstripped: user functions keep their original names.
    We keep everything that isn't ELF boilerplate or a libc thunk.
  - Auto-detect: if the .c file contains FUN_* definitions, treat as stripped.
"""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

import tree_sitter_c as tsc
from tree_sitter import Language, Parser

EXPORT_SCRIPT = Path("/workspaces/decompile_search/src/GhidraFunctionCPPExporter/export.bash")

C_LANGUAGE = Language(tsc.language())

# ELF/runtime boilerplate that is never user code, regardless of strip status
BOILERPLATE_NAMES: set[str] = {
    "_DT_INIT", "_DT_FINI", "_INIT_0", "_FINI_0",
    "_init", "_fini", "_start",
    "__libc_start_main", "__gmon_start__", "__cxa_finalize",
    "__stack_chk_fail", "_ITM_deregisterTMCloneTable",
    "_ITM_registerTMCloneTable", "entry",
    "__do_global_dtors_aux", "frame_dummy",
    "register_tm_clones", "deregister_tm_clones",
    "processEntry",
}

# Prefixes that always indicate runtime/linker boilerplate
BOILERPLATE_PREFIXES: tuple[str, ...] = (
    "_DT_", "_INIT_", "_FINI_",
    "__libc_", "__gmon_", "__cxa_", "__stack_chk",
    "_ITM_", "__do_global", "__x86.",
)

KNOWN_LIBC_NAMES: set[str] = {
    "puts", "printf", "fprintf", "sprintf", "snprintf", "vprintf", "vfprintf",
    "scanf", "fscanf", "sscanf",
    "strcmp", "strncmp", "strcpy", "strncpy", "strcat", "strncat", "strlen",
    "strstr", "strchr", "strrchr", "strtok",
    "malloc", "calloc", "realloc", "free",
    "fopen", "fclose", "fread", "fwrite", "fgets", "fputs", "fseek", "ftell",
    "fflush", "feof", "ferror", "rewind",
    "atoi", "atol", "atof", "strtol", "strtoul", "strtod",
    "memcpy", "memset", "memmove", "memcmp",
    "syscall", "system", "exit", "abort", "_exit",
    "read", "write", "open", "close", "lseek", "dup", "dup2", "pipe",
    "getenv", "setenv", "signal", "raise",
    "socket", "connect", "bind", "listen", "accept",
    "send", "recv", "sendto", "recvfrom",
    "fork", "execve", "execvp", "waitpid", "getpid", "getppid",
    "sleep", "usleep", "nanosleep",
    "perror", "strerror",
    "mmap", "munmap", "mprotect", "brk", "sbrk",
    "ioctl", "fcntl", "select", "poll",
    "getuid", "getgid", "setuid", "setgid",
    "time", "clock", "gettimeofday",
}


@dataclass
class DecompiledFunction:
    name: str
    return_type: str
    signature: str
    body: str
    full_text: str
    leading_comments: str
    start_line: int
    end_line: int


def _make_parser() -> Parser:
    parser = Parser(C_LANGUAGE)
    return parser


def _extract_function_name(declarator_node) -> str | None:
    """Walk the declarator subtree to find the function's identifier."""
    if declarator_node is None:
        return None
    if declarator_node.type == "identifier":
        return declarator_node.text.decode()
    for child in declarator_node.children:
        result = _extract_function_name(child)
        if result is not None:
            return result
    return None


def _get_leading_comments(source_bytes: bytes, func_start: int) -> str:
    """Grab // comment lines immediately preceding a function definition."""
    preceding = source_bytes[:func_start].decode(errors="replace")
    lines = preceding.rstrip("\n").split("\n")

    comment_lines: list[str] = []
    for line in reversed(lines):
        stripped = line.strip()
        if stripped.startswith("//"):
            comment_lines.append(line)
        elif stripped == "":
            continue
        else:
            break
    comment_lines.reverse()
    return "\n".join(comment_lines)


def _body_text(func_node, source_bytes: bytes) -> str:
    """Extract just the compound_statement (body) text of a function."""
    for child in func_node.children:
        if child.type == "compound_statement":
            return source_bytes[child.start_byte : child.end_byte].decode(errors="replace")
    return ""


def _is_trivial_body(body: str) -> bool:
    """Return True if the function body is trivially useless.

    Catches:
      - empty bodies / bare return
      - halt_baddata() thunks (bad instruction data)
      - PLT stubs like (*(code *)(undefined *)0x0)()
      - single-call wrappers that just call themselves (libc thunks)
    """
    stripped = re.sub(r"//[^\n]*", "", body)
    stripped = re.sub(r"/\*.*?\*/", "", stripped, flags=re.DOTALL)
    stripped = stripped.replace("{", "").replace("}", "").strip()

    statements = [s.strip() for s in stripped.split(";") if s.strip()]

    if not statements:
        return True

    if all(s == "return" for s in statements):
        return True

    if any("halt_baddata" in s for s in statements):
        return True

    if any("(*(code *)" in s for s in statements):
        return True

    return False


def _is_libc_wrapper(name: str, body: str) -> bool:
    """Detect Ghidra libc wrappers that just forward to the real symbol."""
    if name not in KNOWN_LIBC_NAMES:
        return False
    stripped = re.sub(r"//[^\n]*", "", body)
    stripped = re.sub(r"/\*.*?\*/", "", stripped, flags=re.DOTALL)
    return name + "(" in stripped


def _is_boilerplate_name(name: str) -> bool:
    """Return True if the name is ELF/runtime boilerplate regardless of strip status."""
    if name in BOILERPLATE_NAMES:
        return True
    return any(name.startswith(p) for p in BOILERPLATE_PREFIXES)


def _is_boilerplate_wrapper(body: str) -> bool:
    """Detect FUN_ functions that are thin wrappers around a single runtime/libc call.

    In stripped binaries, Ghidra sometimes emits FUN_ wrappers for things like
    __cxa_finalize(), __gmon_start__(), etc. These are not real user code.
    """
    cleaned = re.sub(r"//[^\n]*", "", body)
    cleaned = re.sub(r"/\*.*?\*/", "", cleaned, flags=re.DOTALL)
    cleaned = cleaned.replace("{", "").replace("}", "").strip()

    statements = [s.strip() for s in cleaned.split(";") if s.strip()]
    non_return = [s for s in statements if s != "return"]

    if len(non_return) != 1:
        return False

    call = non_return[0]
    for bp_name in BOILERPLATE_NAMES:
        if bp_name + "(" in call:
            return True
    for prefix in BOILERPLATE_PREFIXES:
        if prefix in call:
            return True

    return False


def _detect_stripped(source_bytes: bytes, tree) -> bool:
    """Heuristic: if the file has any FUN_XXXXXXXX definitions, the binary was stripped."""
    fun_re = re.compile(rb"\bFUN_[0-9a-fA-F]{8,}\b")
    return bool(fun_re.search(source_bytes))


def _collect_all_func_defs(tree, source_bytes: bytes) -> list[tuple]:
    """Walk tree and collect (node, name) for every function_definition."""
    results = []

    def visit(node):
        if node.type == "function_definition":
            decl = node.child_by_field_name("declarator")
            name = _extract_function_name(decl)
            if name is not None:
                results.append((node, name))
        for child in node.children:
            visit(child)

    visit(tree.root_node)
    return results


def _build_function(
    node, name: str, source_bytes: bytes
) -> DecompiledFunction:
    """Build a DecompiledFunction from a tree-sitter node."""
    body = _body_text(node, source_bytes)
    ret_type_node = node.child_by_field_name("type")
    return_type = ret_type_node.text.decode() if ret_type_node else ""

    full_text = source_bytes[node.start_byte : node.end_byte].decode(errors="replace")
    sig_end = full_text.find("{")
    signature = full_text[:sig_end].strip() if sig_end != -1 else full_text.split("\n")[0]

    leading_comments = _get_leading_comments(source_bytes, node.start_byte)

    return DecompiledFunction(
        name=name,
        return_type=return_type,
        signature=signature,
        body=body,
        full_text=full_text,
        leading_comments=leading_comments,
        start_line=node.start_point[0] + 1,
        end_line=node.end_point[0] + 1,
    )


def get_all_functions_decompiled(
    decompiled_file_path: str,
    stripped: bool | None = None,
    skip_trivial: bool = True,
) -> list[DecompiledFunction]:
    """Parse a Ghidra-decompiled .c file and return useful function objects.

    Args:
        decompiled_file_path: Path to the Ghidra-exported .c file.
        stripped: Whether the source binary was stripped.
            - ``True``:  keep only ``FUN_*`` functions (Ghidra's auto-names).
            - ``False``: keep all functions except ELF boilerplate and libc thunks.
            - ``None`` (default): auto-detect by checking for ``FUN_*`` names.
        skip_trivial: If True, filter out empty bodies, halt_baddata thunks,
            PLT stubs, and libc wrappers.

    Returns:
        List of ``DecompiledFunction`` for every function passing the filters.
    """
    source_path = Path(decompiled_file_path)
    source_bytes = source_path.read_bytes()

    parser = _make_parser()
    tree = parser.parse(source_bytes)

    if stripped is None:
        stripped = _detect_stripped(source_bytes, tree)

    all_defs = _collect_all_func_defs(tree, source_bytes)
    functions: list[DecompiledFunction] = []

    for node, name in all_defs:
        if stripped:
            if not name.startswith("FUN_"):
                continue
        else:
            if _is_boilerplate_name(name):
                continue
            if name in KNOWN_LIBC_NAMES:
                body = _body_text(node, source_bytes)
                if _is_libc_wrapper(name, body):
                    continue

        body = _body_text(node, source_bytes)

        if skip_trivial:
            if _is_trivial_body(body):
                continue
            if _is_boilerplate_wrapper(body):
                continue

        functions.append(_build_function(node, name, source_bytes))

    return functions


def declaration_to_address(name: str) -> str:
    addr_str = re.sub(r'^FUN_', '0x', name)
    if not addr_str:    
        raise ValueError(f"Invalid function name: {name}")
    return addr_str 


def run_ghidra_export(
    binary_path: str,
    output_dir: str | None = None,
    base_name: str | None = None,
    export_header: bool = False,
    fun_hex_address: str | None = None,
    create_function_ranges: bool = False,
    address_set_str: str | None = None,
    force_function_entries: str | None = None,
) -> tuple[Path, Path]:
    """Run the Ghidra exporter on a binary and return (.c, .h) paths.

    Args:
        create_function_ranges: If True, also emit ``{base_name}_function_ranges.json``
            with entry point, body min/max, and size for every exported function.
        address_set_str: Optional Ghidra address set filter, e.g. ``"0x10000-0x10a4d"``
            to restrict analysis to a specific range (useful for .o files where Ghidra
            may incorrectly analyze non-code sections).
        force_function_entries: Comma-separated hex addresses to force-create functions
            at in Ghidra (e.g. from .eh_frame FDEs for stripped .o files).
    """
    binary = Path(binary_path).resolve()
    if not binary.is_file():
        raise FileNotFoundError(f"Binary not found: {binary}")

    out_dir = Path(output_dir) if output_dir else binary.parent / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    stem = base_name or binary.stem

    header_file_arg = "true" if export_header else "false"
    ranges_file_arg = "true" if create_function_ranges else "false"

    cmd = [
        str(EXPORT_SCRIPT), str(binary),
        "output_dir", str(out_dir),
        "base_name", stem,
        "create_header_file", header_file_arg,
        "create_function_ranges_file", ranges_file_arg,
    ]
    if address_set_str:
        cmd.extend(["address_set_str", address_set_str])
    if force_function_entries:
        cmd.extend(["force_function_entries", force_function_entries])

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if result.returncode != 0:
        raise RuntimeError(
            f"Ghidra export failed (exit {result.returncode}):\n{result.stderr}"
        )

    c_file = out_dir / f"{stem}.c"
    h_file = out_dir / f"{stem}.h" if export_header else None
    if not c_file.exists():
        raise FileNotFoundError(f"Expected C output not found: {c_file}")
    if export_header and not h_file.exists():
        raise FileNotFoundError(f"Expected header output not found: {h_file}")

    return c_file, h_file


def decaf_binary_pipeline(
    binary_path: str,
    output_dir: str | None = None,
    base_name: str | None = None,
    stripped: bool | None = None,
    create_function_ranges: bool = False,
) -> list[DecompiledFunction]:
    """End-to-end pipeline: decompile a binary and extract useful functions.

    1. Runs Ghidra headless export via ``export.bash``
    2. Parses the decompiled .c file with tree-sitter
    3. Filters to user functions, skipping trivial/boilerplate ones

    For stripped binaries (``stripped=True`` or auto-detected), keeps only
    ``FUN_*`` functions. For unstripped binaries, keeps all functions that
    aren't ELF boilerplate or libc thunks.

    Returns:
        List of ``DecompiledFunction`` objects for the interesting functions.
    """
    c_file, _ = run_ghidra_export(
        binary_path,
        output_dir=output_dir,
        base_name=base_name,
        export_header=True,
        create_function_ranges=create_function_ranges,
    )
    return get_all_functions_decompiled(str(c_file), stripped=stripped)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(
        description="Extract useful functions from a Ghidra-decompiled .c file or a raw binary."
    )
    ap.add_argument("target", help="Path to a .c decompilation or a raw binary")
    ap.add_argument(
        "--stripped", choices=["yes", "no", "auto"], default="auto",
        help="Whether the binary is stripped (default: auto-detect from FUN_* names)",
    )
    args = ap.parse_args()

    stripped_flag: bool | None = {"yes": True, "no": False, "auto": None}[args.stripped]

    if args.target.endswith(".c"):
        funcs = get_all_functions_decompiled(args.target, stripped=stripped_flag)
    else:
        funcs = decaf_binary_pipeline(args.target, stripped=stripped_flag)

    print(f"Found {len(funcs)} useful function(s)  [stripped={stripped_flag!r}]\n")
    for fn in funcs:
        print(f"{'='*60}")
        print(f"  {fn.name}  (lines {fn.start_line}-{fn.end_line})")
        print(f"{'='*60}")
        if fn.leading_comments:
            print(fn.leading_comments)
        print(fn.full_text)
        print()
