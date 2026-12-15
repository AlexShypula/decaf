"""
Per-function header extraction from full-binary Ghidra decompilation output.

Given a full-binary .h + .c from Ghidra, produces per-function
``{"header": str, "source": str}`` dicts matching the ExeBench training data
format. Filters out ELF metadata, unused globals, unused function declarations,
and keeps only the typedefs/declarations a specific function actually needs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from scripts.decaf_binary_pipeline import (
    DecompiledFunction,
    get_all_functions_decompiled,
)

# ── ELF / linker metadata blocklist ─────────────────────────────────────────

ELF_METADATA_NAMES: set[str] = {
    "eh_frame_hdr", "Peh_frame_hdr",
    "fde_table_entry", "Pfde_table_entry",
    "NoteAbiTag", "PNoteAbiTag",
    "GnuBuildId", "PGnuBuildId",
    "NoteGnuProperty_4", "PNoteGnuProperty_4",
    "NoteGnuPropertyElement_4", "PNoteGnuPropertyElement_4",
}

ELF_METADATA_PREFIXES: tuple[str, ...] = (
    "Elf64_", "Elf32_", "Elf_",
    "PElf64_", "PElf32_", "PElf_",
)


def _is_elf_metadata(name: str) -> bool:
    if name in ELF_METADATA_NAMES:
        return True
    return any(name.startswith(p) for p in ELF_METADATA_PREFIXES)


# ── Section banners (match ExeBench training data) ──────────────────────────

DATA_TYPES_BANNER = (
    "//==============================================================================\n"
    "// DATA TYPES                                                                \n"
    "// These types were decompiled from the binary and may not match original source\n"
    "//=============================================================================="
)

FUNC_DECL_BANNER = (
    "//==============================================================================\n"
    "// FUNCTION DECLARATIONS                                                     \n"
    "// These function prototypes were extracted from binary analysis             \n"
    "//=============================================================================="
)

GLOBAL_VAR_BANNER = (
    "//==============================================================================\n"
    "// GLOBAL VARIABLES                                                          \n"
    "// These global variables were referenced in the decompiled functions        \n"
    "//=============================================================================="
)

IMPLEMENTATION_BANNER = (
    "//==============================================================================\n"
    "// FUNCTION IMPLEMENTATIONS                                                  \n"
    "// Decompiled code from the binary                                           \n"
    "//=============================================================================="
)

# ── C keywords to ignore during identifier extraction ───────────────────────

_C_KEYWORDS: set[str] = {
    "typedef", "unsigned", "signed", "long", "short", "int", "char",
    "void", "float", "double", "struct", "enum", "union", "const",
    "volatile", "static", "extern", "register", "auto", "inline",
    "if", "else", "while", "do", "for", "switch", "case", "default",
    "break", "continue", "return", "goto", "sizeof", "true", "false",
    "NULL",
}

# ── Data structures ─────────────────────────────────────────────────────────


@dataclass
class TypedefEntry:
    line: str
    defined_names: set[str]
    all_identifiers: set[str]


@dataclass
class ParsedHeader:
    boilerplate_block: str
    boilerplate_names: set[str]
    extra_typedefs: list[TypedefEntry]
    func_declarations: dict[str, str]
    global_variables: dict[str, str]


# ── Header parsing ──────────────────────────────────────────────────────────


def _split_at_endif(header_text: str) -> tuple[str, str]:
    """Split header into boilerplate block (through last #endif) and remainder."""
    lines = header_text.split("\n")
    endif_idx = None
    for i, line in enumerate(lines):
        if line.strip() == "#endif":
            endif_idx = i

    if endif_idx is None:
        return "", header_text

    boilerplate = "\n".join(lines[: endif_idx + 1])
    remainder = "\n".join(lines[endif_idx + 1 :])
    return boilerplate, remainder


def _extract_names_from_boilerplate(boilerplate: str) -> set[str]:
    """Collect all typedef names defined in the boilerplate block."""
    names: set[str] = set()
    for line in boilerplate.split("\n"):
        stripped = line.strip()
        if stripped.startswith("typedef"):
            m = re.search(r"(\w+)\s*;", stripped)
            if m:
                names.add(m.group(1))
    return names


def _parse_typedef(line: str) -> TypedefEntry | None:
    """Parse a single-line typedef into a TypedefEntry."""
    stripped = line.strip()
    if not stripped.startswith("typedef") or not stripped.endswith(";"):
        return None
    if "{" in stripped:
        return None

    all_idents = set(re.findall(r"\b([A-Za-z_]\w*)\b", stripped)) - _C_KEYWORDS

    inner = stripped[len("typedef") :].rstrip(";").strip()
    parts = inner.split(",")
    defined: set[str] = set()
    for part in parts:
        tokens = re.findall(r"\b(\w+)\b", part.strip())
        if tokens:
            defined.add(tokens[-1])

    return TypedefEntry(line=stripped, defined_names=defined, all_identifiers=all_idents)


def _find_section_start(text: str, marker: str) -> int | None:
    idx = text.find(marker)
    return idx if idx != -1 else None


def _parse_extra_types_zone(zone_text: str) -> list[TypedefEntry]:
    """Parse the zone between boilerplate and FUNCTION DECLARATIONS banner.

    Extracts single-line typedefs only. Multi-line struct/enum bodies are
    skipped entirely — we only include flat typedef lines to match ExeBench.
    """
    entries: list[TypedefEntry] = []
    lines = zone_text.split("\n")
    i = 0
    while i < len(lines):
        line = lines[i].strip()

        if line.startswith("struct ") and "{" in line:
            while i < len(lines) and "};" not in lines[i]:
                i += 1
            i += 1
            continue

        if line.startswith("struct ") and i + 1 < len(lines) and "{" in lines[i + 1]:
            while i < len(lines) and "};" not in lines[i]:
                i += 1
            i += 1
            continue

        if re.match(r"typedef\s+enum\s+", line) and "{" in line:
            while i < len(lines) and not re.search(r"\}\s*\w+\s*;", lines[i]):
                i += 1
            i += 1
            continue

        if line.startswith("typedef"):
            entry = _parse_typedef(line)
            if entry is not None:
                is_elf = any(_is_elf_metadata(n) for n in entry.defined_names)
                if not is_elf:
                    entries.append(entry)

        i += 1

    return entries


def _parse_func_declarations(section_text: str) -> dict[str, str]:
    """Parse function declaration lines, deduplicating by name (keep shorter)."""
    decls: dict[str, str] = {}
    for line in section_text.split("\n"):
        stripped = line.strip()
        if not stripped or stripped.startswith("//"):
            continue
        m = re.search(r"\b(\w+)\s*\(", stripped)
        if m:
            name = m.group(1)
            if name not in decls or len(stripped) < len(decls[name]):
                decls[name] = stripped
    return decls


def _parse_global_variables(section_text: str) -> dict[str, str]:
    """Parse global variable declaration lines."""
    globs: dict[str, str] = {}
    for line in section_text.split("\n"):
        stripped = line.strip()
        if not stripped or stripped.startswith("//"):
            continue
        m = re.search(r"\b(\w+)\s*;", stripped)
        if m:
            name = m.group(1)
            globs[name] = stripped
    return globs


def parse_ghidra_header(header_text: str) -> ParsedHeader:
    """Parse a full-binary Ghidra .h file into structured sections."""
    boilerplate, remainder = _split_at_endif(header_text)
    boilerplate_names = _extract_names_from_boilerplate(boilerplate)

    func_decl_marker = "FUNCTION DECLARATIONS"
    global_var_marker = "GLOBAL VARIABLES"

    func_start = _find_section_start(remainder, func_decl_marker)
    global_start = _find_section_start(remainder, global_var_marker)

    if func_start is not None:
        types_zone = remainder[:func_start]
        banner_end = remainder.find("\n", func_start)
        while banner_end < len(remainder) and remainder[banner_end : banner_end + 3] in (
            "\n//",
            "\n\n",
        ):
            next_nl = remainder.find("\n", banner_end + 1)
            if next_nl == -1:
                break
            if remainder[banner_end + 1 : banner_end + 3] == "//":
                banner_end = next_nl
            else:
                break
        banner_end += 1

        if global_start is not None:
            func_decl_zone = remainder[banner_end:global_start]
            glob_banner_end = remainder.find("\n", global_start)
            while glob_banner_end < len(remainder) and remainder[
                glob_banner_end : glob_banner_end + 3
            ] in ("\n//", "\n\n"):
                next_nl = remainder.find("\n", glob_banner_end + 1)
                if next_nl == -1:
                    break
                if remainder[glob_banner_end + 1 : glob_banner_end + 3] == "//":
                    glob_banner_end = next_nl
                else:
                    break
            glob_banner_end += 1
            global_zone = remainder[glob_banner_end:]
        else:
            func_decl_zone = remainder[banner_end:]
            global_zone = ""
    else:
        types_zone = remainder
        func_decl_zone = ""
        global_zone = ""

    extra_typedefs = _parse_extra_types_zone(types_zone)
    func_declarations = _parse_func_declarations(func_decl_zone)
    global_variables = _parse_global_variables(global_zone)

    return ParsedHeader(
        boilerplate_block=boilerplate,
        boilerplate_names=boilerplate_names,
        extra_typedefs=extra_typedefs,
        func_declarations=func_declarations,
        global_variables=global_variables,
    )


# ── Dependency scanning ─────────────────────────────────────────────────────


def _extract_identifiers(text: str) -> set[str]:
    """Extract all non-keyword C identifiers from text."""
    return set(re.findall(r"\b([A-Za-z_]\w*)\b", text)) - _C_KEYWORDS


def _find_callees(func_text: str, known_decls: dict[str, str]) -> set[str]:
    """Find function names called in the body that have declarations."""
    call_candidates = set(re.findall(r"\b(\w+)\s*\(", func_text))
    return call_candidates & set(known_decls.keys())


def _find_referenced_globals(func_text: str, known_globals: dict[str, str]) -> set[str]:
    """Find global variable names that appear in the function text."""
    referenced: set[str] = set()
    for name in known_globals:
        if re.search(r"\b" + re.escape(name) + r"\b", func_text):
            referenced.add(name)
    return referenced


def _collect_needed_types(
    func_text: str,
    callee_decls: dict[str, str],
    global_decls: dict[str, str],
    extra_typedefs: list[TypedefEntry],
    boilerplate_names: set[str],
) -> list[TypedefEntry]:
    """Determine which extra typedefs a function needs.

    Collects identifiers from the function body, callee signatures, and
    referenced global declarations, then does transitive resolution through
    typedef chains.
    """
    needed_idents: set[str] = _extract_identifiers(func_text)

    for decl_line in callee_decls.values():
        needed_idents |= _extract_identifiers(decl_line)

    for glob_line in global_decls.values():
        needed_idents |= _extract_identifiers(glob_line)

    name_to_entry: dict[str, TypedefEntry] = {}
    for entry in extra_typedefs:
        for name in entry.defined_names:
            name_to_entry[name] = entry

    selected: set[int] = set()
    changed = True
    while changed:
        changed = False
        for i, entry in enumerate(extra_typedefs):
            if i in selected:
                continue
            if entry.defined_names & needed_idents:
                selected.add(i)
                needed_idents |= entry.all_identifiers
                changed = True

    return [extra_typedefs[i] for i in sorted(selected)]


# ── Header + source assembly ────────────────────────────────────────────────


def build_per_function_header(
    func_name: str,
    func: DecompiledFunction,
    parsed: ParsedHeader,
) -> str:
    """Build a filtered header string for a single function."""
    callees = _find_callees(func.full_text, parsed.func_declarations)
    callee_decls = {n: parsed.func_declarations[n] for n in callees}

    ref_globals = _find_referenced_globals(func.full_text, parsed.global_variables)
    ref_global_decls = {n: parsed.global_variables[n] for n in ref_globals}

    needed_typedefs = _collect_needed_types(
        func.full_text,
        callee_decls,
        ref_global_decls,
        parsed.extra_typedefs,
        parsed.boilerplate_names,
    )

    parts: list[str] = []

    # 1. Boilerplate block (always)
    parts.append(parsed.boilerplate_block)

    # 2. Extra typedefs (if any)
    if needed_typedefs:
        parts.append("")
        for entry in needed_typedefs:
            parts.append(entry.line)

    # 3. Function declarations
    if callee_decls:
        parts.append("")
        parts.append("")
        parts.append("")
        parts.append(FUNC_DECL_BANNER)
        parts.append("")
        for name in sorted(callee_decls):
            parts.append(callee_decls[name])

    # 4. Global variables
    if ref_global_decls:
        parts.append("")
        parts.append(GLOBAL_VAR_BANNER)
        parts.append("")
        for name in sorted(ref_global_decls):
            parts.append(ref_global_decls[name])

    return "\n".join(parts)


def _build_source_block(func: DecompiledFunction) -> str:
    """Wrap a function's text in the IMPLEMENTATION banner."""
    parts: list[str] = []
    parts.append("")
    parts.append("")
    parts.append("")
    parts.append("")
    parts.append(IMPLEMENTATION_BANNER)
    parts.append("")
    parts.append("")
    if func.leading_comments:
        parts.append(func.leading_comments)
        parts.append("")
    parts.append(func.full_text)
    parts.append("")
    parts.append("")
    return "\n".join(parts)


# ── Public API ──────────────────────────────────────────────────────────────


def extract_per_function_pair(
    func_name: str,
    func: DecompiledFunction,
    parsed: ParsedHeader,
) -> dict[str, str]:
    """Produce a ``{"header": str, "source": str}`` dict for one function."""
    header = build_per_function_header(func_name, func, parsed)
    source = _build_source_block(func)
    return {"header": header, "source": source}


def extract_all_function_pairs(
    c_path: str,
    h_path: str,
    stripped: bool | None = None,
) -> dict[str, dict[str, str]]:
    """Batch extraction: returns ``{func_name: {"header": ..., "source": ...}, ...}``."""
    header_text = Path(h_path).read_text(errors="replace")
    parsed = parse_ghidra_header(header_text)

    functions = get_all_functions_decompiled(c_path, stripped=stripped)

    result: dict[str, dict[str, str]] = {}
    for func in functions:
        result[func.name] = extract_per_function_pair(func.name, func, parsed)

    return result
