#!/usr/bin/env python
"""
End-to-end pipeline for decompiling a stripped/unstripped binary and improving
the decompilation with an LLM.

Stages (can be run individually or all at once):
  prepare  – Ghidra decompile → per-function extraction → dummy ExeBench JSONL
  infer    – VLLM inference → N candidate generations per function
  evaluate – compile each candidate, extract bytes, compute distances
  rerank   – log-prob / byte-dist / neural reranking → ranked output

Usage:
  python scripts/decaf_e2e_pipeline.py --config pipeline_config.yaml
  python scripts/decaf_e2e_pipeline.py --config pipeline_config.yaml --stage prepare
"""

import os
os.environ["MKL_THREADING_LAYER"] = "GNU"

import argparse
import copy
import json
import logging
import sys
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from tqdm import tqdm

logger = logging.getLogger(__name__)


# ── Ghidra → GCC sanitiser ──────────────────────────────────────────────────

import re as _re

_GHIDRA_CALLING_CONVENTIONS = _re.compile(
    r'\b(__regparm[0-9]+|__fastcall|__cdecl|__stdcall|__thiscall|'
    r'__usercall|__userpurge|__spoils)\b'
)
_GHIDRA_PROCESSENTRY = _re.compile(r'\bprocessEntry\s+')

_GHIDRA_UNDEFINED_PREAMBLE = """\
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#ifndef _GHIDRA_TYPES_DEFINED
#define _GHIDRA_TYPES_DEFINED
typedef uint8_t  undefined;
typedef uint16_t undefined2;
typedef uint32_t undefined4;
typedef uint64_t undefined8;
typedef uint8_t  byte;
typedef uint16_t word;
typedef uint32_t dword;
typedef uint64_t qword;
typedef int32_t  bool32;
#endif
"""


_GHIDRA_STDIO_REDECL = _re.compile(
    r'^[^\n]*\b(stderr|stdout|stdin)\b[^\n]*;\s*$',
    _re.MULTILINE,
)
_GHIDRA_IOFILE_TYPEDEF = _re.compile(
    r'^typedef\s+struct\s+_IO_FILE\b.*$', _re.MULTILINE
)
_GHIDRA_SIZE_T_TYPEDEF = _re.compile(
    r'^typedef\s+.*\bsize_t\s*;.*$', _re.MULTILINE
)
_GHIDRA_FILE_TYPEDEF = _re.compile(
    r'^typedef\s+.*\bFILE\s*;.*$', _re.MULTILINE
)
_GHIDRA_SYSTEM_TYPEDEF = _re.compile(
    r'^typedef\s+(?:union|struct)\s+'
    r'(?:pthread_mutex_t|pthread_t|pthread_cond_t|pthread_attr_t'
    r'|pthread_mutexattr_t|pthread_condattr_t|pthread_rwlock_t'
    r'|pthread_rwlockattr_t|pthread_key_t|pthread_once_t'
    r'|pthread_barrier_t|pthread_barrierattr_t|pthread_spinlock_t'
    r'|_IO_FILE|__sigset_t|__jmp_buf_tag|tm|timespec|timeval'
    r'|sockaddr\w*|in_addr|hostent|servent|addrinfo|DIR|dirent'
    r'|stat|iovec|msghdr|cmsghdr|pollfd|sigaction|Elf\d+_\w+)'
    r'\b.*$',
    _re.MULTILINE
)


def _sanitize_ghidra_for_gcc(text: str, use_full_headers: bool = True) -> str:
    """Remove Ghidra-specific annotations that GCC cannot parse.

    When ``use_full_headers`` is True (O2 / default), also strips
    ``_IO_FILE`` and ``FILE`` typedefs plus ``stderr``/``stdout``/``stdin``
    redeclarations — these conflict with ``<stdio.h>`` which is included.

    When False (O0), only strips ``size_t`` retypedefs (conflicts with
    ``<stddef.h>``) and calling-convention noise.  ``FILE`` / ``_IO_FILE``
    typedefs are *kept* because ``<stdio.h>`` is not included and the code
    needs Ghidra's own definitions.
    """
    text = _GHIDRA_CALLING_CONVENTIONS.sub('', text)
    text = _GHIDRA_PROCESSENTRY.sub('', text)
    text = _GHIDRA_SIZE_T_TYPEDEF.sub('', text)
    if use_full_headers:
        text = _GHIDRA_STDIO_REDECL.sub('', text)
        text = _GHIDRA_IOFILE_TYPEDEF.sub('', text)
        text = _GHIDRA_FILE_TYPEDEF.sub('', text)
        text = _GHIDRA_SYSTEM_TYPEDEF.sub('', text)
    return text


def _prepend_ghidra_type_preamble(deps: str) -> str:
    """Prepend typedefs for Ghidra pseudo-types (undefined4, etc.) and
    standard headers (stddef.h for NULL, stdio.h for FILE/stderr) when
    Ghidra types appear in *deps* or the source uses NULL/FILE/stderr."""
    needs = any(kw in deps for kw in ("undefined", "NULL", "FILE", "stderr"))
    if needs:
        return _GHIDRA_UNDEFINED_PREAMBLE + deps
    return deps


# ── Dummy ExeBench row construction ─────────────────────────────────────────

def make_dummy_exebench_row(
    func_name: str,
    per_function_pair: Dict[str, str],
    func_signature: str = "",
    binary_path: str = "",
    original_func_bytes: Optional[List[int]] = None,
    function_range: Optional[Dict[str, Any]] = None,
    decompile_column: str = "strip_decompile_-O0",
) -> Dict[str, Any]:
    """Build a dict that looks like an ExeBench dataset row.

    The returned row is compatible with ``ExebenchEvaluator``, ``inference.py``,
    ``evaluator.py``, and ``eval_rerank.py``.  Fields that don't apply to
    arbitrary binaries (I/O pairs, exe wrappers) are set to ``None`` so the
    evaluator gracefully skips execution tests.

    Args:
        func_name: Name of the function (``FUN_XXXXXXXX`` for stripped).
        per_function_pair: ``{"header": str, "source": str}`` from
            ``per_function_header.extract_per_function_pair``.
        func_signature: Full C signature string.
        binary_path: Path to the original binary (used as cache key).
        original_func_bytes: Raw bytes of the function from the original binary
            (as a list of ints), extracted via ``function_ranges.json``.
        function_range: Ghidra function range dict with ``entry_point``,
            ``body_min``, ``body_max``, ``body_size``.
        decompile_column: Column name for the decompile dict (must contain
            ``"decompile"`` for ``inference.py`` to recognise it).
    """
    source = per_function_pair["source"]
    header = per_function_pair["header"]

    row: Dict[str, Any] = {
        # Core ExeBench fields
        "fname": func_name,
        "func_def": source,
        "func_head_types": func_signature or "",
        "path": f"decaf/{Path(binary_path).stem}/{func_name}",

        # Deps — the per-function header serves as compilation deps
        "synth_deps": header,
        "real_deps": header,

        # I/O testing — unavailable for arbitrary binaries
        "synth_io_pairs": None,
        "synth_exe_wrapper": None,
        "real_io_pairs": None,
        "real_exe_wrapper": None,

        # Decompile column (what inference.py reads)
        decompile_column: {
            "header": header,
            "source": source,
        },

        # Metadata
        "func_signature": func_signature,
        "binary_path": binary_path,
        "original_func_bytes": original_func_bytes,
        "function_range": function_range,
    }
    return row


def _is_relocatable_object(binary_path: str) -> bool:
    """Return True if the ELF is a relocatable object (ET_REL / .o file)."""
    import subprocess
    try:
        r = subprocess.run(["file", binary_path], capture_output=True, text=True, timeout=5)
        return "relocatable" in r.stdout.lower()
    except Exception:
        return False


def _get_section_file_offset(binary_path: str, section_name: str) -> Optional[int]:
    """Return the file offset of a named section using readelf -S."""
    import subprocess
    try:
        r = subprocess.run(["readelf", "-S", binary_path],
                           capture_output=True, text=True, timeout=10)
        for line in r.stdout.splitlines():
            if section_name in line:
                parts = line.split()
                for i, p in enumerate(parts):
                    if p == section_name:
                        hex_vals = [x for x in parts[i+1:] if all(c in "0123456789abcdef" for c in x) and len(x) >= 4]
                        if len(hex_vals) >= 3:
                            return int(hex_vals[1], 16)
                        break
    except Exception as e:
        logger.warning(f"readelf -S failed: {e}")
    return None


def _parse_elf_load_segments(readelf_output: str) -> List[Dict[str, Any]]:
    """Parse LOAD segments from ``readelf -l`` output.

    Handles both 32-bit (single-line) and 64-bit (two-line) formats::

      32-bit: LOAD  Offset   VirtAddr   PhysAddr   FileSiz MemSiz  Flg Align
      64-bit: LOAD  Offset          VirtAddr          PhysAddr
                    FileSiz         MemSiz           Flags  Align
    """
    segments: List[Dict[str, Any]] = []
    lines = readelf_output.splitlines()
    i = 0
    while i < len(lines):
        parts = lines[i].split()
        if not parts or parts[0] != "LOAD":
            i += 1
            continue

        if len(parts) >= 7:
            # 32-bit single-line: LOAD Off VAddr PAddr FSiz MSiz Flg... Align
            offset_val = int(parts[1], 16)
            vaddr = int(parts[2], 16)
            file_size = int(parts[4], 16)
            mem_size = int(parts[5], 16)
            flags = " ".join(parts[6:-1])
            segments.append({
                "file_offset": offset_val, "vaddr": vaddr,
                "file_size": file_size, "mem_size": mem_size,
                "flags": flags,
            })
            i += 1
        elif len(parts) == 4 and i + 1 < len(lines):
            # 64-bit two-line: first line has LOAD Off VAddr PAddr
            offset_val = int(parts[1], 16)
            vaddr = int(parts[2], 16)
            parts2 = lines[i + 1].split()
            if len(parts2) >= 4:
                file_size = int(parts2[0], 16)
                mem_size = int(parts2[1], 16)
                flags = " ".join(parts2[2:-1])
                segments.append({
                    "file_offset": offset_val, "vaddr": vaddr,
                    "file_size": file_size, "mem_size": mem_size,
                    "flags": flags,
                })
            i += 2
        else:
            i += 1
    return segments


def _get_section_info(binary_path: str, section_name: str) -> Optional[Dict[str, int]]:
    """Get addr, offset, and size for a named ELF section via readelf -SW."""
    import subprocess
    try:
        r = subprocess.run(["readelf", "-SW", binary_path],
                           capture_output=True, text=True, timeout=10)
        for line in r.stdout.splitlines():
            if section_name in line and "PROGBITS" in line:
                parts = line.split()
                name_idx = None
                for i, p in enumerate(parts):
                    if p == section_name:
                        name_idx = i
                        break
                if name_idx is None:
                    continue
                hex_fields = []
                for p in parts[name_idx + 1:]:
                    if not p:
                        continue
                    if p in ("PROGBITS", "NOBITS", "NULL", "NOTE", "STRTAB",
                             "SYMTAB", "RELA", "REL", "DYNAMIC", "HASH",
                             "GNU_HASH", "DYNSYM"):
                        continue
                    try:
                        hex_fields.append(int(p, 16))
                    except ValueError:
                        break
                if len(hex_fields) >= 3:
                    return {"addr": hex_fields[0], "offset": hex_fields[1],
                            "size": hex_fields[2]}
    except Exception as e:
        logger.warning(f"readelf -SW failed for section {section_name}: {e}")
    return None


def _detect_ghidra_rebase(binary_path: str, ghidra_image_base: Optional[int],
                          func_ranges_map: Dict[str, Dict[str, Any]]) -> int:
    """Return the offset Ghidra added to virtual addresses.

    For PIE executables Ghidra typically uses 0x100000 as the image base.
    We detect this by comparing Ghidra's ``entry`` function address with the
    ELF entry point, or by using the explicitly stored ``image_base``.

    Returns 0 for non-PIE executables and .o files (handled elsewhere).
    """
    if _is_relocatable_object(binary_path):
        return 0
    if ghidra_image_base is not None and ghidra_image_base > 0:
        import subprocess
        try:
            r = subprocess.run(["readelf", "-h", binary_path],
                               capture_output=True, text=True, timeout=10)
            for line in r.stdout.splitlines():
                if "Entry point" in line:
                    elf_entry = int(line.split()[-1], 16)
                    # Find the Ghidra entry function
                    for fr in func_ranges_map.values():
                        if fr.get("name") in ("entry", "_start"):
                            ghidra_entry = int(fr["entry_point"], 16)
                            rebase = ghidra_entry - elf_entry
                            if rebase > 0:
                                logger.info(f"Detected Ghidra rebase offset: 0x{rebase:x}")
                                return rebase
                    # Fallback: image_base itself is the offset for PIE
                    logger.info(f"Using image_base as rebase offset: 0x{ghidra_image_base:x}")
                    return ghidra_image_base
        except Exception as e:
            logger.warning(f"Failed to detect Ghidra rebase: {e}")
        return ghidra_image_base
    # Old format without image_base: try to detect from ELF entry point
    import subprocess
    try:
        r = subprocess.run(["readelf", "-h", binary_path],
                           capture_output=True, text=True, timeout=10)
        elf_entry = None
        elf_type = None
        for line in r.stdout.splitlines():
            if "Entry point" in line:
                elf_entry = int(line.split()[-1], 16)
            if "Type:" in line:
                elf_type = line.strip()
        if elf_entry is not None:
            for fr in func_ranges_map.values():
                if fr.get("name") in ("entry", "_start"):
                    ghidra_entry = int(fr["entry_point"], 16)
                    rebase = ghidra_entry - elf_entry
                    if rebase > 0:
                        logger.info(f"Auto-detected Ghidra rebase offset: 0x{rebase:x}"
                                     f" (ghidra_entry=0x{ghidra_entry:x},"
                                     f" elf_entry=0x{elf_entry:x})")
                        return rebase
    except Exception as e:
        logger.warning(f"Failed to auto-detect Ghidra rebase: {e}")
    return 0


def parse_eh_frame_fdes(binary_path: str) -> List[Dict[str, int]]:
    """Parse .eh_frame FDEs to get function boundaries.

    Returns a list of ``{"start": int, "end": int, "size": int}`` dicts.
    Addresses are section-relative for .o files.
    """
    import subprocess
    fdes: List[Dict[str, int]] = []
    try:
        r = subprocess.run(
            ["readelf", "--debug-dump=frames", binary_path],
            capture_output=True, text=True, timeout=10,
        )
        for line in r.stdout.splitlines():
            if "FDE" not in line or "pc=" not in line:
                continue
            pc_part = line.split("pc=")[1].split()[0]
            parts = pc_part.split("..")
            if len(parts) == 2:
                start = int(parts[0], 16)
                end = int(parts[1], 16)
                if end > start and (end - start) > 1:
                    fdes.append({"start": start, "end": end, "size": end - start})
    except Exception as e:
        logger.warning(f"Failed to parse .eh_frame: {e}")
    return fdes


def _resolve_function_extent(
    func_range: Dict[str, Any],
    binary_path: str,
    eh_frame_fdes: Optional[List[Dict[str, int]]] = None,
) -> Optional[Dict[str, int]]:
    """Resolve a function's file offset and size.

    For executables with LOAD segments, uses readelf -l.
    For .o files, uses section_base from Ghidra + readelf -S, and falls back
    to .eh_frame for the actual function size when body_size is suspicious.

    Returns ``{"file_offset": int, "size": int, "section_offset": int}``
    or None on failure.
    """
    entry = int(func_range["entry_point"], 16)
    body_min = int(func_range["body_min"], 16)
    body_max = int(func_range["body_max"], 16)
    body_size = func_range.get("body_size", 0)
    section_base = int(func_range.get("section_base", "0x0"), 16)
    section_name = func_range.get("section_name", ".text")

    section_offset = entry - section_base

    if body_size <= 1 and eh_frame_fdes:
        best = None
        for fde in eh_frame_fdes:
            if fde["start"] <= section_offset < fde["end"]:
                best = fde
                break
        if best:
            section_offset = best["start"]
            body_size = best["size"]
            logger.debug(f"  .eh_frame override: offset=0x{section_offset:x} size={body_size}")
        else:
            logger.warning(f"  No .eh_frame FDE covers offset 0x{section_offset:x}")
            return None

    if body_size <= 1:
        actual_size = body_max - body_min + 1
        if actual_size > 1:
            body_size = actual_size
            section_offset = body_min - section_base
        else:
            return None

    sec_info = _get_section_info(binary_path, section_name)
    if sec_info is None:
        sec_info = _get_section_info(binary_path, ".text")
    if sec_info is None:
        return None

    file_offset = sec_info["offset"] + section_offset
    return {"file_offset": file_offset, "size": body_size, "section_offset": section_offset}


def extract_reference_disassembly(binary_path: str, body_min: int, body_max: int,
                                  func_range: Optional[Dict[str, Any]] = None,
                                  eh_frame_fdes: Optional[List[Dict[str, int]]] = None) -> str:
    """Get disassembly for a function range using objdump.

    For .o files, uses section-based addressing.
    """
    import subprocess

    if func_range and _is_relocatable_object(binary_path):
        extent = _resolve_function_extent(func_range, binary_path, eh_frame_fdes)
        if extent:
            sec_name = func_range.get("section_name", ".text")
            start_hex = f"0x{extent['section_offset']:x}"
            stop_hex = f"0x{extent['section_offset'] + extent['size']:x}"
            cmd = (f"objdump -d -j {sec_name}"
                   f" --start-address={start_hex}"
                   f" --stop-address={stop_hex} {binary_path}")
            try:
                result = subprocess.run(cmd, shell=True, capture_output=True,
                                        text=True, timeout=10)
                if result.returncode == 0 and result.stdout.strip():
                    return result.stdout
            except Exception as e:
                logger.warning(f"objdump section-based disassembly failed: {e}")

    start_hex = f"0x{body_min:x}"
    stop_hex = f"0x{body_max + 1:x}"
    cmd = f"objdump -d --start-address={start_hex} --stop-address={stop_hex} {binary_path}"
    try:
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            return result.stdout
    except Exception as e:
        logger.warning(f"objdump disassembly failed: {e}")
    return ""


def extract_original_bytes(binary_path: str, body_min: int, body_max: int,
                           func_range: Optional[Dict[str, Any]] = None,
                           eh_frame_fdes: Optional[List[Dict[str, int]]] = None) -> List[int]:
    """Read raw bytes of a function from a binary file.

    For executables, uses LOAD segment virtual addresses.
    For .o files, uses section offsets (from Ghidra's section_base metadata)
    and falls back to .eh_frame for sizes when body_size is suspicious.
    """
    import subprocess

    if func_range and _is_relocatable_object(binary_path):
        extent = _resolve_function_extent(func_range, binary_path, eh_frame_fdes)
        if extent:
            try:
                with open(binary_path, "rb") as f:
                    f.seek(extent["file_offset"])
                    return list(f.read(extent["size"]))
            except Exception as e:
                logger.warning(f"Section-based byte extraction failed: {e}")
                return []
        return []

    try:
        result = subprocess.run(
            ["readelf", "-l", binary_path],
            capture_output=True, text=True, timeout=10,
        )
        segments = _parse_elf_load_segments(result.stdout)
        for seg in segments:
            if "E" not in seg["flags"]:
                continue
            vaddr = seg["vaddr"]
            if vaddr <= body_min < vaddr + seg["mem_size"]:
                start_offset = seg["file_offset"] + (body_min - vaddr)
                size = body_max - body_min + 1
                with open(binary_path, "rb") as f:
                    f.seek(start_offset)
                    return list(f.read(size))
    except Exception as e:
        logger.warning(f"readelf-based extraction failed: {e}, falling back to objcopy")

    try:
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".bin", delete=True) as tmp:
            subprocess.run(
                ["objcopy", "-O", "binary",
                 f"--set-section-flags=.text=alloc,load",
                 binary_path, tmp.name],
                check=True, capture_output=True, timeout=10,
            )
            with open(tmp.name, "rb") as f:
                data = f.read()
            return list(data[body_min:body_max + 1])
    except Exception as e:
        logger.warning(f"objcopy extraction also failed: {e}")

    return []


# ── Stage 1: PREPARE ────────────────────────────────────────────────────────

def stage_prepare(cfg: "PipelineConfig") -> Path:
    """Ghidra decompile + per-function extraction → JSONL of dummy rows."""
    from scripts.decaf_binary_pipeline import (
        run_ghidra_export,
        get_all_functions_decompiled,
    )
    from src.utils.per_function_header import (
        parse_ghidra_header,
        extract_per_function_pair,
    )

    binary_path = cfg.binary_path
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    analysis_dir = output_dir / "ghidra_output"
    analysis_dir.mkdir(parents=True, exist_ok=True)

    stem = cfg.base_name or Path(binary_path).stem

    c_file = analysis_dir / f"{stem}.c"
    h_file = analysis_dir / f"{stem}.h"
    ranges_file = analysis_dir / f"{stem}_function_ranges.json"

    if c_file.exists() and h_file.exists():
        logger.info(f"Reusing existing Ghidra output: {c_file}")
    else:
        # For .o files, derive function entry points from .eh_frame so Ghidra
        # can create functions in .text even without symbols/relocations.
        force_entries = None
        ghidra_addr_set = cfg.ghidra_address_set
        if _is_relocatable_object(binary_path):
            fdes = parse_eh_frame_fdes(binary_path)
            sec_info = _get_section_info(binary_path, ".text")
            if fdes and sec_info:
                text_size = sec_info["size"]
                ghidra_base = 0x10000  # Ghidra default base for .o files
                valid_entries = []
                for fde in fdes:
                    if fde["start"] < text_size:
                        valid_entries.append(f"0x{ghidra_base + fde['start']:x}")
                if valid_entries:
                    force_entries = ",".join(valid_entries)
                    logger.info(f"Derived {len(valid_entries)} function entries from .eh_frame for Ghidra")
                if not ghidra_addr_set:
                    ghidra_addr_set = f"0x{ghidra_base:x}-0x{ghidra_base + text_size - 1:x}"
                    logger.info(f"Auto-set Ghidra address set to .text: {ghidra_addr_set}")

        logger.info(f"Running Ghidra decompilation on {binary_path}...")
        c_file, h_file = run_ghidra_export(
            binary_path,
            output_dir=str(analysis_dir),
            base_name=stem,
            export_header=True,
            create_function_ranges=True,
            address_set_str=ghidra_addr_set,
            force_function_entries=force_entries,
        )

    if not ranges_file.exists():
        logger.info("Running Ghidra export for function ranges...")
        from scripts.decaf_binary_pipeline import EXPORT_SCRIPT
        import subprocess as _sp
        cmd = [
            str(EXPORT_SCRIPT), str(Path(binary_path).resolve()),
            "output_dir", str(analysis_dir),
            "base_name", stem,
            "create_header_file", "true",
            "create_function_ranges_file", "true",
        ]
        _sp.run(cmd, capture_output=True, text=True, timeout=600)

    # Load function ranges (supports old flat-list and new {image_base, functions} format)
    func_ranges_map: Dict[str, Dict[str, Any]] = {}
    ghidra_image_base: Optional[int] = None
    if ranges_file.exists():
        with open(ranges_file) as f:
            raw = json.load(f)
        if isinstance(raw, dict) and "functions" in raw:
            ranges_list = raw["functions"]
            ghidra_image_base = int(raw.get("image_base", "0x0"), 16)
        else:
            ranges_list = raw
        for entry in ranges_list:
            func_ranges_map[entry["name"]] = entry
        logger.info(f"Loaded ranges for {len(func_ranges_map)} functions"
                     f" (image_base={'0x{:x}'.format(ghidra_image_base) if ghidra_image_base is not None else 'unknown'})")
    else:
        logger.warning("No function_ranges.json found; byte extraction will be skipped")

    # Detect Ghidra address rebase (PIE executables get 0x100000 offset)
    ghidra_rebase = _detect_ghidra_rebase(binary_path, ghidra_image_base, func_ranges_map)

    # Parse functions
    logger.info("Parsing decompiled functions...")
    functions = get_all_functions_decompiled(str(c_file), stripped=cfg.stripped)
    logger.info(f"Found {len(functions)} useful functions")

    # Parse header
    header_text = Path(h_file).read_text(errors="replace")
    parsed_header = parse_ghidra_header(header_text)

    # Pre-parse .eh_frame for .o files where Ghidra body sizes may be wrong
    eh_frame_fdes = None
    if _is_relocatable_object(binary_path):
        eh_frame_fdes = parse_eh_frame_fdes(binary_path)
        if eh_frame_fdes:
            logger.info(f"Parsed {len(eh_frame_fdes)} FDEs from .eh_frame")

    # Build dummy rows
    rows = []
    for func in functions:
        pair = extract_per_function_pair(func.name, func, parsed_header)

        func_range = func_ranges_map.get(func.name)
        original_bytes = None
        ref_disassembly = ""
        if func_range and cfg.extract_original_bytes:
            body_min = int(func_range["body_min"], 16) - ghidra_rebase
            body_max = int(func_range["body_max"], 16) - ghidra_rebase
            original_bytes = extract_original_bytes(
                binary_path, body_min, body_max,
                func_range=func_range, eh_frame_fdes=eh_frame_fdes,
            )
            ref_disassembly = extract_reference_disassembly(
                binary_path, body_min, body_max,
                func_range=func_range, eh_frame_fdes=eh_frame_fdes,
            )
            if original_bytes:
                logger.debug(f"  {func.name}: extracted {len(original_bytes)} bytes")

        row = make_dummy_exebench_row(
            func_name=func.name,
            per_function_pair=pair,
            func_signature=func.signature,
            binary_path=binary_path,
            original_func_bytes=original_bytes,
            function_range=func_range,
            decompile_column=cfg.decompile_column,
        )
        row["reference_disassembly"] = ref_disassembly
        rows.append(row)

    # Save JSONL
    prepared_jsonl = output_dir / "prepared.jsonl"
    with open(prepared_jsonl, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

    logger.info(f"Saved {len(rows)} prepared rows to {prepared_jsonl}")
    return prepared_jsonl


# ── Stage 2: INFER ──────────────────────────────────────────────────────────

def stage_infer(cfg: "PipelineConfig") -> Path:
    """Run VLLM inference with N generations per function."""
    from src.models.vllm_sampler import VLLMSampler
    from scripts.inference import (
        prepare_batch_inputs,
        run_batch_inference,
        run_batch_inference_iterative,
    )

    output_dir = Path(cfg.output_dir)
    prepared_jsonl = output_dir / "prepared.jsonl"

    if not prepared_jsonl.exists():
        raise FileNotFoundError(
            f"{prepared_jsonl} not found. Run 'prepare' stage first."
        )

    os.environ["CUDA_VISIBLE_DEVICES"] = cfg.inference_devices

    logger.info("Loading prepared samples...")
    samples = []
    with open(prepared_jsonl) as f:
        for line in f:
            if line.strip():
                samples.append(json.loads(line))

    if cfg.limit:
        samples = samples[: cfg.limit]
    logger.info(f"Loaded {len(samples)} samples")

    logger.info(f"Loading VLLM model: {cfg.model_name}")
    llm = VLLMSampler(
        model_name=cfg.model_name,
        tensor_parallel_size=cfg.tensor_parallel_size,
        max_model_len=cfg.max_model_len,
        gpu_memory_utilization=cfg.gpu_memory_utilization,
        trust_remote_code=True,
        n=cfg.num_samples,
        top_p=cfg.top_p,
        temperature=cfg.temperature,
        stop_sequences=cfg.stop_sequences,
        max_tokens=cfg.max_tokens,
    )

    logger.info("Preparing batch inputs...")
    batch_inputs = prepare_batch_inputs(
        samples,
        cfg.decompile_column + ".source",
        cfg.opt_level,
    )
    logger.info(f"Prepared {len(batch_inputs)} valid inputs")

    if not batch_inputs:
        raise RuntimeError("No valid inputs after preparation")

    input_type = batch_inputs[0]["input_type"]

    if cfg.max_batch_size and cfg.num_samples > cfg.max_batch_size:
        infer_fn = run_batch_inference_iterative
    else:
        infer_fn = run_batch_inference

    logger.info(f"Running inference ({cfg.num_samples} samples per function)...")
    results = infer_fn(
        llm,
        batch_inputs,
        input_type=input_type,
        opt_level=cfg.opt_level,
        stop_sequences=cfg.stop_sequences,
        num_samples=cfg.num_samples,
        max_batch_size=cfg.max_batch_size,
        add_header_to_prompt=cfg.add_header_to_prompt,
        output_column=cfg.output_column,
        cleaned_output_column=cfg.cleaned_output_column,
    )

    inference_jsonl = output_dir / "inference_results.jsonl"
    with open(inference_jsonl, "w") as f:
        for result in results:
            f.write(json.dumps(result, default=str) + "\n")

    logger.info(f"Saved {len(results)} inference results to {inference_jsonl}")

    # Save config snapshot
    with open(output_dir / "inference_config.yaml", "w") as f:
        yaml.dump({
            "model_name": cfg.model_name,
            "num_samples": cfg.num_samples,
            "temperature": cfg.temperature,
            "top_p": cfg.top_p,
            "max_tokens": cfg.max_tokens,
            "timestamp": datetime.now().isoformat(),
        }, f)

    return inference_jsonl


# ── Stage 3: EVALUATE ───────────────────────────────────────────────────────

def evaluate_single_row(row: Dict[str, Any], cfg: "PipelineConfig") -> Dict[str, Any]:
    """Evaluate all generations for a single row.

    For each candidate generation:
      1. Compile with gcc using the per-function header as deps
      2. Extract function bytes from compiled .o
      3. Compare against original binary bytes (if available)
      4. Compute assembly edit distance
    """
    from src.utils.exebench import ExebenchEvaluator
    from src.utils.prompt import extract_c_function, split_header_source_pair
    from src.utils import byte_dist

    fname = row.get("fname", "unknown")

    # Sanitise path for cache compatibility (legacy rows may have absolute paths)
    raw_path = row.get("path", "")
    if raw_path.startswith("/") or "::" in raw_path:
        binary_stem = Path(row.get("binary_path", "unknown")).stem
        row["path"] = f"decaf/{binary_stem}/{fname}"
    generations = row.get(cfg.output_column, [])
    if isinstance(generations, str):
        generations = [generations]

    if cfg.max_generations:
        generations = generations[: cfg.max_generations]

    row_results: Dict[str, Any] = {}
    original_bytes = row.get("original_func_bytes")

    for gen_idx, gen_text in enumerate(generations):
        idx_result: Dict[str, Any] = {}
        try:
            # the Juliet pipeline compiles static candidates in isolation; keep them (ensure_used_attribute)
            evaluator = ExebenchEvaluator(row, save_cache=False, keep_static_used=True)

            # The model outputs "// Deps\n...\n// Source\n..." format.
            # Split to get generated deps and source separately.
            gen_deps, gen_source = split_header_source_pair(
                gen_text, strategy="deps_first", verbose=False
            )
            if not gen_source or len(gen_source.strip()) < 5:
                gen_source = gen_text
                gen_deps = ""

            # Extract the actual function name from the generated source
            gen_func_name = byte_dist.get_full_function_name(gen_source.encode("utf-8"))
            if not gen_func_name:
                gen_func_name = fname

            # Prefer LLM-generated deps: they are type-consistent with the
            # LLM source (both produced in the same generation).  The Ghidra
            # header (synth_deps) has "correct" C types but they often
            # mismatch the LLM output, and merging both causes conflicting-
            # type errors after __bench renaming.
            synth_deps = row.get("synth_deps", "")
            if gen_deps.strip():
                all_deps = gen_deps
            elif synth_deps.strip():
                all_deps = synth_deps
            else:
                all_deps = ""

            # Strip Ghidra-specific annotations that GCC doesn't understand
            all_deps = _sanitize_ghidra_for_gcc(all_deps)
            gen_source = _sanitize_ghidra_for_gcc(gen_source)

            # Provide typedefs for Ghidra pseudo-types and standard headers
            # (check both deps and source for references to undefined*/NULL/FILE)
            if any(kw in all_deps or kw in gen_source
                   for kw in ("undefined", "NULL", "FILE", "stderr")):
                all_deps = _GHIDRA_UNDEFINED_PREAMBLE + all_deps

            result = evaluator.obtain_object_bytes(
                decompiled_func=gen_source,
                compiler_flags=cfg.compiler_flags,
                compiler_type="gcc",
                eval_stripped_bytes=cfg.eval_stripped_bytes,
                decompiled_deps=all_deps,
                use_exebench_deps=False,
                override_func_name=gen_func_name,
                return_disassembly=True,
            )

            idx_result["compilation_failed"] = result.get("compilation_failed", True)
            idx_result["compilation_errors"] = result.get("compilation_errors")
            idx_result["decompiled_object_disassembly"] = result.get("disassembly")
            idx_result["stripped_decompiled_object_disassembly"] = result.get("stripped_disassembly")

            if not result.get("compilation_failed"):
                candidate_bytes = result.get("bytes", b"")

                # Byte distance against original binary
                if original_bytes and candidate_bytes:
                    from src.utils import byte_dist
                    orig = bytes(original_bytes)
                    cand = bytes(candidate_bytes) if isinstance(candidate_bytes, (list, bytes)) else candidate_bytes

                    wildcard_offsets = byte_dist._compute_relocs_byte_range(
                        result.get("reloc_dict", {})
                    )
                    reloc_dist = byte_dist.levenshtein_with_wildcard(
                        list(orig), list(cand), [], list(wildcard_offsets),
                    )
                    norm_dist = reloc_dist / max(len(orig), len(cand), 1)
                    raw_dist = byte_dist.levenshtein_with_wildcard(
                        list(orig), list(cand), [], []
                    )
                    raw_norm = raw_dist / max(len(orig), len(cand), 1)

                    idx_result["asm_dist"] = norm_dist
                    idx_result["reloc_norm_dist"] = norm_dist
                    idx_result["raw_norm_dist"] = raw_norm
                    idx_result["reloc_exact_match"] = norm_dist == 0.0
                    idx_result["raw_exact_match"] = raw_norm == 0.0
                else:
                    idx_result["asm_dist"] = float("inf")
                    idx_result["reloc_norm_dist"] = float("inf")
                    idx_result["raw_norm_dist"] = float("inf")
                    idx_result["reloc_exact_match"] = False
                    idx_result["raw_exact_match"] = False

                idx_result["reference_func_asm"] = row.get("reference_disassembly", "")
            else:
                idx_result["asm_dist"] = float("inf")
                idx_result["reloc_norm_dist"] = float("inf")
                idx_result["raw_norm_dist"] = float("inf")
                idx_result["reloc_exact_match"] = False
                idx_result["raw_exact_match"] = False

            idx_result["io_correct"] = False
            idx_result["io_percentage"] = 0.0
            idx_result["run_failed"] = True
            idx_result["c_dist"] = float("inf")

        except Exception as e:
            logger.error(f"Error evaluating {fname} gen {gen_idx}: {e}")
            idx_result["compilation_failed"] = True
            idx_result["compilation_errors"] = str(e)
            idx_result["asm_dist"] = float("inf")
            idx_result["reloc_norm_dist"] = float("inf")
            idx_result["io_correct"] = False
            idx_result["run_failed"] = True
        finally:
            try:
                evaluator.clear_cache()
            except Exception:
                pass

        row_results[str(gen_idx)] = idx_result

    return row_results


def stage_evaluate(cfg: "PipelineConfig") -> Path:
    """Compile candidates, extract bytes, compute distances."""
    from joblib import Parallel, delayed

    output_dir = Path(cfg.output_dir)
    inference_jsonl = output_dir / "inference_results.jsonl"

    if not inference_jsonl.exists():
        raise FileNotFoundError(
            f"{inference_jsonl} not found. Run 'infer' stage first."
        )

    logger.info("Loading inference results...")
    rows = []
    with open(inference_jsonl) as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))

    if cfg.limit:
        rows = rows[: cfg.limit]
    logger.info(f"Evaluating {len(rows)} rows...")

    def _process(row):
        results = evaluate_single_row(row, cfg)
        out = copy.deepcopy(row)
        out["results"] = results
        return out

    if cfg.n_jobs > 1:
        evaluated = Parallel(n_jobs=cfg.n_jobs, backend="loky")(
            delayed(_process)(row) for row in tqdm(rows, desc="Evaluating")
        )
    else:
        evaluated = [_process(row) for row in tqdm(rows, desc="Evaluating")]

    eval_jsonl = output_dir / "evaluated_results.jsonl"
    with open(eval_jsonl, "w") as f:
        for row in evaluated:
            f.write(json.dumps(row, default=str) + "\n")

    # Summary
    n_compiled = 0
    n_total = 0
    all_dists: List[float] = []
    per_func_min: List[float] = []
    per_func_compiled: Dict[str, Dict[str, int]] = {}

    for row in evaluated:
        fname = row.get("fname", "unknown")
        results = row.get("results", {})
        func_dists: List[float] = []
        func_compiled = 0
        func_total = 0
        for r in results.values():
            n_total += 1
            func_total += 1
            if not r.get("compilation_failed", True):
                n_compiled += 1
                func_compiled += 1
                dist = r.get("asm_dist", float("inf"))
                if dist != float("inf"):
                    all_dists.append(dist)
                    func_dists.append(dist)
        per_func_compiled[fname] = {
            "compiled": func_compiled,
            "total": func_total,
            "compile_pct": round(100 * func_compiled / max(func_total, 1), 2),
        }
        if func_dists:
            per_func_min.append(min(func_dists))

    compile_pct = 100 * n_compiled / max(n_total, 1)
    avg_dist = sum(all_dists) / len(all_dists) if all_dists else float("nan")
    avg_min_dist = sum(per_func_min) / len(per_func_min) if per_func_min else float("nan")
    global_min = min(all_dists) if all_dists else float("nan")

    eval_summary = {
        "binary": cfg.binary_path,
        "num_functions": len(evaluated),
        "num_samples": cfg.num_samples,
        "total_candidates": n_total,
        "compiled": n_compiled,
        "compile_pct": round(compile_pct, 2),
        "functions_with_compiled": len(per_func_min),
        "byte_dist_all_avg": round(avg_dist, 6) if all_dists else None,
        "byte_dist_all_min": round(global_min, 6) if all_dists else None,
        "byte_dist_best_per_func_avg": round(avg_min_dist, 6) if per_func_min else None,
        "per_function": {
            row["fname"]: {
                **per_func_compiled.get(row["fname"], {}),
                "byte_dist_min": round(m, 6),
            }
            for row, m in zip(evaluated, per_func_min)
        } if per_func_min else {},
    }

    summary_path = output_dir / "eval_summary.json"
    with open(summary_path, "w") as f:
        json.dump(eval_summary, f, indent=2)

    logger.info(f"Evaluation complete:")
    logger.info(f"  Compiled: {n_compiled}/{n_total} ({compile_pct:.1f}%)")
    logger.info(f"  Byte distance (all compiled candidates): avg={avg_dist:.4f}, min={global_min:.4f}")
    logger.info(f"  Byte distance (best per function):       avg={avg_min_dist:.4f}")
    logger.info(f"  Functions with >= 1 compiled candidate:  {len(per_func_min)}/{len(evaluated)}")
    logger.info(f"Saved eval results to {eval_jsonl}")
    logger.info(f"Saved eval summary to {summary_path}")

    return eval_jsonl


# ── Stage 4: RERANK ─────────────────────────────────────────────────────────

def rerank_logprob(row: Dict[str, Any], alpha: float = 0.6) -> List[int]:
    """Rank generations by length-penalized log-probability (best first)."""
    import numpy as np
    logprobs = row.get("logprobs", [])
    scores = []
    for lp in logprobs:
        if lp is None:
            scores.append(float("-inf"))
            continue
        cum = lp.get("cumulative_logprob", float("-inf"))
        tlen = lp.get("token_length", 1)
        penalty = np.power((5 + tlen), alpha) / np.power(6, alpha)
        scores.append(cum / penalty)
    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    return ranked


def rerank_byte_dist(row: Dict[str, Any], dist_field: str = "asm_dist") -> List[int]:
    """Rank generations by byte/asm distance (lowest first)."""
    results = row.get("results", {})
    scores = []
    for i in range(len(row.get("generations", []))):
        r = results.get(str(i), {})
        dist = r.get(dist_field, float("inf"))
        if r.get("compilation_failed", True):
            dist = float("inf")
        scores.append(dist)
    ranked = sorted(range(len(scores)), key=lambda i: scores[i])
    return ranked


def rerank_vanilla(
    rows: List[Dict[str, Any]],
    cfg: "PipelineConfig",
) -> List[List[int]]:
    """Rank generations using vanilla verification (reference asm vs candidate asm).

    For each candidate whose assembly compiled, the classifier verifier scores
    how likely the candidate matches the reference.  Candidates are ranked by
    descending verifier probability.  Exact byte-matches get score 1.0 and
    compilation failures get score 0.0, matching the behaviour in
    ``eval_rerank.get_row_verification_scores``.

    Returns a list of rankings (one per row).
    """
    from scripts.eval_rerank import ClassifierVerifier, SearchConfig

    search_cfg = SearchConfig(
        results_file="",
        verifier_model_path=cfg.verifier_model_path,
        output_dir=cfg.output_dir,
        split="real",
        verifier_devices=cfg.verifier_devices.split(","),
        verification_strategy="vanilla",
        gen_asm_field="decompiled_object_disassembly",
        dist_field="asm_dist",
    )
    verifier = ClassifierVerifier(search_cfg)

    all_rankings: List[List[int]] = []
    for row in tqdm(rows, desc="Vanilla reranking"):
        results = row.get("results", {})
        gen_count = len(row.get(cfg.output_column, []))
        ref_asm = row.get("reference_disassembly", "")

        scores: Dict[int, float] = {}
        ambiguous_indices: List[int] = []
        ambiguous_gen_asms: List[str] = []

        for i in range(gen_count):
            r = results.get(str(i), {})
            if r.get("compilation_failed", True):
                scores[i] = 0.0
                continue
            gen_asm = r.get("decompiled_object_disassembly", "")
            if not gen_asm:
                scores[i] = 0.0
                continue
            if r.get("asm_dist", float("inf")) == 0.0:
                scores[i] = 1.0
                continue
            ambiguous_indices.append(i)
            ambiguous_gen_asms.append(gen_asm)

        if ambiguous_indices and ref_asm:
            ref_asm_list = [ref_asm] * len(ambiguous_gen_asms)
            probs = verifier.predict_batch(ref_asm_list, ambiguous_gen_asms, "real")
            for idx, prob in zip(ambiguous_indices, probs):
                scores[idx] = float(prob)
        elif ambiguous_indices:
            for idx in ambiguous_indices:
                scores[idx] = 0.5

        ranked = sorted(range(gen_count), key=lambda i: scores.get(i, 0.0), reverse=True)
        all_rankings.append(ranked)

    return all_rankings


def stage_rerank(cfg: "PipelineConfig") -> Path:
    """Apply reranking strategies and save final output."""
    output_dir = Path(cfg.output_dir)
    eval_jsonl = output_dir / "evaluated_results.jsonl"

    if not eval_jsonl.exists():
        raise FileNotFoundError(
            f"{eval_jsonl} not found. Run 'evaluate' stage first."
        )

    logger.info("Loading evaluated results...")
    rows = []
    with open(eval_jsonl) as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))

    if cfg.limit:
        rows = rows[: cfg.limit]

    # Log-prob reranking
    logger.info("Applying log-prob reranking...")
    for row in rows:
        row["ranking_logprob"] = rerank_logprob(row, alpha=cfg.logprob_alpha)

    # Byte-distance reranking
    logger.info("Applying byte-distance reranking...")
    for row in rows:
        row["ranking_byte_dist"] = rerank_byte_dist(row, dist_field="asm_dist")

    # Vanilla verifier reranking (optional — requires verifier model)
    if cfg.verifier_model_path:
        logger.info("Applying vanilla verifier reranking...")
        vanilla_rankings = rerank_vanilla(rows, cfg)
        for row, ranking in zip(rows, vanilla_rankings):
            row["ranking_vanilla"] = ranking
    else:
        logger.info("Skipping vanilla reranking (no verifier_model_path configured)")

    # Save reranked output
    reranked_jsonl = output_dir / "reranked_results.jsonl"
    with open(reranked_jsonl, "w") as f:
        for row in rows:
            f.write(json.dumps(row, default=str) + "\n")

    # Print summary
    _print_rerank_summary(rows, cfg)

    logger.info(f"Saved reranked results to {reranked_jsonl}")
    return reranked_jsonl


def _print_rerank_summary(rows: List[Dict[str, Any]], cfg: "PipelineConfig"):
    """Print a summary table of reranking results."""
    for strategy in ["logprob", "byte_dist", "vanilla"]:
        key = f"ranking_{strategy}"
        if not any(key in row for row in rows):
            continue

        exact_at_1 = 0
        compiled_at_1 = 0
        for row in rows:
            ranking = row.get(key, [])
            if not ranking:
                continue
            best_idx = ranking[0]
            results = row.get("results", {})
            r = results.get(str(best_idx), {})
            if not r.get("compilation_failed", True):
                compiled_at_1 += 1
            if r.get("reloc_exact_match", False):
                exact_at_1 += 1

        total = len(rows)
        logger.info(
            f"  {strategy}: compiled@1={compiled_at_1}/{total} "
            f"({100*compiled_at_1/max(total,1):.1f}%), "
            f"exact@1={exact_at_1}/{total} "
            f"({100*exact_at_1/max(total,1):.1f}%)"
        )


# ── Stage 5: merge ──────────────────────────────────────────────────────────

STDLIB_FUNCTIONS = {
    "printf", "fprintf", "sprintf", "snprintf", "scanf", "sscanf",
    "puts", "fputs", "gets", "fgets", "putchar", "getchar",
    "malloc", "calloc", "realloc", "free",
    "memcpy", "memmove", "memset", "memcmp",
    "strcpy", "strncpy", "strcat", "strncat", "strcmp", "strncmp",
    "strlen", "strstr", "strchr", "strrchr", "strtok", "strdup",
    "atoi", "atof", "atol", "strtol", "strtoul", "strtod",
    "fopen", "fclose", "fread", "fwrite", "fseek", "ftell", "rewind",
    "exit", "abort", "atexit", "system",
    "syscall", "ioctl", "open", "close", "read", "write",
    "perror", "strerror", "errno",
    "assert", "sizeof", "offsetof",
    "__stack_chk_fail", "__gmon_start__", "__cxa_finalize",
    "__libc_start_main", "halt_baddata",
    "_ITM_registerTMCloneTable", "_ITM_deregisterTMCloneTable",
}


def _parse_ghidra_function_blocks(ghidra_source: str) -> Dict[str, str]:
    """Parse Ghidra .c file into {function_name: full_block_text}."""
    import re
    blocks = re.split(r'\n{3,}', ghidra_source)
    functions: Dict[str, str] = {}
    for block in blocks:
        block = block.strip()
        if not block or block.startswith("#include"):
            continue
        if block.startswith("//==="):
            continue
        match = re.search(r'\b([A-Za-z_]\w*)\s*\(', block)
        if match:
            name = match.group(1)
            if name in functions:
                if len(block) > len(functions[name]):
                    functions[name] = block
            else:
                functions[name] = block
    return functions


def _extract_fun_callees(code: str) -> List[str]:
    """Return unique FUN_xxx names referenced in code."""
    import re
    return list(set(re.findall(r'\bFUN_[0-9a-f]+', code)))


_callee_mapping_cache: Dict[str, Dict[str, str]] = {}
_callee_mapping_cache_path: Optional[Path] = None


def _load_callee_cache(output_dir: Path) -> None:
    """Load the on-disk callee mapping cache for the given output directory."""
    global _callee_mapping_cache, _callee_mapping_cache_path
    _callee_mapping_cache_path = output_dir / "callee_mapping_cache.json"
    if _callee_mapping_cache_path.exists():
        try:
            _callee_mapping_cache = json.loads(_callee_mapping_cache_path.read_text())
            logger.info(f"Loaded {len(_callee_mapping_cache)} cached callee mappings "
                        f"from {_callee_mapping_cache_path}")
        except Exception:
            _callee_mapping_cache = {}
    else:
        _callee_mapping_cache = {}


def _save_callee_cache() -> None:
    """Persist the callee mapping cache to disk."""
    if _callee_mapping_cache_path is not None:
        _callee_mapping_cache_path.write_text(json.dumps(_callee_mapping_cache, indent=1))


def _callee_cache_key(current_fname: str, ghidra_code: str,
                      llm_code: str, fun_callees: List[str]) -> str:
    import hashlib
    blob = f"{current_fname}\0{ghidra_code}\0{llm_code}\0{','.join(sorted(fun_callees))}"
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def _get_callee_mapping_via_llm(
    ghidra_code: str,
    llm_code: str,
    fun_callees: List[str],
    current_fname: str,
) -> Dict[str, str]:
    """Use OpenAI to map FUN_xxx callees to the names the LLM used.

    Returns {llm_callee_name: FUN_xxx_name} for callees that were renamed.
    Results are cached on disk so repeated runs don't re-query the API.
    """
    import re

    cache_key = _callee_cache_key(current_fname, ghidra_code, llm_code, fun_callees)
    if cache_key in _callee_mapping_cache:
        logger.info(f"  {current_fname}: using cached callee mapping")
        return _callee_mapping_cache[cache_key]

    try:
        import openai
    except ImportError:
        logger.warning("openai package not installed — skipping LLM callee mapping")
        return {}

    from dotenv import dotenv_values
    env = dotenv_values(Path(__file__).resolve().parent.parent / ".dotenv")
    api_key = (env.get("PERSONAL_API_KEY") or os.environ.get("PERSONAL_API_KEY")
               or env.get("OPENAI_API_KEY") or os.environ.get("OPENAI_API_KEY"))
    api_org = (env.get("PERSONAL_API_ORG") or os.environ.get("PERSONAL_API_ORG")
               or env.get("OPENAI_API_ORG") or os.environ.get("OPENAI_API_ORG"))
    if not api_key:
        logger.warning("No OPENAI_API_KEY found — skipping LLM callee mapping")
        return {}

    client = openai.OpenAI(api_key=api_key, organization=api_org)

    prompt = f"""I have two versions of the same function. The Ghidra decompilation uses placeholder names like FUN_xxx for called functions. The improved rewrite renames them.

Ghidra decompilation of {current_fname}:
```c
{ghidra_code}
```

Improved rewrite:
```c
{llm_code}
```

The Ghidra code calls these internal functions: {fun_callees}

For EACH FUN_xxx callee listed above, tell me what name the rewrite used for it.
If the rewrite inlined the call or replaced it with a standard library call (like syscall, printf, etc.), say "STDLIB_OR_INLINED".

Return ONLY a JSON object like:
{{"FUN_00101209": "rewrite_name_or_STDLIB_OR_INLINED", "FUN_00101541": "help"}}
"""

    import time as _time
    max_retries, base_delay = 6, 2.0
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model="gpt-5.4-mini-2026-03-17",
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_completion_tokens=256,
            )
            break
        except Exception as e:
            if attempt == max_retries - 1:
                logger.warning(f"LLM callee mapping failed for {current_fname} after {max_retries} attempts: {e}")
                return {}
            wait = base_delay * (2 ** attempt)
            logger.debug(f"  OpenAI error ({e}), retrying in {wait:.1f}s (attempt {attempt+1}/{max_retries})")
            _time.sleep(wait)
    try:
        content = response.choices[0].message.content.strip()
        json_match = re.search(r'\{[^}]+\}', content, re.DOTALL)
        if not json_match:
            logger.warning(f"Could not parse LLM mapping response: {content}")
            return {}
        raw_mapping = json.loads(json_match.group())
    except Exception as e:
        logger.warning(f"LLM callee mapping response parse failed for {current_fname}: {e}")
        return {}

    inverted: Dict[str, str] = {}
    for ghidra_name, llm_name in raw_mapping.items():
        if llm_name in ("STDLIB_OR_INLINED", "INLINED"):
            continue
        if llm_name == ghidra_name:
            continue
        if llm_name in STDLIB_FUNCTIONS:
            logger.info(f"    Skipping callee mapping {llm_name} → {ghidra_name} (stdlib name)")
            continue
        inverted[llm_name] = ghidra_name

    logger.info(f"  LLM callee mapping for {current_fname}: {raw_mapping} → inverted: {inverted}")
    _callee_mapping_cache[cache_key] = inverted
    _save_callee_cache()
    return inverted


def _extract_defined_function_names(source: str) -> set:
    """Collect all function names *defined* (with a body) in ``source``.

    Scans for lines that look like a function signature followed (possibly
    after whitespace/newlines) by an opening brace, which is the reliable
    C marker of a definition vs a forward declaration.
    """
    import re
    names = set()
    # Match: return-type + name + (params) + {   (body follows)
    # Tolerates qualifiers and multi-line signatures.
    for m in re.finditer(
        r'(?:^|\n)\s*'
        r'(?:static\s+|inline\s+|extern\s+|const\s+)*'
        r'[A-Za-z_][\w\s\*]*?'
        r'([A-Za-z_]\w*)'
        r'\s*\([^{;]*?\)\s*\{',
        source,
    ):
        name = m.group(1)
        if name not in _NOISE_IDENTS:
            names.add(name)
    return names


def _extract_function_signature(source: str) -> Optional[str]:
    """Extract the full function signature from a definition.

    Given ``int foo(int x, char *y) { ... }``, returns
    ``int foo(int x, char *y)``.
    """
    import re
    # Strip GCC __attribute__((...)) annotations first — their nested
    # parens confuse the signature-extraction regex.  Iterate so we
    # remove all occurrences (including malformed ones missing a paren).
    cleaned = re.sub(
        r'__attribute__\s*\(\([^()]*(?:\([^()]*\)[^()]*)*\)?\)?',
        '', source,
    )
    # Match: optional qualifiers, return type, name, params — everything
    # up to the opening brace (handling multi-line signatures).
    m = re.search(
        r'^[ \t]*'                                         # leading ws
        r'((?:static\s+|inline\s+|extern\s+|const\s+)*'    # qualifiers
        r'[A-Za-z_][\w\s\*]*?'                             # return type
        r'[A-Za-z_]\w*'                                    # function name
        r'\s*\([^)]*\))',                                   # params
        cleaned, re.MULTILINE | re.DOTALL,
    )
    if m:
        sig = m.group(1)
        sig = " ".join(sig.split())
        return sig
    return None


def _rename_function_in_source(source: str, old_name: str, new_name: str) -> str:
    """Rename a function definition and self-recursive calls."""
    import re
    if not old_name or old_name == new_name:
        return source
    return re.sub(r'\b' + re.escape(old_name) + r'\b', new_name, source)


def _apply_callee_mapping(source: str, mapping: Dict[str, str]) -> str:
    """Replace callee names according to the mapping."""
    import re
    for old_name, new_name in mapping.items():
        if old_name and old_name != new_name:
            source = re.sub(r'\b' + re.escape(old_name) + r'\b', new_name, source)
    return source


def _replace_forward_decls(
    deps_text: str,
    canonical_signatures: Dict[str, str],
    crossref_map: Dict[str, str],
) -> str:
    """Replace old Ghidra forward declarations with LLM-derived signatures.

    ``canonical_signatures`` maps canonical_name → full signature string.
    ``crossref_map`` maps FUN_xxx → canonical_name.
    """
    import re
    lines = deps_text.split("\n")
    new_lines: List[str] = []
    replaced_names: set = set()
    all_canonical = set(canonical_signatures.keys())
    all_ghidra = set(crossref_map.keys())

    for line in lines:
        stripped = line.strip()
        # Check if this line is a forward decl for a function we decompiled
        skip = False
        for name in (all_canonical | all_ghidra):
            pattern = r'\b' + re.escape(name) + r'\s*\('
            if re.search(pattern, stripped) and stripped.rstrip().endswith(';'):
                canonical = crossref_map.get(name, name)
                if canonical in canonical_signatures and canonical not in replaced_names:
                    new_lines.append(canonical_signatures[canonical] + ";")
                    replaced_names.add(canonical)
                skip = True
                break
        if not skip:
            new_lines.append(line)

    return "\n".join(new_lines)


_ORPHAN_MARKER = "/*<<< orphan*/"

# Function declaration: identifier immediately before '('
_FUNC_DECL_RE = _re.compile(r'([A-Za-z_]\w*)\s*\(')
# Variable declaration: identifier immediately before ';' (last word before ;)
_VAR_DECL_RE = _re.compile(r'([A-Za-z_]\w*)\s*;')

# PSYCHE-C training corpus emits placeholder typedefs/struct tags of the form
# `TYPE_N__` (e.g. `typedef struct TYPE_3__ TYPE_1__;`).  When merging multiple
# functions into one TU, two functions can both define `struct TYPE_3__` with
# different fields → "redefinition" / "conflicting types" errors.  We rename
# these per-function so each function's placeholders live in their own namespace.
_PSYCHE_TYPE_N_RE = _re.compile(r'\bTYPE_(\d+)__\b')


def _rename_psyche_placeholders(text: str, suffix: str) -> str:
    """Append ``suffix`` to every PSYCHE-C ``TYPE_N__`` placeholder in ``text``.

    Matches both `TYPE_N__` typedef aliases and `struct TYPE_N__` tags so a
    function's typedef chain stays consistent after the rename.  Idempotent:
    once renamed to ``TYPE_N__<suffix>``, subsequent passes don't re-match
    because ``__<suffix>`` keeps the trailing word-boundary on the right.
    """
    if not text:
        return text
    return _PSYCHE_TYPE_N_RE.sub(lambda m: f'TYPE_{m.group(1)}__{suffix}', text)


# System struct tag opener: `struct sockaddr_in {…};` (single-line LLM4Decompile
# corpus style).  Used to drop LLM-emitted definitions of system structs that
# would conflict with the real definition from the included header.
_STRUCT_DEF_OPENER_RE = _re.compile(r'^\s*struct\s+([A-Za-z_]\w*)\s*\{')

# Match a void function definition: `void NAME(args) {`.  We allow simple
# arg lists (no nested parens — function-pointer arg types are rare and OK
# to miss).  Used by _coerce_void_returns to fix LLM signature mismatches.
_VOID_FUNC_DEF_RE = _re.compile(
    r'(^|\n)([ \t]*)((?:(?:static|inline|__inline)\s+)*)'
    r'void\s+([a-zA-Z_]\w*)\s*\(([^)]*)\)\s*\{',
    _re.MULTILINE,
)

# Expression-context use of a function: a binary/ternary/return/call/index
# operator immediately to the left of `NAME(`.  Crucially includes `(` so
# `check(NAME())` (NAME used as a function argument) is detected, and `[`
# so `arr[NAME()]` is detected.
_EXPR_USE_OPS = r'[=,(&|!<>?+\-*/%^\[]'


def _find_matching_brace(text: str, open_idx: int) -> int:
    """Return the index of the `}` matching the `{` at ``open_idx``.

    Skips braces inside ``// …`` line comments, ``/* … */`` block comments,
    and ``"…"`` / ``'…'`` string/char literals.  Returns -1 if no match.
    """
    depth = 0
    i = open_idx
    n = len(text)
    while i < n:
        c = text[i]
        if c == '/' and i + 1 < n and text[i + 1] == '/':
            j = text.find('\n', i)
            i = n if j == -1 else j + 1
            continue
        if c == '/' and i + 1 < n and text[i + 1] == '*':
            j = text.find('*/', i + 2)
            i = n if j == -1 else j + 2
            continue
        if c in '"\'':
            quote = c
            j = i + 1
            while j < n:
                if text[j] == '\\':
                    j += 2
                    continue
                if text[j] == quote:
                    break
                j += 1
            i = j + 1
            continue
        if c == '{':
            depth += 1
        elif c == '}':
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def _coerce_void_returns(text: str) -> str:
    """Rewrite ``void NAME(args) { … }`` → ``int NAME(args) { …; return 0; }``
    when NAME is called in expression context elsewhere in ``text``.

    LLM-generated bodies sometimes get the return type wrong — declaring void
    when the caller consumes the call as a value (`x = NAME();`,
    `if (NAME())`, `printf("%d", NAME())`).  Coercing the body's return type
    fixes the compile and is benign for CWE detection: CodeQL examines body
    statements, not the function's return.
    """
    # Find void function definitions: list of (sig_start, body_open_brace, name)
    void_defs: list = []
    for m in _VOID_FUNC_DEF_RE.finditer(text):
        sig_start = m.start() + len(m.group(1))  # skip the leading newline
        body_open = m.end() - 1                   # position of `{`
        void_defs.append((sig_start, body_open, m.group(4)))

    if not void_defs:
        return text

    # Keep only those whose name appears in expression context elsewhere.
    needs_fix: set = set()
    for _, _, name in void_defs:
        # Must have at least one operator immediately before `NAME(`.
        pat = _re.compile(_EXPR_USE_OPS + r'\s*' + _re.escape(name) + r'\s*\(')
        if pat.search(text):
            needs_fix.add(name)
            continue
        # `return NAME(...)` — also expression context.
        ret_pat = _re.compile(r'\breturn\s+' + _re.escape(name) + r'\s*\(')
        if ret_pat.search(text):
            needs_fix.add(name)

    if not needs_fix:
        return text

    # Apply rewrites from end → start so earlier indices stay valid.
    void_defs.sort(key=lambda t: -t[0])
    new_text = text
    for sig_start, body_open, name in void_defs:
        if name not in needs_fix:
            continue
        body_end = _find_matching_brace(new_text, body_open)
        if body_end == -1:
            continue
        sig_end = body_open  # `{` position
        sig = new_text[sig_start:sig_end]
        # Replace `void` with `int` (first occurrence — the return type).
        new_sig = _re.sub(r'\bvoid\b', 'int', sig, count=1)
        body_inner = new_text[body_open + 1:body_end]
        new_body = body_inner.rstrip() + '\n    return 0;\n'
        new_text = (new_text[:sig_start] + new_sig + '{' + new_body + '}'
                    + new_text[body_end + 1:])
    return new_text

_NOISE_IDENTS = frozenset({
    "int", "char", "void", "long", "short", "unsigned", "signed",
    "float", "double", "const", "static", "extern", "struct", "union",
    "enum", "typedef", "size_t", "ssize_t", "bool", "return", "if",
    "else", "for", "while", "do", "switch", "case", "break", "continue",
    "inline", "volatile", "register", "__attribute__", "defined",
})

# Standard library / POSIX function names whose Ghidra-generated forward
# declarations conflict with system headers (e.g. `int puts(char *)` vs
# `int puts(const char *)`).  When we prepend real #include lines, these
# system headers provide the canonical declarations, so we drop any
# Ghidra-style forward decls.
_STDLIB_FUNCS = frozenset({
    # stdio
    "printf", "fprintf", "sprintf", "snprintf", "vprintf", "vfprintf",
    "vsprintf", "vsnprintf",
    "scanf", "fscanf", "sscanf", "vscanf", "vfscanf", "vsscanf",
    "puts", "fputs", "putc", "fputc", "putchar",
    "gets", "fgets", "getc", "fgetc", "getchar",
    "fopen", "fclose", "freopen", "fflush", "fread", "fwrite",
    "fseek", "ftell", "rewind", "fsetpos", "fgetpos",
    "feof", "ferror", "clearerr", "perror", "remove", "rename", "tmpfile",
    "tmpnam", "setbuf", "setvbuf", "ungetc",
    "__isoc99_fread", "__isoc99_fscanf", "__isoc99_scanf", "__isoc99_sscanf",
    "__isoc99_fwscanf", "__isoc99_swscanf", "__isoc99_wscanf",
    # wchar
    "wprintf", "fwprintf", "swprintf", "vwprintf", "vfwprintf", "vswprintf",
    "wscanf", "fwscanf", "swscanf",
    "putwc", "fputwc", "putwchar", "fputws",
    "getwc", "fgetwc", "getwchar", "fgetws", "ungetwc",
    "wcslen", "wcscpy", "wcsncpy", "wcscat", "wcsncat", "wcscmp", "wcsncmp",
    "wcschr", "wcsrchr", "wcsstr", "wcstol", "wcstoul", "wcstod",
    "mbstowcs", "wcstombs", "mbtowc", "wctomb", "btowc", "wctob",
    "iswalpha", "iswdigit", "iswspace", "iswalnum", "towlower", "towupper",
    # stdlib
    "malloc", "calloc", "realloc", "free", "abort", "exit", "atexit",
    "atoi", "atol", "atoll", "atof", "strtol", "strtoul", "strtod",
    "strtoll", "strtoull", "strtof", "strtold",
    "rand", "srand", "qsort", "bsearch", "getenv", "setenv", "system",
    # string
    "strlen", "strcpy", "strncpy", "strcat", "strncat", "strcmp", "strncmp",
    "strchr", "strrchr", "strstr", "strtok", "strspn", "strcspn", "strpbrk",
    "strdup", "strndup", "strerror", "strcasecmp", "strncasecmp",
    "memcpy", "memmove", "memset", "memcmp", "memchr",
    # ctype
    "isalpha", "isdigit", "isspace", "isalnum", "isupper", "islower",
    "ispunct", "isprint", "isxdigit", "tolower", "toupper",
    # ctype glibc internals — LLM redeclares with wrong return type
    # (`int *__ctype_b_loc()` vs `const unsigned short **__ctype_b_loc()`)
    "__ctype_b_loc", "__ctype_toupper_loc", "__ctype_tolower_loc",
    "__ctype_get_mb_cur_max", "__errno_location",
    # wchar — additional wide-char functions LLM tends to redeclare
    "wcrtomb", "mbrtowc", "mbsrtowcs", "wcsrtombs", "wcsdup",
    # POSIX file/process — common holdouts
    "rmdir", "gethostname", "sethostname", "uname", "gethostid",
    "fchdir", "rename", "link", "symlink", "readlink",
    # stdlib abs family (in MINIMAL but missing from FULL)
    "abs", "labs", "llabs", "imaxabs",
    # time
    "time", "clock", "difftime", "mktime", "localtime", "gmtime",
    "asctime", "ctime", "strftime",
    # math (non-builtin versions)
    "sqrt", "pow", "exp", "log", "log2", "log10", "sin", "cos", "tan",
    "asin", "acos", "atan", "atan2", "ceil", "floor", "fabs", "fmod",
    # POSIX / unistd
    "read", "write", "open", "close", "lseek", "access", "unlink",
    "chdir", "getcwd", "fork", "execv", "execl", "execvp", "execlp",
    "waitpid", "wait", "pipe", "dup", "dup2", "getpid", "getppid",
    "sleep", "usleep", "alarm", "kill", "signal",
    # fcntl + signal
    "fcntl", "sigaction", "sigprocmask", "sigemptyset", "sigfillset",
    "sigaddset", "sigdelset", "sigismember", "sigsuspend", "sigpending",
    "raise",
    # sockets
    "socket", "bind", "listen", "accept", "connect", "send", "recv",
    "sendto", "recvfrom", "sendmsg", "recvmsg",
    "setsockopt", "getsockopt", "getsockname", "getpeername",
    "shutdown", "socketpair",
    "inet_addr", "inet_ntoa", "inet_pton", "inet_ntop",
    "htons", "ntohs", "htonl", "ntohl",
    "getaddrinfo", "freeaddrinfo", "getnameinfo", "gai_strerror",
    "gethostbyname", "gethostbyaddr", "getservbyname", "getservbyport",
    # sys/stat.h
    "stat", "fstat", "lstat", "fstatat", "chmod", "fchmod", "mkdir",
    "mkdirat", "umask", "mkfifo", "mknod",
    # process control / exit
    "_exit", "_Exit", "execve", "execvpe",
    # poll / select
    "poll", "ppoll", "select", "pselect",
    # pthread
    "pthread_create", "pthread_join", "pthread_detach", "pthread_exit",
    "pthread_mutex_init", "pthread_mutex_lock", "pthread_mutex_unlock",
    "pthread_mutex_destroy",
    # alloca
    "alloca",
})

# Forward decls for functions from the minimal headers conflict with the
# included headers and must be dropped.  Now covers all 13 headers.
_STDLIB_FUNCS_MINIMAL = frozenset({
    # stdlib.h
    "malloc", "calloc", "realloc", "free", "abort", "exit", "atexit",
    "atoi", "atol", "atoll", "atof", "strtol", "strtoul", "strtod",
    "strtoll", "strtoull", "strtof", "strtold",
    "rand", "srand", "qsort", "bsearch", "getenv", "setenv", "system",
    # stdio.h
    "printf", "fprintf", "sprintf", "snprintf", "vprintf", "vfprintf",
    "vsprintf", "vsnprintf",
    "scanf", "fscanf", "sscanf",
    "puts", "fputs", "putc", "fputc", "putchar",
    "gets", "fgets", "getc", "fgetc", "getchar",
    "fopen", "fclose", "freopen", "fflush", "fread", "fwrite",
    "fseek", "ftell", "rewind", "feof", "ferror", "clearerr",
    "perror", "remove", "rename", "tmpfile", "tmpnam",
    "ungetc", "setbuf", "setvbuf",
    "strlen", "strcpy", "strncpy", "strcat", "strncat", "strcmp", "strncmp",
    "strchr", "strrchr", "strstr", "strtok", "strspn", "strcspn", "strpbrk",
    "strdup", "strndup", "strerror",
    "memcpy", "memmove", "memset", "memcmp", "memchr",
    # ctype.h
    "isalpha", "isdigit", "isspace", "isalnum", "isupper", "islower",
    "ispunct", "isprint", "isxdigit", "tolower", "toupper",
    # time.h
    "time", "clock", "difftime", "mktime", "localtime", "gmtime",
    "asctime", "ctime", "strftime",
    # math.h
    "sqrt", "pow", "exp", "log", "log2", "log10", "sin", "cos", "tan",
    "asin", "acos", "atan", "atan2", "ceil", "floor", "fabs", "fmod",
    # unistd.h
    "read", "write", "open", "close", "lseek", "access", "unlink",
    "chdir", "getcwd", "fork", "execv", "execl", "execvp", "execlp",
    "waitpid", "wait", "pipe", "dup", "dup2", "getpid", "getppid",
    "sleep", "usleep", "alarm", "kill", "signal",
    "getpagesize", "sysconf", "getopt",
    # wchar.h
    "wprintf", "fwprintf", "swprintf", "vwprintf", "vfwprintf", "vswprintf",
    "wscanf", "fwscanf", "swscanf",
    "putwc", "fputwc", "putwchar", "fputws",
    "getwc", "fgetwc", "getwchar", "fgetws", "ungetwc",
    "wcslen", "wcscpy", "wcsncpy", "wcscat", "wcsncat", "wcscmp", "wcsncmp",
    "wcschr", "wcsrchr", "wcsstr", "wcstol", "wcstoul", "wcstod",
    "mbstowcs", "wcstombs", "mbtowc", "wctomb", "btowc", "wctob",
    "iswalpha", "iswdigit", "iswspace", "iswalnum", "towlower", "towupper",
    "iswxdigit", "iswprint", "iswpunct", "iswcntrl", "iswupper", "iswlower",
    "__isoc99_swscanf", "__isoc99_fwscanf", "__isoc99_wscanf",
    # pthread.h
    "pthread_create", "pthread_join", "pthread_detach", "pthread_exit",
    "pthread_mutex_init", "pthread_mutex_lock", "pthread_mutex_unlock",
    "pthread_mutex_destroy", "pthread_mutex_trylock",
    "pthread_cond_init", "pthread_cond_wait", "pthread_cond_signal",
    "pthread_cond_broadcast", "pthread_cond_destroy",
    "pthread_self", "pthread_equal", "pthread_once",
    "pthread_key_create", "pthread_key_delete",
    "pthread_getspecific", "pthread_setspecific",
    # sys/socket.h + netinet/in.h + arpa/inet.h + netdb.h
    "socket", "bind", "listen", "accept", "connect", "send", "recv",
    "sendto", "recvfrom", "sendmsg", "recvmsg",
    "setsockopt", "getsockopt", "getsockname", "getpeername",
    "shutdown", "socketpair",
    "inet_addr", "inet_ntoa", "inet_pton", "inet_ntop",
    "htons", "ntohs", "htonl", "ntohl",
    "getaddrinfo", "freeaddrinfo", "getnameinfo", "gai_strerror",
    "gethostbyname", "gethostbyaddr",
    # sys/stat.h
    "stat", "fstat", "lstat", "chmod", "mkdir",
    # Additional stdlib variants Ghidra / LLM may generate
    "random", "srandom", "initstate", "setstate",
    "sqrtl", "powl", "fabsl", "ceill", "floorl",
    "putenv", "clearenv",
    "getusershell", "setusershell", "endusershell",
    "getgroups", "setgroups",
    "vwarn", "warn", "warnx", "err", "errx",
    "j0", "j1", "y0", "y1",
    "rand64", "__rand64",
    # glibc internal __isoc99_* wrappers for scanf family
    "__isoc99_scanf", "__isoc99_fscanf", "__isoc99_sscanf",
    "__isoc99_vscanf", "__isoc99_vfscanf", "__isoc99_vsscanf",
    # sys/stat.h — missing from original _STDLIB_FUNCS
    "stat", "fstat", "lstat", "chmod", "fchmod", "mkdir", "mkdirat",
    # stdlib.h — abs family
    "abs", "labs", "llabs", "imaxabs",
    # stdlib.h — random family (POSIX extension)
    "random", "srandom", "initstate", "setstate",
    # wchar.h — missing wide-char functions
    "wcsftime", "wcscspn", "wcsspn", "wcsnlen", "wcspbrk",
    "vswscanf", "vfwscanf", "vwscanf",
    # glibc internals that LLMs shadow
    "__ctype_toupper_loc", "__ctype_tolower_loc", "__ctype_b_loc",
    "__errno_location",
})

# Types provided by the minimal headers (stddef, stdint, stdbool).
# Re-typedefs of these always conflict regardless of opt level.
_SYSTEM_TYPEDEFS_MINIMAL = frozenset({
    "bool",
    "wchar_t", "wint_t", "mbstate_t",
    "size_t", "ssize_t", "ptrdiff_t",
    "int8_t", "int16_t", "int32_t", "int64_t",
    "uint8_t", "uint16_t", "uint32_t", "uint64_t",
    "intptr_t", "uintptr_t",
    "int_least8_t", "int_least16_t", "int_least32_t", "int_least64_t",
    "uint_least8_t", "uint_least16_t", "uint_least32_t", "uint_least64_t",
    "int_fast8_t", "int_fast16_t", "int_fast32_t", "int_fast64_t",
    "uint_fast8_t", "uint_fast16_t", "uint_fast32_t", "uint_fast64_t",
    "intmax_t", "uintmax_t",
    # pthread.h types
    "pthread_t", "pthread_attr_t", "pthread_mutex_t", "pthread_mutexattr_t",
    "pthread_cond_t", "pthread_condattr_t", "pthread_key_t", "pthread_once_t",
    "pthread_rwlock_t", "pthread_rwlockattr_t",
    "pthread_barrier_t", "pthread_barrierattr_t", "pthread_spinlock_t",
    # socket/network types (now covered by the socket headers we include)
    "socklen_t", "in_addr_t", "in_port_t", "sa_family_t",
    "sockaddr", "sockaddr_in", "sockaddr_in6", "sockaddr_un",
    "in_addr", "hostent", "servent", "addrinfo",
    # sys/stat.h types
    "stat", "fstat",
    # bool alias
    "bool_t",
})

# Additional types provided by the full header set (stdio, stdlib, wchar,
# time, unistd, etc.).  Only stripped when those headers are included.
_SYSTEM_TYPEDEFS_FULL = _SYSTEM_TYPEDEFS_MINIMAL | frozenset({
    "FILE", "_IO_FILE", "fpos_t", "time_t", "clock_t",
    "div_t", "ldiv_t", "lldiv_t",
    "va_list", "mbstate_t", "wint_t",
    "__time_t", "__sigset_t",
    # pthread types — pulled in transitively by <stdlib.h>
    "pthread_mutex_t", "pthread_t", "pthread_cond_t", "pthread_attr_t",
    "pthread_mutexattr_t", "pthread_condattr_t", "pthread_rwlock_t",
    "pthread_rwlockattr_t", "pthread_key_t", "pthread_once_t",
    "pthread_barrier_t", "pthread_barrierattr_t", "pthread_spinlock_t",
    # sockets / networking
    "socklen_t", "in_addr_t", "in_port_t", "sa_family_t",
    "sockaddr", "sockaddr_in", "sockaddr_in6", "sockaddr_un",
    "sockaddr_storage",
    "in_addr", "in6_addr", "ipv6_mreq", "ip_mreq",
    "hostent", "servent", "addrinfo", "protoent",
    "iovec", "msghdr", "cmsghdr",
    # signal / process
    "sigset_t", "sigaction", "pid_t", "uid_t", "gid_t", "off_t",
    "mode_t", "dev_t", "ino_t", "nlink_t", "blksize_t", "blkcnt_t",
    # dir / stat
    "DIR", "dirent", "stat", "statvfs",
    # poll / select
    "pollfd", "fd_set", "timespec", "timeval",
    # ── Windows API hallucinations from LLM4Decompile training corpus ─────
    # The LLM emits placeholder typedefs (`typedef int /*<<< orphan*/ WCHAR;`)
    # for Windows-style identifiers it picked up from the corpus.  We strip
    # those and provide canonical stub typedefs in the merge preamble so any
    # body that references these names still compiles.
    "WCHAR", "BYTE", "WORD", "DWORD", "QWORD",
    "INT", "UINT", "INT32", "UINT32", "INT64", "UINT64",
    "BOOL", "LONG", "ULONG", "LONGLONG", "ULONGLONG",
    "USHORT", "SHORT", "CHAR", "UCHAR",
    "UINT_PTR", "INT_PTR", "DWORD_PTR", "ULONG_PTR", "LONG_PTR",
    "LPVOID", "PVOID", "HANDLE", "HWND", "HMODULE", "HINSTANCE",
    "LPCSTR", "LPSTR", "LPCWSTR", "LPWSTR", "LPCTSTR", "LPTSTR",
    "BSTR", "VARIANT_BOOL",
    "DWORDLONG", "LONGLONG", "ULONGLONG",
    # ── Linux kernel typedef hallucinations ────────────────────────────────
    "u8", "u16", "u32", "u64",
    "s8", "s16", "s32", "s64",
    "__u8", "__u16", "__u32", "__u64",
    "__s8", "__s16", "__s32", "__s64",
    "__be16", "__be32", "__be64", "__le16", "__le32", "__le64",
    "uint", "ushort", "ulong",
})

# Typedefs that must be stripped from EVERY block (both LLM and synth) because
# they are glibc-internal aliases that conflict with the compiler's built-in
# definitions regardless of origin.
_GLIBC_INTERNAL_TYPEDEFS = frozenset({
    "__gnuc_va_list",    # typedef __builtin_va_list __gnuc_va_list; conflicts with <stdarg.h>
    "__va_list",         # same family
    "__builtin_va_list", # LLM sometimes retypes this directly
})

# Stdio/errno globals that Ghidra sometimes re-declares with opaque
# types.  `stdin`, `stdout`, `stderr` are already declared by <stdio.h>,
# and any Ghidra redeclaration like `undefined8 stdin;` causes a
# "conflicting types" error.
_STDLIB_GLOBALS = frozenset({
    "stdin", "stdout", "stderr", "errno",
    "optarg", "optind", "opterr", "optopt",
    "environ", "__environ",
    "sys_errlist", "sys_nerr",
    # libc macros that expand to function calls — re-declaring them as
    # variables in the LLM's deps block produces a bogus expanded prototype
    # that conflicts with the real one.  E.g. `int MB_CUR_MAX;` →
    # `int __ctype_get_mb_cur_max();` after preprocessing.
    "MB_CUR_MAX", "WEOF",
}) | frozenset({
    # ── POSIX / libc constant macros ────────────────────────────────────
    # The LLM's training corpus emits `int /*<<< orphan*/ AF_UNIX;` for
    # binaries that reference these constants.  After preprocessing,
    # `int AF_UNIX;` → `int 1;` which is a syntax error
    # (`expected identifier or '(' before numeric constant`).  Dropping
    # these LLM declarations lets the real header definitions (which we
    # always #include) provide the value.
    # sys/socket.h
    "AF_INET", "AF_INET6", "AF_UNIX", "AF_LOCAL", "AF_UNSPEC",
    "AF_PACKET", "AF_NETLINK", "AF_BLUETOOTH", "AF_IPX", "AF_X25",
    "PF_INET", "PF_INET6", "PF_UNIX", "PF_LOCAL", "PF_UNSPEC",
    "PF_PACKET", "PF_NETLINK",
    "SOCK_STREAM", "SOCK_DGRAM", "SOCK_RAW", "SOCK_SEQPACKET",
    "SOCK_NONBLOCK", "SOCK_CLOEXEC", "SOCK_RDM",
    "SOL_SOCKET", "SOL_TCP", "SOL_IP", "SOL_IPV6", "SOL_UDP",
    "SO_REUSEADDR", "SO_KEEPALIVE", "SO_LINGER", "SO_BROADCAST",
    "SO_SNDBUF", "SO_RCVBUF", "SO_DEBUG", "SO_DONTROUTE",
    "SO_OOBINLINE", "SO_TYPE", "SO_ERROR", "SO_RCVTIMEO",
    "SO_SNDTIMEO", "SO_REUSEPORT", "SO_BINDTODEVICE", "SO_PRIORITY",
    "SHUT_RD", "SHUT_WR", "SHUT_RDWR",
    "MSG_PEEK", "MSG_OOB", "MSG_DONTWAIT", "MSG_WAITALL",
    "MSG_CONFIRM", "MSG_NOSIGNAL", "MSG_DONTROUTE", "MSG_TRUNC",
    "MSG_CTRUNC", "MSG_EOR", "MSG_MORE",
    # netinet/in.h, netinet/tcp.h
    "IPPROTO_IP", "IPPROTO_TCP", "IPPROTO_UDP", "IPPROTO_ICMP",
    "IPPROTO_IPV6", "IPPROTO_RAW", "IPPROTO_SCTP",
    "INADDR_ANY", "INADDR_LOOPBACK", "INADDR_BROADCAST", "INADDR_NONE",
    "TCP_NODELAY", "TCP_KEEPALIVE", "TCP_KEEPIDLE",
    "TCP_KEEPINTVL", "TCP_KEEPCNT", "TCP_MAXSEG",
    "INET_ADDRSTRLEN", "INET6_ADDRSTRLEN",
    # netdb.h
    "AI_PASSIVE", "AI_CANONNAME", "AI_NUMERICHOST", "AI_NUMERICSERV",
    "AI_V4MAPPED", "AI_ADDRCONFIG", "AI_ALL",
    "NI_NUMERICHOST", "NI_NUMERICSERV", "NI_NAMEREQD", "NI_NOFQDN",
    "NI_DGRAM",
    # stdio.h
    "EOF", "SEEK_SET", "SEEK_CUR", "SEEK_END",
    "BUFSIZ", "FILENAME_MAX", "FOPEN_MAX", "L_tmpnam", "TMP_MAX",
    "_IOFBF", "_IOLBF", "_IONBF",
    # stdlib.h
    "EXIT_SUCCESS", "EXIT_FAILURE", "RAND_MAX",
    # unistd.h, fcntl.h
    "F_OK", "R_OK", "W_OK", "X_OK",
    "STDIN_FILENO", "STDOUT_FILENO", "STDERR_FILENO",
    "O_RDONLY", "O_WRONLY", "O_RDWR", "O_CREAT", "O_EXCL", "O_TRUNC",
    "O_APPEND", "O_NONBLOCK", "O_NOCTTY", "O_SYNC", "O_CLOEXEC",
    "O_NDELAY", "O_DSYNC", "O_RSYNC", "O_DIRECTORY", "O_NOFOLLOW",
    "F_DUPFD", "F_GETFD", "F_SETFD", "F_GETFL", "F_SETFL",
    "F_GETLK", "F_SETLK", "F_SETLKW", "F_GETOWN", "F_SETOWN",
    "FD_CLOEXEC",
    # sys/stat.h
    "S_IFMT", "S_IFREG", "S_IFDIR", "S_IFLNK", "S_IFBLK", "S_IFCHR",
    "S_IFIFO", "S_IFSOCK",
    "S_IRWXU", "S_IRUSR", "S_IWUSR", "S_IXUSR",
    "S_IRWXG", "S_IRGRP", "S_IWGRP", "S_IXGRP",
    "S_IRWXO", "S_IROTH", "S_IWOTH", "S_IXOTH",
    "S_ISUID", "S_ISGID", "S_ISVTX",
    # errno.h (selected — adding the common ones)
    "E2BIG", "EACCES", "EADDRINUSE", "EADDRNOTAVAIL", "EAFNOSUPPORT",
    "EAGAIN", "EALREADY", "EBADF", "EBADMSG", "EBUSY", "ECHILD",
    "ECONNABORTED", "ECONNREFUSED", "ECONNRESET", "EDEADLK",
    "EDESTADDRREQ", "EDOM", "EEXIST", "EFAULT", "EFBIG",
    "EHOSTUNREACH", "EIDRM", "EILSEQ", "EINPROGRESS", "EINTR",
    "EINVAL", "EIO", "EISCONN", "EISDIR", "ELOOP", "EMFILE", "EMLINK",
    "EMSGSIZE", "ENAMETOOLONG", "ENETDOWN", "ENETRESET", "ENETUNREACH",
    "ENFILE", "ENOBUFS", "ENODATA", "ENODEV", "ENOENT", "ENOEXEC",
    "ENOLCK", "ENOLINK", "ENOMEM", "ENOMSG", "ENOPROTOOPT", "ENOSPC",
    "ENOSR", "ENOSTR", "ENOSYS", "ENOTCONN", "ENOTDIR", "ENOTEMPTY",
    "ENOTSOCK", "ENOTSUP", "ENOTTY", "ENXIO", "EOPNOTSUPP",
    "EOVERFLOW", "EPERM", "EPIPE", "EPROTO", "EPROTONOSUPPORT",
    "EPROTOTYPE", "ERANGE", "EROFS", "ESPIPE", "ESRCH", "ESTALE",
    "ETIME", "ETIMEDOUT", "ETXTBSY", "EWOULDBLOCK", "EXDEV",
    # signal.h
    "SIGHUP", "SIGINT", "SIGQUIT", "SIGILL", "SIGTRAP", "SIGABRT",
    "SIGBUS", "SIGFPE", "SIGKILL", "SIGUSR1", "SIGSEGV", "SIGUSR2",
    "SIGPIPE", "SIGALRM", "SIGTERM", "SIGCHLD", "SIGCONT", "SIGSTOP",
    "SIGTSTP", "SIGTTIN", "SIGTTOU", "SIGURG", "SIGXCPU", "SIGXFSZ",
    "SIGVTALRM", "SIGPROF", "SIGWINCH", "SIGIO", "SIGSYS",
    "SIG_BLOCK", "SIG_UNBLOCK", "SIG_SETMASK",
    "SIG_DFL", "SIG_IGN", "SIG_ERR",
    "SA_NOCLDSTOP", "SA_NOCLDWAIT", "SA_RESETHAND",
    "SA_RESTART", "SA_NODEFER", "SA_SIGINFO",
    # limits.h
    "INT_MIN", "INT_MAX", "UINT_MAX",
    "LONG_MIN", "LONG_MAX", "ULONG_MAX",
    "SHRT_MIN", "SHRT_MAX", "USHRT_MAX",
    "CHAR_MIN", "CHAR_MAX", "UCHAR_MAX",
    "SCHAR_MIN", "SCHAR_MAX",
    "LLONG_MIN", "LLONG_MAX", "ULLONG_MAX",
    "PATH_MAX", "NAME_MAX", "PIPE_BUF", "ARG_MAX", "OPEN_MAX",
    # wchar.h, math.h, locale.h
    "WCHAR_MAX", "WCHAR_MIN",
    "M_PI", "M_E", "M_SQRT2", "M_LN2", "M_LN10", "M_LOG2E", "M_LOG10E",
    "HUGE_VAL", "HUGE_VALF", "HUGE_VALL", "INFINITY", "NAN",
    "LC_ALL", "LC_COLLATE", "LC_CTYPE", "LC_MESSAGES", "LC_MONETARY",
    "LC_NUMERIC", "LC_TIME",
    # pthread.h
    "PTHREAD_MUTEX_INITIALIZER", "PTHREAD_COND_INITIALIZER",
    "PTHREAD_RWLOCK_INITIALIZER",
    "PTHREAD_CREATE_JOINABLE", "PTHREAD_CREATE_DETACHED",
    "PTHREAD_MUTEX_NORMAL", "PTHREAD_MUTEX_RECURSIVE",
    "PTHREAD_MUTEX_ERRORCHECK", "PTHREAD_MUTEX_DEFAULT",
})

# Full header set — used for O2 where Ghidra doesn't emit conflicting
# struct/union typedefs for pthread or FILE.
_MERGE_STD_INCLUDES_FULL = """\
#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdarg.h>
#include <string.h>
#include <wchar.h>
#include <time.h>
#include <ctype.h>
#include <math.h>
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <limits.h>
#include <locale.h>
#include <unistd.h>
#include <pthread.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <sys/un.h>
#include <sys/select.h>
#include <poll.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <netdb.h>
/* compat typedefs for LLM-generated aliases */
#ifndef bool_t
typedef bool bool_t;
#endif
/* PSYCHE-C training corpus aliases — stripped during inference (training
   strips them via clean_redundant_deps); restore here so merged TUs that
   reference the placeholder names still link.  scalar_t__ is the catch-all
   "either arithmetic or pointer" type from the corpus. */
#ifndef SCALAR_T___DEFINED
#define SCALAR_T___DEFINED
typedef long scalar_t__;
typedef unsigned long u_scalar_t__;
#endif
/* LLM4Decompile training corpus hallucinations — Windows API + Linux kernel
   typedefs the model picked up from non-PSYCHE-C source.  Provide canonical
   stub typedefs so bodies that reference these names still compile.  We
   also strip LLM-emitted re-typedefs of these names (see
   _SYSTEM_TYPEDEFS_FULL), so only this preamble defines them. */
#ifndef DECAF_CORPUS_STUBS_DEFINED
#define DECAF_CORPUS_STUBS_DEFINED
typedef unsigned char  BYTE;
typedef unsigned short WORD;
typedef unsigned int   DWORD;
typedef unsigned long  QWORD;
typedef int            INT;
typedef unsigned int   UINT;
typedef int            INT32;
typedef unsigned int   UINT32;
typedef long long      INT64;
typedef unsigned long long UINT64;
typedef int            BOOL;
typedef long           LONG;
typedef unsigned long  ULONG;
typedef long long      LONGLONG;
typedef unsigned long long ULONGLONG;
typedef unsigned long long DWORDLONG;
typedef short          SHORT;
typedef unsigned short USHORT;
typedef char           CHAR;
typedef unsigned char  UCHAR;
typedef unsigned long  UINT_PTR;
typedef long           INT_PTR;
typedef unsigned long  DWORD_PTR;
typedef unsigned long  ULONG_PTR;
typedef long           LONG_PTR;
typedef wchar_t        WCHAR;
typedef void          *LPVOID;
typedef void          *PVOID;
typedef void          *HANDLE;
typedef void          *HWND;
typedef void          *HMODULE;
typedef void          *HINSTANCE;
typedef const char    *LPCSTR;
typedef char          *LPSTR;
typedef const wchar_t *LPCWSTR;
typedef wchar_t       *LPWSTR;
typedef const char    *LPCTSTR;
typedef char          *LPTSTR;
typedef wchar_t       *BSTR;
typedef short          VARIANT_BOOL;
/* Linux kernel typedefs */
typedef unsigned char  u8;
typedef unsigned short u16;
typedef unsigned int   u32;
typedef unsigned long long u64;
typedef signed char    s8;
typedef short          s16;
typedef int            s32;
typedef long long      s64;
typedef unsigned char  __u8;
typedef unsigned short __u16;
typedef unsigned int   __u32;
typedef unsigned long long __u64;
typedef signed char    __s8;
typedef short          __s16;
typedef int            __s32;
typedef long long      __s64;
typedef unsigned short __be16;
typedef unsigned int   __be32;
typedef unsigned long long __be64;
typedef unsigned short __le16;
typedef unsigned int   __le32;
typedef unsigned long long __le64;
typedef unsigned int   uint;
typedef unsigned short ushort;
typedef unsigned long  ulong;
#endif
"""

# Minimal header set — used for O0 where Ghidra emits typedef unions for
# pthread_mutex_t (conflicts with <stdlib.h>).  <stdio.h> is included
# here but we strip Ghidra's FILE/_IO_FILE typedefs via
# _sanitize_ghidra_for_gcc regardless of opt level.
_MERGE_STD_INCLUDES_MINIMAL = """\
#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdarg.h>
#include <wchar.h>
#include <string.h>
#include <time.h>
#include <ctype.h>
#include <math.h>
#include <unistd.h>
#include <pthread.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <netdb.h>
/* compat typedefs for LLM-generated aliases */
#ifndef bool_t
typedef bool bool_t;
#endif
/* PSYCHE-C training corpus aliases — stripped during inference (training
   strips them via clean_redundant_deps); restore here so merged TUs that
   reference the placeholder names still link.  scalar_t__ is the catch-all
   "either arithmetic or pointer" type from the corpus. */
#ifndef SCALAR_T___DEFINED
#define SCALAR_T___DEFINED
typedef long scalar_t__;
typedef unsigned long u_scalar_t__;
#endif
/* LLM4Decompile training corpus hallucinations — Windows API + Linux kernel
   typedefs the model picked up from non-PSYCHE-C source.  Provide canonical
   stub typedefs so bodies that reference these names still compile.  We
   also strip LLM-emitted re-typedefs of these names (see
   _SYSTEM_TYPEDEFS_FULL), so only this preamble defines them. */
#ifndef DECAF_CORPUS_STUBS_DEFINED
#define DECAF_CORPUS_STUBS_DEFINED
typedef unsigned char  BYTE;
typedef unsigned short WORD;
typedef unsigned int   DWORD;
typedef unsigned long  QWORD;
typedef int            INT;
typedef unsigned int   UINT;
typedef int            INT32;
typedef unsigned int   UINT32;
typedef long long      INT64;
typedef unsigned long long UINT64;
typedef int            BOOL;
typedef long           LONG;
typedef unsigned long  ULONG;
typedef long long      LONGLONG;
typedef unsigned long long ULONGLONG;
typedef unsigned long long DWORDLONG;
typedef short          SHORT;
typedef unsigned short USHORT;
typedef char           CHAR;
typedef unsigned char  UCHAR;
typedef unsigned long  UINT_PTR;
typedef long           INT_PTR;
typedef unsigned long  DWORD_PTR;
typedef unsigned long  ULONG_PTR;
typedef long           LONG_PTR;
typedef wchar_t        WCHAR;
typedef void          *LPVOID;
typedef void          *PVOID;
typedef void          *HANDLE;
typedef void          *HWND;
typedef void          *HMODULE;
typedef void          *HINSTANCE;
typedef const char    *LPCSTR;
typedef char          *LPSTR;
typedef const wchar_t *LPCWSTR;
typedef wchar_t       *LPWSTR;
typedef const char    *LPCTSTR;
typedef char          *LPTSTR;
typedef wchar_t       *BSTR;
typedef short          VARIANT_BOOL;
/* Linux kernel typedefs */
typedef unsigned char  u8;
typedef unsigned short u16;
typedef unsigned int   u32;
typedef unsigned long long u64;
typedef signed char    s8;
typedef short          s16;
typedef int            s32;
typedef long long      s64;
typedef unsigned char  __u8;
typedef unsigned short __u16;
typedef unsigned int   __u32;
typedef unsigned long long __u64;
typedef signed char    __s8;
typedef short          __s16;
typedef int            __s32;
typedef long long      __s64;
typedef unsigned short __be16;
typedef unsigned int   __be32;
typedef unsigned long long __be64;
typedef unsigned short __le16;
typedef unsigned int   __le32;
typedef unsigned long long __le64;
typedef unsigned int   uint;
typedef unsigned short ushort;
typedef unsigned long  ulong;
#endif
"""


def _extract_declared_ident(line: str) -> Optional[str]:
    """Best-effort extraction of the primary identifier from a declaration.

    For function declarations, extracts the name before '('.
    For variable declarations, extracts the name before ';'.
    Skips C keywords and type names.
    """
    stripped = line.strip()
    if not stripped or stripped.startswith("//") or stripped.startswith("/*"):
        return None
    if stripped.startswith("#") or stripped.startswith("typedef"):
        return None

    # Strip orphan comments for cleaner matching
    clean = stripped.replace("/*<<< orphan*/", "")

    # Try function declaration first (has parens)
    if "(" in clean:
        for m in _FUNC_DECL_RE.finditer(clean):
            name = m.group(1)
            if name not in _NOISE_IDENTS:
                return name

    # Variable declaration
    for m in _VAR_DECL_RE.finditer(clean):
        name = m.group(1)
        if name not in _NOISE_IDENTS:
            return name

    return None


# Ghidra-only opaque type names that reliably identify a line as a
# Ghidra-generated forward declaration.  If a forward decl mentions any
# of these, it cannot possibly match a system header's signature (which
# uses concrete C types), so dropping it is always safe — the system
# header or the function's own body provides the canonical declaration.
_GHIDRA_OPAQUE_TYPES = frozenset({
    "undefined", "undefined1", "undefined2", "undefined3", "undefined4",
    "undefined5", "undefined6", "undefined7", "undefined8",
    "byte", "word", "dword", "qword", "dwfenc",
    "uint", "ushort", "ulong",
    "unkbyte9", "unkbyte10", "unkbyte11", "unkbyte12", "unkbyte13",
    "unkbyte14", "unkbyte15", "unkbyte16",
    "code",
})

# Typedef identifiers that are purely Ghidra boilerplate and safe to drop
# when not referenced in the merged bodies.  These are Ghidra-internal
# pseudo-types and are never generated by the LLM.
_GHIDRA_BOILERPLATE_TYPEDEF_IDENTS = _GHIDRA_OPAQUE_TYPES | frozenset({
    "BADSPACEBASE",
    "sbyte", "sbyte1", "sbyte2", "sbyte3", "sbyte4",
    "sbyte5", "sbyte6", "sbyte7", "sbyte8",
    # unkbyte 1–8 (9–16 already in _GHIDRA_OPAQUE_TYPES above)
    "unkbyte1", "unkbyte2", "unkbyte3", "unkbyte4",
    "unkbyte5", "unkbyte6", "unkbyte7", "unkbyte8",
    # unkuint — all variants
    "unkuint1", "unkuint2", "unkuint3", "unkuint4",
    "unkuint5", "unkuint6", "unkuint7", "unkuint8",
    "unkuint9", "unkuint10", "unkuint11", "unkuint12",
    "unkuint13", "unkuint14", "unkuint15", "unkuint16",
    # unkint — all variants
    "unkint1", "unkint2", "unkint3", "unkint4",
    "unkint5", "unkint6", "unkint7", "unkint8",
    "unkint9", "unkint10", "unkint11", "unkint12",
    "unkint13", "unkint14", "unkint15", "unkint16",
    # unkfloat — all variants
    "unkfloat1", "unkfloat2", "unkfloat3", "unkfloat4",
    "unkfloat5", "unkfloat6", "unkfloat7", "unkfloat8",
    "unkfloat9", "unkfloat10", "unkfloat11", "unkfloat12",
    "unkfloat13", "unkfloat14", "unkfloat15", "unkfloat16",
    "addr", "off", "seg",
})

_OPAQUE_TOKEN_RE = _re.compile(r'\b(' + '|'.join(_GHIDRA_OPAQUE_TYPES) + r')\b')


def _has_ghidra_opaque_type(line: str) -> bool:
    """True if ``line`` references a Ghidra-only opaque type name."""
    return bool(_OPAQUE_TOKEN_RE.search(line))


# Network/socket types Ghidra references that come from <arpa/inet.h>,
# <netinet/in.h>, <sys/socket.h>.  We don't include these headers (they
# pull in pthread_mutex_t conflicts at O0), so any forward decl using
# these types as parameters or return types is unparseable.
_UNDEFINED_NETWORK_TYPES = frozenset({
    # Types that are NOT covered by our included headers.
    # (sockaddr*, in_addr*, socklen_t, etc. are now covered by
    # <sys/socket.h> + <netinet/in.h> + <arpa/inet.h> + <netdb.h>)
    "protoent",          # from <netdb.h> but rarely used; some Ghidra decls
    "__start_routine",   # internal glibc type, not in any public header
})
_NETWORK_TYPE_RE = _re.compile(
    r'\b(' + '|'.join(_UNDEFINED_NETWORK_TYPES) + r')\b'
)


def _has_undefined_network_type(line: str) -> bool:
    """True if ``line`` references a socket/network type we don't define."""
    return bool(_NETWORK_TYPE_RE.search(line))


def _filter_stale_forward_decls(deps_text: str, skip_functions: set,
                                stdlib_funcs: Optional[frozenset] = None,
                                stdlib_globals: Optional[frozenset] = None) -> str:
    """Drop forward declarations that would conflict with the final TU.

    Removes a forward decl line when any of:
      - its identifier is a function defined in this TU (body wins)
      - its identifier is in ``stdlib_funcs`` / ``stdlib_globals``
        (provided by included headers — Ghidra forward decl conflicts)
      - it references a Ghidra opaque type (``undefined8`` etc.) and is
        therefore guaranteed to clash with real declarations

    Intended to run *after* callee renaming so ``skip_functions`` uses
    canonical names.
    """
    if stdlib_funcs is None:
        stdlib_funcs = _STDLIB_FUNCS
    if stdlib_globals is None:
        stdlib_globals = _STDLIB_GLOBALS

    new_lines: List[str] = []
    for line in deps_text.split("\n"):
        stripped = line.strip()
        if not stripped:
            new_lines.append(line)
            continue

        is_decl = stripped.rstrip().endswith(";")
        ident = _extract_declared_ident(stripped)

        if is_decl and ident and ident in skip_functions:
            continue
        if is_decl and ident and ident in stdlib_funcs:
            continue
        if is_decl and ident and ident in stdlib_globals:
            continue
        # Drop any decl that mentions Ghidra opaque types — it cannot
        # match any real signature from a system header or LLM body.
        # Skip typedefs of the opaque names themselves (we need those
        # upstream typedefs so the rest of the deps/functions parse).
        if is_decl and not stripped.startswith("typedef") \
                and _has_ghidra_opaque_type(stripped):
            continue
        # Drop any decl referencing socket/network types we never define
        # (in_addr_t, sockaddr, etc.) — Ghidra emits these for binaries
        # that use the BSD socket API but we don't include <arpa/inet.h>.
        if is_decl and not stripped.startswith("typedef") \
                and _has_undefined_network_type(stripped):
            continue
        # Drop any decl with a malformed/unbalanced `__attribute__((...))`
        # construct — Ghidra sometimes emits truncated attributes that
        # GCC cannot parse.
        if "__attribute__" in stripped and \
                stripped.count("(") != stripped.count(")"):
            continue
        new_lines.append(line)
    return "\n".join(new_lines)


def _is_system_typedef_line(line: str,
                            system_typedefs: frozenset = None) -> bool:
    """True if this line looks like a typedef for a system-provided type.

    Handles Ghidra's comma-separated multi-typedef style, e.g.
    ``typedef union pthread_attr_t pthread_attr_t, *Ppthread_attr_t;``
    where ANY of the declared names may be a system type.
    """
    if system_typedefs is None:
        system_typedefs = _SYSTEM_TYPEDEFS_FULL
    stripped = line.strip()
    if not stripped.startswith("typedef"):
        return False
    for m in _re.finditer(r'([A-Za-z_]\w*)', stripped):
        if m.group(1) in system_typedefs:
            return True
    return False


def _deduplicate_deps(
    dep_blocks: List[Any],
    skip_functions: Optional[set] = None,
    system_typedefs: frozenset = None,
    stdlib_funcs: Optional[frozenset] = None,
    stdlib_globals: Optional[frozenset] = None,
) -> str:
    """Merge multiple dep blocks, deduplicating by declared identifier.

    ``dep_blocks`` may contain either plain strings (treated as "synth") or
    2-tuples of ``(origin, text)`` where *origin* is ``"llm"`` or ``"synth"``.

    LLM-generated blocks are treated as authoritative: they are kept verbatim
    (only struct-identical deduplication) and always win over synth/Ghidra
    content.  Heavy filtering (system typedef removal, network-type pruning,
    broken __attribute__ stripping) is applied **only** to ``synth`` blocks
    so that the LLM's own forward-decls and typedefs are never silently
    discarded.

    Forward decls are dropped when the identifier is:
      - in ``stdlib_funcs`` / ``stdlib_globals`` — provided by included
        headers; Ghidra's signatures (wrong types) would conflict.
      - a function defined in this TU (``skip_functions``) — the body
        signature wins implicitly.
    """
    skip_functions = skip_functions or set()
    if system_typedefs is None:
        system_typedefs = _SYSTEM_TYPEDEFS_FULL
    if stdlib_funcs is None:
        stdlib_funcs = _STDLIB_FUNCS
    if stdlib_globals is None:
        stdlib_globals = _STDLIB_GLOBALS

    # Normalise blocks to tagged tuples.
    tagged: List[tuple] = []
    for b in dep_blocks:
        if isinstance(b, tuple):
            tagged.append(b)
        else:
            tagged.append(("synth", b))

    seen_includes: set = set()
    result_includes: List[str] = []

    # ident → (line, has_orphan, is_llm)
    decl_map: Dict[str, tuple] = {}
    decl_order: List[str] = []
    seen_full_lines: set = set()

    for origin, block in tagged:
        is_llm = (origin == "llm")
        if not block:
            continue
        for line in block.split("\n"):
            stripped = line.strip()
            if not stripped or stripped.startswith("//"):
                continue
            if stripped.startswith("#include"):
                if stripped not in seen_includes:
                    seen_includes.add(stripped)
                    result_includes.append(stripped)
                continue
            if stripped.startswith("# ") or stripped.startswith("/*"):
                continue

            # ── Always-strip glibc-internal typedefs (LLM and synth) ───────
            # e.g. typedef __builtin_va_list __gnuc_va_list; conflicts with
            # <stdarg.h> regardless of whether the LLM or Ghidra generated it.
            if _is_system_typedef_line(stripped, _GLIBC_INTERNAL_TYPEDEFS):
                continue

            # ── Always-strip system typedefs (LLM and synth) ───────────────
            # `typedef int wchar_t;`, `typedef struct stat stat;`, etc.
            # The LLM was previously trusted here, but it emits placeholder
            # typedefs (`typedef int /*<<< orphan*/ wchar_t;`) that conflict
            # with the system header definitions we always #include.
            if _is_system_typedef_line(stripped, system_typedefs):
                continue

            # ── Always-strip system struct definitions (LLM and synth) ─────
            # `struct sockaddr_in {…};`, `struct stat {…};` — single-line
            # LLM4Decompile corpus style.  The included system header provides
            # the canonical definition, so the placeholder body would be a
            # `redefinition of 'struct X'` error.
            _struct_m = _STRUCT_DEF_OPENER_RE.match(stripped)
            if _struct_m and _struct_m.group(1) in system_typedefs:
                continue

            # ── Synth-only aggressive filters ──────────────────────────────
            if not is_llm:
                # Drop broken Ghidra __attribute__ fragments like
                # `__attribute__ ((noinline);` or `void __attribute__ ...`
                if "__attribute__" in stripped and ";" in stripped \
                        and stripped.count("(") != stripped.count(")"):
                    continue

                # Drop forward decls referencing socket/network types we
                # never define (in_addr_t, sockaddr, ...).
                if stripped.endswith(";") and not stripped.startswith("typedef") \
                        and _has_undefined_network_type(stripped):
                    continue

                # Skip lines with Ghidra symbol names containing characters
                # that are invalid in C (e.g. PTR_s_/g"_config.h_>_tmpconf).
                quote_count = stripped.count('"')
                if quote_count % 2 != 0:
                    continue
                if not stripped.startswith("#") and \
                        _re.search(r'[A-Za-z_]\w*[/><]', stripped):
                    continue
            # ── End synth-only filters ──────────────────────────────────────

            norm = " ".join(stripped.split())
            # Typedef lines aren't handled by _extract_declared_ident (it
            # returns None for `typedef …`).  Without this fallback, two
            # LLM-emitted `typedef int WCHAR;` / `typedef char WCHAR;` lines
            # dedup by full text → both survive and conflict.  Fall back to
            # the typedef-name extractor so each typedef name has at most one
            # surviving definition.
            if stripped.startswith("typedef"):
                ident = _extract_typedef_name(stripped)
            else:
                ident = _extract_declared_ident(stripped)
            has_orphan = _ORPHAN_MARKER in stripped

            if ident:
                # Drop forward decls for functions defined in this TU.
                if ident in skip_functions:
                    continue
                # Drop forward decls for stdlib functions/globals provided
                # by the included headers — wrong signatures would conflict.
                if ident in stdlib_funcs:
                    continue
                if ident in stdlib_globals:
                    continue

                # ── #ifndef-guard the long tail of orphan-marked uppercase
                # placeholders (e.g. `int /*<<< orphan*/ SOL_ICMPV6;`).
                # When the included system headers `#define` the name as a
                # macro, the placeholder is skipped (preprocessor-driven,
                # so we don't need exhaustive enumeration).  When the name
                # is NOT a system macro (LLM corpus hallucination), the
                # placeholder declaration stays.
                line_to_store = line
                if has_orphan \
                        and not stripped.startswith("typedef") \
                        and len(ident) >= 2 \
                        and _re.match(r'^[A-Z][A-Z0-9_]+$', ident):
                    line_to_store = f"#ifndef {ident}\n{line}\n#endif"

                prev = decl_map.get(ident)
                if prev is None:
                    decl_map[ident] = (line_to_store, has_orphan, is_llm)
                    decl_order.append(ident)
                else:
                    prev_line, prev_orphan, prev_is_llm = prev
                    # LLM content always wins over synth content.
                    if is_llm and not prev_is_llm:
                        decl_map[ident] = (line_to_store, has_orphan, is_llm)
                    elif prev_is_llm and not is_llm:
                        pass  # keep LLM version
                    elif prev_orphan and not has_orphan:
                        # Same origin: prefer non-orphan version.
                        decl_map[ident] = (line_to_store, has_orphan, is_llm)
                    # else: keep first seen
            else:
                # No identifiable name — deduplicate by full text.
                if norm not in seen_full_lines:
                    seen_full_lines.add(norm)
                    decl_order.append(f"__raw__{norm}")
                    decl_map[f"__raw__{norm}"] = (line, False, is_llm)

    parts = []
    if result_includes:
        parts.append("\n".join(sorted(result_includes)))

    result_decls = []
    for key in decl_order:
        if key in decl_map:
            result_decls.append(decl_map[key][0])
    if result_decls:
        parts.append("\n".join(result_decls))

    return "\n\n".join(parts)


def _extract_typedef_name(line: str) -> Optional[str]:
    """Extract the primary declared name from a typedef line.

    Handles:
      ``typedef unsigned char  byte;``     → ``byte``
      ``typedef void BADSPACEBASE;``       → ``BADSPACEBASE``
      ``typedef union X X, *PX;``         → ``X``  (first non-keyword token after '*')
      ``typedef long __time_t;``          → ``__time_t``
    """
    stripped = line.strip()
    if not stripped.startswith("typedef"):
        return None
    # Remove pointer deref chars and commas, take the last word-token before ';'
    body = stripped[len("typedef"):].rstrip(";").rstrip()
    # Split off the last comma-group (for "X, *PX" patterns)
    tokens = _re.findall(r'[A-Za-z_]\w*', body)
    # The declared name is the last plain identifier (no leading '*')
    for tok in reversed(tokens):
        if tok not in _NOISE_IDENTS:
            return tok
    return None


def _drop_unreferenced_deps(deps_text: str, bodies_text: str) -> str:
    """Drop Ghidra boilerplate typedef lines whose identifier is never used.

    Only drops typedef lines where the declared identifier is a known Ghidra
    pseudo-type (``undefined8``, ``BADSPACEBASE``, ``unkbyte9``, etc.) AND
    that identifier does not appear in the merged function bodies or in any
    kept non-typedef dep line.

    LLM-generated typedefs (structs, custom types) are always preserved — the
    LLM is authoritative about what it needs and we should not silently discard
    its type definitions.

    Non-typedef forward decl lines that reference Ghidra opaque types are
    also dropped since they can never match a real C signature.

    ``#include``, ``#if``/``#endif``, and comment lines are always kept.
    """
    lines = deps_text.split("\n")

    typedef_lines: List[tuple] = []    # (idx, line, ident)
    nontypedef_lines: List[tuple] = [] # (idx, line, ident_or_None)
    structural_idx: set = set()

    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("//") \
                or stripped.startswith("/*"):
            structural_idx.add(idx)
        elif stripped.startswith("typedef"):
            ident = _extract_typedef_name(stripped)
            typedef_lines.append((idx, line, ident))
        else:
            ident = _extract_declared_ident(stripped)
            nontypedef_lines.append((idx, line, ident))

    def used_in(text: str, ident: str) -> bool:
        return bool(_re.search(r'\b' + _re.escape(ident) + r'\b', text))

    # Drop non-typedef forward decl lines that use Ghidra opaque types —
    # they can never match a real C signature.
    kept_nontypedef: List[tuple] = []
    for idx, line, ident in nontypedef_lines:
        stripped = line.strip()
        if _has_ghidra_opaque_type(stripped) and stripped.endswith(";") \
                and not stripped.startswith("typedef"):
            continue
        kept_nontypedef.append((idx, line, ident))

    # Only prune typedef lines that are known Ghidra boilerplate pseudo-types.
    # All other typedefs (LLM-generated structs, custom types, etc.) are kept.
    kept_decls_text = "\n".join(ln for _, ln, _ in kept_nontypedef)
    typedef_ref = bodies_text + "\n" + kept_decls_text

    kept_typedef: List[tuple] = []
    for idx, line, ident in typedef_lines:
        # If it's a known Ghidra boilerplate ident and not referenced anywhere,
        # drop it.  Everything else is preserved unconditionally.
        if ident is not None \
                and ident in _GHIDRA_BOILERPLATE_TYPEDEF_IDENTS \
                and not used_in(typedef_ref, ident):
            continue
        kept_typedef.append((idx, line, ident))

    # Rebuild in original order
    kept_set: Dict[int, str] = {}
    for idx in structural_idx:
        kept_set[idx] = lines[idx]
    for idx, line, _ in kept_typedef:
        kept_set[idx] = line
    for idx, line, _ in kept_nontypedef:
        kept_set[idx] = line

    return "\n".join(kept_set[i] for i in range(len(lines)) if i in kept_set)


def merge_binary(
    rows: List[Dict[str, Any]],
    ghidra_c_path: Path,
    ghidra_h_path: Optional[Path],
    strategy_output_paths: Dict[str, Path],
    opt_level: Optional[str] = None,
) -> List[str]:
    """Merge reranked rows into .c files, one per ranking strategy.

    Args:
        rows: Reranked rows for a single binary (all must share the same binary).
        ghidra_c_path: Ghidra-exported .c file for that binary.
        ghidra_h_path: Ghidra-exported .h file (may be None or missing).
        strategy_output_paths: Maps strategy_short (e.g. "logprob") to the
            desired output .c path.  Only strategies present in this dict AND
            present in the rows are written.
        opt_level: Optimization level (e.g. "O0", "O2").  At O0, a minimal
            header set is used to avoid conflicts with Ghidra's pthread /
            FILE typedefs.  At O2 (or None), the full header set is used.

    Returns:
        List of paths that were actually written.
    """
    from src.utils.prompt import split_header_source_pair
    from src.utils import byte_dist

    use_full_headers = (opt_level or "").upper() != "O0"
    if use_full_headers:
        merge_includes = _MERGE_STD_INCLUDES_FULL
        system_typedefs = _SYSTEM_TYPEDEFS_FULL
        stdlib_funcs = _STDLIB_FUNCS
        stdlib_globals = _STDLIB_GLOBALS
    else:
        merge_includes = _MERGE_STD_INCLUDES_MINIMAL
        system_typedefs = _SYSTEM_TYPEDEFS_FULL  # strip FILE/pthread too since we sanitize them
        stdlib_funcs = _STDLIB_FUNCS_MINIMAL
        stdlib_globals = frozenset()  # no globals from the minimal headers
    logger.info(f"Merge headers: {'full' if use_full_headers else 'minimal'} "
                f"(opt_level={opt_level})")

    if _callee_mapping_cache_path is None:
        first_out = next(iter(strategy_output_paths.values()), None)
        if first_out is not None:
            _load_callee_cache(Path(first_out).parent)

    with open(ghidra_c_path) as f:
        ghidra_full_source = f.read()
    # Always sanitize FILE/_IO_FILE/pthread typedefs from Ghidra — we
    # include stdio.h for both O0 and O2, so those Ghidra redefinitions
    # always conflict.
    ghidra_full_source = _sanitize_ghidra_for_gcc(
        ghidra_full_source, use_full_headers=True
    )
    ghidra_blocks = _parse_ghidra_function_blocks(ghidra_full_source)
    logger.info(f"Parsed {len(ghidra_blocks)} function blocks from {ghidra_c_path.name}")

    strategies = [
        s for s in ["ranking_logprob", "ranking_byte_dist", "ranking_vanilla"]
        if any(s in r for r in rows)
    ]

    output_paths_written: List[str] = []

    for strategy in strategies:
        strategy_short = strategy.replace("ranking_", "")
        out_path = strategy_output_paths.get(strategy_short)
        if out_path is None:
            continue

        logger.info(f"\n--- Merging for strategy: {strategy_short} ---")

        best_per_func: Dict[str, Dict[str, Any]] = {}
        all_dep_blocks: List[str] = []

        for func_idx, row in enumerate(rows):
            ranking = row.get(strategy, [])
            if not ranking:
                continue
            best_idx = ranking[0]
            gen = row["generations"][best_idx]

            deps, source = split_header_source_pair(gen, "deps_first")
            if not source or len(source.strip()) < 5:
                source = gen
                deps = ""

            # Rename PSYCHE-C TYPE_N__ placeholders per-function so that two
            # functions in the same merged TU don't both define `struct
            # TYPE_3__` (with different fields).  Suffix uses func_idx so it
            # stays stable across re-runs.
            psyche_suffix = f"f{func_idx}"
            deps = _rename_psyche_placeholders(deps, psyche_suffix)
            source = _rename_psyche_placeholders(source, psyche_suffix)

            fname = row["fname"]
            llm_name = byte_dist.get_full_function_name(source.encode("utf-8"))

            best_per_func[fname] = {
                "source": source,
                "deps": deps,
                "llm_name": llm_name or fname,
                "synth_deps": row.get("synth_deps", ""),
            }
            # Track LLM-generated and Ghidra deps separately.
            all_dep_blocks.append(("llm", deps))
            all_dep_blocks.append(("synth", row.get("synth_deps", "")))

        # ── Phase 1: build the canonical name table ──
        # ghidra_to_canonical: FUN_xxx → LLM-chosen name (the "real" name)
        # Disambiguate when multiple FUN_xxx get the same LLM name.
        ghidra_to_canonical: Dict[str, str] = {}
        _seen_canonical: Dict[str, List[str]] = {}
        for fname, info in best_per_func.items():
            canonical = info["llm_name"]
            _seen_canonical.setdefault(canonical, []).append(fname)

        for canonical, fnames in _seen_canonical.items():
            if len(fnames) == 1:
                ghidra_to_canonical[fnames[0]] = canonical
            else:
                for fn in fnames:
                    addr_suffix = fn.replace("FUN_", "")
                    disambiguated = f"{canonical}_{addr_suffix}"
                    ghidra_to_canonical[fn] = disambiguated
                    # Also rename in the stored source so the function
                    # definition matches the canonical name.
                    old_source = best_per_func[fn]["source"]
                    best_per_func[fn]["source"] = _rename_function_in_source(
                        old_source, canonical, disambiguated
                    )
                    best_per_func[fn]["llm_name"] = disambiguated
                    logger.info(f"  Disambiguated duplicate '{canonical}': "
                                f"{fn} → {disambiguated}")

        for fname, canonical in ghidra_to_canonical.items():
            logger.info(f"  Canonical: {fname} → {canonical}")

        # ── Phase 2: ask the LLM for callee cross-ref mapping ──
        # For each function, the LLM may have used a *different* name for a
        # callee than that callee's canonical name.  We need:
        #   wrong_llm_callee_name → canonical_llm_name
        crossref_map: Dict[str, str] = {}

        for fname, info in best_per_func.items():
            ghidra_code = ghidra_blocks.get(fname, "")
            if not ghidra_code:
                continue
            fun_callees = [c for c in _extract_fun_callees(ghidra_code) if c != fname]
            if not fun_callees:
                continue

            logger.info(f"  {fname}: Ghidra calls {fun_callees}, asking LLM for mapping...")
            # Returns {wrong_llm_name: FUN_xxx}
            raw_map = _get_callee_mapping_via_llm(
                ghidra_code, info["source"], fun_callees, fname
            )
            # Convert to {wrong_llm_name: canonical_llm_name}
            for wrong_name, ghidra_name in raw_map.items():
                canonical = ghidra_to_canonical.get(ghidra_name)
                if canonical and wrong_name != canonical:
                    crossref_map[wrong_name] = canonical
                    logger.info(f"    Cross-ref fix: {wrong_name} → {canonical}")

        # Also map any remaining FUN_xxx references → canonical names
        # (e.g. in deps/forward declarations)
        for ghidra_name, canonical in ghidra_to_canonical.items():
            if ghidra_name != canonical:
                crossref_map[ghidra_name] = canonical

        logger.info(f"  Full cross-ref mapping: {crossref_map}")

        # ── Phase 3: apply mappings to function bodies + extract signatures ──
        merged_functions: List[str] = []
        canonical_signatures: Dict[str, str] = {}

        for fname, info in best_per_func.items():
            source = info["source"]
            source = _apply_callee_mapping(source, crossref_map)

            canonical = ghidra_to_canonical[fname]
            sig = _extract_function_signature(source)

            # Skip stdlib-shadowing bodies: if the LLM named its function
            # the same as a known stdlib function, its body will conflict
            # with the declaration from our included headers (wrong return
            # type, wrong arg count, etc.).  The real stdlib implementation
            # is already provided by the included headers so we lose nothing
            # by dropping the shadow body.  Keeping it guarantees a
            # "conflicting types" compile error.
            llm_func_name = info["llm_name"]
            if llm_func_name in stdlib_funcs or llm_func_name in stdlib_globals:
                logger.info(f"  Skipping stdlib-shadow body for '{llm_func_name}' "
                            f"({fname}) — conflicts with included headers")
                continue

            merged_functions.append(source.rstrip())

            if sig:
                canonical_signatures[canonical] = sig
                logger.info(f"  Signature for {canonical}: {sig}")

        # ── Phase 4: include Ghidra versions of prepared-but-not-improved funcs ──
        # Only include Ghidra fallback for functions that were in prepared.jsonl
        # (i.e. passed quality filters) but the LLM didn't produce a usable
        # decompilation for.  Functions that prepare already rejected (junk,
        # bad analysis, boilerplate) are intentionally excluded.
        prepared_fnames = {r["fname"] for r in rows}
        remaining_funs = prepared_fnames - set(best_per_func.keys())
        for fun_name in sorted(remaining_funs):
            if fun_name in ghidra_blocks:
                # Skip stdlib-shadow Ghidra fallbacks — same reason as Phase 3.
                if fun_name in stdlib_funcs or fun_name in stdlib_globals:
                    logger.info(f"  Skipping stdlib-shadow Ghidra fallback '{fun_name}' "
                                f"— conflicts with included headers")
                    continue
                logger.info(f"  Including Ghidra version of {fun_name}")
                block = ghidra_blocks[fun_name].rstrip()
                block = _apply_callee_mapping(block, crossref_map)
                merged_functions.append(
                    f"/* Original Ghidra decompilation (not LLM-improved) */\n" + block
                )

        # ── Phase 5: deduplicate deps, rewrite names, fix forward decls ──
        # LLM deps are tagged "llm" and treated as authoritative — only
        # struct-identical deduplication is applied so the LLM's own
        # typedefs and forward decls are never silently discarded.
        # Synth deps (Ghidra header) are tagged "synth" and filtered more
        # aggressively: system typedefs (pthread_mutex_t, FILE), network
        # types, broken __attribute__ lines, and opaque Ghidra types are
        # all stripped.  LLM content wins on identifier conflicts.
        defined_fn_names: set = set()
        for fn_src in merged_functions:
            defined_fn_names |= _extract_defined_function_names(fn_src)

        merged_deps = _deduplicate_deps(
            all_dep_blocks, skip_functions=defined_fn_names,
            system_typedefs=system_typedefs,
            stdlib_funcs=stdlib_funcs,
            stdlib_globals=stdlib_globals,
        )
        merged_deps = _apply_callee_mapping(merged_deps, crossref_map)
        # After callee renaming FUN_xxx → canonical, filter again: a
        # Ghidra forward decl `void FUN_xxx(char *param_1);` will have
        # just been renamed to `void print_string(char *param_1);` and
        # still conflicts with the LLM body's real signature.
        merged_deps = _filter_stale_forward_decls(
            merged_deps, skip_functions=defined_fn_names,
            stdlib_funcs=stdlib_funcs,
            stdlib_globals=stdlib_globals,
        )
        merged_deps = _replace_forward_decls(
            merged_deps, canonical_signatures, crossref_map
        )

        # ── Phase 5b: drop unused Ghidra boilerplate from deps ──
        # Only removes typedef lines for known Ghidra pseudo-types
        # (unkbyte9, BADSPACEBASE, undefined8, ...) that are unreferenced
        # in the merged function bodies.  All other typedefs, especially
        # LLM-generated structs and custom types, are kept unconditionally.
        all_bodies_text = "\n".join(merged_functions)
        merged_deps = _drop_unreferenced_deps(merged_deps, all_bodies_text)

        # NOTE: We experimented with two fixes for bodies that shadow
        # stdlib names (getwchar, printf, ...).  Neither was a net win:
        #   (a) Rename body+calls to `name__bench` — fixed compile but
        #       CodeQL rules (e.g. CWE-134) key on the real name and
        #       stopped firing (F1 dropped).
        #   (b) Drop the body entirely — doubled compile rate but lost
        #       2/5 TPs on bytewise because the LLM had *wrapped* the
        #       actual buggy call in a helper of the stdlib name, so
        #       deleting the wrapper deleted the bug-site too.
        # Leaving these shadowing bodies in place is the best trade: we
        # lose ~40pp of compile rate but keep ~40pp more of the TPs
        # CodeQL would otherwise have found on those files.

        # ── Phase 6: write output ──
        # Always prepend standard headers so stdlib symbols (NULL, FILE,
        # size_t, printf, ...) resolve and we don't rely on Ghidra-style
        # typedef shims that would conflict.
        out_lines = [merge_includes, ""]
        if merged_deps:
            out_lines.append("/* === Merged Dependencies === */\n")
            out_lines.append(merged_deps)
            out_lines.append("\n\n")
        # Coerce `void NAME(...) { ... }` → `int NAME(...) { …; return 0; }`
        # for any NAME that's called in expression context — the LLM
        # occasionally gets the return type wrong (declares void when callers
        # consume the call as a value).  Done on the joined body text so
        # caller↔callee can be detected across function boundaries.
        joined_functions = _coerce_void_returns("\n\n\n".join(merged_functions))

        out_lines.append("/* === Decompiled Functions === */\n")
        out_lines.append(joined_functions)
        out_lines.append("\n")

        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            f.write("\n".join(out_lines))
        output_paths_written.append(str(out_path))
        logger.info(f"  Wrote {out_path} ({len(merged_functions)} functions)")

    return output_paths_written


def stage_merge(cfg) -> str:
    """Stage 5: Merge top-ranked decompiled functions into .c files.

    For each ranking strategy, produces a single .c file containing:
    - The best LLM-decompiled version of each function (keeping LLM names)
    - Any remaining FUN_ functions from the Ghidra output that weren't decompiled
    - Cross-references unified: every reference uses the canonical LLM name
    - Forward declarations updated to match new signatures
    - Deduplicated deps/includes
    """
    output_dir = Path(cfg.output_dir)
    _load_callee_cache(output_dir)
    reranked_path = output_dir / "reranked_results.jsonl"
    ghidra_dir = output_dir / "ghidra_output"
    base_name = cfg.base_name or Path(cfg.binary_path).stem

    with open(reranked_path) as f:
        rows = [json.loads(l) for l in f if l.strip()]
    logger.info(f"Loaded {len(rows)} functions from {reranked_path}")

    ghidra_c_path = ghidra_dir / f"{base_name}.c"
    ghidra_h_path = ghidra_dir / f"{base_name}.h"

    strategy_output_paths = {
        "logprob": output_dir / "merged_logprob.c",
        "byte_dist": output_dir / "merged_byte_dist.c",
        "vanilla": output_dir / "merged_vanilla.c",
    }

    opt = getattr(cfg, "opt_level", None)
    written = merge_binary(rows, ghidra_c_path, ghidra_h_path,
                           strategy_output_paths, opt_level=opt)
    return ", ".join(written)


# ── Config ──────────────────────────────────────────────────────────────────

@dataclass
class PipelineConfig:
    # Stage 1: prepare
    binary_path: str = ""
    output_dir: str = "pipeline_output"
    base_name: Optional[str] = None
    stripped: Optional[bool] = None
    decompile_column: str = "strip_decompile_-O0"
    extract_original_bytes: bool = True
    ghidra_address_set: Optional[str] = None

    # Stage 2: infer
    model_name: str = ""
    inference_devices: str = "0"
    tensor_parallel_size: int = 1
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.9
    num_samples: int = 8
    temperature: float = 0.7
    top_p: float = 0.9
    max_tokens: int = 1024
    stop_sequences: List[str] = field(default_factory=lambda: ["#", "\n\n\n"])
    max_batch_size: Optional[int] = None
    add_header_to_prompt: bool = True
    opt_level: str = "O2"
    output_column: str = "generations"
    cleaned_output_column: str = "cleaned_generations"

    # Stage 3: evaluate
    compiler_flags: str = "-O2 -fno-inline -fno-builtin -lm"
    eval_stripped_bytes: bool = True
    n_jobs: int = 4
    max_generations: Optional[int] = None

    # Stage 4: rerank
    logprob_alpha: float = 0.6
    verifier_model_path: Optional[str] = None
    verifier_devices: str = "0,1"  # len(devices) determines tensor_parallel_size

    # Stage 5: merge
    merge_model: str = "gpt-4o-mini"

    # General
    limit: Optional[int] = None
    debug: bool = False
    stages: List[str] = field(
        default_factory=lambda: ["prepare", "infer", "evaluate", "rerank", "merge"]
    )


# ── CLI ─────────────────────────────────────────────────────────────────────

def setup_logging(debug=False, log_file=None):
    level = logging.DEBUG if debug else logging.INFO
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    root = logging.getLogger()
    root.setLevel(level)
    root.handlers.clear()
    ch = logging.StreamHandler()
    ch.setLevel(level)
    ch.setFormatter(formatter)
    root.addHandler(ch)
    if log_file:
        fh = logging.FileHandler(log_file, mode="a")
        fh.setLevel(level)
        fh.setFormatter(formatter)
        root.addHandler(fh)


def main():
    parser = argparse.ArgumentParser(
        description="End-to-end decompilation improvement pipeline"
    )
    parser.add_argument(
        "--config", type=str, required=True, help="Path to YAML config file"
    )
    parser.add_argument(
        "--stage",
        type=str,
        default=None,
        choices=["prepare", "infer", "evaluate", "rerank", "merge"],
        help="Run only a specific stage (default: run all configured stages)",
    )
    args = parser.parse_args()

    with open(args.config) as f:
        raw_cfg = yaml.safe_load(f)

    cfg = PipelineConfig(**{
        k: v for k, v in raw_cfg.items()
        if k in PipelineConfig.__dataclass_fields__
    })

    if args.stage:
        cfg.stages = [args.stage]

    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(debug=cfg.debug, log_file=str(output_dir / "pipeline.log"))

    logger.info("=" * 60)
    logger.info("DECAF End-to-End Pipeline")
    logger.info("=" * 60)
    logger.info(f"Config:  {args.config}")
    logger.info(f"Binary:  {cfg.binary_path}")
    logger.info(f"Output:  {cfg.output_dir}")
    logger.info(f"Stages:  {cfg.stages}")
    logger.info(f"Model:   {cfg.model_name}")
    logger.info(f"Devices: inference={cfg.inference_devices}  verifier={cfg.verifier_devices}")
    logger.info(f"Samples: {cfg.num_samples}  batch={cfg.max_batch_size}  tp={cfg.tensor_parallel_size}")
    logger.info(f"Flags:   {cfg.compiler_flags}")
    logger.info(f"PID:     {os.getpid()}")

    stage_map = {
        "prepare": stage_prepare,
        "infer": stage_infer,
        "evaluate": stage_evaluate,
        "rerank": stage_rerank,
        "merge": stage_merge,
    }

    pipeline_start = time.time()
    status = {
        "config": args.config,
        "binary": cfg.binary_path,
        "output_dir": cfg.output_dir,
        "stages": cfg.stages,
        "pid": os.getpid(),
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "stage_results": {},
    }

    for stage_name in cfg.stages:
        logger.info(f"\n{'='*60}")
        logger.info(f"Stage: {stage_name.upper()}")
        logger.info(f"{'='*60}")
        start = time.time()
        try:
            output_path = stage_map[stage_name](cfg)
            elapsed = time.time() - start
            logger.info(f"Stage {stage_name} completed in {elapsed:.1f}s → {output_path}")
            status["stage_results"][stage_name] = {
                "status": "ok", "elapsed_s": round(elapsed, 1),
                "output": str(output_path),
            }
        except Exception as e:
            elapsed = time.time() - start
            logger.error(f"Stage {stage_name} failed after {elapsed:.1f}s: {e}")
            logger.error(traceback.format_exc())
            status["stage_results"][stage_name] = {
                "status": "failed", "elapsed_s": round(elapsed, 1),
                "error": str(e),
            }
            status["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
            status["total_elapsed_s"] = round(time.time() - pipeline_start, 1)
            status["success"] = False
            with open(output_dir / "pipeline_status.json", "w") as sf:
                json.dump(status, sf, indent=2)
            sys.exit(1)

    total_elapsed = time.time() - pipeline_start
    logger.info(f"\nPipeline complete! Total time: {total_elapsed:.1f}s")
    status["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    status["total_elapsed_s"] = round(total_elapsed, 1)
    status["success"] = True
    with open(output_dir / "pipeline_status.json", "w") as sf:
        json.dump(status, sf, indent=2)


if __name__ == "__main__":
    main()
