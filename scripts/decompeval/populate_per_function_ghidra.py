#!/usr/bin/env python3
"""
Populate experiments/ghidra_per_function/<opt>/src/ from per-binary ghidra .c
files. For each entry in function_manifest.json, find the FUN_xxx that maps
to that real function name, extract its body from the sanitized ghidra .c,
and write a standalone per-function .c containing:
  - the sanitized .h content (type definitions, forward decls)
  - the file preamble (everything outside any function body)
  - just that single function body

Uses scripts/decompeval/_alignments/<bin>.alignment.json for the
FUN_xxx → real-name mapping (run align_function_names.py first).

Usage:
    python -m scripts.decompeval.populate_per_function_ghidra \
        --function-manifest data/.../function_manifest.json \
        --alignments-dir   data/.../funceval_O2_experiments/_alignments \
        --output-root      data/.../funceval_O2_experiments/ghidra_per_function/src
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, '.')
from scripts.decompeval.populate_ghidra import sanitize_c, sanitize_h, patch_include
from scripts.decompeval.extract_juliet_functions import extract_functions, FUNC_HEADER_RE


def real_to_funxxx(alignment_mapping: dict, real_name: str):
    """Reverse-lookup: given alignment {FUN_xxx: real}, find FUN_xxx for real."""
    for fun_xxx, real in alignment_mapping.items():
        if real == real_name:
            return fun_xxx
    return None


def extract_one_function(c_text: str, h_text: str, fun_xxx_target: str):
    """Return h_text + preamble + the target function body. Returns None if
    the target function isn't found. All other FUN_xxx are left as extern
    references (they'll be implicit declarations under -w).
    """
    fns = extract_functions(c_text)
    by_name = {name: (hdr_start, body_end) for name, hdr_start, _, body_end in fns}
    if fun_xxx_target not in by_name:
        return None

    # Build preamble: text outside ANY function body.
    out = []
    pos = 0
    for name, hdr_start, _, body_end in fns:
        out.append(c_text[pos:hdr_start])
        pos = body_end
    out.append(c_text[pos:])
    preamble = ''.join(out)
    # Drop the leading `#include "<kind>.h"` — we inline .h content directly.
    preamble = re.sub(r'^#include\s+"[^"]+\.h"\s*\n', '', preamble, count=1, flags=re.MULTILINE)

    body_chunks = []
    for name, hdr_start, _, body_end in fns:
        if name == fun_xxx_target:
            body_chunks.append(c_text[hdr_start:body_end])
    bodies_blob = '\n\n'.join(body_chunks)

    header = (f'/* === Inlined .h === */\n{h_text}\n\n'
              f'/* === Preamble === */\n{preamble}\n')
    label = '/* === Function === */\n'
    return header + label + bodies_blob + '\n'


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--function-manifest', type=Path, required=True)
    ap.add_argument('--alignments-dir', type=Path, required=True)
    ap.add_argument('--output-root', type=Path, required=True)
    args = ap.parse_args()

    args.output_root.mkdir(parents=True, exist_ok=True)

    fmanifest = json.loads(args.function_manifest.read_text())

    # Cache loaded alignments + sanitized ghidra texts per binary
    alignments = {}    # binary_basename -> mapping
    sanitized_c = {}   # ghidra_c_path -> sanitized text
    sanitized_h = {}   # ghidra_h_path -> sanitized text

    n_ok = 0
    n_no_align = 0
    n_no_match = 0
    n_no_funxxx = 0
    for entry in fmanifest:
        kind = entry['kind']  # 'bad' or 'good'
        # Reconstruct stripped binary name from testcase + kind
        stem = entry['testcase']
        cwe_dir = entry['cwe_dir']
        stripped_name = f'{stem}-{kind}-stripped'
        align_path = args.alignments_dir / f'{stripped_name}.alignment.json'
        if not align_path.exists():
            n_no_align += 1
            continue
        if align_path.name not in alignments:
            alignments[align_path.name] = json.loads(align_path.read_text())['mapping']
        mapping = alignments[align_path.name]

        # The function body's name we want = entry['func_name']
        # If entry['func_name'] is already FUN_xxx (no real name), use as-is
        target = entry['func_name']
        if not target.startswith('FUN_'):
            funxxx = real_to_funxxx(mapping, target)
            if funxxx is None:
                n_no_funxxx += 1
                continue
        else:
            funxxx = target

        # Locate the ghidra .c + .h
        # per_binary path follows the file-level layout
        rel_dir = Path(cwe_dir) / kind / stripped_name / 'ghidra_output'
        # parents[4] is data/downstream/juliet-test-suite-c (the juliet-dir)
        ghidra_c = (Path(entry['ref_path']).parents[4] / 'batch_output_ceiling_O2_funceval'
                    / 'per_binary' / rel_dir / f'{stripped_name}.c')
        ghidra_h = ghidra_c.with_suffix('.h')
        if not ghidra_c.exists() or not ghidra_h.exists():
            n_no_match += 1
            continue

        # Sanitize once per binary
        if str(ghidra_c) not in sanitized_c:
            c_text = ghidra_c.read_text(errors='replace')
            c_text = patch_include(c_text, kind)
            c_text = sanitize_c(c_text)
            sanitized_c[str(ghidra_c)] = c_text
            h_text = ghidra_h.read_text(errors='replace')
            h_text = sanitize_h(h_text)
            sanitized_h[str(ghidra_h)] = h_text

        result = extract_one_function(
            sanitized_c[str(ghidra_c)],
            sanitized_h[str(ghidra_h)],
            funxxx,
        )
        if result is None:
            n_no_match += 1
            continue

        out_dir = args.output_root / f"{stem}__{entry['func_name']}"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_name = 'bad.c' if kind == 'bad' else 'good.c'
        (out_dir / out_name).write_text(result)
        n_ok += 1

    print(f'Populated {n_ok}/{len(fmanifest)} per-function ghidra entries')
    print(f'  no alignment file:     {n_no_align}')
    print(f'  funxxx not in mapping: {n_no_funxxx}')
    print(f'  funxxx not in c file:  {n_no_match}')


if __name__ == '__main__':
    main()
