#!/usr/bin/env python3
"""
Extract individual *good/bad-named* functions from original Juliet .c sources
and write each to a standalone per-function .c file.

For each manifest entry:
  1. unifdef the original Juliet source twice (bad-only and good-only flavors)
     -- same gating analyze.sh / populate_reference.py already use.
  2. Find every function definition whose name contains "bad" or "good".
  3. For each such function, emit a per-function .c at:
       <output_root>/<testcase>__<funcname>/{bad,good}.c
     containing:
       - the original `#include` directives from the source preamble
       - any top-level type decls / typedefs / #defines / extern decls
         (i.e. everything outside any function body)
       - the SINGLE function body (no other functions from the same source)
  4. `bad.c` if the function name contains "bad", else `good.c`.

The bounded-scope per-function trees feed analyze.sh -> CodeQL. Functions
where CodeQL doesn't fire the matching CWE rule on the bad-named file
should be dropped from the function-level manifest (no signal possible).

Multi-file Juliet testcases (51-54 variants split across _51a.c, _51b.c,
...) get all their .c parts concatenated before extraction; cross-file
helper calls are preserved as external references (callees won't be
inlined).

Usage:
    python -m scripts.decompeval.extract_juliet_functions \
        --manifest data/.../manifest_ceiling_O2_funceval.json \
        --juliet-dir data/.../testcases \
        --output-root data/.../funceval_O2_experiments/_reference_per_function/src
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple


# Match a top-level function definition's HEADER LINE.
# We require the line look like `<retty> <name>(<args>)` followed (possibly
# on a later line) by `{`. Restricted to the simple Juliet style:
#   void NAME(args)
#   static void NAME(args)
#   int NAME(args)
# Multi-line return types are unusual in Juliet, but if you hit them, extend
# the leading-tokens part of the regex.
FUNC_HEADER_RE = re.compile(
    r'^(?:static\s+|inline\s+|extern\s+)*'        # storage / inline qualifiers
    r'(?:[A-Za-z_]\w*\s*\*?\s+)+'                 # return type (one or more tokens, optional *)
    r'(?P<name>[A-Za-z_]\w*)\s*'                  # function name
    r'\([^)]*\)\s*'                               # arg list (single-line)
    r'\n*\{',                                     # opening brace possibly on next line
    re.MULTILINE,
)


def run_unifdef(src_text: str, flags: List[str]) -> str:
    r = subprocess.run(['unifdef', *flags], input=src_text,
                       capture_output=True, text=True)
    # unifdef returns 0 if file unchanged, 1 if changed (normal), 2 = error
    if r.returncode not in (0, 1):
        raise RuntimeError(f'unifdef failed (rc={r.returncode}): {r.stderr}')
    return r.stdout


def extract_functions(text: str) -> List[Tuple[str, int, int, int]]:
    """Find each top-level function and return (name, header_start, body_start,
    body_end_exclusive) tuples. body_end_exclusive points just past the matching
    closing `}`.
    """
    out = []
    for m in FUNC_HEADER_RE.finditer(text):
        name = m.group('name')
        # find body via brace counter starting at the `{` consumed by the regex
        depth = 1
        i = m.end()
        n = len(text)
        while i < n and depth > 0:
            ch = text[i]
            if ch == '{':
                depth += 1
            elif ch == '}':
                depth -= 1
            i += 1
        if depth != 0:
            continue  # malformed; skip
        out.append((name, m.start(), m.end() - 1, i))
    return out


def remove_function_bodies(text: str, fns: List[Tuple[str, int, int, int]]) -> str:
    """Return `text` with the body of every function in `fns` removed,
    leaving only the preamble and (textual) gaps between functions.
    """
    if not fns:
        return text
    out = []
    pos = 0
    for _, hdr_start, _, body_end in fns:
        out.append(text[pos:hdr_start])
        pos = body_end
    out.append(text[pos:])
    return ''.join(out)


def emit_per_function(text: str, fns: List[Tuple[str, int, int, int]],
                      kind: str, output_root: Path, testcase: str,
                      bad_funcs: list, good_funcs: list) -> None:
    preamble = remove_function_bodies(text, fns)
    # Strip Juliet's `#include "std_testcase.h"` — analyze.sh provides juliet_helpers.h
    preamble = re.sub(r'^\s*#include\s+"std_testcase\.h"\s*\n', '', preamble, flags=re.MULTILINE)
    preamble = re.sub(r'^\s*#include\s+<std_testcase\.h>\s*\n', '', preamble, flags=re.MULTILINE)

    for name, hdr_start, _, body_end in fns:
        lname = name.lower()
        is_bad = 'bad' in lname
        is_good = 'good' in lname
        if not (is_bad or is_good):
            continue
        if kind == 'bad' and not is_bad:
            continue
        if kind == 'good' and not is_good:
            continue
        body = text[hdr_start:body_end]
        out_dir = output_root / f'{testcase}__{name}'
        out_dir.mkdir(parents=True, exist_ok=True)
        # bad.c if the function is bad, otherwise good.c — analyze.sh's
        # CMakeLists picks up both names from the GLOB.
        out_name = 'bad.c' if is_bad else 'good.c'
        (out_dir / out_name).write_text(preamble + '\n' + body + '\n')
        (bad_funcs if is_bad else good_funcs).append(f'{testcase}__{name}/{out_name}')


def process_one(entry: dict, output_root: Path,
                bad_funcs: list, good_funcs: list,
                skipped: list) -> None:
    testcase = entry['testcase']
    sources = [Path(p) for p in entry.get('original_sources', [])]
    if not sources:
        skipped.append((testcase, 'no_original_sources'))
        return
    # Concatenate all source parts (handles multi-file testcases)
    combined = []
    for sp in sources:
        if not sp.exists():
            skipped.append((testcase, f'missing:{sp}'))
            return
        combined.append(sp.read_text(errors='replace'))
    text = '\n'.join(combined)
    # Strip Juliet's std_testcase include up front (also done in emit, but
    # cheap to be defensive)
    text = text.replace('#include "std_testcase.h"', '')
    text = text.replace('#include <std_testcase.h>', '')

    bad_text  = run_unifdef(text, ['-UOMITBAD', '-DOMITGOOD', '-UINCLUDEMAIN'])
    good_text = run_unifdef(text, ['-DOMITBAD', '-UOMITGOOD', '-UINCLUDEMAIN'])

    bad_fns  = extract_functions(bad_text)
    good_fns = extract_functions(good_text)

    emit_per_function(bad_text,  bad_fns,  'bad',  output_root, testcase, bad_funcs, good_funcs)
    emit_per_function(good_text, good_fns, 'good', output_root, testcase, bad_funcs, good_funcs)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--manifest', type=Path, required=True,
                    help='Path to ceiling/funceval manifest.json')
    ap.add_argument('--juliet-dir', type=Path,
                    help='Override juliet testcases dir (default: derived from manifest entries)')
    ap.add_argument('--output-root', type=Path, required=True,
                    help='Where to write per-function .c files')
    ap.add_argument('--limit', type=int, default=None,
                    help='Process only first N manifest entries (for testing)')
    args = ap.parse_args()

    manifest = json.loads(args.manifest.read_text())
    if args.limit:
        manifest = manifest[:args.limit]

    args.output_root.mkdir(parents=True, exist_ok=True)
    bad_funcs, good_funcs, skipped = [], [], []
    for entry in manifest:
        try:
            process_one(entry, args.output_root, bad_funcs, good_funcs, skipped)
        except Exception as e:
            skipped.append((entry.get('testcase', '?'), f'error:{type(e).__name__}:{e}'))

    print(f'Testcases processed: {len(manifest) - len(skipped)} / {len(manifest)}')
    print(f'  bad-named functions extracted:  {len(bad_funcs)}')
    print(f'  good-named functions extracted: {len(good_funcs)}')
    if skipped:
        print(f'  skipped: {len(skipped)}')
        for tc, reason in skipped[:10]:
            print(f'    {tc}: {reason}')


if __name__ == '__main__':
    main()
