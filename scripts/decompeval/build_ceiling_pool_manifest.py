#!/usr/bin/env python3
"""
Build a manifest of Juliet testcases (no binaries required) so CodeQL
can be run against the preprocessed original sources to establish a
"ceiling" set — testcases where CodeQL reliably flags the bad variant
and not the good variant.

Stratified sample: up to --per-cwe testcases per CWE (optionally
restrict to --cwes).  Output format is a superset of the bin_subset_2
manifest so populate_reference.py can consume it directly.
"""
import argparse
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

DEFAULT_JULIET_DIR = 'data/downstream/juliet-test-suite-c'


def list_testcase_stems(testcases_root: Path):
    """Return {cwe_dir: {stem: [source_paths...]}}."""
    # A stem is CWE..._NN (without trailing a/b/aa suffix and without .c).
    by_cwe: dict = defaultdict(lambda: defaultdict(list))
    for p in testcases_root.rglob('CWE*.c'):
        m = re.match(r'^(.*?)_(\d{2,3})(?:[a-z]+)?$', p.stem)
        if not m:
            continue
        stem = f"{m.group(1)}_{m.group(2)}"
        # Find the CWE top-level dir (first part with CWE prefix under root)
        try:
            rel = p.relative_to(testcases_root)
        except ValueError:
            continue
        cwe_dir = rel.parts[0] if rel.parts else 'unknown'
        by_cwe[cwe_dir][stem].append(p)
    # Skip w32/wchar_t windows-only variants (can't build on Linux).
    filtered = defaultdict(dict)
    for cwe_dir, stems in by_cwe.items():
        for stem, paths in stems.items():
            if '_w32_' in stem or '_wchar_t_' in stem:
                continue
            filtered[cwe_dir][stem] = sorted(paths)
    return filtered


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--repo-root', type=Path, default=Path('.'))
    ap.add_argument('--juliet-dir', type=Path, default=None)
    ap.add_argument('--cwes', default='',
                    help='Comma-separated CWE numbers to include. '
                         'Empty = all CWEs present in testcases/.')
    ap.add_argument('--per-cwe', type=int, default=20,
                    help='Max testcases sampled per CWE (default 20).')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--output', type=Path, default=None,
                    help='Default: <juliet_dir>/manifest_ceiling_pool.json')
    args = ap.parse_args()

    juliet_dir = args.juliet_dir or (args.repo_root / DEFAULT_JULIET_DIR)
    output = args.output or (juliet_dir / 'manifest_ceiling_pool.json')

    testcases_root = juliet_dir / 'testcases'
    if not testcases_root.exists():
        sys.exit(f'ERROR: testcases/ not found: {testcases_root}')

    cwe_filter: set[int] = set()
    if args.cwes.strip():
        cwe_filter = {int(c) for c in args.cwes.split(',') if c.strip()}

    print(f'Scanning {testcases_root}...')
    by_cwe = list_testcase_stems(testcases_root)
    print(f'  Found {len(by_cwe)} CWE dirs, '
          f'{sum(len(s) for s in by_cwe.values())} testcase stems')

    rng = random.Random(args.seed)
    entries = []
    per_cwe_selected = {}
    for cwe_dir, stems in sorted(by_cwe.items()):
        m = re.match(r'CWE(\d+)', cwe_dir)
        if not m:
            continue
        cwe_num = int(m.group(1))
        if cwe_filter and cwe_num not in cwe_filter:
            continue
        stem_items = sorted(stems.items())
        if len(stem_items) > args.per_cwe:
            stem_items = rng.sample(stem_items, args.per_cwe)
            stem_items.sort()
        per_cwe_selected[cwe_num] = len(stem_items)
        for stem, paths in stem_items:
            entries.append({
                'cwe':              cwe_num,
                'cwe_dir':          cwe_dir,
                'testcase':         stem,
                'original_sources': [str(p) for p in paths],
                # Populators check these but tolerate missing — OK for ceiling.
                'ghidra_good_c':    '',
                'ghidra_bad_c':     '',
            })

    output.write_text(json.dumps(entries, indent=2))
    print(f'Wrote {len(entries)} entries to {output}')
    print('Per-CWE sampled count:')
    for cwe in sorted(per_cwe_selected):
        print(f'  CWE{cwe}: {per_cwe_selected[cwe]}')


if __name__ == '__main__':
    main()
