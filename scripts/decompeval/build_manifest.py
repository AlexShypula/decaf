#!/usr/bin/env python3
"""
Build manifest JSON from bin_subset_2/ (stripped binaries only).

Resolves Juliet source paths and pre-computes paths into Ghidra + neural
decompiler output dirs. Skips Windows-only testcases.

Output file name convention: manifest_bin_subset_2_<opt>_stripped.json
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

DEFAULT_JULIET_DIR = 'data/downstream/juliet-test-suite-c'
DEFAULT_OUTPUT     = 'manifest_bin_subset_2_O0_stripped.json'

NEURAL_METHODS = ('vanilla', 'logprob', 'bytewise')


def testcase_stem(bin_name: str) -> str:
    return re.sub(r'-(good|bad)-stripped$', '', bin_name)


def build_source_index(juliet_src_root: Path) -> dict[str, list[Path]]:
    """Index all .c/.cpp files by stem once to avoid repeated rglob calls."""
    index: dict[str, list[Path]] = defaultdict(list)
    for p in juliet_src_root.rglob('*.c'):
        index[p.stem].append(p)
    for p in juliet_src_root.rglob('*.cpp'):
        index[p.stem].append(p)
    return index


def find_juliet_sources(index: dict[str, list[Path]], stem: str) -> list[Path]:
    """Find .c/.cpp files that contributed to this binary using pre-built index.

    Multi-file testcases use suffixes like _51a.c, _54d.c. If stem ends
    in _NN we also match _NN[a-z].c files.
    """
    m = re.match(r'^(.*?)_(\d{2,3})$', stem)
    if not m:
        return sorted(index.get(stem, []))

    prefix, variant = m.group(1), m.group(2)
    results: set[Path] = set()
    # exact match
    results.update(index.get(stem, []))
    # multi-file suffixes: _NNa, _NNb, ..., _NNaa, _NNab, ...
    import string
    for c in string.ascii_lowercase:
        results.update(index.get(f'{prefix}_{variant}{c}', []))
        for c2 in string.ascii_lowercase:
            results.update(index.get(f'{prefix}_{variant}{c}{c2}', []))
    return sorted(results)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--repo-root', type=Path, default=Path('.'))
    ap.add_argument('--juliet-dir', type=Path, default=None,
                    help='Path to juliet-test-suite-c/ (default: repo_root/data/downstream/juliet-test-suite-c)')
    ap.add_argument('--output', type=Path, default=None,
                    help='Output path (default: <juliet_dir>/manifest_bin_subset_2_O0_stripped.json)')
    args = ap.parse_args()

    juliet_dir = args.juliet_dir or (args.repo_root / DEFAULT_JULIET_DIR)
    output     = args.output     or (juliet_dir / DEFAULT_OUTPUT)

    bin_root   = juliet_dir / 'bin_subset_2'
    juliet_src = juliet_dir / 'testcases'
    per_binary = juliet_dir / 'batch_output_subset_2/per_binary'

    for p, n in [(bin_root, 'bin_subset_2'), (juliet_src, 'testcases'),
                 (per_binary, 'per_binary')]:
        if not p.exists():
            sys.exit(f'ERROR: {n} not found: {p}')

    neural_roots = {m: juliet_dir / f'source_subset_2_{m}' for m in NEURAL_METHODS}
    for m, p in neural_roots.items():
        if not p.exists():
            print(f'WARN: neural source root for {m} not found: {p}')

    print('Indexing Juliet sources...')
    src_index = build_source_index(juliet_src)
    print(f'  {sum(len(v) for v in src_index.values())} source files indexed')

    entries = []
    skipped = defaultdict(int)

    for cwe_dir in sorted(bin_root.iterdir()):
        if not cwe_dir.is_dir() or cwe_dir.name == 'support':
            continue
        m_cwe = re.match(r'CWE(\d+)', cwe_dir.name)
        if not m_cwe:
            skipped['non_cwe_dir'] += 1
            continue
        cwe_num = int(m_cwe.group(1))

        good_dir = cwe_dir / 'good'
        bad_dir  = cwe_dir / 'bad'
        if not (good_dir.exists() and bad_dir.exists()):
            skipped['missing_good_or_bad_dir'] += 1
            continue

        for good_bin in sorted(good_dir.iterdir()):
            if not good_bin.name.endswith('-good-stripped'):
                continue
            stem = testcase_stem(good_bin.name)
            bad_bin = bad_dir / f'{stem}-bad-stripped'
            if not bad_bin.exists():
                skipped['no_paired_bad_stripped'] += 1
                continue
            if '_w32_' in stem or '_wchar_t_' in stem:
                skipped['win32'] += 1
                continue

            original_sources = find_juliet_sources(src_index, stem)
            if not original_sources:
                skipped['no_original_source'] += 1
                continue

            cwe_name = cwe_dir.name

            ghidra_good = (per_binary / cwe_name / 'good' /
                           f'{stem}-good-stripped' / 'ghidra_output' /
                           f'{stem}-good-stripped.c')
            ghidra_bad  = (per_binary / cwe_name / 'bad' /
                           f'{stem}-bad-stripped' / 'ghidra_output' /
                           f'{stem}-bad-stripped.c')

            neural_paths = {}
            for method, root in neural_roots.items():
                neural_paths[f'neural_{method}_good'] = str(
                    root / cwe_name / 'good' / f'{stem}-good-stripped.c')
                neural_paths[f'neural_{method}_bad'] = str(
                    root / cwe_name / 'bad'  / f'{stem}-bad-stripped.c')

            entries.append({
                'cwe':              cwe_num,
                'cwe_dir':          cwe_name,
                'testcase':         stem,
                'good_binary':      str(good_bin),
                'bad_binary':       str(bad_bin),
                'ghidra_good_c':    str(ghidra_good),
                'ghidra_bad_c':     str(ghidra_bad),
                **neural_paths,
                'original_sources': [str(p) for p in original_sources],
            })

    output.write_text(json.dumps(entries, indent=2))
    print(f'Wrote {len(entries)} entries to {output}')
    if skipped:
        print('Skipped:')
        for reason, n in sorted(skipped.items()):
            print(f'  {reason}: {n}')


if __name__ == '__main__':
    main()
