#!/usr/bin/env python3
"""Pre-flight check: verify every expected input path exists."""
import argparse
from pathlib import Path

# Paths relative to JULIET_DIR (data/downstream/juliet-test-suite-c/)
EXPECTED = {
    'bin_subset_2':      'bin_subset_2',
    'testcases':         'testcases',
    'testcasesupport':   'testcasesupport',
    'per_binary':        'batch_output_subset_2/per_binary',
    'source_vanilla':    'source_subset_2_vanilla',
    'source_logprob':    'source_subset_2_logprob',
    'source_bytewise':   'source_subset_2_bytewise',
}

DEFAULT_JULIET_DIR = 'data/downstream/juliet-test-suite-c'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo-root', type=Path, default=Path('.'))
    ap.add_argument('--juliet-dir', type=Path, default=None,
                    help='Path to juliet-test-suite-c/ (default: repo_root/data/downstream/juliet-test-suite-c)')
    args = ap.parse_args()

    juliet_dir = args.juliet_dir or (args.repo_root / DEFAULT_JULIET_DIR)
    print(f'Juliet dir: {juliet_dir.resolve()}')

    all_good = True
    for name, rel in EXPECTED.items():
        p = juliet_dir / rel
        if p.exists():
            n = len(list(p.iterdir()))
            print(f'  \u2713 {name}: {p} ({n} entries)')
        else:
            print(f'  \u2717 {name}: {p}  MISSING')
            all_good = False

    print('\nSpot checks:')
    bin_root = juliet_dir / 'bin_subset_2'
    if bin_root.exists():
        cwes = sorted([p for p in bin_root.iterdir()
                       if p.is_dir() and p.name.startswith('CWE')])
        print(f'  bin_subset_2: {len(cwes)} CWE dirs')
        if cwes:
            s = cwes[0]
            g = list((s / 'good').glob('*-good-stripped')) if (s / 'good').exists() else []
            b = list((s / 'bad').glob('*-bad-stripped')) if (s / 'bad').exists() else []
            print(f'    {s.name}: {len(g)} good-stripped, {len(b)} bad-stripped')

    pb = juliet_dir / 'batch_output_subset_2/per_binary'
    if pb.exists():
        cwes = sorted([p for p in pb.iterdir()
                       if p.is_dir() and p.name.startswith('CWE')])
        print(f'  per_binary: {len(cwes)} CWE dirs')
        if cwes:
            s = cwes[0]
            stems = list((s / 'bad').iterdir()) if (s / 'bad').exists() else []
            print(f'    {s.name}/bad: {len(stems)} per-stem dirs')
            if stems:
                gh = stems[0] / 'ghidra_output'
                cf = list(gh.glob('*.c')) if gh.exists() else []
                print(f'    sample ghidra_output: {len(cf)} .c files')

    for m in ('vanilla', 'logprob', 'bytewise'):
        r = juliet_dir / f'source_subset_2_{m}'
        if r.exists():
            cwes = sorted([p for p in r.iterdir()
                           if p.is_dir() and p.name.startswith('CWE')])
            print(f'  source_subset_2_{m}: {len(cwes)} CWE dirs')
            if cwes:
                s = cwes[0]
                bf = list((s / 'bad').glob('*.c')) if (s / 'bad').exists() else []
                gf = list((s / 'good').glob('*.c')) if (s / 'good').exists() else []
                print(f'    {s.name}: {len(gf)} good, {len(bf)} bad')

    print('\n' + ('OK' if all_good else 'FAIL: inputs missing'))
    return 0 if all_good else 1


if __name__ == '__main__':
    import sys
    sys.exit(main())
