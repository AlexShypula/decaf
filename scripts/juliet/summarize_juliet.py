#!/usr/bin/env python3
"""
Print the headline Juliet table from each condition's eval_ceiling.json.

Reads <funceval_O2_experiments>/<cond>/eval_ceiling.json for each known
condition, extracts the silent-as-negative metrics, and prints the
comparison table reported in the paper.

Usage:
    python3 -m scripts.juliet.summarize_juliet
    python3 -m scripts.juliet.summarize_juliet --variant eval         # 296-entry manifest
    python3 -m scripts.juliet.summarize_juliet --markdown > out.md
"""
import argparse
import json
from pathlib import Path

DEFAULT_EXP = Path('data/downstream/juliet-test-suite-c/funceval_O2_experiments')

# (display name, condition dir under funceval_O2_experiments/)
# All neural conditions use no-system-headers to match the paper. The vanilla
# row reports the no-rerank baseline (sample 0 by ranking_vanilla).
CONDS = [
    ('Reference (ceiling)',  '_reference_per_function'),
    ('Ghidra',               'ghidra_per_function'),
    ('Decaf vanilla',        'neural_no_headers_vanilla_per_function'),
    ('Decaf byte_dist',      'neural_no_headers_byte_dist_per_function'),
    ('Decaf logprob',        'neural_no_headers_logprob_per_function'),
]


def load(exp_root: Path, cond: str, variant: str):
    p = exp_root / cond / f'{variant}.json'
    if not p.exists():
        return None
    return json.loads(p.read_text())['overall']


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--exp-root', type=Path, default=DEFAULT_EXP)
    ap.add_argument('--variant', default='eval_ceiling',
                    choices=['eval', 'eval_ceiling'],
                    help='eval = 296-entry manifest; eval_ceiling = 238 balanced')
    ap.add_argument('--markdown', action='store_true',
                    help='Emit a markdown table instead of plain text')
    args = ap.parse_args()

    rows = []
    for label, cond in CONDS:
        e = load(args.exp_root, cond, args.variant)
        if e is None:
            rows.append((label, None))
        else:
            rows.append((label, e))

    manifest_label = '238 ceiling-balanced' if args.variant == 'eval_ceiling' else '296'
    if args.markdown:
        print(f'# Juliet O2 — function-level (silent-as-negative, {manifest_label} manifest)\n')
        print('| Condition | Compile | P | R | F1 | MCC | TP | FP | FN | TN | BF |')
        print('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
        for label, e in rows:
            if e is None:
                print(f'| {label} | — | — | — | — | — | — | — | — | — | — |')
                continue
            bf = e['build_failed_bad'] + e['build_failed_good']
            print(f"| {label} | {e['compile_rate']*100:.1f}% | {e['precision']*100:.1f} | "
                  f"{e['recall_all']*100:.1f} | {e['f1_all']*100:.1f} | "
                  f"{e['mcc_all']:+.3f} | {e['tp']} | {e['fp']} | {e['fn']} | {e['tn']} | {bf} |")
    else:
        print(f'\nJuliet O2 — function-level (silent-as-negative, {manifest_label} manifest)\n')
        print(f'{"Condition":<32} {"Comp":>7} {"P":>6} {"R":>6} {"F1":>6} {"MCC":>7} '
              f'{"TP":>4} {"FP":>4} {"FN":>4} {"TN":>4} {"BF":>4}')
        print('-' * 100)
        for label, e in rows:
            if e is None:
                print(f'{label:<32} (eval file missing)')
                continue
            bf = e['build_failed_bad'] + e['build_failed_good']
            print(f"{label:<32} {e['compile_rate']*100:>6.1f}% "
                  f"{e['precision']*100:>6.1f} {e['recall_all']*100:>6.1f} "
                  f"{e['f1_all']*100:>6.1f} {e['mcc_all']:>+7.3f} "
                  f"{e['tp']:>4} {e['fp']:>4} {e['fn']:>4} {e['tn']:>4} {bf:>4}")
        print()


if __name__ == '__main__':
    main()
