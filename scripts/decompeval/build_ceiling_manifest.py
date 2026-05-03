#!/usr/bin/env python3
"""
Filter function_manifest.json to entries where the reference (perfect-source)
is correct: bad-named entries that CodeQL flags (TP) and good-named entries
that compile and are not flagged (TN). Drops:

    flagged_good   reference itself emits a false positive
    unflagged_bad  reference compiles but CodeQL doesn't fire
    build_failed   reference fails to compile (unifdef + gcc gave up)
    missing        reference populator didn't produce output

The point: with this filter, the reference-condition F1 / Acc / MCC are
1.000 by construction, so the gap between any decompiler and the ceiling
is purely the decompiler's fault — no "manifest noise" confound.

Usage:
    python -m scripts.decompeval.build_ceiling_manifest \\
        --reference-eval data/.../funceval_O2_experiments/_reference_per_function/eval.json \\
        --manifest       data/.../function_manifest.json \\
        --output         data/.../function_manifest_ceiling100.json
"""
import argparse
import json
import random
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--reference-eval', type=Path, required=True,
                    help='eval.json from _reference_per_function (must contain `detail`)')
    ap.add_argument('--manifest', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--balance', action='store_true',
                    help='Randomly drop excess bads or goods so |bad|=|good|.')
    ap.add_argument('--seed', type=int, default=0,
                    help='RNG seed for --balance (default: 0, reproducible).')
    args = ap.parse_args()

    ref = json.loads(args.reference_eval.read_text())
    detail = ref['detail']
    keep = {(e['tc'], e['fn'], 'bad')  for e in detail['flagged_bad']} \
         | {(e['tc'], e['fn'], 'good') for e in detail['unflagged_good']}

    manifest = json.loads(args.manifest.read_text())
    filtered = [m for m in manifest
                if (m['testcase'], m['func_name'], m['kind']) in keep]

    n_bad  = sum(1 for m in filtered if m['kind'] == 'bad')
    n_good = sum(1 for m in filtered if m['kind'] == 'good')

    dropped_to_balance = []
    if args.balance and n_bad != n_good:
        rng = random.Random(args.seed)
        majority = 'bad' if n_bad > n_good else 'good'
        n_drop = abs(n_bad - n_good)
        majority_idx = [i for i, m in enumerate(filtered) if m['kind'] == majority]
        drop_idx = set(rng.sample(majority_idx, n_drop))
        dropped_to_balance = [filtered[i] for i in sorted(drop_idx)]
        filtered = [m for i, m in enumerate(filtered) if i not in drop_idx]
        n_bad  = sum(1 for m in filtered if m['kind'] == 'bad')
        n_good = sum(1 for m in filtered if m['kind'] == 'good')

    args.output.write_text(json.dumps(filtered, indent=2))
    print(f'Kept {len(filtered)}/{len(manifest)} entries')
    print(f'  bad={n_bad}  good={n_good}')
    print(f'  dropped: flagged_good={len(detail["flagged_good"])}  '
          f'unflagged_bad={len(detail["unflagged_bad"])}  '
          f'build_failed={len(detail["build_failed"])}  '
          f'missing={len(detail["missing"])}')
    if dropped_to_balance:
        print(f'  randomly dropped to balance (seed={args.seed}): '
              f'{len(dropped_to_balance)} {dropped_to_balance[0]["kind"]}')
        for m in dropped_to_balance:
            print(f'    {m["testcase"]} :: {m["func_name"]}')
    print(f'-> {args.output}')


if __name__ == '__main__':
    main()
