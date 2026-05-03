#!/usr/bin/env python3
"""
Emit a per-CWE breakdown of all per-function conditions, in markdown.
Reads eval_ceiling.json (or eval.json with --variant eval) for each
condition under funceval_O2_experiments/.

Usage:
    python -m scripts.decompeval.per_cwe_table > /tmp/by_cwe.md
    python -m scripts.decompeval.per_cwe_table --variant eval > /tmp/by_cwe_296.md
"""
import argparse
import json
import math
from pathlib import Path

CONDS = [
    ('reference',  '_reference_per_function'),
    ('ghidra',     'ghidra_per_function'),
    ('ghidra_inl', 'ghidra_inlined_per_function'),
    ('byte_dist',  'neural_byte_dist_per_function'),
    ('logprob',    'neural_logprob_per_function'),
]


def metrics(c):
    tp  = c.get('tp', 0);  fp  = c.get('fp', 0)
    fn  = c.get('fn', 0);  tn  = c.get('tn', 0)
    bfb = c.get('bf_bad', 0);  bfg = c.get('bf_good', 0)
    mib = c.get('mi_bad', 0);  mig = c.get('mi_good', 0)
    fn_all, tn_all = fn + bfb + mib, tn + bfg + mig
    p = tp/(tp+fp) if (tp+fp) else 0.0
    r = tp/(tp+fn) if (tp+fn) else 0.0
    f = 2*p*r/(p+r) if (p+r) else 0.0
    r_a = tp/(tp+fn_all) if (tp+fn_all) else 0.0
    f_a = 2*p*r_a/(p+r_a) if (p+r_a) else 0.0
    def _mcc(tp, fp, fn, tn):
        d = (tp+fp)*(tp+fn)*(tn+fp)*(tn+fn)
        return (tp*tn - fp*fn)/math.sqrt(d) if d > 0 else 0.0
    return {
        'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
        'silent': bfb + bfg + mib + mig,
        'p': p, 'r': r, 'f1': f, 'mcc': _mcc(tp, fp, fn, tn),
        'r_all': r_a, 'f1_all': f_a, 'mcc_all': _mcc(tp, fp, fn_all, tn_all),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--exp-root', type=Path,
                    default=Path('data/downstream/juliet-test-suite-c/funceval_O2_experiments'))
    ap.add_argument('--variant', default='eval_ceiling',
                    choices=['eval', 'eval_ceiling'],
                    help='Which eval json to read (default: eval_ceiling)')
    args = ap.parse_args()

    data = {}
    cwes = set()
    for label, c in CONDS:
        e = json.loads((args.exp_root / c / f'{args.variant}.json').read_text())
        data[label] = e['per_cwe']
        cwes.update(int(k) for k in e['per_cwe'])

    ref = data['reference']
    bad_only_cwes = []
    good_only_cwes = []
    bothful_cwes = []
    for cwe in sorted(cwes):
        rc = ref.get(str(cwe), {})
        n_bad  = rc.get('tp', 0) + rc.get('fn', 0) + rc.get('bf_bad',  0) + rc.get('mi_bad',  0)
        n_good = rc.get('fp', 0) + rc.get('tn', 0) + rc.get('bf_good', 0) + rc.get('mi_good', 0)
        if n_bad == 0:
            good_only_cwes.append((cwe, n_good))
        elif n_good == 0:
            bad_only_cwes.append((cwe, n_bad))
        else:
            bothful_cwes.append((cwe, n_bad, n_good))

    print(f'## Per-CWE breakdown ({args.variant} manifest)\n')
    print('Each row is one condition on one CWE. `silent` = build_failed + missing.')
    print('`F1*` and `MCC*` are the silent-as-negative variants.\n')

    print('### CWEs with both bad and good entries\n')
    print('| CWE | n_b | n_g | cond | TP | FP | FN | TN | sil | P | R | F1 | MCC | R\\* | F1\\* | MCC\\* |')
    print('|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for cwe, n_bad, n_good in bothful_cwes:
        for label, c in CONDS:
            cw = data[label].get(str(cwe))
            if not cw:
                continue
            m = metrics(cw)
            cwe_disp = f'CWE-{cwe}' if label == 'reference' else ''
            nb_disp  = str(n_bad)   if label == 'reference' else ''
            ng_disp  = str(n_good)  if label == 'reference' else ''
            print(f'| {cwe_disp} | {nb_disp} | {ng_disp} | {label} '
                  f'| {m["tp"]} | {m["fp"]} | {m["fn"]} | {m["tn"]} | {m["silent"]} '
                  f'| {m["p"]:.2f} | {m["r"]:.2f} | {m["f1"]:.2f} | {m["mcc"]:+.2f} '
                  f'| {m["r_all"]:.2f} | {m["f1_all"]:.2f} | {m["mcc_all"]:+.2f} |')

    if good_only_cwes:
        print()
        print('### CWEs with only good entries (no F1 — no positives possible)\n')
        print('Reference TN counts shown to confirm the manifest contains them:\n')
        print('| CWE | n_g | reference TN | byte_dist FP | logprob FP | ghidra FP |')
        print('|---:|---:|---:|---:|---:|---:|')
        for cwe, n_good in good_only_cwes:
            r_tn = data['reference'].get(str(cwe), {}).get('tn', 0)
            b_fp = data['byte_dist'].get(str(cwe), {}).get('fp', 0)
            l_fp = data['logprob'].get(str(cwe), {}).get('fp', 0)
            g_fp = data['ghidra'].get(str(cwe), {}).get('fp', 0)
            print(f'| CWE-{cwe} | {n_good} | {r_tn} | {b_fp} | {l_fp} | {g_fp} |')

    if bad_only_cwes:
        print()
        print('### CWEs with only bad entries (no precision denominator from goods)\n')
        for cwe, n_bad in bad_only_cwes:
            print(f'- CWE-{cwe}: n_bad={n_bad}')


if __name__ == '__main__':
    main()
