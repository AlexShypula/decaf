#!/usr/bin/env python3
"""
Per-function aggregation of CodeQL SARIF, keyed on function_manifest.json.

For each manifest entry (testcase, func_name, kind, cwe), we ask: did any
SARIF result fire in this entry's per-function dir, with a rule whose CWE
tags include the entry's CWE? That's the function-level analogue of
sarif_file_level.py's CWE-fairness gate.

Outcomes per entry:
    flagged       compiled + matching-CWE rule fired in this dir
    unflagged     compiled + no matching-CWE rule fired
    build_failed  present on disk but failed to compile
    missing       populator didn't produce the file

Metrics:
    coverage          present / expected
    compile_rate      compiled / present
    accuracy_compiled (TP + TN) / (TP + TN + FP + FN)
    precision / recall / f1   (over compiled only)
    mcc               Matthews correlation (compiled only)
    TP = bad-named  + flagged
    FP = good-named + flagged
    FN = bad-named  + unflagged
    TN = good-named + unflagged

  "Inclusive" variants (suffix _all): treat build_failed + missing as a
  predicted-negative (the system produced no flag, so it implicitly says
  "not buggy"). This is the fairer cross-condition number — penalises
  conditions that fail to compile bad functions instead of dropping them.
    TP_all = TP                                  (must compile + flag)
    FP_all = FP                                  (must compile + flag)
    FN_all = FN + build_failed_bad + missing_bad   (silent on a bug)
    TN_all = TN + build_failed_good + missing_good (silent on a non-bug)
    precision_all / recall_all / f1_all / mcc_all / accuracy_all over these.

Usage:
    python -m scripts.decompeval.sarif_function_level \
        --sarif    .../experiments_func/<cond>/codeql_results.sarif \
        --src-root .../experiments_func/<cond>/src \
        --function-manifest data/.../function_manifest.json \
        --build-failures .../build/build_failures.txt \
        --json-out .../experiments_func/<cond>/eval.json
"""
import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path


def _prf1(tp: int, fp: int, fn: int):
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f1


def _mcc(tp: int, fp: int, fn: int, tn: int):
    num = tp * tn - fp * fn
    denom_sq = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    if denom_sq <= 0:
        return 0.0
    return num / math.sqrt(denom_sq)


def load_sarif(sarif_path: Path):
    """Return: rule_cwes (rule_id -> set[int]) and dir_kind_rules
    (dict {(per_func_dir, kind): set[rule_id]})."""
    data = json.loads(sarif_path.read_text())
    run = data['runs'][0]
    rule_cwes = {}
    for r in run['tool']['driver'].get('rules', []):
        tags = r.get('properties', {}).get('tags', [])
        rule_cwes[r['id']] = {
            int(t.split('-')[-1])
            for t in tags if t.startswith('external/cwe/cwe-')
        }
    fires = defaultdict(set)
    for r in run.get('results', []):
        rule_id = r.get('ruleId', '')
        try:
            uri = r['locations'][0]['physicalLocation']['artifactLocation']['uri']
        except (KeyError, IndexError):
            continue
        parts = Path(uri).parts
        if len(parts) < 2 or parts[-1] not in ('bad.c', 'good.c'):
            continue
        kind = parts[-1][:-2]  # bad / good
        per_func_dir = parts[-2]
        fires[(per_func_dir, kind)].add(rule_id)
    return rule_cwes, fires


def parse_build_failures(path: Path):
    """build_failures.txt has one path per line like `<TC>__<func>/bad.c`."""
    if not path.exists():
        return set()
    failed = set()
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        parts = Path(line).parts
        if len(parts) >= 2 and parts[-1] in ('bad.c', 'good.c'):
            failed.add((parts[-2], parts[-1][:-2]))
    return failed


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--sarif', type=Path, required=True)
    ap.add_argument('--src-root', type=Path, required=True)
    ap.add_argument('--function-manifest', type=Path, required=True)
    ap.add_argument('--build-failures', type=Path, default=None)
    ap.add_argument('--json-out', type=Path, default=None)
    ap.add_argument('--by-cwe', action='store_true')
    args = ap.parse_args()

    fmanifest = json.loads(args.function_manifest.read_text())
    rule_cwes, fires = load_sarif(args.sarif)
    enabled_cwes = frozenset(c for cs in rule_cwes.values() for c in cs)
    build_failed = parse_build_failures(
        args.build_failures or (args.src_root.parent / 'build/build_failures.txt')
    )

    # Set of (dir, kind) currently on disk
    present = set()
    for d in args.src_root.iterdir():
        if not d.is_dir():
            continue
        for k in ('bad', 'good'):
            if (d / f'{k}.c').exists():
                present.add((d.name, k))

    counts = defaultdict(lambda: defaultdict(int))
    detail = {'flagged_bad': [], 'flagged_good': [],
              'unflagged_bad': [], 'unflagged_good': [],
              'build_failed': [], 'missing': []}

    for entry in fmanifest:
        testcase = entry['testcase']
        func_name = entry['func_name']
        kind = entry['kind']
        cwe = entry['cwe']
        per_func_dir = f"{testcase}__{func_name}"
        key = (per_func_dir, kind)

        if cwe not in enabled_cwes:
            # No rule even targets this CWE; not evaluable.
            continue

        if key not in present:
            counts[cwe][f'mi_{kind}'] += 1
            detail['missing'].append({'tc': testcase, 'fn': func_name, 'kind': kind, 'cwe': cwe})
            continue
        if key in build_failed:
            counts[cwe][f'bf_{kind}'] += 1
            detail['build_failed'].append({'tc': testcase, 'fn': func_name, 'kind': kind, 'cwe': cwe})
            continue

        rules_fired = fires.get(key, set())
        matching_fired = any(cwe in rule_cwes.get(rid, set()) for rid in rules_fired)

        if matching_fired:
            if kind == 'bad':
                counts[cwe]['tp'] += 1
                detail['flagged_bad'].append({'tc': testcase, 'fn': func_name, 'cwe': cwe})
            else:
                counts[cwe]['fp'] += 1
                detail['flagged_good'].append({'tc': testcase, 'fn': func_name, 'cwe': cwe})
        else:
            if kind == 'bad':
                counts[cwe]['fn'] += 1
                detail['unflagged_bad'].append({'tc': testcase, 'fn': func_name, 'cwe': cwe})
            else:
                counts[cwe]['tn'] += 1
                detail['unflagged_good'].append({'tc': testcase, 'fn': func_name, 'cwe': cwe})

    def s(f): return sum(counts[c][f] for c in counts)
    tp, fp, fn_, tn = s('tp'), s('fp'), s('fn'), s('tn')
    bf_bad, bf_good = s('bf_bad'), s('bf_good')
    mi_bad, mi_good = s('mi_bad'), s('mi_good')
    expected = tp + fp + fn_ + tn + bf_bad + bf_good + mi_bad + mi_good

    denom_c = tp + fp + fn_ + tn
    present_c = denom_c + bf_bad + bf_good
    compile_rate = denom_c / present_c if present_c else 0.0
    coverage = present_c / expected if expected else 0.0
    acc_c = (tp + tn) / denom_c if denom_c else 0.0
    prec, rec, f1 = _prf1(tp, fp, fn_)
    mcc = _mcc(tp, fp, fn_, tn)

    # Inclusive ("_all"): build_failed/missing → predicted-negative.
    # Bad+silent → FN, good+silent → TN. Precision unchanged (FP only
    # comes from compiled+flagged); recall and F1 fall as compile rate
    # drops; accuracy_all / mcc_all reward compiling-and-not-flagging
    # the goods rather than just dropping them.
    fn_all = fn_ + bf_bad + mi_bad
    tn_all = tn + bf_good + mi_good
    prec_a, rec_a, f1_a = _prf1(tp, fp, fn_all)
    mcc_a = _mcc(tp, fp, fn_all, tn_all)
    acc_a = (tp + tn_all) / expected if expected else 0.0

    print(f'SARIF       : {args.sarif}')
    print(f'Manifest    : {args.function_manifest}')
    print(f'  Expected functions   : {expected}')
    print(f'  Present on disk      : {present_c}')
    print(f'  Compiled successfully: {denom_c}')
    print(f'  Coverage             : {coverage:.3f}')
    print(f'  Compile rate         : {compile_rate:.3f}')
    print()
    print(f'  TP : {tp:>4}   FP : {fp:>4}')
    print(f'  FN : {fn_:>4}   TN : {tn:>4}')
    print(f'  build_failed : bad={bf_bad} good={bf_good}')
    print(f'  missing      : bad={mi_bad} good={mi_good}')
    print()
    print(f'  Compiled-only:')
    print(f'    Precision         : {prec:.3f}')
    print(f'    Recall            : {rec:.3f}')
    print(f'    F1                : {f1:.3f}')
    print(f'    Accuracy          : {acc_c:.3f}')
    print(f'    MCC               : {mcc:.3f}')
    print(f'  All (silent=neg):')
    print(f'    FN_all={fn_all}  TN_all={tn_all}')
    print(f'    Precision_all     : {prec_a:.3f}')
    print(f'    Recall_all        : {rec_a:.3f}')
    print(f'    F1_all            : {f1_a:.3f}')
    print(f'    Accuracy_all      : {acc_a:.3f}')
    print(f'    MCC_all           : {mcc_a:.3f}')

    if args.by_cwe:
        print()
        print('Per-CWE:')
        print(f"  {'CWE':<6} {'TP':>4} {'FP':>4} {'FN':>4} {'TN':>4} {'BF':>4} {'MI':>4} "
              f"{'F1':>6} {'F1*':>6} {'MCC':>6} {'MCC*':>6}    (* = silent-as-neg)")
        for cwe in sorted(counts):
            if cwe not in enabled_cwes:
                continue
            c = counts[cwe]
            t, fp_ = c['tp'], c['fp']
            fn_c, tn_c = c['fn'], c['tn']
            bfb, bfg = c['bf_bad'], c['bf_good']
            mib, mig = c['mi_bad'], c['mi_good']
            bf = bfb + bfg
            mi = mib + mig
            _, _, f = _prf1(t, fp_, fn_c)
            m = _mcc(t, fp_, fn_c, tn_c)
            _, _, f_all = _prf1(t, fp_, fn_c + bfb + mib)
            m_all = _mcc(t, fp_, fn_c + bfb + mib, tn_c + bfg + mig)
            print(f"  {cwe:<6} {t:>4} {fp_:>4} {fn_c:>4} {tn_c:>4} {bf:>4} {mi:>4} "
                  f"{f:>6.3f} {f_all:>6.3f} {m:>6.3f} {m_all:>6.3f}")

    if args.json_out:
        args.json_out.write_text(json.dumps({
            'sarif': str(args.sarif),
            'function_manifest': str(args.function_manifest),
            'overall': {
                'tp': tp, 'fp': fp, 'fn': fn_, 'tn': tn,
                'build_failed_bad': bf_bad, 'build_failed_good': bf_good,
                'missing_bad': mi_bad, 'missing_good': mi_good,
                'expected': expected, 'present': present_c, 'compiled': denom_c,
                'coverage': coverage, 'compile_rate': compile_rate,
                # compiled-only
                'precision': prec, 'recall': rec, 'f1': f1,
                'accuracy_compiled': acc_c, 'mcc': mcc,
                # silent-as-negative variants
                'fn_all': fn_all, 'tn_all': tn_all,
                'precision_all': prec_a, 'recall_all': rec_a, 'f1_all': f1_a,
                'accuracy_all': acc_a, 'mcc_all': mcc_a,
            },
            'per_cwe': {str(c): dict(counts[c]) for c in counts},
            'detail': detail,
        }, indent=2))
        print(f'\nJSON: {args.json_out}')


if __name__ == '__main__':
    main()
