#!/usr/bin/env python3
"""
File-level precision/recall/accuracy for CodeQL SARIF on decompiled Juliet.

Uses the manifest as source-of-truth for expected (testcase, kind) pairs so
conditions with different coverage are evaluated against the same target set.

Per-pair outcomes:
    flagged      : matching-CWE rule fired (counted as TP/FP regardless of
                   compile status — CodeQL extracts partial facts even from
                   TUs that don't fully compile, and a fired rule is a real
                   detection).
    unflagged    : compiled + no matching-CWE rule fired (TN/FN).
    build_failed : present on disk but failed to compile AND not flagged
                   (rule never fired, could be because extraction was too
                   partial — excluded from compiled-only TP/FP/FN/TN).
    missing      : populator didn't produce the file.

CWE-fairness gate: SARIF results only count toward TP/FP if the firing rule's
CWE tags include the file's directory CWE.

Two metric families (mirrors sarif_function_level.py):

    Compiled-only:
        precision / recall / f1 / accuracy_compiled / mcc
        — build_failed and missing excluded from every term.

    Silent-as-negative ("_all" variants):
        FN_all = FN + bf_bad  + mi_bad     # silent on a bug → missed
        TN_all = TN + bf_good + mi_good    # silent on non-bug → correct
        precision_all = precision (FP only comes from compiled+flagged)
        recall_all    = TP / (TP + FN_all)
        f1_all        = 2·P·R_all / (P + R_all)
        accuracy_all  = (TP + TN_all) / expected
        mcc_all       = MCC over (TP, FP, FN_all, TN_all)
        — the cross-condition fair number; penalises low compile rate
          honestly without giving free precision.

Other:
    coverage     = present / expected
    compile_rate = compiled / present
"""
import argparse
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

CWE_DIR_RE = re.compile(r'CWE(\d+)_')

DEFAULT_JULIET_DIR = 'data/downstream/juliet-test-suite-c'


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


def cwe_from_path(p: Path) -> int | None:
    for part in p.parts:
        m = CWE_DIR_RE.match(part)
        if m:
            return int(m.group(1))
    return None


def load_sarif(sarif_path: Path):
    data = json.loads(sarif_path.read_text())
    run = data['runs'][0]
    results = run['results']
    rule_cwes = {}
    for r in run['tool']['driver'].get('rules', []):
        tags = r.get('properties', {}).get('tags', [])
        rule_cwes[r['id']] = frozenset(
            int(t.split('-')[-1])
            for t in tags if t.startswith('external/cwe/cwe-')
        )
    return results, rule_cwes


def parse_build_failures(path: Path) -> set[tuple[str, str]]:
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
    ap.add_argument('sarif', type=Path)
    ap.add_argument('--source-root', type=Path, default=Path('src'))
    ap.add_argument('--repo-root', type=Path, default=Path('.'))
    ap.add_argument('--juliet-dir', type=Path, default=None)
    ap.add_argument('--manifest', type=Path, default=None,
                    help='Default: <juliet_dir>/manifest_bin_subset_2_O0_stripped.json')
    ap.add_argument('--build-failures', type=Path,
                    default=Path('build/build_failures.txt'))
    ap.add_argument('--by-cwe', action='store_true')
    ap.add_argument('--json-out', type=Path, default=None)
    args = ap.parse_args()

    juliet_dir    = args.juliet_dir or (args.repo_root / DEFAULT_JULIET_DIR)
    manifest_path = args.manifest   or (juliet_dir / 'manifest_bin_subset_2_O0_stripped.json')

    manifest = json.loads(manifest_path.read_text())
    expected = [(e['testcase'], e['cwe']) for e in manifest]

    results, rule_cwes = load_sarif(args.sarif)
    enabled_cwes = frozenset(c for cwes in rule_cwes.values() for c in cwes)

    flagged: set[tuple[str, str]] = set()
    unclassified = 0
    for r in results:
        try:
            uri = r['locations'][0]['physicalLocation']['artifactLocation']['uri']
        except (KeyError, IndexError):
            unclassified += 1
            continue
        path = Path(uri)
        file_cwe = cwe_from_path(path)
        rule_id = r.get('ruleId', '')
        rule_cwe_set = rule_cwes.get(rule_id, frozenset())
        if file_cwe is None or file_cwe not in rule_cwe_set:
            unclassified += 1
            continue
        parts = path.parts
        if len(parts) < 2 or parts[-1] not in ('bad.c', 'good.c'):
            unclassified += 1
            continue
        flagged.add((parts[-2], parts[-1][:-2]))

    build_failed = parse_build_failures(args.build_failures)
    present: set[tuple[str, str]] = set()
    for p in args.source_root.rglob('bad.c'):
        present.add((p.parent.name, 'bad'))
    for p in args.source_root.rglob('good.c'):
        present.add((p.parent.name, 'good'))

    counts = defaultdict(lambda: defaultdict(int))

    def classify(testcase: str, cwe: int, kind: str):
        key = (testcase, kind)
        if cwe not in enabled_cwes:
            return None
        if key not in present:   return 'missing'
        # flagged wins over build_failed: if CodeQL fired a rule on the
        # file (even partial extraction), treat it as a real detection.
        if key in flagged:       return 'flagged'
        if key in build_failed:  return 'build_failed'
        return 'unflagged'

    total_expected = 0
    for testcase, cwe in expected:
        for kind in ('bad', 'good'):
            o = classify(testcase, cwe, kind)
            if o is None:
                continue
            total_expected += 1
            if   o == 'flagged'   and kind == 'bad':  counts[cwe]['tp'] += 1
            elif o == 'flagged'   and kind == 'good': counts[cwe]['fp'] += 1
            elif o == 'unflagged' and kind == 'bad':  counts[cwe]['fn'] += 1
            elif o == 'unflagged' and kind == 'good': counts[cwe]['tn'] += 1
            elif o == 'build_failed':  counts[cwe][f'bf_{kind}'] += 1
            elif o == 'missing':       counts[cwe][f'mi_{kind}'] += 1

    def s(f): return sum(counts[c][f] for c in counts)
    tp, fp, fn, tn = s('tp'), s('fp'), s('fn'), s('tn')
    bf_bad, bf_good = s('bf_bad'), s('bf_good')
    mi_bad, mi_good = s('mi_bad'), s('mi_good')

    # Compile rate: fraction of present files that actually compiled.
    # A file that was flagged despite build failure still counts as a
    # build failure here — CodeQL got partial facts but gcc didn't emit
    # a clean object.
    def s_flagged_failed(kind):
        return sum(1 for (t, k) in (flagged & build_failed) if k == kind)
    flagged_failed_bad  = s_flagged_failed('bad')
    flagged_failed_good = s_flagged_failed('good')

    present_count = tp + fp + fn + tn + bf_bad + bf_good
    compiled_only = tp + fp + fn + tn - flagged_failed_bad - flagged_failed_good
    compile_rate  = compiled_only / present_count if present_count else 0.0
    coverage      = present_count / total_expected if total_expected else 0.0
    denom_c       = tp + fp + fn + tn  # files where CodeQL produced any verdict
    acc_c         = (tp + tn) / denom_c if denom_c else 0.0
    prec, rec, f1 = _prf1(tp, fp, fn)
    mcc           = _mcc(tp, fp, fn, tn)

    # Silent-as-negative variants: build_failed/missing → predicted-negative.
    # Bad+silent → FN_all, good+silent → TN_all. Precision unchanged because
    # FP only comes from compiled+flagged. Recall and F1 fall as compile rate
    # drops; accuracy_all and mcc_all credit silent-on-good as TN.
    fn_all = fn + bf_bad + mi_bad
    tn_all = tn + bf_good + mi_good
    prec_a, rec_a, f1_a = _prf1(tp, fp, fn_all)
    mcc_a               = _mcc(tp, fp, fn_all, tn_all)
    acc_a               = (tp + tn_all) / total_expected if total_expected else 0.0

    print(f'SARIF: {args.sarif}')
    print(f'Source root: {args.source_root}')
    print(f'Manifest: {manifest_path}')
    print()
    print(f'  Total SARIF results     : {len(results)}')
    print(f'  Unclassified results    : {unclassified}')
    print(f'  Evaluatable CWEs        : {len(set(counts) & enabled_cwes)}')
    print(f'  Expected files          : {total_expected}')
    print(f'  Present on disk         : {present_count}')
    print(f'  Compiled successfully   : {compiled_only}')
    print(f'  Flagged despite no compile (partial extraction): '
          f'bad={flagged_failed_bad} good={flagged_failed_good}')
    print()
    print(f'  Coverage      : {coverage:.3f}')
    print(f'  Compile rate  : {compile_rate:.3f}')
    print()
    print(f'  TP : {tp:>5}   FP : {fp:>5}')
    print(f'  FN : {fn:>5}   TN : {tn:>5}')
    print(f'  build_failed : bad={bf_bad} good={bf_good}')
    print(f'  missing      : bad={mi_bad} good={mi_good}')
    print()
    print(f'  Compiled-only:')
    print(f'    Precision         : {prec:.3f}')
    print(f'    Recall            : {rec:.3f}')
    print(f'    F1                : {f1:.3f}')
    print(f'    Accuracy          : {acc_c:.3f}')
    print(f'    MCC               : {mcc:.3f}')
    print(f'  Silent-as-negative (*):')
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
            m       = _mcc(t, fp_, fn_c, tn_c)
            _, _, f_all = _prf1(t, fp_, fn_c + bfb + mib)
            m_all       = _mcc(t, fp_, fn_c + bfb + mib, tn_c + bfg + mig)
            print(f"  {cwe:<6} {t:>4} {fp_:>4} {fn_c:>4} {tn_c:>4} {bf:>4} {mi:>4} "
                  f"{f:>6.3f} {f_all:>6.3f} {m:>6.3f} {m_all:>6.3f}")

    if args.json_out:
        args.json_out.write_text(json.dumps({
            'sarif':       str(args.sarif),
            'source_root': str(args.source_root),
            'manifest':    str(manifest_path),
            'overall': {
                'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
                'build_failed_bad':  bf_bad,
                'build_failed_good': bf_good,
                'missing_bad':  mi_bad,
                'missing_good': mi_good,
                'total_expected':  total_expected,
                'total_present':   present_count,
                'total_compiled':  denom_c,
                'coverage':           coverage,
                'compile_rate':       compile_rate,
                # compiled-only
                'precision':          prec,
                'recall':             rec,
                'f1':                 f1,
                'accuracy_compiled':  acc_c,
                'mcc':                mcc,
                # silent-as-negative variants
                'fn_all':             fn_all,
                'tn_all':             tn_all,
                'precision_all':      prec_a,
                'recall_all':         rec_a,
                'f1_all':             f1_a,
                'accuracy_all':       acc_a,  # NOTE: now (TP+TN_all)/expected
                'mcc_all':            mcc_a,
            },
            'per_cwe': {str(cwe): dict(counts[cwe]) for cwe in counts},
        }, indent=2))
        print(f'\nJSON written to {args.json_out}')


if __name__ == '__main__':
    main()
