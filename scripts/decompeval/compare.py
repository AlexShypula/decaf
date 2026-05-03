#!/usr/bin/env python3
"""Cross-condition comparison table with recovery ratios.

Optionally reads compile_errors.json written by check_compile.sh to add
a compilation failure analysis section (what fraction of failures are due
to stdlib-symbol redefinition / CONFLICT errors vs missing types, etc.).
"""
import argparse
import json
from pathlib import Path

DEFAULT_JULIET_DIR = 'data/downstream/juliet-test-suite-c'


def find_eval_files(root: Path):
    for method_dir in sorted(root.iterdir()):
        if not method_dir.is_dir():
            continue
        direct = method_dir / 'eval.json'
        if direct.exists():
            yield method_dir.name, None, direct
        for opt_dir in sorted(method_dir.iterdir()):
            if not opt_dir.is_dir():
                continue
            nested = opt_dir / 'eval.json'
            if nested.exists():
                yield method_dir.name, opt_dir.name, nested


def _load_compile_errors(json_path: Path) -> dict:
    """Load compile_errors.json if it exists; return empty dict otherwise."""
    if not json_path.exists():
        return {}
    try:
        data = json.loads(json_path.read_text())
        return data.get('strategies', {})
    except Exception:
        return {}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo-root', type=Path, default=Path('.'))
    ap.add_argument('--juliet-dir', type=Path, default=None)
    ap.add_argument('--experiments-root', type=Path, default=None,
                    help='Default: <juliet_dir>/bin_subset_2_O0_stripped_experiments')
    ap.add_argument('--compile-errors-json', type=Path, default=None,
                    help='Path to compile_errors.json from check_compile.sh. '
                         'If omitted, looked up next to --output.')
    ap.add_argument('--output', type=Path, default=None,
                    help='Default: <experiments_root>/comparison_file_level.md')
    ap.add_argument('--include-per-function', action='store_true',
                    help='Also include conditions whose method name contains '
                         '"_per_function". Default: file-level only.')
    args = ap.parse_args()

    juliet_dir       = args.juliet_dir       or (args.repo_root / DEFAULT_JULIET_DIR)
    experiments_root = args.experiments_root or (juliet_dir / 'bin_subset_2_O0_stripped_experiments')
    output           = args.output           or (experiments_root / 'comparison_file_level.md')

    # Look for compile_errors.json in same dir as output unless overridden
    compile_errors_json = args.compile_errors_json or (output.parent / 'compile_errors.json')
    compile_errors = _load_compile_errors(compile_errors_json)

    rows = []
    skipped_per_function = []
    METRIC_KEYS = (
        'coverage', 'compile_rate',
        'precision', 'recall', 'f1', 'mcc', 'accuracy_compiled',
        'recall_all', 'f1_all', 'mcc_all', 'accuracy_all',
    )
    for method, opt, path in find_eval_files(experiments_root):
        if '_per_function' in method and not args.include_per_function:
            skipped_per_function.append(method)
            continue
        data = json.loads(path.read_text())
        m = data['overall']
        # Tolerate older eval.json files that lack the silent-as-negative
        # fields by defaulting to the compiled-only equivalents (or 0.0
        # for mcc, which the older file-level eval didn't compute at all).
        row = {'method': method, 'opt': opt or '-'}
        for k in METRIC_KEYS:
            if k in m:
                row[k] = m[k]
            elif k == 'mcc':
                row[k] = 0.0
            elif k == 'recall_all':
                row[k] = m.get('recall', 0.0)
            elif k == 'f1_all':
                row[k] = m.get('f1', 0.0)
            elif k == 'mcc_all':
                row[k] = 0.0
            else:
                row[k] = 0.0
        rows.append(row)

    title_suffix = '' if args.include_per_function else ' (file-level)'
    lines = [f'# Decompilation Analyzability Comparison{title_suffix}', '']
    lines.append('_`*` columns = silent-as-negative variants: `build_failed`/`missing` '
                 'count as predicted-not-buggy. `bad`+silent → FN, `good`+silent → TN. '
                 'Precision is unchanged because failures-to-compile cannot produce a '
                 'flag — only Recall, F1, Accuracy, and MCC differ between the families._')
    if skipped_per_function:
        lines.append('')
        lines.append(
            f'_Per-function conditions excluded by default '
            f'({len(skipped_per_function)}): {", ".join(skipped_per_function)}. '
            f'Use `--include-per-function` to add them, or see the per-function '
            f'breakdown produced separately by `per_cwe_table.py`._'
        )
    lines += ['']
    lines.append('| Method | Opt | Coverage | Compile | P | R | F1 | MCC '
                 '| Acc | R\\* | F1\\* | MCC\\* | Acc\\* |')
    lines.append('|---|---|---|---|---|---|---|---|---|---|---|---|---|')
    for r in rows:
        lines.append(
            f"| {r['method']} | {r['opt']} | "
            f"{r['coverage']:.1%} | {r['compile_rate']:.1%} | "
            f"{r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} | {r['mcc']:.3f} | "
            f"{r['accuracy_compiled']:.3f} | "
            f"{r['recall_all']:.3f} | {r['f1_all']:.3f} | {r['mcc_all']:.3f} | "
            f"{r['accuracy_all']:.3f} |"
        )

    # ── Compilation Failure Analysis ─────────────────────────────────────────
    if compile_errors:
        lines += ['', '## Compilation Failure Analysis', '']
        lines.append(
            '_Based on `check_compile.sh` output. '
            'CONFLICT = stdlib-symbol redefinition (LLM re-implemented a standard library '
            'function with a conflicting signature — our models were not trained to avoid this). '
            'UNKNOWN\\_TYPE = undeclared custom type. '
            'UNDEF\\_STRUCT = incomplete struct definition._'
        )
        lines += ['']
        lines.append('| Strategy | Total | Fail | Compile% | CONFLICT | UNKNOWN\\_TYPE | UNDEF\\_STRUCT | Other | CONFLICT% of Fails |')
        lines.append('|---|---|---|---|---|---|---|---|---|')
        for strat, sd in sorted(compile_errors.items()):
            total  = sd.get('total', 0)
            fail   = sd.get('fail', 0)
            pass_n = sd.get('pass', 0)
            cr     = sd.get('compile_rate', pass_n / total if total else 0)
            cf     = sd.get('conflict_failures', 0)
            ut     = sd.get('unknown_type_failures', 0)
            us     = sd.get('undef_struct_failures', 0)
            other  = sd.get('other_failures', fail - cf - ut - us)
            cpct   = sd.get('conflict_pct_of_failures', cf / fail if fail else 0)
            lines.append(
                f'| {strat} | {total} | {fail} | {cr:.1%} '
                f'| {cf} | {ut} | {us} | {other} | {cpct:.1%} |'
            )

        # Top error categories across all strategies
        all_errors: dict = {}
        for sd in compile_errors.values():
            for cat, cnt in sd.get('errors', {}).items():
                all_errors[cat] = all_errors.get(cat, 0) + cnt
        if all_errors:
            lines += ['', '### Top error categories (all strategies combined)', '']
            lines.append('| Rank | Category | Count |')
            lines.append('|---|---|---|')
            for i, (cat, cnt) in enumerate(
                sorted(all_errors.items(), key=lambda x: -x[1])[:20], 1
            ):
                lines.append(f'| {i} | `{cat}` | {cnt} |')

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text('\n'.join(lines))
    print('\n'.join(lines))
    print(f'\nWritten to {output}')


if __name__ == '__main__':
    main()
