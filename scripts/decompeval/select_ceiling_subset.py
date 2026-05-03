#!/usr/bin/env python3
"""
Given the CodeQL SARIF + build_failures log from a _reference pool run,
emit the set of testcases where CodeQL reliably distinguishes bad from
good — i.e. bad.c flagged with a matching-CWE rule AND good.c not
flagged by any matching-CWE rule AND both files compiled cleanly.

That set is the "analyzability ceiling" subset — the only testcases
whose neural decompilation could possibly recover a CWE signal.
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

CWE_DIR_RE = re.compile(r'CWE(\d+)_')


def cwe_from_path(p: Path):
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


def parse_build_failures(path: Path):
    failed = set()
    if not path.exists():
        return failed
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
    ap.add_argument('--source-root', type=Path, required=True)
    ap.add_argument('--manifest', type=Path, required=True)
    ap.add_argument('--build-failures', type=Path, required=True)
    ap.add_argument('--require-compile', action='store_true',
                    help='Exclude testcases where either file failed to compile.')
    ap.add_argument('--strict-good', action='store_true',
                    help='Require good.c be flagged by NO rule (not just no matching CWE).')
    ap.add_argument('--output', type=Path, required=True,
                    help='Where to write the subset manifest (JSON list of entries).')
    ap.add_argument('--output-stems', type=Path, default=None,
                    help='Optionally write a plain list of testcase stems.')
    args = ap.parse_args()

    manifest = json.loads(args.manifest.read_text())
    results, rule_cwes = load_sarif(args.sarif)

    # Collect (testcase, kind) -> set of CWE numbers flagged on it
    flagged_cwes: dict = defaultdict(set)
    flagged_any: set = set()
    for r in results:
        try:
            uri = r['locations'][0]['physicalLocation']['artifactLocation']['uri']
        except (KeyError, IndexError):
            continue
        path = Path(uri)
        parts = path.parts
        if len(parts) < 2 or parts[-1] not in ('bad.c', 'good.c'):
            continue
        key = (parts[-2], parts[-1][:-2])
        flagged_any.add(key)
        rule_cwe_set = rule_cwes.get(r.get('ruleId', ''), frozenset())
        flagged_cwes[key] |= rule_cwe_set

    build_failed = parse_build_failures(args.build_failures)

    present: set = set()
    for p in args.source_root.rglob('bad.c'):
        present.add((p.parent.name, 'bad'))
    for p in args.source_root.rglob('good.c'):
        present.add((p.parent.name, 'good'))

    kept: list = []
    per_cwe_kept: dict = defaultdict(int)
    stats = defaultdict(int)

    for entry in manifest:
        tc = entry['testcase']
        cwe = entry['cwe']
        bad_key = (tc, 'bad')
        good_key = (tc, 'good')

        # Must be present
        if bad_key not in present or good_key not in present:
            stats['missing_source'] += 1
            continue

        # Bad flagged with matching CWE?
        bad_flagged_ok = cwe in flagged_cwes.get(bad_key, set())
        # Good not flagged?
        if args.strict_good:
            good_ok = good_key not in flagged_any
        else:
            good_ok = cwe not in flagged_cwes.get(good_key, set())

        if args.require_compile:
            bad_compiled = bad_key not in build_failed
            good_compiled = good_key not in build_failed
            if not (bad_compiled and good_compiled):
                stats['build_failed'] += 1
                continue

        if not bad_flagged_ok:
            stats['bad_not_flagged_matching_cwe'] += 1
            continue
        if not good_ok:
            stats['good_also_flagged'] += 1
            continue

        kept.append(entry)
        per_cwe_kept[cwe] += 1

    args.output.write_text(json.dumps(kept, indent=2))
    print(f'Kept {len(kept)} / {len(manifest)} testcases')
    print('Rejection reasons:')
    for k, v in sorted(stats.items()):
        print(f'  {k}: {v}')
    print('Per-CWE kept:')
    for cwe in sorted(per_cwe_kept):
        print(f'  CWE{cwe}: {per_cwe_kept[cwe]}')
    print(f'Written to {args.output}')

    if args.output_stems:
        stems = [e['testcase'] for e in kept]
        args.output_stems.write_text('\n'.join(stems) + '\n')
        print(f'Stems written to {args.output_stems}')


if __name__ == '__main__':
    main()
