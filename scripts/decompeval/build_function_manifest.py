#!/usr/bin/env python3
"""
Build a function-level manifest from the per-function reference SARIF.

Reads codeql_results.sarif from <reference_per_function_dir>, plus the
parent file-level manifest. For each per-function dir of shape
`<testcase>__<funcname>/{bad,good}.c`:

  - bad-named functions:
      keep iff CodeQL fired ≥1 rule whose CWE tags include the testcase's
      expected CWE (i.e. the function actually triggers the CWE detector
      under the perfect-source ceiling). Drop otherwise.

  - good-named functions:
      keep all (false-positive control). If --max-good-per-bad N is set
      and there are >N times more good than bad, subsample to N×n_bad
      uniformly at random (deterministic seed). Default: no subsample.

Output: function_manifest.json with one entry per kept function:
  {
    "testcase":   "CWE121_..._13",
    "func_name":  "goodG2B1",
    "kind":       "good"|"bad",
    "cwe":        121,
    "cwe_dir":    "CWE121_Stack_Based_Buffer_Overflow",
    "ref_path":   "<reference_per_function_dir>/src/<testcase>__<funcname>/{bad,good}.c",
    "ref_fired":  bool,            # whether the matching CWE rule fired here
    "fired_rules": [...],          # rule IDs that fired (for debugging)
  }

Usage:
    python -m scripts.decompeval.build_function_manifest \
        --ref-dir data/.../funceval_O2_experiments/_reference_per_function \
        --file-manifest data/.../manifest_ceiling_O2_funceval.json \
        --output data/.../function_manifest.json
"""
import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path


CWE_DIR_RE = re.compile(r'CWE(\d+)_')


def cwe_from_name(name: str):
    m = CWE_DIR_RE.match(name)
    return int(m.group(1)) if m else None


def parse_sarif(sarif_path: Path):
    """Return: rule_cwes (rule_id -> set[int]) and findings (list of
    (per_function_dir, rule_id, kind))."""
    data = json.loads(sarif_path.read_text())
    run = data['runs'][0]
    rule_cwes = {}
    for r in run['tool']['driver'].get('rules', []):
        tags = r.get('properties', {}).get('tags', [])
        rule_cwes[r['id']] = {
            int(t.split('-')[-1])
            for t in tags if t.startswith('external/cwe/cwe-')
        }
    findings = []
    for r in run['results']:
        rule_id = r.get('ruleId', '')
        try:
            uri = r['locations'][0]['physicalLocation']['artifactLocation']['uri']
        except (KeyError, IndexError):
            continue
        parts = Path(uri).parts
        if len(parts) < 2:
            continue
        # uri is something like src/<testcase>__<funcname>/bad.c
        # parts[-1] in {bad.c, good.c}; parts[-2] is the per-function dir
        kind = parts[-1].rsplit('.', 1)[0]
        if kind not in ('bad', 'good'):
            continue
        per_func_dir = parts[-2]
        findings.append((per_func_dir, rule_id, kind))
    return rule_cwes, findings


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ref-dir', type=Path, required=True,
                    help='Path to _reference_per_function/ (with src/ subdir + codeql_results.sarif)')
    ap.add_argument('--file-manifest', type=Path, required=True,
                    help='Path to the file-level manifest (gives expected CWE per testcase)')
    ap.add_argument('--output', type=Path, required=True,
                    help='Path to write function_manifest.json')
    ap.add_argument('--dropped-output', type=Path, default=None,
                    help='Optional: also write dropped bad-named functions here '
                         '(no-CodeQL-signal entries we may want to revisit)')
    ap.add_argument('--max-good-per-bad', type=float, default=None,
                    help='If set, subsample good functions to N times the bad count')
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    sarif_path = args.ref_dir / 'codeql_results.sarif'
    src_root   = args.ref_dir / 'src'
    if not sarif_path.exists():
        raise SystemExit(f'No SARIF at {sarif_path} — did analyze.sh finish?')
    if not src_root.exists():
        raise SystemExit(f'No src/ at {src_root}')

    file_manifest = json.loads(args.file_manifest.read_text())
    # testcase -> expected CWE
    expected_cwe = {e['testcase']: e['cwe'] for e in file_manifest}
    expected_cwe_dir = {e['testcase']: e['cwe_dir'] for e in file_manifest}

    rule_cwes, findings = parse_sarif(sarif_path)

    # per_func_dir -> set of (rule_id, kind) firings
    fires = defaultdict(set)
    for per_func_dir, rule_id, kind in findings:
        fires[per_func_dir].add((rule_id, kind))

    bad_kept = []
    bad_dropped = []
    good_kept = []
    no_match = []  # functions where we can't find a testcase prefix

    # Iterate every per-function dir on disk (some may have 0 findings)
    for func_dir in sorted(src_root.iterdir()):
        if not func_dir.is_dir():
            continue
        # Recover testcase + funcname from "<testcase>__<funcname>"
        # The funcname can contain underscores but `__` separates them.
        name = func_dir.name
        if '__' not in name:
            no_match.append(name)
            continue
        # Some Juliet testcases themselves contain "__" (e.g., CWE121__CWE805…),
        # so split on the LAST occurrence of "__" only if the suffix matches a
        # function name we wrote. Heuristic: try every "__" split position and
        # pick the one where the prefix is a known testcase.
        candidates = []
        idx = -1
        while True:
            idx = name.find('__', idx + 1)
            if idx < 0:
                break
            tc, fn = name[:idx], name[idx+2:]
            if tc in expected_cwe:
                candidates.append((tc, fn))
        if not candidates:
            no_match.append(name)
            continue
        # Prefer the LONGEST testcase prefix (most specific)
        testcase, func_name = max(candidates, key=lambda c: len(c[0]))

        # bad.c or good.c?
        bad_path = func_dir / 'bad.c'
        good_path = func_dir / 'good.c'
        if bad_path.exists():
            kind, src_path = 'bad', bad_path
        elif good_path.exists():
            kind, src_path = 'good', good_path
        else:
            continue

        cwe = expected_cwe[testcase]
        # Did any rule with matching CWE fire on this dir's bad/good kind?
        fired_rules = sorted({rid for rid, k in fires.get(name, set()) if k == kind})
        ref_fired = any(cwe in rule_cwes.get(rid, set()) for rid in fired_rules)

        entry = {
            'testcase':    testcase,
            'func_name':   func_name,
            'kind':        kind,
            'cwe':         cwe,
            'cwe_dir':     expected_cwe_dir[testcase],
            'ref_path':    str(src_path),
            'ref_fired':   ref_fired,
            'fired_rules': fired_rules,
        }

        if kind == 'bad':
            if ref_fired:
                bad_kept.append(entry)
            else:
                bad_dropped.append(entry)
        else:
            good_kept.append(entry)

    # Optional good subsampling
    if args.max_good_per_bad is not None and len(bad_kept) > 0:
        target_good = int(args.max_good_per_bad * len(bad_kept))
        if len(good_kept) > target_good:
            random.Random(args.seed).shuffle(good_kept)
            good_kept = good_kept[:target_good]

    out = bad_kept + good_kept
    args.output.write_text(json.dumps(out, indent=2))
    if args.dropped_output:
        args.dropped_output.write_text(json.dumps(bad_dropped, indent=2))

    print(f'Reference SARIF:        {sarif_path}')
    print(f'Per-function dirs seen: {len(list(src_root.iterdir()))}')
    print(f'  bad-named — fired:    {len(bad_kept)}')
    print(f'  bad-named — dropped:  {len(bad_dropped)}  (no matching CWE rule fired)')
    print(f'  good-named — kept:    {len(good_kept)}')
    print(f'  unmatched dirs:       {len(no_match)}')
    print()
    if bad_dropped:
        print('First 10 dropped bad-named functions:')
        for e in bad_dropped[:10]:
            print(f'  {e["testcase"]}__{e["func_name"]} (CWE{e["cwe"]})')
    print()
    print(f'Wrote {len(out)} entries to {args.output}')


if __name__ == '__main__':
    main()
