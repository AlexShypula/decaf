#!/usr/bin/env python3
"""
Populate experiments/_reference/src/ via unifdef on Juliet sources.

For each manifest entry:
  1. Concatenate original .c files.
  2. Strip `#include "std_testcase.h"` lines (the real header is provided
     via -I testcasesupport/ at compile time, not needed in the source).
  3. unifdef twice:
       -UOMITBAD -DOMITGOOD -UINCLUDEMAIN -> bad.c  (keep vulnerable path)
       -DOMITBAD -UOMITGOOD -UINCLUDEMAIN -> good.c (keep safe path)

unifdef exit codes: 0 = unchanged, 1 = changed (normal), 2 = error.
"""
import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

DEFAULT_JULIET_DIR = 'data/downstream/juliet-test-suite-c'


def run_unifdef(src_text: str, flags: list[str]) -> str:
    r = subprocess.run(['unifdef', *flags], input=src_text,
                       capture_output=True, text=True)
    if r.returncode not in (0, 1):
        raise RuntimeError(f'unifdef failed (rc={r.returncode}): {r.stderr}')
    return r.stdout


def populate_one(entry: dict, dest_root: Path) -> dict:
    testcase = entry['testcase']
    dest = dest_root / testcase
    dest.mkdir(parents=True, exist_ok=True)
    try:
        texts = []
        for sp in entry['original_sources']:
            p = Path(sp)
            if not p.exists():
                return {'testcase': testcase, 'status': 'missing_source', 'path': str(p)}
            texts.append(p.read_text(errors='replace'))
        combined = '\n'.join(texts)
        # Keep #include "std_testcase.h" — the compiler resolves it via
        # -I testcasesupport/ (set in CMakeLists via JULIET_SUPPORT_DIR)

        bad  = run_unifdef(combined, ['-UOMITBAD',  '-DOMITGOOD', '-UINCLUDEMAIN'])
        good = run_unifdef(combined, ['-DOMITBAD',  '-UOMITGOOD', '-UINCLUDEMAIN'])

        (dest / 'bad.c').write_text(bad)
        (dest / 'good.c').write_text(good)
        return {'testcase': testcase, 'status': 'ok'}
    except Exception as e:
        return {'testcase': testcase, 'status': 'error', 'error': str(e)}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--repo-root', type=Path, default=Path('.'))
    ap.add_argument('--juliet-dir', type=Path, default=None)
    ap.add_argument('--manifest', type=Path, default=None,
                    help='Default: <juliet_dir>/manifest_bin_subset_2_O0_stripped.json')
    ap.add_argument('--output-root', type=Path, default=None,
                    help='Default: <juliet_dir>/bin_subset_2_O0_stripped_experiments/_reference')
    args = ap.parse_args()

    juliet_dir   = args.juliet_dir   or (args.repo_root / DEFAULT_JULIET_DIR)
    manifest_path = args.manifest    or (juliet_dir / 'manifest_bin_subset_2_O0_stripped.json')
    output_root  = args.output_root  or (juliet_dir / 'bin_subset_2_O0_stripped_experiments/_reference')

    manifest = json.loads(manifest_path.read_text())
    src_root = output_root / 'src'
    src_root.mkdir(parents=True, exist_ok=True)

    statuses = [populate_one(e, src_root) for e in manifest]
    ok      = sum(1 for s in statuses if s['status'] == 'ok')
    errs    = [s for s in statuses if s['status'] == 'error']
    missing = [s for s in statuses if s['status'] == 'missing_source']

    print(f'Populated {ok}/{len(manifest)} reference testcases')
    if errs:
        print(f'  errors: {len(errs)}')
        for e in errs[:5]:
            print(f'    {e["testcase"]}: {e["error"]}')
    if missing:
        print(f'  missing sources: {len(missing)}')
        for e in missing[:5]:
            print(f'    {e["testcase"]}: {e["path"]}')

    (output_root / 'meta.json').write_text(json.dumps({
        'method':          '_reference',
        'opt_level':       None,
        'description':     'Preprocessed original Juliet sources via unifdef',
        'source_of_src':   'testcases/ after unifdef',
        'populated_at':    datetime.now().isoformat(),
        'total_testcases': len(manifest),
        'populated_ok':    ok,
    }, indent=2))

    if errs:
        sys.exit(1)


if __name__ == '__main__':
    main()
