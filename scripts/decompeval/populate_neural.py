#!/usr/bin/env python3
"""
Populate experiments/neural_<method>/<opt>/src/ from source_subset_*_<method>/.

Pass --sanitize to apply best-effort cleanups for LLM-decompile training-corpus
isms gcc rejects (`<<< orphan` placeholder typedefs/structs that conflict with
the real system headers the merge step also pulled in, missing scalar_t__ /
TYPE_X__ declarations, etc.). Iterate on the sanitizer based on the per-file
build_failures.txt analyze.sh produces.

Usage:
    python -m scripts.decompeval.populate_neural --method logprob --opt-level O2
    python -m scripts.decompeval.populate_neural --method logprob --opt-level O2 --sanitize
"""
import argparse
import json
import re
import shutil
from datetime import datetime
from pathlib import Path

DEFAULT_JULIET_DIR = 'data/downstream/juliet-test-suite-c'
METHODS = ('vanilla', 'logprob', 'bytewise')

# The merge step prepends real system headers to the LLM-generated source
# (<sys/socket.h>, <netinet/in.h>, <sys/stat.h>, etc.) AND the LLM emits
# placeholder typedefs/structs from its training corpus that conflict with
# those real types (`struct sockaddr_in {int sin_port;}`, `int AF_INET`,
# `scalar_t__ stat(char *, struct stat *)`, etc.). Trying to reconcile both
# is a losing game (gcc has no permissive mode for C); the LLM's placeholders
# are at least *self-consistent*. So: strip the system <…> includes and
# add minimal compatibility typedefs for things the LLM references but never
# defines (scalar_t__, TYPE_N__, bool, etc.).
SYSTEM_INCLUDE_RE = re.compile(r'^#include\s+<[^>]*>\s*\n', re.MULTILINE)

# Compatibility typedefs the LLM's training corpus expects. These are
# referenced throughout the merged file but never defined locally.
COMPAT_SHIM = (
    '/* injected by populate_neural --sanitize: stand in for system types */\n'
    '#ifndef DECOMPEVAL_COMPAT_SHIM\n'
    '#define DECOMPEVAL_COMPAT_SHIM\n'
    '#ifndef bool\n'
    '#define bool _Bool\n'
    '#define true 1\n'
    '#define false 0\n'
    '#endif\n'
    'typedef long long scalar_t__;\n'
    'typedef unsigned long long u_scalar_t__;\n'
    'typedef struct TYPE_2__ TYPE_2__;\n'
    'typedef struct TYPE_3__ TYPE_3__;\n'
    'typedef struct TYPE_4__ TYPE_4__;\n'
    'typedef struct TYPE_5__ TYPE_5__;\n'
    'typedef struct TYPE_6__ TYPE_6__;\n'
    'typedef struct TYPE_7__ TYPE_7__;\n'
    'typedef struct TYPE_8__ TYPE_8__;\n'
    'typedef long long size_t;\n'
    'typedef long long ssize_t;\n'
    'typedef long long off_t;\n'
    'typedef int socklen_t;\n'
    'typedef int wchar_t;\n'
    'typedef int wint_t;\n'
    'typedef long time_t;\n'
    'typedef long long intmax_t;\n'
    'typedef unsigned long long uintmax_t;\n'
    'typedef int FILE;\n'
    '#endif\n\n'
)


def sanitize_neural_c(text: str, strategy: str = 'strip-system') -> str:
    """Apply one of several sanitization strategies; both currently get ~0%
    compile rate on the funceval-O2 neural output, but they fail in
    different ways. Use analyze_compile_failures.sh to compare error
    distributions and iterate.

    Strategies:
      strip-system    Strip every `#include <...>` line and inject a small
                      compat shim (NULL, stdin/stdout/stderr extern, errno,
                      common typedefs). Lets the LLM's self-consistent
                      placeholder types be the source of truth.
      keep-system     Keep system headers; strip the LLM's conflicting
                      placeholder structs / typedefs (everything tagged
                      `<<< orphan` plus single-line struct redefinitions of
                      well-known system types). User-suggested approach.
      orphan-only     Just strip orphan-marked lines; leave everything else
                      alone. Most conservative.
      none            No-op (same as not passing --sanitize).
    """
    if strategy == 'none':
        return text
    if strategy in ('orphan-only', 'keep-system'):
        # Drop every line containing the LLM placeholder marker.
        text = '\n'.join(l for l in text.split('\n') if ORPHAN_MARKER not in l)
        if strategy == 'keep-system':
            # Also drop single-line redefinitions of well-known system structs
            text = LLM_STUB_STRUCT_RE.sub('', text)
        return text
    if strategy == 'strip-system':
        text = SYSTEM_INCLUDE_RE.sub('', text)
        text = COMPAT_SHIM + text
        return text
    raise ValueError(f"unknown sanitize strategy: {strategy}")


# Marker the LLM training corpus uses for unknown-type placeholders.
ORPHAN_MARKER = '<<< orphan'

# Single-line struct redefinitions of well-known system types (used by
# `keep-system` strategy to scrub conflicts after orphan strip).
LLM_STUB_STRUCT_RE = re.compile(
    r'^\s*struct\s+(?:sockaddr\w*|stat\w*|addrinfo|tm|timeval|timespec|FILE|TYPE_\d+__|foo)\s*'
    r'\{[^}]*\}\s*;\s*$',
    re.MULTILINE,
)


def copy_one(entry: dict, method: str, src_root: Path,
             sanitize_strategy: str = 'none') -> dict:
    testcase = entry['testcase']
    dest = src_root / testcase
    dest.mkdir(parents=True, exist_ok=True)
    bad_src  = Path(entry[f'neural_{method}_bad'])
    good_src = Path(entry[f'neural_{method}_good'])
    status = {'testcase': testcase,
              'bad_exists': bad_src.exists(),
              'good_exists': good_src.exists()}
    for src, dst_name in ((bad_src, 'bad.c'), (good_src, 'good.c')):
        if not src.exists():
            continue
        if sanitize_strategy != 'none':
            (dest / dst_name).write_text(
                sanitize_neural_c(src.read_text(errors='replace'),
                                  strategy=sanitize_strategy)
            )
        else:
            shutil.copy(src, dest / dst_name)
    status['status'] = 'ok' if (bad_src.exists() and good_src.exists()) else 'partial'
    return status


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--repo-root', type=Path, default=Path('.'))
    ap.add_argument('--juliet-dir', type=Path, default=None)
    ap.add_argument('--manifest', type=Path, default=None,
                    help='Default: <juliet_dir>/manifest_bin_subset_2_O0_stripped.json')
    ap.add_argument('--method', required=True, choices=METHODS)
    ap.add_argument('--opt-level', default='O0')
    ap.add_argument('--experiments-root', type=Path, default=None,
                    help='Default: <juliet_dir>/bin_subset_2_O0_stripped_experiments')
    ap.add_argument('--sanitize', action='store_true',
                    help='Shorthand for --sanitize-strategy strip-system')
    ap.add_argument('--sanitize-strategy', default=None,
                    choices=['none', 'orphan-only', 'keep-system', 'strip-system'],
                    help='Sanitization strategy. See sanitize_neural_c() docstring.')
    args = ap.parse_args()
    # Normalize: --sanitize maps to strip-system; default is 'none'.
    sanitize_strategy = (args.sanitize_strategy
                         or ('strip-system' if args.sanitize else 'none'))

    juliet_dir       = args.juliet_dir       or (args.repo_root / DEFAULT_JULIET_DIR)
    manifest_path    = args.manifest         or (juliet_dir / 'manifest_bin_subset_2_O0_stripped.json')
    experiments_root = args.experiments_root or (juliet_dir / 'bin_subset_2_O0_stripped_experiments')

    manifest  = json.loads(manifest_path.read_text())
    cond_name = f'neural_{args.method}'
    cond      = experiments_root / cond_name / args.opt_level
    src_root  = cond / 'src'
    src_root.mkdir(parents=True, exist_ok=True)

    statuses = [copy_one(e, args.method, src_root, sanitize_strategy=sanitize_strategy) for e in manifest]
    ok      = sum(1 for s in statuses if s['status'] == 'ok')
    partial = [s for s in statuses if s['status'] == 'partial']
    mb      = sum(1 for s in statuses if not s['bad_exists'])
    mg      = sum(1 for s in statuses if not s['good_exists'])

    print(f'Populated {ok}/{len(manifest)} {cond_name}/{args.opt_level} testcases  '
          f'(sanitize_strategy={sanitize_strategy})')
    print(f'  partial: {len(partial)}  (missing_bad={mb}, missing_good={mg})')
    if partial:
        print('  first 5 partials:')
        for s in partial[:5]:
            print(f'    {s["testcase"]}: bad={s["bad_exists"]} good={s["good_exists"]}')

    (cond / 'meta.json').write_text(json.dumps({
        'method':            cond_name,
        'opt_level':         args.opt_level,
        'description':       f'Neural decompiler, {args.method} reranking',
        'source_of_src':     str(manifest_path.parent.name) + f' -> neural_{args.method}',
        'sanitize_strategy': sanitize_strategy,
        'populated_at':      datetime.now().isoformat(),
        'total_testcases':   len(manifest),
        'populated_ok':      ok,
        'partial':           len(partial),
    }, indent=2))


if __name__ == '__main__':
    main()
