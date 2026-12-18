#!/usr/bin/env python3
"""
Populate experiments/ghidra/<opt>/src/ from per_binary/.../ghidra_output/.

For each manifest entry, copies:
  <stem>-bad-stripped.c  -> <testcase>/bad.c   (#include rewritten to "bad.h")
  <stem>-bad-stripped.h  -> <testcase>/bad.h
  <stem>-good-stripped.c -> <testcase>/good.c  (#include rewritten to "good.h")
  <stem>-good-stripped.h -> <testcase>/good.h

The Ghidra-emitted .c starts with `#include "<stem>-{good,bad}-stripped.h"`.
We rewrite that to a kind-local name so the same testcase dir works for both
files without symlink shenanigans.

Pass --sanitize to also apply best-effort cleanups for common Ghidra-isms
that gcc rejects (NULL function-pointer placeholders, etc.). Iterate on the
sanitizer based on `build/build_failures.txt` from analyze.sh.

Usage:
    python -m scripts.decompeval.populate_ghidra --opt-level O2
    python -m scripts.decompeval.populate_ghidra --opt-level O2 --sanitize
"""
import argparse
import json
import re
import shutil
from datetime import datetime
from pathlib import Path

DEFAULT_JULIET_DIR = 'data/downstream/juliet-test-suite-c'

# Matches: #include "<anything>-{good,bad}-stripped.h"  (one line, with optional ws)
INCLUDE_RE = re.compile(
    r'^[ \t]*#include[ \t]+"[^"]*-(?:good|bad)-stripped\.h"[ \t]*$',
    re.MULTILINE,
)

# Sanitizer pieces — keep cheap, regex-only, conservative. Extend as we iterate.

# `(*(code *)(undefined *)0x0)();`  — Ghidra emits this for unresolved indirect
# calls; comment it out so the compiler doesn't try to call address 0.
NULL_CALL_RE = re.compile(
    r'\(\s*\*\s*\(\s*code\s*\*\s*\)\s*\(\s*undefined\s*\*\s*\)\s*0x0\s*\)\s*\(\s*\)\s*;',
)

# K&R no-arg placeholder decls Ghidra emits for unknown-signature externs:
#   undefined __cxa_finalize();
#   undefined8 FUN_xxx();          (rare)
# These conflict with proper `void __cxa_finalize(void);` later in the same
# header (different return type). The proper version is more accurate, so we
# drop the K&R placeholder. Restricted to `undefined[N]?` return type so we
# don't accidentally remove real decls that happen to use `()` for unknown args.
KNR_UNDEFINED_DECL_RE = re.compile(
    r'^undefined(?:\d+)?\s+\w+\s*\(\s*\)\s*;\s*$\n?',
    re.MULTILINE,
)

# Two-identifier function decl Ghidra sometimes emits, e.g.
#   void processEntry entry(undefined8 param_1,undefined8 param_2);
# The first identifier looks like a stale Ghidra label/comment that leaked
# into the decl. Strip it. Restricted to `void` return so we don't accidentally
# rewrite legitimate `unsigned int foo(...)` etc.
DOUBLE_IDENT_DECL_RE = re.compile(
    r'^void\s+\w+\s+(\w+\s*\([^;]*\)\s*;)\s*$',
    re.MULTILINE,
)

# Same double-identifier pattern but at a function *definition* in the .c:
#   void processEntry entry(undefined8 param_1,undefined8 param_2)
# (no trailing semicolon — body follows on the next non-blank line)
DOUBLE_IDENT_DEFN_RE = re.compile(
    r'^void\s+\w+\s+(\w+\s*\([^)]*\)\s*)$',
    re.MULTILINE,
)

# Names of standard libc / runtime functions Ghidra emits as recursive PLT
# stubs in the decompiled .c. Each stub looks like:
#   <type> NAME(<args>) {
#     <type> v;
#     v = NAME(<args>);
#     return v;
#   }
# These conflict with the real libc decls and would cause juliet build errors (and call themselves), so we delete
# the whole definition. Extend this list as new failure modes appear.
LIBC_STUB_NAMES = {
    # stdio
    'puts', 'printf', 'fprintf', 'sprintf', 'snprintf', 'vprintf', 'vfprintf',
    'wprintf', 'vwprintf', 'fwprintf',
    'fopen', 'fclose', 'fread', 'fwrite', 'fgets', 'fputs', 'fflush',
    'scanf', 'fscanf', 'sscanf', 'wscanf', 'swscanf',
    '__isoc99_scanf', '__isoc99_fscanf', '__isoc99_sscanf',
    '__isoc99_wscanf', '__isoc99_swscanf', '__isoc99_fwscanf',
    # stdlib
    'malloc', 'calloc', 'realloc', 'free',
    'exit', '_exit', 'abort', 'atexit',
    'getenv', 'setenv', 'putenv', 'unsetenv',
    'rand', 'srand', 'system',
    # string
    'strlen', 'strcpy', 'strncpy', 'strcat', 'strncat',
    'strcmp', 'strncmp', 'strchr', 'strrchr', 'strstr',
    'memcpy', 'memmove', 'memset', 'memcmp', 'memchr',
    # exec / process
    'execl', 'execlp', 'execle', 'execv', 'execvp', 'execve',
    'fork', 'wait', 'waitpid', 'kill',
    # I/O
    'open', 'close', 'read', 'write', 'lseek', 'access', 'unlink',
    'stat', 'lstat', 'fstat', 'fstatat',  # also clash with `struct stat`
    # time
    'time', 'gmtime', 'localtime', 'strftime',
    # net (Juliet uses these in injection CWEs)
    'socket', 'bind', 'listen', 'accept', 'connect', 'send', 'recv',
    'inet_addr', 'inet_ntoa', 'htons', 'htonl', 'ntohs', 'ntohl',
    # ctype / wide
    'iswxdigit', '__ctype_b_loc',
    # internals Ghidra often emits
    '__cxa_finalize', '__gmon_start__', '__libc_start_main',
    '__stack_chk_fail',
    # init/fini wrappers Ghidra fabricates
    '_DT_INIT', '_DT_FINI', '_INIT_0', '_FINI_0',
    '_ITM_registerTMCloneTable', '_ITM_deregisterTMCloneTable',
    # binary entry-point wrappers Ghidra fabricates (after the
    # DOUBLE_IDENT_DEFN_RE rewrite, `void processEntry entry(...)` becomes
    # `void entry(...)`, but the body references stack0x… symbols that
    # don't exist; safer to strip the whole thing)
    'entry', '_start',
}

# Function-definition header for any name in LIBC_STUB_NAMES. We use this to
# locate the start of each stub; the body is removed by `_strip_function_body`
# using a brace counter (handles nested braces, unlike a regex).
_LIBC_NAME_ALT = '|'.join(sorted(re.escape(n) for n in LIBC_STUB_NAMES))
LIBC_STUB_HEADER_RE = re.compile(
    r'^(?:[A-Za-z_]\w*(?:\s*\*+)?\s+)+'        # return type
    r'(?P<name>(?:' + _LIBC_NAME_ALT + r'))\s*\([^)]*\)\s*'
    r'\n+\{',
    re.MULTILINE,
)

# Decls in the .h for libc names — strip these too, so calls in the .c default
# to implicit (gcc -w accepts) rather than conflict with `void NAME(void);`.
LIBC_DECL_RE = re.compile(
    r'^[A-Za-z_]\w*(?:\s*\*+)?\s+'
    r'(?:' + _LIBC_NAME_ALT + r')\s*\([^;]*\)\s*;\s*$\n?',
    re.MULTILINE,
)

# `true`/`false` shim. .h files typedef `unsigned char bool;` so we can't
# `#include <stdbool.h>` (would conflict). Define them as macros, but only
# if not already defined.
TRUE_FALSE_SHIM = (
    '/* injected by populate_ghidra sanitizer */\n'
    '#ifndef true\n# define true 1\n#endif\n'
    '#ifndef false\n# define false 0\n#endif\n'
    '\n'
)

# Ghidra uses `&stack0xNNNNNNNN` to refer to caller-frame slots inside
# vararg-handling functions. There's no real C variable behind them, so we
# declare each referenced one as a `static void *` at the top of the file
# (same address taken; just needs to be a defined symbol).
STACK_REF_RE = re.compile(r'\bstack0x[0-9a-fA-F]+\b')


def _strip_function_body(text: str, header_re: re.Pattern, replacement: str = '') -> str:
    """Find each function whose header matches header_re, then remove header
    + body using a brace counter starting at the `{` consumed by header_re.
    """
    out = []
    pos = 0
    for m in header_re.finditer(text):
        # Append text up to match start
        out.append(text[pos:m.start()])
        # Skip past matching closing brace; m already consumed the opening `{`
        depth = 1
        i = m.end()
        n = len(text)
        while i < n and depth > 0:
            ch = text[i]
            if ch == '{':
                depth += 1
            elif ch == '}':
                depth -= 1
            i += 1
        # Optionally consume a trailing newline so we don't leave a blank line
        if i < n and text[i] == '\n':
            i += 1
        out.append(replacement)
        pos = i
    out.append(text[pos:])
    return ''.join(out)


def patch_include(text: str, kind: str) -> str:
    """Rewrite the Ghidra-generated `#include "<stem>-…-stripped.h"` to "kind.h"."""
    new = INCLUDE_RE.sub(f'#include "{kind}.h"', text, count=1)
    return new


def sanitize_c(text: str) -> str:
    """Conservative cleanups for Ghidra-isms gcc rejects in the .c.

    Currently:
      - Comment out (*(code *)(undefined *)0x0)() NULL-call placeholders.
      - Strip the spurious middle identifier in `void X Y(args)` definitions.
      - Drop function definitions whose name is in LIBC_STUB_NAMES (handles
        nested braces via brace counter).
      - Inject true/false macros (Ghidra emits `while (true)` etc., and the
        .h typedefs `bool` so we can't use <stdbool.h>).
    """
    text = NULL_CALL_RE.sub('/* removed: NULL-call placeholder */;', text)
    text = DOUBLE_IDENT_DEFN_RE.sub(r'void \1', text)
    text = _strip_function_body(text, LIBC_STUB_HEADER_RE,
                                replacement='/* removed: Ghidra PLT/runtime stub */\n')
    # Inject true/false shim after the leading #include "..." line.
    if '#include "' in text and 'true' not in text[:200]:
        text = re.sub(r'(^#include\s+"[^"]*"\s*\n)',
                      r'\1' + TRUE_FALSE_SHIM, text, count=1, flags=re.MULTILINE)

    # Forward-declare stack0xNNN symbols so `&stack0xNNN` resolves.
    stack_refs = sorted(set(STACK_REF_RE.findall(text)))
    if stack_refs:
        decl_block = ('/* injected stack-slot placeholders */\n'
                      + ''.join(f'static char {s};\n' for s in stack_refs)
                      + '\n')
        text = re.sub(r'(^#include\s+"[^"]*"\s*\n)',
                      r'\1' + decl_block, text, count=1, flags=re.MULTILINE)
    return text


def sanitize_h(text: str) -> str:
    """Conservative cleanups for Ghidra-isms gcc rejects in the .h.

    Currently:
      - Drop K&R no-arg `undefined NAME();` placeholder decls (they conflict
        with the proper `void NAME(void);` decl that follows).
      - Strip the spurious middle identifier in `void X Y(args);` decls.
      - Strip libc/runtime function decls — bodies in the .c are removed by
        sanitize_c; without those, `void NAME(void);` decls would conflict
        with the multi-arg call sites Ghidra emits in the .c. Removing the
        decls lets gcc -w accept implicit declarations at the call sites.
    """
    text = KNR_UNDEFINED_DECL_RE.sub('', text)
    text = DOUBLE_IDENT_DECL_RE.sub(r'void \1', text)
    text = LIBC_DECL_RE.sub('', text)
    return text


def copy_one(entry: dict, src_root: Path, sanitize: bool = False) -> dict:
    testcase = entry['testcase']
    dest = src_root / testcase
    dest.mkdir(parents=True, exist_ok=True)

    status = {'testcase': testcase, 'kinds': {}}
    for kind in ('bad', 'good'):
        c_src = Path(entry[f'ghidra_{kind}_c'])
        h_src = c_src.with_suffix('.h')
        kind_status = {'c_exists': c_src.exists(), 'h_exists': h_src.exists()}

        if c_src.exists():
            text = c_src.read_text(errors='replace')
            text = patch_include(text, kind)
            if sanitize:
                text = sanitize_c(text)
            (dest / f'{kind}.c').write_text(text)

        if h_src.exists():
            if sanitize:
                (dest / f'{kind}.h').write_text(sanitize_h(h_src.read_text(errors='replace')))
            else:
                shutil.copy(h_src, dest / f'{kind}.h')

        status['kinds'][kind] = kind_status

    both_c = all(s['c_exists'] for s in status['kinds'].values())
    both_h = all(s['h_exists'] for s in status['kinds'].values())
    status['status'] = 'ok' if (both_c and both_h) else 'partial'
    status['c_complete'] = both_c
    status['h_complete'] = both_h
    return status


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument('--repo-root', type=Path, default=Path('.'))
    ap.add_argument('--juliet-dir', type=Path, default=None)
    ap.add_argument('--manifest', type=Path, default=None,
                    help='Default: <juliet_dir>/manifest_bin_subset_2_O0_stripped.json')
    ap.add_argument('--opt-level', default='O0')
    ap.add_argument('--experiments-root', type=Path, default=None,
                    help='Default: <juliet_dir>/bin_subset_2_O0_stripped_experiments')
    ap.add_argument('--sanitize', action='store_true',
                    help='Apply sanitize_c() cleanups while copying .c files')
    args = ap.parse_args()

    juliet_dir       = args.juliet_dir       or (args.repo_root / DEFAULT_JULIET_DIR)
    manifest_path    = args.manifest         or (juliet_dir / 'manifest_bin_subset_2_O0_stripped.json')
    experiments_root = args.experiments_root or (juliet_dir / 'bin_subset_2_O0_stripped_experiments')

    manifest = json.loads(manifest_path.read_text())
    cond     = experiments_root / 'ghidra' / args.opt_level
    src_root = cond / 'src'
    src_root.mkdir(parents=True, exist_ok=True)

    statuses = [copy_one(e, src_root, sanitize=args.sanitize) for e in manifest]
    ok        = sum(1 for s in statuses if s['status'] == 'ok')
    partial   = [s for s in statuses if s['status'] == 'partial']
    n_no_c    = sum(1 for s in statuses if not s.get('c_complete'))
    n_no_h    = sum(1 for s in statuses if not s.get('h_complete'))

    print(f'Populated {ok}/{len(manifest)} ghidra/{args.opt_level} testcases  '
          f'(sanitize={args.sanitize})')
    print(f'  partial: {len(partial)}  '
          f'(missing both .c: {n_no_c}, missing both .h: {n_no_h})')
    if partial:
        print('  first 5 partials:')
        for s in partial[:5]:
            kk = {k: f"c={v['c_exists']} h={v['h_exists']}" for k, v in s['kinds'].items()}
            print(f'    {s["testcase"]}: {kk}')

    (cond / 'meta.json').write_text(json.dumps({
        'method':          'ghidra',
        'opt_level':       args.opt_level,
        'description':     ('Ghidra baseline (.c + .h, #include patched'
                            + (', sanitized' if args.sanitize else '')
                            + ')'),
        'source_of_src':   str(manifest_path.parent.name) + ' -> ghidra',
        'sanitize':        args.sanitize,
        'populated_at':    datetime.now().isoformat(),
        'total_testcases': len(manifest),
        'populated_ok':    ok,
        'partial':         len(partial),
    }, indent=2))


if __name__ == '__main__':
    main()
