#!/usr/bin/env python3
"""
Populate experiments/ghidra_per_function/<opt>/src/ from per-binary ghidra .c
files. For each entry in function_manifest.json, find the FUN_xxx that maps
to that real function name, extract its body from the sanitized ghidra .c,
and write a standalone per-function .c containing:
  - the sanitized .h content (type definitions, forward decls)
  - the file preamble (everything outside any function body)
  - just that single function body

Uses scripts/decompeval/_alignments/<bin>.alignment.json for the
FUN_xxx → real-name mapping (run align_function_names.py first).

Usage:
    python -m scripts.decompeval.populate_per_function_ghidra \
        --function-manifest data/.../function_manifest.json \
        --alignments-dir   data/.../funceval_O2_experiments/_alignments \
        --output-root      data/.../funceval_O2_experiments/ghidra_per_function/src
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, '.')
from scripts.decompeval.populate_ghidra import sanitize_c, sanitize_h, patch_include
from scripts.decompeval.extract_juliet_functions import extract_functions, FUNC_HEADER_RE


def real_to_funxxx(alignment_mapping: dict, real_name: str):
    """Reverse-lookup: given alignment {FUN_xxx: real}, find FUN_xxx for real."""
    for fun_xxx, real in alignment_mapping.items():
        if real == real_name:
            return fun_xxx
    return None


FUN_REF_RE = re.compile(r'\bFUN_[0-9a-fA-F]+\b')


# Optional system-header preamble (mirrors populate_per_function_neural.py).
# When --with-system-headers is set, we prepend these so CodeQL's CWE rules
# can bind to canonical libc declarations (e.g. recognizing `free` as
# stdlib free for the CWE-415 query). Without it, Ghidra-decompiled bodies
# that contain textbook double-frees / NULL-derefs / etc. are not detected
# because the analyzer can't link the call to a known signature.
SYSTEM_HEADER_PREAMBLE = """\
/* injected by populate_per_function_ghidra (--with-system-headers) */
#define _GNU_SOURCE
#include <stddef.h>
#include <stdint.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>
#include <wctype.h>
#include <ctype.h>
#include <time.h>
#include <math.h>
#include <unistd.h>
#include <fcntl.h>
#include <errno.h>
#include <sys/types.h>
#include <sys/stat.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <netdb.h>

"""

# ─── Ghidra-specific sanitizer for system-header coexistence ───────────────
# Mirrors populate_per_function_neural.sanitize_deps_for_system_headers in
# spirit (one composing function, three orthogonal regexes), but the
# patterns are Ghidra-specific because Ghidra emits very different conflict
# shapes than the LLM does.
#
# Three things in Ghidra's .h conflict with system headers when included:
#   (1) Typedefs of names that system headers also typedef (wchar_t, uint,
#       size_t, FILE, ...). Ghidra writes these with arbitrary backing
#       types (e.g. `typedef int wchar_t;` while <wchar.h> defines it
#       differently). Each is on its own line at the top of the .h.
#   (2) Libc function forward declarations with arbitrary return types,
#       sometimes multi-pointer (`ushort * * __ctype_b_loc(void);`),
#       sometimes K&R-style (`undefined puts();`). System headers declare
#       these too, so they collide.
#   (3) Libc global-variable forward declarations (`FILE *stdin;`,
#       `int errno;`) — same problem, and the wrong type to boot.

# (1) Typedef redeclarations of names that system headers own.
GHIDRA_LIBC_TYPEDEF_RE = re.compile(
    r'^\s*typedef\s+[^;]*\b(?:'
    r'wchar_t|wint_t|va_list|__gnuc_va_list|__builtin_va_list|'
    r'uint|ulong|ushort|u_char|u_short|u_int|u_long|'
    r'size_t|ssize_t|off_t|time_t|clock_t|pid_t|uid_t|gid_t|mode_t|'
    r'socklen_t|in_addr_t|in_port_t|sa_family_t|'
    r'int8_t|int16_t|int32_t|int64_t|'
    r'uint8_t|uint16_t|uint32_t|uint64_t|'
    r'intptr_t|uintptr_t|intmax_t|uintmax_t|ptrdiff_t|'
    r'FILE'
    r')\s*;\s*$\n?',
    re.MULTILINE,
)

# (2) Libc function forward decls — arbitrary return type, possibly
# multi-pointer. We don't bound the return type tokens; we anchor on the
# function name being a known libc identifier and the line ending in `);`.
# Names cover the libc stubs Ghidra reconstructs from PLT trampolines plus
# a few glibc internals it picks up.
_GHIDRA_LIBC_NAMES = (
    # stdio
    'puts', 'printf', 'fprintf', 'sprintf', 'snprintf', 'vprintf', 'vfprintf',
    'wprintf', 'vwprintf', 'fwprintf', 'fopen', 'fclose', 'fread', 'fwrite',
    'fgets', 'fputs', 'fflush', 'scanf', 'fscanf', 'sscanf', 'wscanf', 'swscanf',
    '__isoc99_scanf', '__isoc99_fscanf', '__isoc99_sscanf',
    '__isoc99_wscanf', '__isoc99_swscanf', '__isoc99_fwscanf',
    'putchar', 'getchar', 'putc', 'getc',
    # stdlib
    'malloc', 'calloc', 'realloc', 'free',
    'exit', '_exit', '_Exit', 'abort', 'atexit',
    'getenv', 'setenv', 'putenv', 'unsetenv',
    'rand', 'srand', 'system',
    # string
    'strlen', 'strcpy', 'strncpy', 'strcat', 'strncat',
    'strcmp', 'strncmp', 'strchr', 'strrchr', 'strstr', 'strdup',
    'memcpy', 'memmove', 'memset', 'memcmp', 'memchr',
    # exec / process
    'execl', 'execlp', 'execle', 'execv', 'execvp', 'execve',
    'fork', 'wait', 'waitpid', 'kill',
    # I/O
    'open', 'close', 'read', 'write', 'lseek', 'access', 'unlink',
    'stat', 'lstat', 'fstat', 'fstatat', 'chmod',
    # time
    'time', 'gmtime', 'localtime', 'strftime', 'mktime',
    # net
    'socket', 'bind', 'listen', 'accept', 'connect', 'send', 'recv',
    'inet_addr', 'inet_ntoa', 'htons', 'htonl', 'ntohs', 'ntohl',
    # ctype / wide
    'iswxdigit', 'iswalpha', 'iswdigit', 'iswspace',
    # glibc internals Ghidra exposes from PLT
    '__ctype_b_loc', '__ctype_toupper_loc', '__ctype_tolower_loc',
    '__ctype_get_mb_cur_max', '__errno_location',
    '__cxa_finalize', '__gmon_start__', '__libc_start_main',
    '__stack_chk_fail',
)
_GHIDRA_LIBC_NAME_ALT = '|'.join(sorted(re.escape(n) for n in _GHIDRA_LIBC_NAMES))
GHIDRA_LIBC_FUNC_DECL_RE = re.compile(
    r'^[^;\n]*\b(?:' + _GHIDRA_LIBC_NAME_ALT + r')\s*\([^;]*\)\s*;\s*$\n?',
    re.MULTILINE,
)

# (3') Struct redefinitions of types system headers own. Ghidra writes
# the actual definition (`struct _IO_FILE { ... };`) verbatim from its
# type recovery, which collides with <stdio.h>'s definition. Use brace
# counter (regex can't match nested braces in struct fields).
_GHIDRA_SYS_STRUCT_NAMES = (
    '_IO_FILE', '_IO_marker', '_IO_codecvt', '_IO_wide_data',
    'sockaddr', 'sockaddr_in', 'sockaddr_in6', 'sockaddr_un', 'sockaddr_storage',
    'in_addr', 'in6_addr',
    'addrinfo', 'hostent', 'servent', 'protoent', 'netent',
    'stat', 'tm', 'timeval', 'timespec', 'iovec',
    'pthread_mutex_t', 'pthread_cond_t', 'pthread_rwlock_t',
)
_GHIDRA_SYS_STRUCT_HEADER_RE = re.compile(
    r'^\s*(?:typedef\s+)?struct\s+(?P<name>'
    + '|'.join(re.escape(n) for n in _GHIDRA_SYS_STRUCT_NAMES) + r')\s*\{',
    re.MULTILINE,
)


def _strip_sys_struct_defs(h_text: str) -> str:
    """Remove `struct NAME { ... };` blocks for any NAME in
    _GHIDRA_SYS_STRUCT_NAMES via brace counter (handles nested braces in
    field types)."""
    out = []
    pos = 0
    for m in _GHIDRA_SYS_STRUCT_HEADER_RE.finditer(h_text):
        out.append(h_text[pos:m.start()])
        # Walk past the closing `}` and the `;`
        depth = 1
        i = m.end()
        n = len(h_text)
        while i < n and depth > 0:
            if h_text[i] == '{':
                depth += 1
            elif h_text[i] == '}':
                depth -= 1
            i += 1
        # Consume optional `;` and trailing newline
        while i < n and h_text[i] in ' \t':
            i += 1
        if i < n and h_text[i] == ';':
            i += 1
        if i < n and h_text[i] == '\n':
            i += 1
        pos = i
    out.append(h_text[pos:])
    return ''.join(out)


# (3) Libc global-variable redecls. Ghidra emits these in the .h or as
# `extern` lines.
_GHIDRA_LIBC_VARS = (
    'stdin', 'stdout', 'stderr', 'errno',
    'optarg', 'optind', 'opterr', 'optopt',
    'environ', 'sys_errlist', 'sys_nerr', 'h_errno',
    'tzname', 'timezone', 'daylight',
)
_GHIDRA_LIBC_VAR_ALT = '|'.join(sorted(re.escape(n) for n in _GHIDRA_LIBC_VARS))
GHIDRA_LIBC_VAR_DECL_RE = re.compile(
    r'^[^;\n]*\b(?:' + _GHIDRA_LIBC_VAR_ALT + r')\s*;\s*$\n?',
    re.MULTILINE,
)


def sanitize_h_for_system_headers(h_text: str) -> str:
    """Strip Ghidra-emitted decls that conflict with included system headers.

    Removes (1) typedefs of names that system headers own (`typedef int
    wchar_t;`), (2) libc function forward-decls regardless of return type
    (`ushort * * __ctype_b_loc(void);`), and (3) libc global-variable
    redecls (`FILE *stdin;`). Pure removal — no replacement; system
    headers supply the canonical declarations."""
    h_text = GHIDRA_LIBC_TYPEDEF_RE.sub('', h_text)
    h_text = _strip_sys_struct_defs(h_text)
    h_text = GHIDRA_LIBC_FUNC_DECL_RE.sub('', h_text)
    h_text = GHIDRA_LIBC_VAR_DECL_RE.sub('', h_text)
    return h_text


def extract_one_function(c_text: str, h_text: str, fun_xxx_target: str,
                         inline_callees: bool = False, max_depth: int = 16,
                         with_system_headers: bool = False):
    """Return (h_text + preamble + target body [+ transitively-reachable callee
    bodies if inline_callees]). Returns None if the target function isn't
    found.

    inline_callees=False: only the target body, all other FUN_xxx left as
    extern references (they'll be implicit declarations under -w).

    inline_callees=True: walks every FUN_xxx the target body calls, pulls
    those bodies in too, repeats up to `max_depth`. Used for the A/B
    "ghidra_inlined_per_function" condition — gives CodeQL the actual data
    flow through helper functions Ghidra produced from the same stripped
    binary (no symbol-table consultation; this is purely text from the
    decompiler's own output).
    """
    fns = extract_functions(c_text)
    by_name = {name: (hdr_start, body_end) for name, hdr_start, _, body_end in fns}
    if fun_xxx_target not in by_name:
        return None

    # Decide which functions end up inlined.
    if inline_callees:
        wanted = set()
        frontier = {fun_xxx_target}
        depth = 0
        while frontier and depth < max_depth:
            new_frontier = set()
            for name in frontier:
                if name in wanted or name not in by_name:
                    continue
                wanted.add(name)
                hdr, end = by_name[name]
                body_text = c_text[hdr:end]
                for ref in FUN_REF_RE.findall(body_text):
                    if ref not in wanted:
                        new_frontier.add(ref)
            frontier = new_frontier
            depth += 1
    else:
        wanted = {fun_xxx_target}

    # Build preamble: text outside ANY function body (incl. the inlined ones).
    out = []
    pos = 0
    for name, hdr_start, _, body_end in fns:
        out.append(c_text[pos:hdr_start])
        pos = body_end
    out.append(c_text[pos:])
    preamble = ''.join(out)
    # Drop the leading `#include "<kind>.h"` — we inline .h content directly.
    preamble = re.sub(r'^#include\s+"[^"]+\.h"\s*\n', '', preamble, count=1, flags=re.MULTILINE)

    # Emit bodies in source order (not topo-order; ghidra .c is a flat list and
    # forward decls are in the .h, so order shouldn't matter for compile).
    body_chunks = []
    for name, hdr_start, _, body_end in fns:
        if name in wanted:
            body_chunks.append(c_text[hdr_start:body_end])
    bodies_blob = '\n\n'.join(body_chunks)

    if with_system_headers:
        h_text = sanitize_h_for_system_headers(h_text)
        sys_block = SYSTEM_HEADER_PREAMBLE
    else:
        sys_block = ''
    header = (f'{sys_block}'
              f'/* === Inlined .h === */\n{h_text}\n\n'
              f'/* === Preamble === */\n{preamble}\n')
    label = f'/* === Function (+ {len(wanted)-1} callees inlined) === */\n' if inline_callees \
            else '/* === Function === */\n'
    return header + label + bodies_blob + '\n'


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--function-manifest', type=Path, required=True)
    ap.add_argument('--alignments-dir', type=Path, required=True)
    ap.add_argument('--output-root', type=Path, required=True)
    ap.add_argument('--inline-callees', action='store_true',
                    help='Transitively inline bodies of every FUN_xxx the '
                         'target calls. Source: same per_binary ghidra .c '
                         "(no symbol-table consultation — this is text from "
                         "the decompiler's own output, so no oracle leak).")
    ap.add_argument('--max-depth', type=int, default=16,
                    help='Cap on transitive inline depth')
    ap.add_argument('--with-system-headers', action='store_true',
                    help='Prepend a system-header preamble (<stdlib.h>, '
                         '<stdio.h>, etc.) so CodeQL CWE queries bind to '
                         'canonical libc signatures. Strips conflicting '
                         'Ghidra typedefs (wchar_t, uint, ulong, ...) too.')
    args = ap.parse_args()

    args.output_root.mkdir(parents=True, exist_ok=True)

    fmanifest = json.loads(args.function_manifest.read_text())

    # Cache loaded alignments + sanitized ghidra texts per binary
    alignments = {}    # binary_basename -> mapping
    sanitized_c = {}   # ghidra_c_path -> sanitized text
    sanitized_h = {}   # ghidra_h_path -> sanitized text

    n_ok = 0
    n_no_align = 0
    n_no_match = 0
    n_no_funxxx = 0
    for entry in fmanifest:
        kind = entry['kind']  # 'bad' or 'good'
        # Reconstruct stripped binary name from testcase + kind
        stem = entry['testcase']
        cwe_dir = entry['cwe_dir']
        stripped_name = f'{stem}-{kind}-stripped'
        align_path = args.alignments_dir / f'{stripped_name}.alignment.json'
        if not align_path.exists():
            n_no_align += 1
            continue
        if align_path.name not in alignments:
            alignments[align_path.name] = json.loads(align_path.read_text())['mapping']
        mapping = alignments[align_path.name]

        # The function body's name we want = entry['func_name']
        # If entry['func_name'] is already FUN_xxx (no real name), use as-is
        target = entry['func_name']
        if not target.startswith('FUN_'):
            funxxx = real_to_funxxx(mapping, target)
            if funxxx is None:
                n_no_funxxx += 1
                continue
        else:
            funxxx = target

        # Locate the ghidra .c + .h
        # per_binary path follows the file-level layout
        rel_dir = Path(cwe_dir) / kind / stripped_name / 'ghidra_output'
        # parents[4] is data/downstream/juliet-test-suite-c (the juliet-dir)
        ghidra_c = (Path(entry['ref_path']).parents[4] / 'batch_output_ceiling_O2_funceval'
                    / 'per_binary' / rel_dir / f'{stripped_name}.c')
        ghidra_h = ghidra_c.with_suffix('.h')
        if not ghidra_c.exists() or not ghidra_h.exists():
            n_no_match += 1
            continue

        # Sanitize once per binary
        if str(ghidra_c) not in sanitized_c:
            c_text = ghidra_c.read_text(errors='replace')
            c_text = patch_include(c_text, kind)
            c_text = sanitize_c(c_text)
            sanitized_c[str(ghidra_c)] = c_text
            h_text = ghidra_h.read_text(errors='replace')
            h_text = sanitize_h(h_text)
            sanitized_h[str(ghidra_h)] = h_text

        result = extract_one_function(
            sanitized_c[str(ghidra_c)],
            sanitized_h[str(ghidra_h)],
            funxxx,
            inline_callees=args.inline_callees,
            max_depth=args.max_depth,
            with_system_headers=args.with_system_headers,
        )
        if result is None:
            n_no_match += 1
            continue

        out_dir = args.output_root / f"{stem}__{entry['func_name']}"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_name = 'bad.c' if kind == 'bad' else 'good.c'
        (out_dir / out_name).write_text(result)
        n_ok += 1

    print(f'Populated {n_ok}/{len(fmanifest)} per-function ghidra entries')
    print(f'  no alignment file:     {n_no_align}')
    print(f'  funxxx not in mapping: {n_no_funxxx}')
    print(f'  funxxx not in c file:  {n_no_match}')


if __name__ == '__main__':
    main()
