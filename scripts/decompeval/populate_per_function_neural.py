#!/usr/bin/env python3
"""
Populate experiments/neural_<method>_per_function/<opt>/src/ from
reranked_results.jsonl directly (BYPASSING the merge step that produces
file-level neural_*/O2/ output). For each entry in function_manifest.json:

  1. Look up FUN_xxx via the per-binary alignment.
  2. Find the matching row in reranked_results.jsonl by (binary_path, fname).
  3. Take the best-by-method (--method logprob | byte_dist | vanilla) generation.
  4. Split into // Deps / // Source via split_header_source_pair.
  5. Add psyche_c_redundant_deps + system-header preamble.
  6. Write a self-contained .c.

Each per-function .c structure:
    /* system headers */
    #include <stdio.h>
    ...
    /* psyche-c redundant deps */
    #define NULL ((void *)0)
    typedef long scalar_t__;
    ...
    /* deps from LLM */
    {parsed deps block}
    /* source from LLM */
    {function body}

Compile flags follow `_compile_to_object_file` in src/utils/exebench.py:
    gcc -c -fcommon {flags} -o impl.o impl.c

Usage:
    python -m scripts.decompeval.populate_per_function_neural \
        --function-manifest data/.../function_manifest.json \
        --alignments-dir   data/.../funceval_O2_experiments/_alignments \
        --reranked        data/.../batch_output_ceiling_O2_funceval/reranked_results.jsonl \
        --method          logprob | byte_dist | vanilla \
        --output-root     data/.../funceval_O2_experiments/neural_logprob_per_function/src
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, '.')
from src.utils.prompt import split_header_source_pair, add_psyche_c_deps
from scripts.decompeval.populate_ghidra import LIBC_STUB_NAMES


# We DO want system headers (so CodeQL's CWE rules see canonical declarations
# of libc functions for taint tracking), but they conflict with the LLM's
# placeholder libc redeclarations like `int /*<<< orphan*/ strncpy(char*,
# char*, int)`. Strip those LLM lines, then include system headers.
SYSTEM_HEADER_PREAMBLE = """\
/* injected by populate_per_function_neural — system headers for CodeQL */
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

# Match LLM-emitted forward declarations of libc-ish names so we can strip them.
# Pattern: optional `int /*<<< orphan*/` style decoration, then `<type> NAME (args);`
_LIBC_NAME_ALT_NEURAL = '|'.join(sorted(re.escape(n) for n in LIBC_STUB_NAMES))
LIBC_DECL_RE = re.compile(
    r'^[ \t]*'
    r'(?:[A-Za-z_]\w*\s*(?:/\*[^*]*\*/\s*)?\*?\s+)+'   # type tokens (may include /*<<< orphan*/)
    r'(?:\*\s*)?'                                       # optional leading `*`
    r'(?:' + _LIBC_NAME_ALT_NEURAL + r')\s*\([^;]*\)\s*;\s*$\n?',
    re.MULTILINE,
)


def strip_libc_decls(deps_text: str) -> str:
    """Remove LLM forward-decls of libc names that conflict with system headers."""
    return LIBC_DECL_RE.sub('', deps_text)


# Variables that system headers expose as extern; LLM often redeclares with
# the wrong type (`int stdin` vs `extern FILE *stdin`).
LLM_LIBC_VAR_RE = re.compile(
    r'^[ \t]*'
    r'(?:int|char|void|long|short|unsigned|signed|FILE|scalar_t__)\s*\*?\s*'
    r'(?:stdin|stdout|stderr|errno|optarg|optind|opterr|optopt|environ|sys_errlist|sys_nerr|h_errno|tzname|timezone|daylight)\s*'
    r';\s*$\n?',
    re.MULTILINE,
)

# LLM-emitted placeholder struct redefinitions of common system structs.
LLM_SYS_STRUCT_RE = re.compile(
    r'^\s*struct\s+(?:sockaddr\w*|stat\w*|addrinfo|tm|timeval|timespec|iovec|in_addr|hostent|servent|protoent|netent|FILE|TYPE_\d+__)\s*'
    r'\{[^}]*\}\s*;\s*$\n?',
    re.MULTILINE,
)

# Lines containing the LLM training-corpus placeholder marker.
ORPHAN_LINE_RE = re.compile(r'^.*<<< orphan.*\n?', re.MULTILINE)


def sanitize_deps_for_system_headers(deps_text: str) -> str:
    """Strip ONLY clearly-conflicting decls so LLM deps coexist with system headers.

    What we strip:
      - LLM forward-decls of libc functions (`int strncpy(char*,char*,int);`)
        — system header has the canonical signature.
      - LLM redefinitions of well-known system structs by NAME
        (`struct sockaddr_in {…};`) — system header has the canonical layout.
      - LLM redecls of stdin/stdout/stderr/errno — the LLM types these as
        `int` or `int*` but they're `FILE*`/`int` per system headers.

    What we DO NOT strip:
      - Lines containing `<<< orphan` — the LLM uses these as placeholders
        for *unknown* types/functions the body still references. Stripping
        them blindly leaves the body referencing undeclared symbols.
      - Synthetic typedefs like `TYPE_2__`, `scalar_t__` — the LLM body
        depends on them.
    """
    deps_text = LIBC_DECL_RE.sub('', deps_text)          # libc fn redecls
    deps_text = LLM_SYS_STRUCT_RE.sub('', deps_text)     # struct redefs
    deps_text = LLM_LIBC_VAR_RE.sub('', deps_text)       # stdin/stdout/etc
    return deps_text


def real_to_funxxx(mapping: dict, real_name: str):
    for fun_xxx, real in mapping.items():
        if real == real_name:
            return fun_xxx
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--function-manifest', type=Path, required=True)
    ap.add_argument('--alignments-dir', type=Path, required=True)
    ap.add_argument('--reranked', type=Path, required=True,
                    help='Path to reranked_results.jsonl (~3 GB; we stream it)')
    ap.add_argument('--method', required=True,
                    choices=['logprob', 'byte_dist', 'vanilla'])
    ap.add_argument('--output-root', type=Path, required=True)
    ap.add_argument('--no-system-headers', action='store_true',
                    help="Don't prepend the SYSTEM_HEADER_PREAMBLE. Used for "
                         "the fair-baseline comparison against Ghidra (which "
                         "by default ships no system headers). The LLM-emitted "
                         "deps block becomes the sole source of declarations.")
    ap.add_argument('--no-deps-sanitize', action='store_true',
                    help="Don't strip LLM redecls of libc / system structs / "
                         "stdin-stdout-stderr from the deps block, even when "
                         "we inject system headers. Used to measure the cost "
                         "of LLM-vs-system conflicts when both coexist.")
    args = ap.parse_args()

    args.output_root.mkdir(parents=True, exist_ok=True)
    rank_field = f'ranking_{args.method}'

    fmanifest = json.loads(args.function_manifest.read_text())

    # Build the wanted set: (binary_path, FUN_xxx) -> [manifest_entries]
    # Same FUN_xxx may map to multiple entries (rare, but handle it).
    print(f'Building (binary, FUN_xxx) wanted set from {len(fmanifest)} manifest entries...')
    alignments = {}
    wanted = {}  # (abs_binary, fun_xxx) -> list of (entry, kind)
    n_no_align = 0
    n_no_funxxx = 0
    for entry in fmanifest:
        kind = entry['kind']
        stem = entry['testcase']
        stripped_name = f'{stem}-{kind}-stripped'
        align_path = args.alignments_dir / f'{stripped_name}.alignment.json'
        if not align_path.exists():
            n_no_align += 1
            continue
        if align_path.name not in alignments:
            d = json.loads(align_path.read_text())
            alignments[align_path.name] = d
        d = alignments[align_path.name]
        # The alignment stores the unstripped binary path; the reranked row's
        # binary_path is absolute and ends with -stripped. Convert.
        binary_abs = str(Path(d['binary'] + '-stripped').resolve())
        target = entry['func_name']
        if target.startswith('FUN_'):
            funxxx = target
        else:
            funxxx = real_to_funxxx(d['mapping'], target)
            if funxxx is None:
                n_no_funxxx += 1
                continue
        wanted.setdefault((binary_abs, funxxx), []).append(entry)

    print(f'  {len(wanted)} unique (binary, FUN_xxx) pairs wanted')
    print(f'  {n_no_align} entries had no alignment file')
    print(f'  {n_no_funxxx} entries had no FUN_xxx mapping')

    # Stream reranked_results.jsonl, pluck only the wanted rows.
    print(f'Streaming {args.reranked}...')
    n_rows_seen = 0
    n_matched = 0
    n_ok = 0
    n_empty_gen = 0
    n_split_failed = 0
    with open(args.reranked) as f:
        for line in f:
            n_rows_seen += 1
            row = json.loads(line)
            key = (row.get('binary_path'), row.get('fname'))
            if key not in wanted:
                continue
            n_matched += 1

            ranking = row.get(rank_field, [])
            # Use raw `generations`, not `cleaned_generations` — the latter
            # is truncated at the model's stop sequence (`\n\n\n`) and often
            # cuts off the // Source block. The raw output has the full body.
            gens = row.get('generations', []) or row.get('cleaned_generations', [])
            if not ranking or not gens:
                n_empty_gen += 1
                continue
            chosen = None
            for idx in ranking:
                if idx >= len(gens):
                    continue
                gen = gens[idx]
                if gen and '// Source' in gen:
                    chosen = gen
                    break
            if chosen is None:
                n_empty_gen += 1
                continue

            # Split: deps_first → returns (deps_block, source_block)
            try:
                deps, source = split_header_source_pair(chosen, strategy='deps_first', verbose=False)
            except Exception:
                n_split_failed += 1
                continue
            if not source.strip():
                n_split_failed += 1
                continue

            # Strip the leading `// Deps\n` if present (deps still has it).
            if deps.startswith('// Deps'):
                deps = deps[len('// Deps'):].lstrip('\n')
            # Add psyche-c redundant deps to the deps block.
            deps_with_shim = add_psyche_c_deps(deps)

            # System headers come first (CodeQL needs canonical libc decls for
            # taint tracking). Strip the LLM's redeclarations of libc names,
            # placeholder structs, orphan-marked decls, and stdin/stdout/etc
            # so they don't conflict with the system headers. When
            # --no-system-headers is set, we skip both the preamble and the
            # libc-conflict sanitizer since the LLM's own decls are now the
            # sole source of truth (this is the fair-baseline condition for
            # comparison against bare Ghidra).
            if args.no_system_headers:
                preamble = ''
                deps_block_label = '/* === Forward declarations and type definitions (LLM deps + psyche-c) === */\n'
            else:
                preamble = SYSTEM_HEADER_PREAMBLE
                if not args.no_deps_sanitize:
                    deps_with_shim = sanitize_deps_for_system_headers(deps_with_shim)
                deps_block_label = '/* === Forward declarations and type definitions (LLM deps + psyche-c) === */\n'
            assembled = (
                preamble
                + deps_block_label
                + deps_with_shim
                + '\n\n/* === Function implementation === */\n'
                + source
                + '\n'
            )

            for entry in wanted[key]:
                kind = entry['kind']
                stem = entry['testcase']
                out_dir = args.output_root / f"{stem}__{entry['func_name']}"
                out_dir.mkdir(parents=True, exist_ok=True)
                out_name = 'bad.c' if kind == 'bad' else 'good.c'
                (out_dir / out_name).write_text(assembled)
                n_ok += 1

    print(f'  scanned {n_rows_seen} reranked rows')
    print(f'  matched (binary, FUN_xxx) on {n_matched} rows')
    print(f'  wrote {n_ok} per-function files')
    print(f'  empty/missing generation: {n_empty_gen}')
    print(f'  split failed:            {n_split_failed}')


if __name__ == '__main__':
    main()
