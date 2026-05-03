#!/usr/bin/env python3
"""
Post-process merged file-level neural .c output to drop function bodies
whose name is a stdlib function. This is the (b) experiment from
`decaf_e2e_pipeline.py:3052-3063` — currently the merge step keeps these
wrappers (option c) because dropping them lost some TPs in earlier
testing. We want to measure the trade-off on the current corpus.

What gets stripped:
    int printf(char *__format, ...) { ... }
    int puts(char *s) { ... }
    size_t strlen(char *s) { ... }
    ...
    (any name in scripts.decaf_e2e_pipeline._STDLIB_FUNCS)

Brace counter handles nested braces. Replacement: a comment placeholder.

Reads the existing merged output (e.g. source_subset_ceiling_O2_funceval_logprob/),
writes the stripped version to a parallel tree under --output-root.
The result can be fed into populate_neural.py + analyze.sh exactly like
the kept-wrappers version.

Usage:
    python -m scripts.decompeval.drop_libc_wrappers \\
        --src-root  data/.../source_subset_ceiling_O2_funceval_logprob \\
        --output-root data/.../source_subset_ceiling_O2_funceval_logprob_dropwrap
"""
import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, '.')
from scripts.decaf_e2e_pipeline import _STDLIB_FUNCS

_NAME_ALT = '|'.join(sorted(re.escape(n) for n in _STDLIB_FUNCS))

# Function-definition header for any name in _STDLIB_FUNCS, ending at the
# opening `{`. Tolerates multi-token return types and pointer/space variants.
HEADER_RE = re.compile(
    r'^(?:[A-Za-z_]\w*(?:\s*\*+)?\s+)+'                  # return type tokens
    r'(?P<name>(?:' + _NAME_ALT + r'))\s*\([^)]*\)\s*'   # name + parens
    r'\n*\s*\{',                                          # opening brace
    re.MULTILINE,
)


def _strip_bodies(text: str) -> tuple[str, list[str]]:
    """Remove function definitions whose name is in _STDLIB_FUNCS using a
    brace counter. Returns (new_text, list_of_names_stripped)."""
    out = []
    pos = 0
    stripped = []
    for m in HEADER_RE.finditer(text):
        out.append(text[pos:m.start()])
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
        if i < n and text[i] == '\n':
            i += 1
        out.append(f'/* removed: stdlib-shadow body for {m.group("name")} */\n')
        stripped.append(m.group('name'))
        pos = i
    out.append(text[pos:])
    return ''.join(out), stripped


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--src-root', type=Path, required=True,
                    help='Existing merged neural output (mirrors CWE/{good,bad}/<stem>-stripped.c)')
    ap.add_argument('--output-root', type=Path, required=True)
    args = ap.parse_args()

    args.output_root.mkdir(parents=True, exist_ok=True)
    n_files = 0
    n_stripped_files = 0
    total_strips = 0
    name_counts: dict[str, int] = {}
    for c in sorted(args.src_root.rglob('*.c')):
        rel = c.relative_to(args.src_root)
        out = args.output_root / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        text = c.read_text(errors='replace')
        new_text, stripped = _strip_bodies(text)
        out.write_text(new_text)
        n_files += 1
        if stripped:
            n_stripped_files += 1
            total_strips += len(stripped)
            for s in stripped:
                name_counts[s] = name_counts.get(s, 0) + 1

    print(f'Processed {n_files} .c files')
    print(f'  files with stripped bodies : {n_stripped_files}')
    print(f'  total bodies stripped      : {total_strips}')
    if name_counts:
        top = sorted(name_counts.items(), key=lambda kv: -kv[1])[:15]
        print('  top stripped names:')
        for name, n in top:
            print(f'    {n:>4}  {name}')
    (args.output_root / 'drop_libc_wrappers_meta.json').write_text(json.dumps({
        'src_root': str(args.src_root),
        'files': n_files,
        'files_with_strips': n_stripped_files,
        'total_strips': total_strips,
        'name_counts': name_counts,
        'created_at': datetime.now().isoformat(),
    }, indent=2))


if __name__ == '__main__':
    main()
