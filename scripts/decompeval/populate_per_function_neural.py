#!/usr/bin/env python3
"""
Populate experiments/neural_<method>_per_function/<opt>/src/ from
reranked_results.jsonl directly (BYPASSING the merge step that produces
file-level neural_*/O2/ output). For each entry in function_manifest.json:

  1. Look up FUN_xxx via the per-binary alignment.
  2. Find the matching row in reranked_results.jsonl by (binary_path, fname).
  3. Take the best-by-method (--method logprob | byte_dist | vanilla) generation.
  4. Split into // Deps / // Source via split_header_source_pair.
  5. Add psyche_c_redundant_deps.
  6. Write a self-contained .c.

Each per-function .c structure:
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
import sys
from pathlib import Path

sys.path.insert(0, '.')
from src.utils.prompt import split_header_source_pair, add_psyche_c_deps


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

            deps_block_label = '/* === Forward declarations and type definitions (LLM deps + psyche-c) === */\n'
            assembled = (
                deps_block_label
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
