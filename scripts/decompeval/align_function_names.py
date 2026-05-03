#!/usr/bin/env python3
"""
For every binary referenced by the file-level manifest, parse the unstripped
binary's symtab and run `get_mapping_from_decomp_fun` on the ghidra source
to map every `FUN_xxx`/`DAT_xxx` to the real Juliet symbol name.

Caches each binary's mapping at:
  <output_dir>/<binary_basename>.alignment.json

Output schema per binary:
  {
    "binary":      "/abs/path/to/CWE..._bad",
    "ghidra_c":    "/abs/path/.../ghidra_output/<stem>-stripped.c",
    "mapping":     {"FUN_001012c9": "real_name", "DAT_xxx": "real_data", ...},
    "unmatched":   ["FUN_xxx", ...],         # ghidra idents we couldn't align
    "n_mapped":    41,
    "n_unmatched": 4,
  }

Usage:
    python -m scripts.decompeval.align_function_names \
        --manifest data/.../manifest_ceiling_O2_funceval.json \
        --output-dir data/.../funceval_O2_experiments/_alignments
"""
import argparse
import json
import re
import sys
import warnings
from pathlib import Path

# Suppress the per-unmatched-symbol warning the existing helper emits;
# we collect unmatched ourselves.
warnings.filterwarnings('ignore', message='Warning didnt find mapping for')


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--manifest', type=Path, required=True)
    ap.add_argument('--output-dir', type=Path, required=True)
    ap.add_argument('--limit', type=int, default=None,
                    help='Process only first N entries (testing)')
    args = ap.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, '.')
    from src.utils.exebench import ExebenchEvaluator
    from src.utils.decomp_mapping import get_mapping_from_decomp_fun, decomp_fun_regex, get_decomp_data_regex

    manifest = json.loads(args.manifest.read_text())
    if args.limit:
        manifest = manifest[:args.limit]

    ee = ExebenchEvaluator.__new__(ExebenchEvaluator)
    n_done = 0
    total_mapped = 0
    total_unmatched = 0
    for entry in manifest:
        for kind in ('bad', 'good'):
            stripped_binp = entry[f'{kind}_binary']
            ghidra_c = entry[f'ghidra_{kind}_c']
            # Manifest points to the stripped binary; we need the unstripped
            # version (same path minus the trailing `-stripped`) for the symtab.
            assert stripped_binp.endswith('-stripped'), stripped_binp
            binp = stripped_binp[:-len('-stripped')]
            out_path = args.output_dir / f"{Path(stripped_binp).name}.alignment.json"
            if out_path.exists():
                d = json.loads(out_path.read_text())
                total_mapped += d['n_mapped']
                total_unmatched += d['n_unmatched']
                continue
            try:
                syms = ee.parse_symtab(binp)
                ghidra_text = Path(ghidra_c).read_text(errors='replace')
                mapping = get_mapping_from_decomp_fun(ghidra_text, syms)
                all_idents = set(decomp_fun_regex(ghidra_text)) | set(get_decomp_data_regex(ghidra_text))
                unmatched = sorted(all_idents - set(mapping))
                rec = {
                    'binary':      binp,
                    'ghidra_c':    ghidra_c,
                    'mapping':     mapping,
                    'unmatched':   unmatched,
                    'n_mapped':    len(mapping),
                    'n_unmatched': len(unmatched),
                }
                out_path.write_text(json.dumps(rec, indent=2))
                total_mapped += rec['n_mapped']
                total_unmatched += rec['n_unmatched']
                n_done += 1
            except Exception as e:
                print(f'  ERROR on {binp}: {type(e).__name__}: {e}', file=sys.stderr)
    print(f'Aligned {n_done} new binaries (skipped pre-existing).')
    print(f'  total mappings:   {total_mapped}')
    print(f'  total unmatched:  {total_unmatched} (typical: PLT thunks like __do_global_dtors_aux)')


if __name__ == '__main__':
    main()
