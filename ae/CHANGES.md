# Changes made for artifact evaluation

Baseline: tag `ae-backup-2026-12-15-open-science` (f33c8f45), the `open-science` branch as used for the NDSS submission.
Check this log against `git diff --stat ae-backup-2026-12-15-open-science` before release.

## Edits to original code

| Task | File | Function / class | What changed | Why | Behaviour change |
|---|---|---|---|---|---|
| C2 | `src/utils/prompt.py` | `decomp_identifier_dict_prompt` (new, 7 lines) | Added, verbatim from the research branch `e2e-pipeline` | `src/utils/decomp_mapping.py` imports it; missing from this branch | None for existing code paths; restores an import |

## Files restored (missing from the branch, copied unchanged)

| Task | File | Source | Why |
|---|---|---|---|
| C2 | `scripts/create_base_training_pairs.py` | `e2e-pipeline` | Imported at the top of `scripts/inference.py` |
| C2 | `scripts/decaf_binary_pipeline.py` | `e2e-pipeline` | Imported by `scripts/decaf_e2e_pipeline.py` and `src/utils/per_function_header.py` |
| C2 | `src/utils/decomp_mapping.py` | `e2e-pipeline` | Imported by `scripts/decompeval/align_function_names.py` |
| C2 | `src/utils/per_function_header.py` | Apr 16 2026 archive (never committed) | Imported by `scripts/decaf_e2e_pipeline.py`; builds the per-function prompt header for whole-binary (Juliet) inputs |

C2 check: re-preparing 25 of the paper's Juliet binaries from their stored Ghidra output reproduces all 594 stored `prepared.jsonl` rows exactly.

## New files (AE only)

| Task | File | Purpose |
|---|---|---|
| LOG | `ae/CHANGES.md` | This log |
| R5 | `scripts/make_tables.py` | Recomputes every NDSS table cell from stored per-row results (paper-era rules), writes CSV + LaTeX with paper value and delta |
| R5 | `ae/paper_cells.csv` | One row per NDSS table cell: paper value, metric, result file (relative to the data root) |

## Deleted files

None yet.
