# Changes made for artifact evaluation

Baseline: tag `ae-backup-2026-12-15-open-science` (f33c8f45), the code used for the NDSS submission.
Full diff: `git diff --stat ae-backup-2026-12-15-open-science`.

## Edits to original code

| Task | File | What changed | Behaviour change |
|---|---|---|---|
| C2 | `src/utils/prompt.py` | Added `decomp_identifier_dict_prompt` (7 lines, verbatim from the research branch); `src/utils/decomp_mapping.py` imports it | None |
| E4a | `src/models/vllm_sampler.py` | New `VLLMSamplerRemoteEndpoint(VLLMSampler)`: sends generation to a hosted vLLM server (URL from config, key from `REMOTE_ENDPOINT_API_KEY`). `vllm` is now imported inside `load_model` / `sample` / `sample_batch` so the module imports without it | None in local mode |
| E4a | `scripts/inference.py` | New config field `remote_endpoint` (default unset = local); if set, the sampler above is used with the same arguments | None when unset |

**Stop sequences (R7).** The inference configs set `stop_sequences`, but `VLLMSampler.sample` / `sample_batch` never passed them to vLLM in the paper runs. Remote mode also sends none, so outputs do not change.

Missing modules that the released scripts import were restored unchanged from the research branch (C2): `scripts/create_base_training_pairs.py`, `scripts/decaf_binary_pipeline.py`, `src/utils/decomp_mapping.py`, `src/utils/per_function_header.py`, `shared/`.

## New files

- `scripts/make_tables.py`: recomputes the NDSS tables from stored results (R5).
- `ae/paper_cells.csv`: paper value and source file for each table cell (R5).
- `ae/CHANGES.md`: this file.
