# Changes made for artifact evaluation

Baseline: tag `ae-backup-2026-12-15-open-science` (f33c8f45), the code used for the NDSS submission.
Full diff: `git diff --stat ae-backup-2026-12-15-open-science`.

## Edits to original code

| Task | File | What changed | Behaviour change |
|---|---|---|---|
| C2 | `src/utils/prompt.py` | Added `decomp_identifier_dict_prompt` (7 lines, verbatim from the research branch); `src/utils/decomp_mapping.py` imports it | None |
| E4a | `src/models/vllm_sampler.py` | New `VLLMSamplerRemoteEndpoint(VLLMSampler)`: sends generation to a hosted vLLM server (URL from config, key from `REMOTE_ENDPOINT_API_KEY`). `vllm` is now imported inside `load_model` / `sample` / `sample_batch` so the module imports without it | None in local mode |
| E4a | `scripts/inference.py` | New config field `remote_endpoint` (default unset = local); if set, the sampler above is used with the same arguments | None when unset |
| HF | `src/models/vllm_sampler.py` | Removed the two module-level `assert os.environ.get("HF_TOKEN") ...` lines; the `.dotenv` load stays. The models are public on Hugging Face, so no token is needed to import or run | Module imports without `HF_TOKEN` |
| R2 | `scripts/eval_rerank.py` | Merged with `eval_rerank_comprehensive.py` (removed; original kept outside the repo). Two config fields: `count_object_exact_match_as_correct` (default false: a pick is correct if `io_correct`, as in the paper; true adds `object_exact_match`, the rule used since May 2026) and `early_return_on_exact` (default true; false ranks all samples in vanilla mode, as the comprehensive script did) | Reported Acc is I/O-only again (e.g. Decaf-22B stripped Real-O2 reranker 85.4 -> 83.9, the paper value). Picks unchanged |
| R2 | `configs/test_experiments/ours_base_merged_v2/rerank_comprehensive/*/*_vanilla.yaml` (8), `scripts/merged_test_set_experiments/ours_base_v2_n32_rerank_comprehensive.sh` | Configs add `early_return_on_exact: false`; driver calls `eval_rerank.py` | Comprehensive runs now cap an all-failed `c_dist` at 1.0 and count `runtime_ok` only when the sample compiled (not paper columns) |
| C4 | `configs/test_experiments/ours_base_{1.3b,6.7b}/**` (122 YAMLs) | Data paths `data/exebench_mining/test_experiments/ours_base_{1.3b,6.7b}/...` -> `data/exebench_mining/post_rebuttal_experiments/ours_base_{1.3b,6.7b}/...`, where the stored results are (the rename in f5c80453 moved the configs but not the data). Model, test-set and verifier paths were already correct | Configs now read and write the stored result dirs |
| R4 | `configs/test_experiments/ours_base_merged_v2/rerank_comprehensive/stripped/rerank_real_O2_32_stripped_vanilla.yaml` | `split: synthetic` -> `split: real` (real test data; the verifier was trained with real data tagged `real`). `output_dir` `.../reranking_comprehensive/vanilla_w_verification_scores_synthetic_tag` -> `.../reranking_comprehensive/vanilla`, so a rerun neither overwrites the stored synthetic-tag run nor the published `reranking/vanilla` (83.9) that `make_tables.py` reads | Reranker prompt tag for this pool; the published number came from a `split: real` run |

**Stop sequences (R7).** The inference configs set `stop_sequences`, but `VLLMSampler.sample` / `sample_batch` never passed them to vLLM in the paper runs. Remote mode also sends none, so outputs do not change.

Missing modules that the released scripts import were restored unchanged from the research branch (C2): `scripts/create_base_training_pairs.py`, `scripts/decaf_binary_pipeline.py`, `src/utils/decomp_mapping.py`, `src/utils/per_function_header.py`, `shared/`.

## New files

- `scripts/make_tables.py`: recomputes the NDSS tables from stored results (R5).
- `ae/paper_cells.csv`: paper value and source file for each table cell (R5).
- `ae/CHANGES.md`: this file.
