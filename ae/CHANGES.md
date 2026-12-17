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
| TRUNC | `src/models/vllm_sampler.py`, `scripts/inference.py` | `VLLMSampler._truncate_prompt` (also used by `VLLMSamplerRemoteEndpoint`) again does `decode(encode(prompt)[:n])`, as in the paper runs: the prompt keeps the BOS text and vLLM adds a second BOS. The one-BOS truncation from 65f13cfa stays behind config field `single_bos_truncation` (default false) | Prompts match the stored paper prompts byte for byte (200/200 checked) |
| R2b | `scripts/eval_rerank.py` | `from vllm import LLM` moved into `ClassifierVerifier`'s model loading, so Byte Dist and Log Prob reranking run without vllm installed | None |
| E4b | `scripts/eval_rerank.py` | ClassifierVerifier: model load moved to load_model() and the classify call to _classify() (same calls). New ClassifierVerifierRemoteEndpoint(ClassifierVerifier) overrides only those two and sends prompts to a Runpod worker-vllm endpoint started with RUNNER=pooling (route /classify via /runsync, polling /status). Config field verifier_remote_endpoint (default unset = local); key from env REMOTE_ENDPOINT_API_KEY | None in local mode |
| JULIET | `scripts/decompeval/populate_per_function_ghidra.py`, `populate_per_function_neural.py`, `analyze.sh`, `shared/CMakeLists.txt`, `scripts/juliet/*` | Removed header-injection and other options not used by the paper's Juliet path (`--with-system-headers`, `--inline-callees`, `--max-depth`; neural system-header mode, `--no-system-headers`, `--no-deps-sanitize`; `--common-headers`, `--no-juliet-support`; CMake `USE_COMMON_HEADERS`) | None: Table V inputs regenerate byte-identical; CodeQL rerun gives F1 1.7/25.0/29.6/29.8 |

**Stop sequences (R7).** The inference configs set `stop_sequences`, but `VLLMSampler.sample` / `sample_batch` never passed them to vLLM in the paper runs. Remote mode also sends none, so outputs do not change.

Missing modules that the released scripts import were restored unchanged from the research branch (C2): `scripts/create_base_training_pairs.py`, `scripts/decaf_binary_pipeline.py`, `src/utils/decomp_mapping.py`, `src/utils/per_function_header.py`, `shared/`.

Configs restored unchanged from the original checkout (R1(d)): `configs/post_rebuttal_experiments/ours_base_{1.3b,6.7b}/**`, the 134 1.3B/6.7B configs whose `output_dir` holds the stored results (eval, inference, rerank, and 12 `rerank_comprehensive_v2`). The 36 `rerank_comprehensive_v2` configs that wrote nothing were left out. They use absolute `/workspaces/...` paths; `configs/test_experiments/ours_base_{1.3b,6.7b}/` are the same runs with repo-relative paths.

Restored unchanged from the original checkout (R1(c)): `scripts/merged_test_set_experiments/ours_base_v2_n32_rerank.sh` and 22 of its 24 configs in `configs/test_experiments/ours_base_merged_v2/rerank/**`, the ones whose `output_dir` (`reranking/{byte_dist,log_prob,vanilla}`) is the source of NDSS Table IV/VII cells. Not restored: `stripped/rerank_real_O2_32_stripped_vanilla.yaml` (edited after the paper run to write `vanilla_w_verification_scores_synthetic_tag` with `split: synthetic`; the published `reranking/vanilla` has no surviving config) and `unstripped/rerank_real_O2_32_unstripped_vanilla.yaml` (that cell comes from `reranking_comprehensive_v2/vanilla`). The driver still lists both, so those two lines fail if it is run.

## New files

- `scripts/make_tables.py`: recomputes the NDSS tables from stored results (R5).
- `ae/paper_cells.csv`: paper value and source file for each table cell (R5).
- `ae/CAMERA_READY_FIXES.md`: paper cells off by rounding and other corrections for the camera-ready version (CR).
- `ae/run_juliet.sh`: one-command reproduction of Table V (Juliet CodeQL F1/P/R) from the shipped per-function inputs; about 8.5 min on 16 cores (X2).
- `ae/explorer/`: results browser (`browse_server.py`, `index_results.py`) and live demo (`live.py`, local vLLM or a hosted OpenAI-compatible endpoint via `--backend-url`, key from `REMOTE_ENDPOINT_API_KEY`); data root via `--data-root`/`DECAF_DATA_ROOT`; prompts verified byte-identical to the stored ones (1000/1000) (U1U2).
- `ae/slim_results.py`: writes a slim copy of the stored result files (155 GB to 12 GB, about 1.2 GB as tar.gz) with the same paths, rows and values; keeps every field `make_tables.py` and `ae/explorer` read and drops per-token log-probs, hexdumps, repeated reference fields and dataset copies. `make_tables.py` on the slim bundle gives byte-identical tables (SLIM).
- `ae/CHANGES.md`: this file.
