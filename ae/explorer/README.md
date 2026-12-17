# Results explorer and live demo

Two local web pages. Neither is needed to reproduce the tables; they are for looking at the data.

| Page | Server | Default port | Needs |
|---|---|---|---|
| Stored-results browser | `browse_server.py` | 8775 | Python 3.8+ (standard library only), the stored result files |
| Live demo | `live.py` | 8776 | the container's Python environment, the two ExeBench test sets, and a generation backend: local vLLM (GPU) or a hosted OpenAI-compatible endpoint |

Both bind to 127.0.0.1 by default. Inside Docker, pass `--host 0.0.0.0` (or `LIVE_HOST=0.0.0.0`) and publish the port, e.g. `docker run -p 8775:8775 -p 8776:8776 ...`. Each page links to the other; set the targets with `browse_server.py --live-url` and `live.py --browse-url` if you change ports.

All paths are relative to a data directory (the directory that contains `exebench_mining/`). It defaults to `/workspaces/decompile_search/data`, the container layout. Override it with `--data-root` or the environment variable `DECAF_DATA_ROOT`.

## 1. Stored-results browser

For each function: the original source, the Ghidra output the model saw, Hex-Rays output, all N candidates with their compile, I/O, byte-exact, edit-distance, byte-distance, log-prob and reranker scores, and the pick of each method (N=1, Oracle, Log Prob, Byte Dist, Decaf ReRanker, and the clang-reference reruns of Table VIII). It diffs a candidate against the source, and the reference disassembly against the candidate's. The strip at the top recomputes Acc / BM / Comp / Edit for the whole split with the rules of `scripts/make_tables.py` and prints the paper value under each number.

```bash
# 1. index the result files once (CPU; about 2 minutes with 12 workers for all files, reruns rescan only changed files)
python ae/explorer/index_results.py --data-root /workspaces/decompile_search/data
# 2. serve on http://127.0.0.1:8775/
python ae/explorer/browse_server.py --data-root /workspaces/decompile_search/data
```

Files it reads (all under the data directory):

- The `detailed_results.jsonl` and `reranked_results.jsonl` files listed in `ae/paper_cells.csv` (column `result_file`; a reranked file implies the `detailed_results.jsonl` of its pool). This is the set `make_tables.py` reads for the ExeBench tables: 116 files, 107 GB.
- If present, also the N=32 pool next to each paper pool and its `reranking/{byte_dist,log_prob,vanilla}` runs: 54 more files, 48 GB. With these there are 49 views (170 files, 155 GB).
- Any file that is missing is skipped, so the browser works on whatever part of the stored outputs you downloaded. For example, the 8 Ghidra files plus one LLM4Decompile N=32 pool and its Byte Dist run (2 GB) give 9 views and index in 8 s.

The index (`<data-root>/ae_explorer_cache/index.json`, 41 MB for all files, plus a 44 MB per-file scan cache in `ae_explorer_cache/files/`) is written next to the data. If the data directory is read-only, use `index_results.py --out <dir>/index.json` and `browse_server.py --index <dir>/index.json`. The server reads one row by byte offset per request and never loads a whole result file. Juliet (Table V) is not included.

Keys: `j`/`k` next/previous function, `1`-`9` select a candidate, `p` the method's pick, `d` toggle the diff, `c`/`a`/`i` switch tabs, `m` cycle the method, `/` search. The URL hash stores the view, so a link reopens the same function and candidate.

Views and methods without a paper value under their numbers are not in the paper; they are shown because their files were on disk.

## 2. Live demo

Pick a test function, press Run, and watch Decaf-1.3B or Decaf-6.7B generate N candidates (1, 8, 16 or 32) token by token. Each finished candidate is compiled, run on the ExeBench I/O tests and scored by byte distance on local CPU workers while the others are still generating. When all are scored, the candidates are reordered by byte distance and the pick (the lowest) is highlighted. This is `scripts/eval_rerank.py` with `verification_strategy: asm_dist`; the learned reranker is not used.

It reuses the paper code rather than copying it:

- Prompt: `scripts/inference.py:prepare_batch_inputs` and `src/utils/prompt.py:decomp_header_source_prompt`, truncated as in the paper runs (`decode(encode(prompt)[:2048])` with the model's tokenizer, which keeps the BOS text). `live_check.py prompt` checks that the prompt equals the stored `results.jsonl` prompt byte for byte.
- Sampling: temperature 0.8, top_p 1.0, no stop sequences (the paper runs sent none), max_tokens = 4096 − longest prompt in the split − 32 (the batch-wide rule of `VLLMSampler.sample_batch`).
- Output cleaning `clean_vllm_output_text`; evaluation `scripts/evaluator.py:process_row` with the stored evaluation settings; reranking `process_row_asm_dist_verification` and `check_best_of_n_results` from `scripts/eval_rerank.py`.

Files it reads: `exebench_mining/merged_test_sets/merged_test_{synth,real}_with_stripped_and_hexrays_1000.jsonl` (120 MB) and the model's tokenizer from Hugging Face (downloaded on first start).

### With a hosted endpoint (no GPU)

Any OpenAI-compatible completions endpoint serving a Decaf generator works, e.g. a RunPod vLLM worker. The key is read from the environment only:

```bash
export REMOTE_ENDPOINT_API_KEY=<key>
PYTHONPATH=$PWD:$PWD/src/idioms python ae/explorer/live.py \
    --backend-url https://api.runpod.ai/v2/<endpoint id>/openai/v1 \
    --backend-model Decaf-Decompile/decaf-gen-1.3b --backend-size 1.3b
# or in the background, log in ae/explorer/logs/live_app.log:
bash ae/explorer/live_ctl.sh start-app --backend-url https://api.runpod.ai/v2/<endpoint id>/openai/v1
```

Then open http://127.0.0.1:8776/. Only the model the endpoint serves is offered. A serverless endpoint that has scaled to zero needs several minutes for the first request (about 6 to 7 minutes for the 1.3B RunPod endpoint); the page shows the prompt and waits. While the worker is warm, later runs start in seconds.

### With local vLLM (GPU)

```bash
GPU_13=0 GPU_67=1 bash ae/explorer/live_ctl.sh start-vllm   # Decaf-1.3B on :8801, Decaf-6.7B on :8802 (16 GB and 24 GB GPUs)
bash ae/explorer/live_ctl.sh start-app                       # after both vllm logs say the server is up (about 1 minute)
bash ae/explorer/live_ctl.sh status
bash ae/explorer/live_ctl.sh stop                            # stops only what live_ctl.sh started
```

Models default to the Hugging Face ids; set `M13` / `M67` to a local directory instead. Logs and PIDs are in `ae/explorer/logs/`. `start-app` passes extra arguments to `live.py` (`--port`, `--host`, `--workers`, `--data-root`).

### Checks

```bash
# the prompt equals the stored paper prompt (reads the stored results.jsonl of the 1.3B run)
PYTHONPATH=$PWD:$PWD/src/idioms python ae/explorer/live_check.py prompt --model 1.3b --split synth --setting stripped --opt O0 --rows 1000
# one run through the server's streaming API
python ae/explorer/live_check.py run --model 1.3b --fn_id 0 --n 8 --url http://127.0.0.1:8776
```

### Limits

- Compile, I/O and byte distance come from one `process_row` call per candidate, so the three results of a candidate appear together.
- A candidate that hits the compile or run timeout (30 s each, as in the paper) can delay the rerank by several minutes (one Real-O2 run with 8 candidates took 5 minutes to evaluate on a busy machine; generation took 5 s).
- Sampling is stochastic: a run is a fresh draw from the same distribution, not the stored candidates.
