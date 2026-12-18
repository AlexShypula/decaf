# Results explorer and Live lab

Two local web pages. Neither is needed to reproduce the tables; they are for looking at the data.

| Page | Server | Default port | Needs |
|---|---|---|---|
| Stored-results browser | `browse_server.py` | 8775 | Python 3.8+ (standard library only), the stored result files |
| Live lab | `live.py` | 8776 | the container's Python environment, the two ExeBench test sets, and a generation backend: the hosted endpoints in `ae/endpoints.env` (default) or local vLLM (GPU) |

Both bind to 127.0.0.1 by default. Inside Docker, pass `--host 0.0.0.0` (or `LIVE_HOST=0.0.0.0`) and publish the port, e.g. `docker run -p 8775:8775 -p 8776:8776 ...`. The two pages are separate; the Live lab links to the stored run of the same function (`live.py --browse-url` if you change the port).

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

The page reads top to bottom: one line saying how many candidates are correct and which methods pick one; a lineup of each method's pick (outcome, edit distance to the source, byte distance to the binary) next to the split-level numbers; a strip of all N candidates (colour = compiles / passes I/O, bold = picked by some method, ▾ = pick of the selected method, B = byte-exact); then two panes: the original source, Ghidra or Hex-Rays on the left, the selected candidate on the right, diffed line by line, or the reference disassembly against the candidate's, or the candidate's details (all stored fields, reranker orderings, compiler messages, raw generation, prompt). Click a lineup or table row to select a method; the function list on the left, its filters and its status column follow the selected method.

Keys: `j`/`k` next/previous function, `1`-`9` select a candidate, `[`/`]` previous/next candidate, `p` the method's pick, `m`/`M` next/previous method, `d` toggle the diff, `c`/`a`/`i` code / disassembly / details, `s`/`g`/`h` left pane source / Ghidra / Hex-Rays, `w` wrap long lines, `/` search, `?` all keys. The URL hash stores the view, method, function, candidate and panes, so a link reopens the same state. The previous page is kept as `static/index_old.html` (http://127.0.0.1:8775/index_old.html).

Views and methods without a paper value under their numbers are not in the paper; they are shown because their files were on disk.

## 2. Live lab

Pick a test function, press Run, and watch Decaf-1.3B or Decaf-22B write N candidates (1, 8, 16 or 32) token by token. Each finished candidate is compiled, run on the ExeBench I/O tests and scored by byte distance on local CPU workers while the others are still generating. When all are scored, the page shows which candidate each method picks, as in the stored-results browser: N=1 (the first sample), Oracle@N (any candidate passes), Log Prob (length-penalised log-probability of the sample) and Byte Dist (lowest byte distance). The Decaf ReRanker (32B) does not run here. Next to the fresh run, the page shows the stored paper run of the same function (N=32, all methods including the Decaf ReRanker) and links to it in the browser.

Generation runs on the hosted endpoints from the HotCRP submission; everything else runs on your machine.

### Start

Save the `endpoints.env` file from the HotCRP submission as `ae/endpoints.env` (format: `ae/endpoints.env.example`), then, inside the container from the repo root:

```bash
PYTHONPATH=$PWD:$PWD/src/idioms python ae/explorer/live.py        # http://127.0.0.1:8776/
# or in the background (log in ae/explorer/logs/live_app.log):
bash ae/explorer/live_ctl.sh start-app
```

`live.py` reads `DECAF_ENDPOINT_1_3B`, `DECAF_ENDPOINT_22B` and `REMOTE_ENDPOINT_API_KEY` from `ae/endpoints.env` with the same rules as `ae/reproduce.sh`: plain `KEY=VALUE` lines, nothing is executed, and a variable already set in the environment wins. Use `--endpoints-file` or `DECAF_ENDPOINTS_FILE` for another path. The key stays in the server; the page never sees it. The first start downloads the two tokenizers from Hugging Face (no token needed) and takes about a minute.

Pages: http://127.0.0.1:8776/ is the Live lab; http://127.0.0.1:8776/live.html is the earlier tile view of the same pipeline.

### Live session and Tear down

The endpoints are Runpod serverless workers that scale to zero. A worker costs money from the moment it starts until it stops, and it stops by itself one idle timeout after the last request (60 s on our endpoints). Each endpoint runs at most one worker, shared by everyone who has the key.

- **Start live session** starts the worker (a 1-token request) and keeps it warm for up to 60 minutes: `Session: 47:12 left`. While it starts, the panel shows the elapsed time, e.g. `Starting Decaf-22B… 1:42 (usually 3–4 min from cold)`; Decaf-1.3B took 9.5 minutes in our last test because Runpod had to find a GPU. Below it are the worker and job counts from Runpod's health route (initializing, idle, running, throttled; in queue, in progress), polled by the server.
- During the session the page sends a 1-token ping every 45 s, so the worker never reaches the idle timeout. The pings come from the page: closing the tab stops them, and a tab hidden for more than 5 minutes tears the session down. **Extend 30 min** adds time.
- **Tear down**: if you are leaving, press it to stop billing. No more requests are sent, and the panel shows `Worker stops within 0:52` (the idle timeout after the last request). The reviewer key cannot stop a worker directly.
- Run works with or without a session; on a cold endpoint its first request waits for the worker.
- If the health route shows requests that are not from your page, another reviewer is using the endpoint; their run goes first.

### Money (estimates)

The panel shows the estimated spend of this session and the budget left, and each finished run reports both too. Spend is warm worker time (cold start, generation and the idle timeout after the last request) times the GPU price per hour: about $0.63/h for Decaf-1.3B and $5.89/h for Decaf-22B. A one-hour 22B session costs about $6.

The budget is shared with the command-line runs: every finished stretch of worker time is written to a small ledger (`~/.decaf_ae/spend.json`, or `DECAF_SPEND_LEDGER`) by `ae/spend.py`, and the budget left is `DECAF_BUDGET_USD` (from `ae/endpoints.env` or the environment, default 25) minus the ledger. `python -m ae.spend show` prints it. When the budget is used up, the session ends and each Run or Start asks for confirmation in the page. All figures are estimates; the account balance itself is only visible to the authors.

| Variable | Default | Meaning |
|---|---|---|
| `DECAF_IDLE_TIMEOUT_S` | 60 | the endpoints' idle timeout (Tear down countdown, spend estimate) |
| `DECAF_KEEPWARM_PING_S` | 30 | ping interval during a session; keep it below the idle timeout |
| `DECAF_SESSION_MINUTES` | 60 | length of a live session |
| `DECAF_PRICE_PER_HOUR_1_3B` / `DECAF_PRICE_PER_HOUR_22B` | 0.63 / 5.89 | $/h of a worker |
| `DECAF_BUDGET_USD` | 25 | budget shared by the Live lab and the command-line runs |
| `DECAF_SPEND_LEDGER` | `~/.decaf_ae/spend.json` | the shared ledger |

### What it runs

It reuses the paper code rather than copying it:

- Prompt: `scripts/inference.py:prepare_batch_inputs` and `src/utils/prompt.py:decomp_header_source_prompt`, with the settings of each model's paper inference config (`configs/test_experiments/ours_base_1.3b/inference/...` for 1.3B, `configs/test_experiments/ours_base_merged_v2/inference/...` for 22B), truncated as in the paper runs (`decode(encode(prompt)[:max_model_len // 2])` with the model's own tokenizer, which keeps the BOS text). `live_check.py prompt` checks that the prompt equals the stored `results.jsonl` prompt byte for byte.
- Sampling: temperature and top_p from the config (0.8 and 1.0), no stop sequences (the paper runs sent none), max_tokens = config max_tokens (4096) − longest prompt in the split − 32 (the batch-wide rule of `VLLMSampler.sample_batch`), computed with each model's tokenizer.
- Output cleaning `clean_vllm_output_text`; evaluation `scripts/evaluator.py:process_row` with the stored evaluation settings; Byte Dist `process_row_asm_dist_verification`, Log Prob `process_row_logprob_lp_rerank` (alpha 0.6, from the log-probs the endpoint returns) and `check_best_of_n_results`, all from `scripts/eval_rerank.py`.

Files it reads: `exebench_mining/merged_test_sets/merged_test_{synth,real}_with_stripped_and_hexrays_1000.jsonl` (120 MB), the tokenizers from Hugging Face, and, for the stored paper picks, the browser's index `ae_explorer_cache/index.json` if it exists (`--index` to point elsewhere; without it the stored column is empty).

### With local vLLM (GPU)

```bash
GPU_13=0 GPU_67=1 bash ae/explorer/live_ctl.sh start-vllm   # Decaf-1.3B on :8801, Decaf-6.7B on :8802 (16 GB and 24 GB GPUs)
bash ae/explorer/live_ctl.sh start-app --local               # after both vllm logs say the server is up (about 1 minute)
bash ae/explorer/live_ctl.sh status
bash ae/explorer/live_ctl.sh stop                            # stops only what live_ctl.sh started
```

With `--local` the endpoint panel shows which local servers are up; there are no costs or timers. Without `--local`, `live.py` stops with a message if it finds no hosted endpoint (in `data/endpoints.env`, `ae/endpoints.env` or the environment). Models default to the Hugging Face ids; set `M13` / `M67` to a local directory instead. `--backend-url URL --backend-size 1.3b|22b` still serves a single endpoint given on the command line (key in `REMOTE_ENDPOINT_API_KEY`). `start-app` passes extra arguments to `live.py` (`--port`, `--host`, `--workers`, `--data-root`, `--endpoints-file`).

### Checks

```bash
# the prompt equals the stored paper prompt (CPU only, no endpoint): 1.3B from the post_rebuttal_experiments run, 22B from ours_base_merged_v2
PYTHONPATH=$PWD:$PWD/src/idioms python ae/explorer/live_check.py prompt --model 1.3b --split synth --setting stripped --opt O0 --rows 200
PYTHONPATH=$PWD:$PWD/src/idioms python ae/explorer/live_check.py prompt --model 22b --split real --setting stripped --opt O2 --rows 200
# one run through the server's streaming API (starts the endpoint if it is cold)
python ae/explorer/live_check.py run --model 1.3b --fn_id 0 --n 8 --url http://127.0.0.1:8776
```

Both prompt checks print `prompt identical for 200/200 rows`.

### Limits

- Compile, I/O and byte distance come from one `process_row` call per candidate, so the three results of a candidate appear together.
- A candidate that hits the compile or run timeout (30 s each, as in the paper) can delay the rerank by several minutes (one Real-O2 run with 8 candidates took 5 minutes to evaluate on a busy machine; generation took 5 s).
- Sampling is stochastic: a run is a fresh draw from the same distribution, not the stored candidates, so its picks can differ from the stored ones.
- The stored Decaf-22B stripped Synth-O0 and Synth-O2 evaluations did not run the I/O tests (`skip_execution: true` in their eval configs), so for those the stored column shows only whether each pick compiles; the live run executes the tests.
