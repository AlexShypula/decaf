# Decaf: artifact evaluation

Here we have the steps for artifact evaluation of the Decaf paper. The short version of jobs to run once the container is running and the endpoint file is in place is below. Please note that for the 22b, llm4d and clang runs our scripts recompute only 50 out of 1000 functions on the Stripped Real -O2 split, because inference and evaluation are resource intensive and can take many hours. We provide scripts and instructions for running on more than this if you have more time and CPU resources. 

```bash
# tldr; run these

ae/reproduce.sh tables              # recomputes Tables III to VIII, from the stored outputs    ~2 min
ae/reproduce.sh 22b --subset 50     # Decaf-22B with reranking, fresh run on 50 functions       ~5-6 h on 8 cores
ae/reproduce.sh llm4d --subset 50   # LLM4Decompile with reranking, fresh run on 50 functions   ~5-6 h on 8 cores
ae/reproduce.sh clang --subset 50   # Table VIII: clang recompilation + reranking, 50 functions  ~1 h on 8 cores, ~$1
ae/reproduce.sh juliet              # Table V                                                   ~9 min
```

Add `--dry-run` to any of them to see what it would run, and `-j N` (or `--jobs N`) to set how many CPU cores they use for compiling and testing (default: all cores). Without `--subset` `22b` and `llm4d` run all 1,000 functions of the split (about 95 to 130 hours each on 8 cores and higher remote LLM API costs on our end) 

We have set up remote inference endpoints for LLMs to run without you needing excessive hardware. We recommend each reviewer uses $33 of credits: if you run the recommended scripts you should be well-below that threshold. We also ship utilities to roughly estimate how much cumulative spending has been done through your jobs (more info below). 

## Hardware Requirements

You need Docker, 8 or more cores, 16 GB of RAM, 40 GB of free disk and outbound HTTPS. The supported and tested platform is x86-64 Linux. Intel Macs with Docker should work and are untested. On Apple Silicon, Docker emulates amd64, and the evaluation compiles a very large number of executables, so it is much slower there and the times below do not apply.

LLM generation is very hardware-intensive: we have set up on-demand remote LLM inference so that you do not need GPUs. There are two ways to do the generation and reranking steps:


|                                          | What runs where                                                                                                                                                                      | Extra hardware                                                                                                                                                                |
| ---------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| CPU + our hosted endpoints (recommended) | Generation (Decaf-1.3B, Decaf-22B, LLM4Decompile-22B) and the Decaf ReRanker run on serverless endpoints we're paying for. Compilation, testing and everything else run on your CPU. | None.                                                                                                                 |
| Local GPUs                               | The same, with generation and the Decaf ReRanker on your own GPUs.                                                                                                                   | An NVIDIA GPU with a CUDA 12 driver: 16 GB for 1.3B, 24 GB for 6.7B, 80 GB for a 22B generator, 2x 48 GB or 1x 80 GB for the 32B reranker. 250 to 600 GB of disk for weights. |


## Get the container

Everything runs inside one image that contains the code, gcc, LLVM 19, Ghidra, CodeQL and the Python environment.
Pull the prebuilt image from Docker Hub:

```bash
ae/docker/pull_docker.sh cpu             # recommended: (5.3 GB)
ae/docker/pull_docker.sh gpu             # only for --local runs: the cpu image plus vLLM (14.8 GB)
```

Or build them yourself from this repository:

```bash
ae/docker/build.sh                       # decaf-ae:cpu, about 25 minutes
ae/docker/build_gpu.sh                   # decaf-ae:gpu, built on top of decaf-ae:cpu
```

## Check the installation (recommended)

Recommended, not required: nothing later depends on it. It checks, without network access or data, that the compile, Ghidra and run tests pass and that the evaluator reproduces a stored evaluation. With the GPU image, write `decaf-ae:gpu` instead of `decaf-ae:cpu`.

```bash
docker run --rm --network none decaf-ae:cpu ae/docker/install_check.sh
```

Time: about 15 minutes. The evaluator step takes about 12 of them: it compiles and runs many ExeBench test executables and prints nothing while it does. It then prints one line per function and metric, for example:

```
boyer_moore_majority_vote    io_correct                  stored 4/6  this run 4/6  differing samples 0
```

`stored` is the paper's stored evaluation of these 6 samples, `this run` is your evaluator's. The check passes when every line shows `differing samples 0` (then `EVALUATOR CHECK MATCH`). Expected last line:

```
INSTALL CHECK OK
```

## Download the data

This downloads the ExeBench test sets, the stored outputs of every paper run (what Tables III to VIII are recomputed from and what the fresh runs are compared against) and the Juliet data. No model weights. It is 1.8 GB to download and 15 GB unpacked. Pick a data directory:

```bash
export DATA_DIR=/path/to/decaf_data
ae/download_data.sh "$DATA_DIR"
```

On the host this needs bash, curl or wget, sha256sum and tar. Or download inside the container, which has all of them:

```bash
docker run --rm --user $(id -u):$(id -g) -v "$DATA_DIR":/workspaces/decompile_search/data \
    decaf-ae:cpu ae/download_data.sh /workspaces/decompile_search/data
```

Time: about 10 minutes, mostly download. Expected last line: `DATA OK: <your data dir>`. The archives are kept in `$DATA_DIR/_archives/` and can be deleted afterwards. The data is on Hugging Face at [Decaf-Decompile/decaf-ae-data](https://huggingface.co/datasets/Decaf-Decompile/decaf-ae-data) (DOI [10.57967/hf/12543](https://doi.org/10.57967/hf/12543)).

## Set up the endpoints file

The `endpoints.env` file is in the HotCRP submission. If you downloaded the code zip from HotCRP, it is already inside as `endpoints.env` at the top of the unzipped folder; copy it with `cp endpoints.env "$DATA_DIR"/`. Otherwise save the separate file as `$DATA_DIR/endpoints.env`. Either way, do this before you start the container (inside the container it is `data/endpoints.env`, so it survives container restarts). It has plain `KEY=VALUE` lines (format: `ae/endpoints.env.example`):

```
DECAF_ENDPOINT_22B=https://api.runpod.ai/v2/<endpoint id>/openai/v1
DECAF_ENDPOINT_LLM4D=https://api.runpod.ai/v2/<endpoint id>/openai/v1
DECAF_ENDPOINT_1_3B=https://api.runpod.ai/v2/<endpoint id>/openai/v1
DECAF_ENDPOINT_RERANKER=https://api.runpod.ai/v2/<endpoint id>
DECAF_ENDPOINT_RERANKER_UNSTRIPPED=https://api.runpod.ai/v2/<endpoint id>
REMOTE_ENDPOINT_API_KEY=<key>
```

To check, inside the container, that it is read (this sends no request and shows only the key's last 4 characters):

```bash
ae/reproduce.sh endpoints
```

- A `REMOTE_ENDPOINT_API_KEY` (or `DECAF_ENDPOINT_*`) exported in your shell overrides the file.
- If `ae/endpoints.env` exists, it is read instead of `data/endpoints.env`.
- HTTP 401 from an endpoint: the key is wrong or outdated; use the current file from HotCRP and check that no exported variable overrides it. HTTP 403: the key has no permission for that endpoint; tell us on HotCRP.

You can skip this if you use local GPUs. The endpoints are torn down when idle, so the first request of a run starts a worker and loads the model, which takes 2 to 10 minutes.

## Start the container

All our configs and stored rows use the absolute path `/workspaces/decompile_search` for the repository inside the container, so the data directory is mounted at `data/` under it. Every command from here on runs in this shell:

```bash
docker run -it --rm --name decaf-ae --user $(id -u):$(id -g) -v "$DATA_DIR":/workspaces/decompile_search/data \
    -p 8775:8775 -p 8776:8776 decaf-ae:cpu bash
```

The prompt then looks like `decaf@3f2a9c1b7d4e:/workspaces/decompile_search$` (or `I have no name!@3f2a9c1b7d4e:...` if your user id is not 1000; that is harmless). If you want to spin up multiple shell sessions with the container you can run `docker exec -it decaf-ae /bin/bash`.

### Local GPUs (optional)

Only for `--local` runs. Pull the GPU image (`ae/docker/pull_docker.sh gpu`, needs the NVIDIA Container Toolkit on the host) and start it with your GPUs:

```bash
docker run -it --rm --name decaf-ae --gpus all --user $(id -u):$(id -g) -v "$DATA_DIR":/workspaces/decompile_search/data \
    -p 8775:8775 -p 8776:8776 decaf-ae:gpu bash
```

The models are public on Hugging Face under `Decaf-Decompile/` and need no token. With `--local` they are downloaded on first use into `data/hf_cache` (250 to 600 GB, see Hardware Requirements). With the hosted endpoints you do not download them; only small tokenizers are fetched.

## Results explorer: live demo decompile 1 function at a time + inspecting paper's full results

We have a UI explorer that you can spin up to look at the paper's results one function at a time. It has two modes.


| Mode           | What it shows                                                                                                                                                                                                                                                                                                                                                        | Cost                                              |
| -------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------- |
| Stored results | Every test function of the paper's runs: the original code to decompile, the Ghidra and Hex-Rays output, all 32 LLM-generated candidates with their scores, each method's pick, and diffs.                                                                                                                                                                           | No cost. It runs locally from the stored outputs. |
| Live           | Decompiles a function you choose in real time, end to end: it generates candidates on our hosted Decaf-1.3B or Decaf-22B endpoint, compiles and tests each one, and reranks them by byte distance and log probability as they finish. To keep it simple and cheap, the live mode does not run the 32B Decaf ReRanker; the Decaf-22B and LLM4Decompile runs below do. | Uses our GPU budget (see below).                  |


It runs inside the container started in "Start the container". Run both servers, each in its own terminal (`docker exec -it decaf-ae /bin/bash` opens a second one), so the live page's "Stored results" link works. Ctrl+C stops each.

```bash
python ae/explorer/index_results.py --data-root /workspaces/decompile_search/data    # once, a few seconds for the AE download
python ae/explorer/browse_server.py --data-root /workspaces/decompile_search/data --host 0.0.0.0
# terminal 1, stored results: open http://127.0.0.1:8775/

python ae/explorer/live.py --host 0.0.0.0    # reads data/endpoints.env
# terminal 2, live lab: open http://127.0.0.1:8776/
```

`live.py` takes about 20 seconds to start; open the page after it prints `live lab on ...`. `--workers N` sets its CPU worker processes (default 16).

Live mode serves Decaf-1.3B and Decaf-22B from the hosted endpoints; with `--local` it uses your own vLLM servers (`bash ae/explorer/live_ctl.sh start-vllm [1.3b|6.7b|22b]`, GPU image). Details: `ae/explorer/README.md`.

In live mode, pick Decaf-1.3B or Decaf-22B and press "Start live session". This starts a GPU worker and keeps it running for up to 1 hour while the page is open ("Extend 30 min" adds time). The first start takes 2 to 10 minutes while the GPU server loads the model. The page shows the time remaining in the session, the estimated spend and the estimated budget left. If you are leaving before the hour is up, please press "Tear down": the worker then stops within about a minute and billing stops with it. The `22b`, `llm4d` and `1.3b` runs below print the same estimated budget left when they finish.
Decaf-1.3B costs about $0.63 per hour of GPU time and Decaf-22B about $3 to $6.

Note: the live mode can take a while for each candidate to compile/execute: ExeBench requires a separate compilation for each test case to compile the funciton within its test case harness: so 8 generations x 30 test cases would require upwards of 240 compilations and executions. The UI will prevent you from decompiling a new function before the previous execution pipeline finishes. 

## Recompute table cells

This recomputes every cell of Tables III to VIII from the stored outputs. It covers LLM4Decompile and Decaf-22B with reranking, the other ExeBench results (Ghidra, Idioms Gemma, Decaf-1.3B and Decaf-6.7B on all splits, stripped and unstripped, Synth and Real, O0 and O2), the clang recompilation stress test (Table VIII), and the data used for figures. 

```bash
ae/reproduce.sh tables
```

Time: about 2 minutes, cached afterwards.

It prints every recomputed table (III to VIII, and the numbers quoted in the text) in the paper's row and column order, for you to compare with the paper. The cells that differ are listed under [Differences from the submitted paper](#differences-from-the-submitted-paper); none of them changes a claim.

`ae/tables/<table>.csv` has the recomputed value, paper value, delta and source file for every cell; `ae/tables/<table>.tex` has each table in the paper's layout. `ae/paper_cells.csv` names the result file behind
each cell.

Full run: this already reads existing stored outputs of every paper run. To regenerate those outputs instead on your own, run the original drivers listed with each result below and then run `ae/reproduce.sh tables` again. The drivers will overwrite into the stored result directories and replace what is there.

## Decaf-22B with reranking (fresh run)

The paper reports that Decaf-22B with the Decaf ReRanker reaches 83.9% Acc on stripped Real-O2, above Ghidra and all
baselines (Abstract; Tables IV, VII). This step samples 32 candidates per function from the hosted Decaf-22B,
evaluates them, reranks them with Byte Dist, Log Prob and the Decaf ReRanker, and compares the result with the
stored paper run on the same functions.

Regenerating the full 1,000-function split takes about 12.5 GPU-hours plus about 750 CPU-hours of evaluation, so we
recommend `--subset 50`: 50 functions of stripped Real-O2 drawn at random with seed 0 (the same 50 functions as our
own runs below, `ae/subsets/real_O2_stripped_50.txt`).

```bash
ae/reproduce.sh 22b --subset 50              # hosted endpoints
ae/reproduce.sh 22b --subset 50 --local 0    # or: local GPUs
```

Time: about 5 to 6 hours on 8 cores. Generation takes a few minutes (plus the cold start), reranking a few minutes on the hosted 32B reranker; the rest is evaluation.

While it runs, the terminal shows one status line per stage (generate, evaluate, rerank): how far through it is and the
time left. Each stage's full output, including the compiler errors of candidates that do not compile, goes to
`ae_runs/<run>/logs/<stage>.log` (the path is printed; `DECAF_VERBOSE=1` prints everything instead).

Expected output: a table like this one, from one of our runs (the BM, Edit and Comp lines are left out here):

```
method               metric  this run stored, same fns  paper, all 1000
N=1 (first sample)   Acc        66.0             70.0             59.1
Oracle@32            Acc        90.0             90.0            88.3*
Byte Dist            Acc        88.0             86.0             81.1
Log Prob             Acc        70.0             70.0             64.2
Decaf ReRanker       Acc        88.0             88.0             83.9
```

\* The paper shows Oracle@32 only in its sampling-scaling figure, so the script prints `--` there; 88.3 is the stored run over all 1000 functions.

It is generally better to compare "this run" with "stored, same fns", not with "paper, all 1000". The 50 subset functions may differ from the full split. 

Sampling from LLMs is stochastic (32 samples at T=0.8, as in the paper), so your numbers very likely will not equal ours exactly. Lower N as well as a lower subset of functions to run (e.g. 50 vs 1000) will both contribute to more variance and noisy results. We ran this subset 5 times, Decaf-22B 3 times and LLM4Decompile twice, on local GPUs and on the hosted endpoints. The largest difference from the stored run on the same functions, in Acc points (note: given there are 50 functions, one function off is worth 2 percentage points):


| Line           | Decaf-22B | LLM4Decompile |
| -------------- | --------- | ------------- |
| N=1            | 22        | 16            |
| Oracle@32      | 4         | 2             |
| Log Prob       | 4         | 4             |
| Byte Dist      | 2         | 6             |
| Decaf ReRanker | 2         | 4             |


So it is reasonable to expect the reranked and Oracle@32 lines within about 6 points of "stored, same fns", and N=1 within about 20 from our own runs on this noisy subset. N=1 is a single T=0.8 sample per function, which is why it moves the most. In every run the Decaf ReRanker gained 22 to 38 points over N=1 for Decaf-22B.

Outputs go to `ae_runs/<config>_<time>/`.

### More functions, other splits and the full run

`ae/reproduce.sh 22b` takes these options:


| Option            | Default             | Meaning                                                                               |
| ----------------- | ------------------- | ------------------------------------------------------------------------------------- |
| `--subset N`      | all 1,000 functions | run N functions drawn at random                                                       |
| `--seed S`        | 0                   | seed of the draw; seed 0 on stripped Real-O2 gives the 50 functions of our runs above |
| `--setting`       | `stripped`          | `stripped` or `unstripped` binaries                                                   |
| `--split`         | `real`              | ExeBench split: `real` or `synth`                                                     |
| `--opt`           | `O2`                | optimization level: `O2` or `O0`                                                      |
| `--local DEVICES` | hosted endpoints    | generate and run the Decaf ReRanker on local GPUs                                     |
| `-j N`, `--jobs N` | all cores (`nproc`) | CPU worker processes for compiling and testing candidates                            |

The evaluator works on one function per worker, so a very small subset does not get faster with more cores: `--subset 2` takes about 30 minutes, nearly all of it testing the 64 candidates.


For example:

```bash
ae/reproduce.sh 22b --subset 200                          # 200 functions of stripped Real-O2
ae/reproduce.sh 22b --subset 50 --seed 42                 # a different 50 functions
ae/reproduce.sh 22b --subset 50 --split synth --opt O0    # 50 functions of stripped Synth-O0
ae/reproduce.sh 22b                                       # full run: all 1,000 functions of stripped Real-O2
ae/reproduce.sh 22b --local 0                             # the same full run on local GPUs
```

Every run writes to a new `ae_runs/` directory, compares with the stored paper run on the same functions, and never
changes the stored outputs. Runs with `--setting unstripped` use the unstripped Decaf ReRanker, which is also hosted.

Expected time and cost of a full run (1,000 functions, one split):


| Part                                          | Hosted endpoints                                                                                         | Local GPUs                                                                               |
| --------------------------------------------- | -------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------- |
| Generation (32,000 candidates)                | about 2 hours (we measured 5.5 minutes per 50 functions), about $6 to $12                                | about 7 hours on one 48 GB GPU (we measured 20 minutes per 50 functions on an RTX A6000) |
| Decaf ReRanker                                | about 1 hour (we measured 3 to 5 minutes per 50 functions), about $3 to $6                               | 2x 48 GB or 1x 80 GB GPU                                                                 |
| Evaluation (compile and test every candidate) | 750 to 1,000 CPU-hours on your machine: about 4 to 5 days with 8 processes, about 24 to 36 hours with 32 | same                                                                                     |


The costs are rough estimates from our endpoints' hourly prices ($2.99 to $5.89 per hour for a 22B or 32B worker)
and come out of our budget; the run prints the estimated budget left when it finishes. Set the number of evaluator
processes with `-j N` (the default is the number of cores).

## LLM4Decompile with reranking (fresh run)

The paper reports that sampling 32 candidates and reranking them raises LLM4Decompile's Acc on stripped Real-O2 from 24.0% (N=1) to 73.5% with the Decaf ReRanker, and 77.8% with an oracle (Abstract, Tables III, VI). This is the same pipeline as for Decaf-22B above, on the same 50 functions, with LLM4Decompile-22B-v2 as the generator. It can run at the same time as the Decaf-22B run.

```bash
ae/reproduce.sh llm4d --subset 50              # hosted endpoints
ae/reproduce.sh llm4d --subset 50 --local 0    # or: local GPUs
```

Time: about 5 to 6 hours on 8 cores.

Expected output: the same table layout as for Decaf-22B above. In our runs the Decaf ReRanker gained 46 to 52 points over N=1 for LLM4Decompile.

Full run: `ae/reproduce.sh llm4d` (remote-hosted) or `ae/reproduce.sh llm4d --local 0` runs all 1,000 functions of stripped Real-O2; time and cost are the same as for Decaf-22B ("More functions, other splits and the full run" above). 

## The other ExeBench results (optional fresh run)

We host three models: Decaf-22B, LLM4Decompile-22B-v2 and Decaf-1.3B, the `22b`, `llm4d` and `1.3b` targets. All three take the options in "More functions, other splits and the full run" above. 

The other models in the tables (Decaf-6.7B, Idioms Gemma) are not hosted and would run on local GPUs only; we can look into hosting them as well remotely if you like during the ae window.  

To get results for these tables, e.g. for Decaf-1.3B on 20 functions of stripped Synth-O0 and compareing it with the stored run would be: 

```bash
ae/reproduce.sh 1.3b --subset 20 --split synth --opt O0              # hosted endpoint
ae/reproduce.sh 1.3b --subset 20 --split synth --opt O0 --local 0    # or: local GPU
```

## Clang recompilation stress test (Table VIII)

The paper reports that the reranking results hold when the candidates are recompiled with clang -O2 and -Os
(Appendix, Table VIII). "Recompute table cells" already recomputed every cell of Table VIII from the stored outputs.
To rerun the pipeline itself on a subset, this takes the stored 32 Decaf-22B candidates of each function, recompiles
them with clang -O2 and -Os, reranks them with Byte Dist, Log Prob and the Decaf ReRanker (on our hosted endpoint),
and compares the result with the stored paper run on the same functions:

```bash
ae/reproduce.sh clang --subset 50              # 50 functions:  ~45 min on 8 cores + ~8 min reranker, ~$1 (the tldr; command)
ae/reproduce.sh clang --subset 50 --local 0    # the same with the Decaf ReRanker on local GPUs: no hosted cost
ae/reproduce.sh clang --subset 200             # 200 functions: ~2.5 h on 8 cores + ~30 min reranker, ~$3
```

It takes `--seed`, `--setting stripped|unstripped` and `--split real|synth` like the runs above (Table VIII is O2
only). No generator runs, so the candidates are the stored ones: Byte Dist and Log Prob should match "stored, same fns"
exactly, and the Decaf ReRanker lines within a function or two (its scores can tie).

Time and cost: about 45 minutes on 8 cores for 50 functions, plus about 8 minutes on the hosted Decaf ReRanker
(about $1). `--subset 200` takes about 2.5 hours on 8 cores plus about 30 minutes on the hosted Decaf ReRanker (about $3).

What we measured in the container (stripped Real-O2, seed 0; Acc, higher is better):


| Method         | clang | This run, 50 | Stored, same 50 | This run, 200 | Stored, same 200 | Paper, all 1,000 |
| -------------- | ----- | ------------ | --------------- | ------------- | ---------------- | ---------------- |
| Byte Dist      | -O2   | 74.0         | 74.0            | 68.0          | 68.0             | 63.7             |
| Log Prob       | -O2   | 70.0         | 70.0            | 70.5          | 70.5             | 64.2             |
| Decaf ReRanker | -O2   | 76.0         | 78.0            | 70.5          | 70.0             | 70.5             |
| Byte Dist      | -Os   | 72.0         | 72.0            | 66.5          | 66.5             | 63.7             |
| Log Prob       | -Os   | 70.0         | 70.0            | 70.5          | 70.5             | 64.2             |
| Decaf ReRanker | -Os   | 80.0         | 78.0            | 72.5          | 72.0             | 70.2             |


Byte Dist and Log Prob also matched the stored run exactly, on every metric, for unstripped Real-O2 and for stripped
and unstripped Synth-O2 (50 functions each).

Full run: `ae/reproduce.sh clang` without `--subset` runs all 1,000 functions (add `--setting`/`--split` for the other
splits). Scaled up from the 200-function run: about 12 hours on 8 cores plus about 2.5 hours on the hosted Decaf
ReRanker (about $15) per split.

## Juliet / CodeQL (Table V)

The paper reports that CodeQL run over Decaf output reaches F1 29.8 on Juliet (Abstract, Table V). This step builds each condition (Ghidra, Byte Dist, Log Prob, Decaf ReRanker) from the 32 stored candidates per function, runs CodeQL, and scores the alerts per function over the 238 scored functions.

```bash
ae/reproduce.sh juliet 
```

Time: about 9 minutes on 16 cores. (`ae/reproduce.sh juliet-quick` runs 20 functions in about 2 minutes; it checks
the pipeline, and its numbers are not comparable to the paper.)

Expected output (results may differ due to stochasticity of LLMs):

```
Table V, Juliet (CodeQL)
                     F1       P       R   | paper F1       P       R
Ghidra              1.7   100.0     0.8   |      1.7   100.0     0.8
Byte Dist          25.0   100.0    14.3   |     25.0   100.0    14.3
Log Prob           29.6    91.3    17.6   |     29.6    91.3    17.6
Decaf ReRanker     29.8    95.5    17.6   |     29.8    95.5    17.6
MATCHES the paper
```

Full run: `scripts/juliet/run_juliet_pipeline.sh` regenerates the 32 candidates per function on a GPU and then runs  
the same analysis.

---

## How much your runs cost (`ae/spend.py`)

Runs that use our hosted models come out of our budget. We recommend a $33 budget per reviewer. To help you keep track, every such run (`22b`, `llm4d`, `1.3b`,`clang`, and the explorer's live mode) records its estimated cost when it finishes and prints your total so far. To see the cost of each of your runs and the total at any time:

```bash
python -m ae.spend show
```

```
2026-12-18T10:31:52  reproduce 22b           600 s  $0.98
estimated spend $0.98 · budget $33.00 · left $32.02
```

These are estimates (how long the GPU was on, times its price per hour). They count only your own runs, and only in
this container: a new container starts from zero. Runs with `--local` use your own GPUs and cost us nothing.

## Differences from the submitted paper

The camera-ready corrections are in `ae/CAMERA_READY_FIXES.md`.

1. Rounding (8 cells). The paper rounded to two decimals, then to one (44.551 -> 44.55 -> 44.5); rounding once
  gives 44.6.
2. Decaf ReRanker, 22B unstripped Synth-O2 Acc (1 cell). The paper has 54.5, a typo; the stored run gives 54.6.
3. Decaf-1.3B unstripped Synth-O0 (4 cells, Table VII). The paper row came from an evaluation that dropped
  candidates under storage pressure. The stored file is the complete re-evaluation of the same generations: Acc
   44.1, BM 20.8, Edit 41.6, Comp 76.6 (paper: 33.6, 19.5, 46.9, 70.3). Four other 1.3B/6.7B N=1 rows were affected
   the same way; their complete values are in `CAMERA_READY_FIXES.md` and replace the paper values. No  best-in-column result changes; this error actually under-reported results for our models)
4. Clang -Os Byte Dist (Table VIII). The -Os Byte Dist cells used a gcc -Os build as the byte-distance reference.
  The stored files reproduce the paper values; the corrected values are in `CAMERA_READY_FIXES.md`. No
   best-in-column result changes.
5. Juliet caption. It says 296 functions; all Juliet values are actually over 238 scored functions.
6. Juliet build flags. The paper says `-O2 -fno-inline`; the Juliet `CMakeLists.txt` builds with `-O0` which we will update as a correction.

Two notes on where cells come from: five 1.3B/6.7B N=1 cells come from separate `test_*_1_sampled` runs, not from  
the first sample of the N=32 pool; and the stripped Real-O2 Decaf-22B ReRanker run (83.9) has no surviving config  
under `rerank/`, but the one under `rerank_comprehensive/` reproduces it, and `run_subset.sh` uses that one.

## How the actual paper runs were organized

Every paper run is three steps, each a Python script driven by a YAML config:


| Step                                | Script                                      | Configs                                       |
| ----------------------------------- | ------------------------------------------- | --------------------------------------------- |
| Generate 32 candidates per function | `scripts/inference.py --config_path <yaml>` | `configs/test_experiments/<group>/inference/` |
| Compile and test every candidate    | `scripts/evaluator.py --config_path <yaml>` | `configs/test_experiments/<group>/eval/`      |
| Rerank the candidates               | `scripts/eval_rerank.py --config <yaml>`    | `configs/test_experiments/<group>/rerank/`    |


`<group>` is one model, for example `ours_base_merged_v2` for Decaf-22B. The drivers in
`scripts/merged_test_set_experiments/` call these scripts for every config of a group, on 8 GPUs at once, and write
into the stored result directories.

`ae/reproduce.sh` (through `ae/run_subset.sh`) runs the same three scripts on copies of these configs, changed only  
in their file paths, function subset and GPU or endpoint settings. Its output goes to a new `ae_runs/` directory, so the  
stored outputs are never touched.

## Repository layout


| Path                                            | What it is                                                                                         |
| ----------------------------------------------- | -------------------------------------------------------------------------------------------------- |
| `scripts/inference.py`                          | Samples candidates from a generator (local vLLM or a hosted endpoint)                              |
| `scripts/evaluator.py`, `src/utils/exebench.py` | Compiles each candidate, runs the I/O tests, computes edit and byte distances                      |
| `scripts/eval_rerank.py`                        | Reranking: Byte Dist, Log Prob and the Decaf ReRanker                                              |
| `scripts/juliet/`                               | The Juliet + CodeQL pipeline                                                                       |
| `configs/test_experiments/`                     | The config of every paper run (inference, eval, rerank)                                            |
| `scripts/merged_test_set_experiments/`          | The drivers that ran them                                                                          |
| `scripts/make_tables.py`                        | Recomputes every cell of Tables III to VIII from the stored outputs and compares it with the paper |
| `ae/reproduce.sh`                               | One command per result                                                                             |
| `ae/download_data.sh`                           | Downloads, checks and unpacks the data                                                             |
| `ae/spend.py`                                   | Estimated spend on the hosted endpoints, shared by the live mode and the runs                      |
| `ae/paper_cells.csv`                            | Each paper cell with its value and source file                                                     |
| `ae/run_subset.sh`                              | Regenerates, evaluates and reranks a subset of any paper configuration, next to the stored run     |
| `ae/run_juliet.sh`                              | Rebuilds Table V                                                                                   |
| `ae/subsets/`                                   | The seed-0 function list of stripped Real-O2 used for `--subset`                                   |
| `ae/draw_subset.py`                             | Draws the functions for `--subset N --seed S`                                                      |
| `ae/explorer/`                                  | Results browser and live demo                                                                      |
| `ae/docker/`                                    | Docker images: download (`pull_docker.sh`), build, installation check                              |
| `ae/endpoints.env.example`                      | Format of the endpoint file from HotCRP                                                            |
| `ae/CAMERA_READY_FIXES.md`                      | Corrections for the camera-ready version                                                           |


