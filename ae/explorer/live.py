"""Live Decaf demo: stream N candidates from an OpenAI-compatible server (local vLLM or a hosted endpoint),
evaluate each with the paper's evaluator as soon as it finishes, then rerank by byte distance (eval_rerank asm_dist).
Evaluation and reranking run locally on CPU.

Run inside the container from the repo root, with PYTHONPATH=<root>:<root>/src/idioms:
    python ae/explorer/live.py --port 8776                      # local vLLM on 8801 (1.3B) and 8802 (6.7B)
    REMOTE_ENDPOINT_API_KEY=... python ae/explorer/live.py --port 8776 --backend-url https://.../openai/v1
See ae/explorer/README.md.
"""
import argparse
import json
import math
import os
import threading
import time
import uuid
from concurrent.futures import ProcessPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from openai import OpenAI
from transformers import AutoTokenizer

from scripts.inference import prepare_batch_inputs
from scripts.evaluator import EvalConfig, process_row
from scripts.eval_rerank import SearchConfig, check_best_of_n_results, process_row_asm_dist_verification
from src.models.vllm_sampler import BUFFER_TOKENS, clean_vllm_output_text
from src.utils.prompt import decomp_header_source_prompt

DATA = os.environ.get("DECAF_DATA_ROOT", "/workspaces/decompile_search/data")
TEST_SET = "exebench_mining/merged_test_sets/merged_test_{}_with_stripped_and_hexrays_1000.jsonl"


def set_data_root(root):
    for split in ("synth", "real"):
        TEST_SETS[split] = os.path.join(root, TEST_SET.format(split))


TEST_SETS = {}  # split -> test-set jsonl
set_data_root(DATA)
# Hugging Face copies of the paper checkpoints (ae/hf/stage_model.py); the tokenizer is loaded from the same id.
# Local mode: `vllm serve <hf id> --served-model-name decaf-<size>` on the ports below (ae/explorer/live_ctl.sh).
MODELS = {
    "1.3b": dict(name="decaf-1.3b", url="http://127.0.0.1:8801/v1", path="Decaf-Decompile/decaf-gen-1.3b", key="EMPTY"),
    "6.7b": dict(name="decaf-6.7b", url="http://127.0.0.1:8802/v1", path="Decaf-Decompile/decaf-gen-6.7b", key="EMPTY"),
}
REMOTE = False  # True when --backend-url is given: one model, served by a hosted endpoint
# sampling params from configs/test_experiments/ours_base_{1.3b,6.7b}/inference/*/test_*_32.yaml
TEMPERATURE, TOP_P, MAX_MODEL_LEN, MAX_TOKENS = 0.8, 1.0, 4096, 4096
BROWSE_URL = "http://127.0.0.1:8775/"
STATIC = Path(__file__).parent / "static"


def input_column(setting, opt):
    return f"strip_decompile_-{opt}" if setting == "stripped" else f"decompile_-{opt}.source"


def eval_config(split, setting, opt):
    # as in the stored evaluated_results_n=32/evaluation_config.yaml of the 1.3b/6.7b runs
    stripped = setting == "stripped"
    return EvalConfig(input_jsonl="", output_dir="", generations_column="generations",
                      data_type="synthetic" if split == "synth" else "real",
                      compiler_flags=f"-{opt} -fno-inline -fkeep-static-functions -fno-builtin -lm -pipe",
                      add_psyche_c_deps=True, extract_deps_strategy="deps_first", use_exebench_deps=False,
                      eval_stripped_bytes=stripped, exec_use_ref_func_name=stripped)


def rerank_config(split, setting, n):
    # as in configs/test_experiments/ours_base_*/rerank/*/rerank_*_byte_dist.yaml; top_k=n keeps the full order
    stripped = setting == "stripped"
    return SearchConfig(results_file="", verifier_model_path="", output_dir="live", split="synthetic" if split == "synth" else "real",
                        verification_strategy="asm_dist", max_samples=n, top_k=n,
                        dist_field="reloc_norm_stripped_dist" if stripped else "reloc_norm_dist")


def eval_candidate(row, text, split, setting, opt):
    # runs in a worker process; the same per-generation path as scripts/evaluator.py
    t = time.time()
    res = process_row({**row, "generations": [text]}, eval_config(split, setting, opt))
    return res.get(0), time.time() - t


class Catalog:
    def __init__(self):
        self.offsets, self.entries = {}, {}
        for split, path in TEST_SETS.items():
            offs, ents = [], []
            with open(path, "rb") as f:
                while True:
                    off = f.tell()
                    line = f.readline()
                    if not line:
                        break
                    r = json.loads(line)
                    has = [f"{s}-{o}" for s in ("stripped", "unstripped") for o in ("O0", "O2")
                           if (r.get(input_column(s, o).split(".")[0]) or {}).get("source")]
                    offs.append(off)
                    ents.append(dict(id=len(ents), fname=r["fname"], path=r.get("path"), n_lines=r["func_def"].count("\n") + 1,
                                     n_tests=(r.get("reference_output") or {}).get("total_test_cases"), has=has))
            self.offsets[split], self.entries[split] = offs, ents

    def row(self, split, fn_id):
        with open(TEST_SETS[split], "rb") as f:
            f.seek(self.offsets[split][fn_id])
            return json.loads(f.readline())


class Prompts:
    def __init__(self, catalog):
        self.catalog = catalog
        self.tok = {m: AutoTokenizer.from_pretrained(v["path"]) for m, v in MODELS.items()}
        self.max_tokens_cache, self.lock = {}, threading.Lock()

    def build(self, model, row, setting, opt):
        b = prepare_batch_inputs([row], input_column(setting, opt), opt)
        if not b:
            return None
        prompt = decomp_header_source_prompt(b[0]["header"], b[0]["input_data"])
        # VLLMSampler._truncate_prompt as of the 1.3b/6.7b paper runs (commit a96759ec): encode() adds BOS and
        # decode() keeps it, so the prompt string starts with the BOS text, as in the stored results.jsonl
        tok = self.tok[model]
        return tok.decode(tok.encode(prompt)[:MAX_MODEL_LEN // 2])

    def max_tokens(self, model, split, setting, opt):
        # VLLMSampler.sample_batch: max_tokens = 4096 - longest prompt in the batch - 32, and the batch was the whole split.
        # The 1.3b and 6.7b tokenizers are identical, so the value is shared between models.
        key = (split, setting, opt)
        with self.lock:
            if key not in self.max_tokens_cache:
                lens = []
                for i in range(len(self.catalog.entries[split])):
                    p = self.build(model, self.catalog.row(split, i), setting, opt)
                    if p is not None:
                        lens.append(len(self.tok[model].encode(p)))
                self.max_tokens_cache[key] = int(MAX_TOKENS - max(lens) - BUFFER_TOKENS)
            return self.max_tokens_cache[key]


class Run:
    def __init__(self, params):
        self.params, self.events, self.finished = params, [], False
        self.cond = threading.Condition()

    def emit(self, kind, **data):
        with self.cond:
            self.events.append((kind, data))
            self.cond.notify_all()

    def finish(self):
        with self.cond:
            self.finished = True
            self.cond.notify_all()


def finite(x):
    return None if x is None or (isinstance(x, float) and (math.isinf(x) or math.isnan(x))) else x


def run_pipeline(run, catalog, prompts, pool):
    p = run.params
    model, split, setting, opt, fn_id, n = p["model"], p["split"], p["setting"], p["opt"], p["fn_id"], p["n"]
    stripped = setting == "stripped"
    t0 = time.time()
    row = catalog.row(split, fn_id)
    prompt = prompts.build(model, row, setting, opt)
    if prompt is None:
        run.emit("error", message=f"no {setting} {opt} Ghidra output for this function")
        return run.finish()
    max_tokens = prompts.max_tokens(model, split, setting, opt)
    n_tests = (row.get("reference_output") or {}).get("total_test_cases")
    run.emit("prompt", text=prompt, max_tokens=max_tokens, temperature=TEMPERATURE, top_p=TOP_P, n=n,
             model=MODELS[model]["path"], n_tests=n_tests)

    results, timings, lock = {}, {"prompt_s": time.time() - t0}, threading.Lock()
    all_done = threading.Event()
    ref_sent, evaluated = [], set()

    def on_eval(i, fut):
        r, dt = fut.result()
        with lock:
            if r is None:
                run.emit("compile", i=i, ok=False, stderr_tail="evaluator raised an exception (see live_app.log)")
            else:
                ok = not r["compilation_failed"]
                err = r.get("compilation_errors") or r.get("compile_and_link_errors") or ""
                run.emit("compile", i=i, ok=ok, stderr_tail=str(err)[-800:])
                total = n_tests or 0
                run.emit("io", i=i, **{"pass": bool(r["io_correct"])}, passed=round(r["io_percentage"] * total / 100) if total else None,
                         total=total, run_failed=bool(r["run_failed"]), io_percentage=r["io_percentage"])
                dist_field = rerank_config(split, setting, n).dist_field
                exact = r.get("reloc_exact_match_stripped" if stripped else "reloc_exact_match", False)
                gen_asm = r.get("stripped_decompiled_object_disassembly" if stripped else "decompiled_object_disassembly")
                if not ref_sent:
                    ref_sent.append(1)
                    run.emit("ref_asm", text=r.get("stripped_ref_disassembly" if stripped else "reference_func_asm") or "")
                run.emit("bytedist", i=i, score=finite(r[dist_field]), exact=bool(exact), gen_asm=gen_asm or "", eval_s=round(dt, 2))
                results[i] = r
            evaluated.add(i)
            if len(evaluated) == n:
                timings["eval_end_s"] = time.time() - t0
                all_done.set()

    # timeout covers a hosted endpoint's cold start (several minutes when it has scaled to zero)
    client = OpenAI(base_url=MODELS[model]["url"], api_key=MODELS[model]["key"], timeout=1200, max_retries=0)
    # no stop sequences: the paper runs never passed them to vllm (see ae/CHANGES.md, R7)
    stream = client.completions.create(model=MODELS[model]["name"], prompt=prompt, n=n, temperature=TEMPERATURE, top_p=TOP_P,
                                       max_tokens=max_tokens, logprobs=1, stream=True)
    texts, pending, ntok, t_first = [""] * n, [""] * n, [0] * n, [None] * n
    last_flush = time.time()
    for chunk in stream:
        now = time.time()
        for c in chunk.choices:
            i = c.index
            if t_first[i] is None:
                t_first[i] = now - t0
                timings.setdefault("ttft_s", now - t0)
            texts[i] += c.text
            pending[i] += c.text
            ntok[i] += len(c.logprobs.tokens) if c.logprobs and c.logprobs.tokens else 1
            if c.finish_reason:
                if pending[i]:
                    run.emit("token", i=i, delta=pending[i], n_tokens=ntok[i])
                    pending[i] = ""
                gen_s = now - t0 - t_first[i]
                text = clean_vllm_output_text(texts[i])
                run.emit("done_gen", i=i, text=text, n_tokens=ntok[i], finish_reason=c.finish_reason,
                         gen_s=round(gen_s, 2), tok_per_s=round(ntok[i] / gen_s, 1) if gen_s > 0 else None)
                pool.submit(eval_candidate, row, text, split, setting, opt).add_done_callback(lambda f, i=i: on_eval(i, f))
        if now - last_flush > 0.05:
            for i in range(n):
                if pending[i]:
                    run.emit("token", i=i, delta=pending[i], n_tokens=ntok[i])
                    pending[i] = ""
            last_flush = now
    timings["gen_end_s"] = time.time() - t0
    all_done.wait()

    t_r = time.time()
    cfg = rerank_config(split, setting, n)
    order, _ = process_row_asm_dist_verification({"results": dict(sorted(results.items()))}, None, cfg)
    order += [i for i in range(n) if i not in order]
    timings["rerank_s"] = time.time() - t_r
    pick = order[0]
    run.emit("rerank", order=order, pick=pick, scores={i: finite(results[i][cfg.dist_field]) for i in results})
    if pick in results:
        pick_io, _, _, _, _, rel, rel_s = check_best_of_n_results(results, [pick])
    else:
        pick_io, rel, rel_s = False, False, False
    any_io = check_best_of_n_results(results, list(results))[0] if results else False
    timings["total_s"] = time.time() - t0
    run.emit("summary", any_io=bool(any_io), pick_io=bool(pick_io), pick_bytematch=bool(rel_s if stripped else rel),
             n_compiled=sum(not r["compilation_failed"] for r in results.values()),
             n_io=sum(bool(r["io_correct"]) for r in results.values()), n=n,
             timings={k: round(v, 2) for k, v in timings.items()})
    run.finish()


def check_servers():
    import urllib.request
    if REMOTE:  # not probed: any request may start a billed worker
        return {m: True for m in MODELS}
    up = {}
    for m, v in MODELS.items():
        try:
            urllib.request.urlopen(v["url"].replace("/v1", "/health"), timeout=2)
            up[m] = True
        except Exception:
            up[m] = False
    return up


def make_handler(catalog, prompts, pool, runs):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            pass

        def send_json(self, obj, code=200):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            if u.path in ("/", "/live.html"):
                body = (STATIC / "live.html").read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            elif u.path == "/api/config":
                self.send_json(dict(models={m: dict(name=v["name"], path=v["path"]) for m, v in MODELS.items()},
                                    up=check_servers(), remote=REMOTE, browse_url=BROWSE_URL,
                                    temperature=TEMPERATURE, top_p=TOP_P, max_model_len=MAX_MODEL_LEN))
            elif u.path == "/api/functions":
                self.send_json(catalog.entries[q.get("split", "synth")])
            elif u.path == "/api/function":
                row = catalog.row(q["split"], int(q["fn_id"]))
                setting, opt = q.get("setting", "stripped"), q.get("opt", "O0")
                d = row.get(input_column(setting, opt).split(".")[0]) or {}
                self.send_json(dict(fname=row["fname"], path=row.get("path"), source=row["func_def"],
                                    ghidra_source=d.get("source"), ghidra_header=d.get("header"),
                                    hexrays=row.get(f"hex-rays_{opt}"), n_tests=(row.get("reference_output") or {}).get("total_test_cases")))
            elif u.path.startswith("/api/stream/"):
                self.stream(runs.get(u.path.rsplit("/", 1)[1]))
            else:
                self.send_json({"error": "not found"}, 404)

        def do_POST(self):
            if urlparse(self.path).path != "/api/run":
                return self.send_json({"error": "not found"}, 404)
            p = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            params = dict(model=p.get("model", next(iter(MODELS))), split=p.get("split", "synth"), setting=p.get("setting", "stripped"),
                          opt=p.get("opt", "O0"), fn_id=int(p.get("fn_id", 0)), n=int(p.get("n", 8)))
            if params["model"] not in MODELS or params["split"] not in TEST_SETS or params["n"] not in (1, 8, 16, 32):
                return self.send_json({"error": "bad parameters"}, 400)
            run_id = uuid.uuid4().hex[:12]
            runs[run_id] = run = Run(params)

            def target():
                try:
                    run_pipeline(run, catalog, prompts, pool)
                except Exception as e:
                    import traceback
                    traceback.print_exc()
                    run.emit("error", message=f"{type(e).__name__}: {e}")
                    run.finish()

            threading.Thread(target=target, daemon=True).start()
            self.send_json({"run_id": run_id, **params})

        def stream(self, run):
            if run is None:
                return self.send_json({"error": "unknown run"}, 404)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            k = 0
            try:
                while True:
                    with run.cond:
                        run.cond.wait_for(lambda: len(run.events) > k or run.finished, timeout=15)
                        new, finished = run.events[k:], run.finished
                    if not new and not finished:
                        self.wfile.write(b": keepalive\n\n")
                    for kind, data in new:
                        self.wfile.write(f"event: {kind}\ndata: {json.dumps(data)}\n\n".encode())
                    k += len(new)
                    self.wfile.flush()
                    if finished and k == len(run.events):
                        self.wfile.write(b"event: end\ndata: {}\n\n")
                        self.wfile.flush()
                        break
            except (BrokenPipeError, ConnectionResetError):
                pass
            self.close_connection = True

    return Handler


def main():
    global REMOTE, BROWSE_URL
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 inside a container with a published port")
    ap.add_argument("--port", type=int, default=8776)
    ap.add_argument("--workers", type=int, default=16, help="CPU processes for compile / run / byte distance")
    ap.add_argument("--data-root", default=DATA, help="directory holding exebench_mining/merged_test_sets/ (env DECAF_DATA_ROOT)")
    ap.add_argument("--backend-url", default=None,
                    help="OpenAI-compatible endpoint (e.g. https://api.runpod.ai/v2/<id>/openai/v1) used instead of local vLLM; "
                         "API key from env REMOTE_ENDPOINT_API_KEY")
    ap.add_argument("--backend-model", default="Decaf-Decompile/decaf-gen-1.3b",
                    help="model name the endpoint serves; also the tokenizer used for prompt truncation")
    ap.add_argument("--backend-size", default="1.3b", choices=sorted(MODELS), help="which Decaf model the endpoint serves")
    ap.add_argument("--browse-url", default="http://127.0.0.1:8775/", help="target of the 'Browse stored results' link")
    args = ap.parse_args()
    BROWSE_URL = args.browse_url
    set_data_root(args.data_root)
    if args.backend_url:
        key = os.environ.get("REMOTE_ENDPOINT_API_KEY")
        if not key:
            raise SystemExit("--backend-url needs the endpoint key in the environment variable REMOTE_ENDPOINT_API_KEY")
        REMOTE = True
        MODELS.clear()
        MODELS[args.backend_size] = dict(name=args.backend_model, url=args.backend_url.rstrip("/"), path=args.backend_model, key=key)
        print(f"backend: {args.backend_url} model {args.backend_model} (key from REMOTE_ENDPOINT_API_KEY)", flush=True)
    catalog = Catalog()
    prompts = Prompts(catalog)
    pool = ProcessPoolExecutor(max_workers=args.workers, initializer=os.nice, initargs=(10,))
    runs = {}
    # warm the batch-wide max_tokens so the first run of each setting does not wait on it
    combos = [(sp, s, o) for sp in TEST_SETS for s in ("stripped", "unstripped") for o in ("O0", "O2")]
    threading.Thread(target=lambda: [prompts.max_tokens(next(iter(MODELS)), *c) for c in combos], daemon=True).start()
    print(f"live demo on http://{args.host}:{args.port}/", flush=True)
    ThreadingHTTPServer((args.host, args.port), make_handler(catalog, prompts, pool, runs)).serve_forever()


if __name__ == "__main__":
    main()
