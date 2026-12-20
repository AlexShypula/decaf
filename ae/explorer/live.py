"""Live Decaf demo: stream N candidates from an OpenAI-compatible server (hosted endpoints or local vLLM),
evaluate each with the paper's evaluator as soon as it finishes, then rerank by byte distance (eval_rerank asm_dist)
and by log-probability. Evaluation and reranking run locally on CPU.

Run inside the container from the repo root, with PYTHONPATH=<root>:<root>/src/idioms:
    python ae/explorer/live.py                 # hosted Decaf-1.3B / Decaf-22B from ae/endpoints.env, http://127.0.0.1:8776/
    python ae/explorer/live.py --local         # local vLLM (live_ctl.sh start-vllm): 1.3B :8801, 6.7B :8802, 22B :8803
    REMOTE_ENDPOINT_API_KEY=... python ae/explorer/live.py --backend-url https://.../openai/v1   # one endpoint, as before
Pages: / and /lab (Live lab: endpoint timers, keep-warm, cost estimate), /live.html (the first live page).
See ae/explorer/README.md.
"""
import argparse
import atexit
import json
import math
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import logging

import openai
import yaml
from openai import OpenAI
from transformers import AutoTokenizer


class _NoLongSequenceWarning(logging.Filter):
    # Prompts.build encodes the whole prompt and then truncates it to max_model_len // 2 tokens (as the paper runs did),
    # so transformers' "Token indices sequence length is longer than the specified maximum" warning does not apply.
    def filter(self, record):
        return not record.getMessage().startswith("Token indices sequence length is longer")


logging.getLogger("transformers.tokenization_utils_base").addFilter(_NoLongSequenceWarning())

from scripts.inference import prepare_batch_inputs
from scripts.evaluator import EvalConfig, process_row
from scripts.eval_rerank import (SearchConfig, check_best_of_n_results, process_row_asm_dist_verification,
                                 process_row_logprob_lp_rerank, logprob_lp_rerank)
from src.models.vllm_sampler import BUFFER_TOKENS, clean_vllm_output_text
from src.utils.prompt import decomp_header_source_prompt
from ae import spend

REPO = Path(__file__).resolve().parents[2]
DATA = os.environ.get("DECAF_DATA_ROOT", "/workspaces/decompile_search/data")
TEST_SET = "exebench_mining/merged_test_sets/merged_test_{}_with_stripped_and_hexrays_1000.jsonl"


def set_data_root(root):
    for split in ("synth", "real"):
        TEST_SETS[split] = os.path.join(root, TEST_SET.format(split))


TEST_SETS = {}  # split -> test-set jsonl
set_data_root(DATA)

# Hugging Face copies of the paper checkpoints; the tokenizer is loaded from the same id.
HF_ID = {"1.3b": "Decaf-Decompile/decaf-gen-1.3b", "6.7b": "Decaf-Decompile/decaf-gen-6.7b", "22b": "Decaf-Decompile/decaf-gen-22b"}
LABEL = {"1.3b": "Decaf-1.3B", "6.7b": "Decaf-6.7B", "22b": "Decaf-22B"}
# the paper run of each model: its configs (prompt, sampling) and its stored results (Reader index)
PAPER_GROUP = {"1.3b": "ours_base_1.3b", "6.7b": "ours_base_6.7b", "22b": "ours_base_merged_v2"}
# hosted endpoints, as in ae/endpoints.env (read by ae/reproduce.sh too)
ENDPOINT_VAR = {"1.3b": "DECAF_ENDPOINT_1_3B", "22b": "DECAF_ENDPOINT_22B"}
# Local mode: `vllm serve <hf id> --served-model-name decaf-<size>` on these ports (ae/explorer/live_ctl.sh start-vllm).
LOCAL_MODELS = {
    "1.3b": dict(name="decaf-1.3b", url="http://127.0.0.1:8801/v1", path=HF_ID["1.3b"], key="EMPTY"),
    "6.7b": dict(name="decaf-6.7b", url="http://127.0.0.1:8802/v1", path=HF_ID["6.7b"], key="EMPTY"),
    "22b": dict(name="decaf-22b", url="http://127.0.0.1:8803/v1", path=HF_ID["22b"], key="EMPTY"),
}
LOCAL_DEFAULT = ("1.3b", "6.7b")  # what `live_ctl.sh start-vllm` starts with no model argument


def start_cmd(model):
    return f"bash ae/explorer/live_ctl.sh start-vllm {model}"
MODELS = {}       # size -> dict(name, url, path, key[, health]) of the models this server offers
TRACKERS = {}     # size -> EndpointTracker (hosted endpoints only)
REMOTE = False    # True when the models are hosted endpoints (billed while a worker is up)
BROWSE_URL = "http://127.0.0.1:8775/"
BROWSE_CMD = "python ae/explorer/browse_server.py"   # shown when the results browser does not answer
WORKERS = 16
STATIC = Path(__file__).parent / "static"


def env_float(name, default):
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        raise SystemExit(f"{name} must be a number")


# Hosted-endpoint economics (estimates, shown in the page). Idle timeout = the endpoints' Runpod setting (60 s).
IDLE_TIMEOUT_S = env_float("DECAF_IDLE_TIMEOUT_S", 60)
KEEPWARM_PING_S = env_float("DECAF_KEEPWARM_PING_S", 30)        # session pings; must stay below the idle timeout
SESSION_S = env_float("DECAF_SESSION_MINUTES", 60) * 60         # a live session keeps the worker warm this long
EXTEND_S = 30 * 60
HIDDEN_TEARDOWN_S = 300                                         # the page tears down after this long hidden
PRICE_PER_HOUR = {"1.3b": spend.price_per_hour("1.3b"), "22b": spend.price_per_hour("22b")}
COLD_HINT = {"1.3b": "usually 1–3 min", "22b": "usually 3–5 min"}


def read_endpoints_file(path):
    # ae/spend.py: the rules of ae/reproduce.sh (KEY=VALUE, nothing executed, environment wins)
    return spend.read_endpoints_file(path)


HTTP_HINT = {401: "the API key is invalid: check REMOTE_ENDPOINT_API_KEY in endpoints.env",
             403: "the API key lacks permission for this endpoint",
             404: "endpoint or model not found: check the endpoint URL in endpoints.env",
             429: "the endpoint is busy or rate-limited: try again in a minute"}


def http_hint(status):
    return HTTP_HINT.get(status) or ("server error on the endpoint: try again in a minute" if status and status >= 500 else "")


def _no_key(text):
    # never echo a key, even if a server reflects it
    for m in MODELS.values():
        if m.get("key") and len(m["key"]) > 6:
            text = text.replace(m["key"], "***")
    return text


def explain_error(e, model):
    """One plain line for a failed request: what failed, the HTTP status and the server's own message, and a hint."""
    lab, m = LABEL.get(model, model), MODELS.get(model, {})
    if not REMOTE and isinstance(e, openai.APIConnectionError) and not isinstance(e, openai.APITimeoutError):
        return f"{lab}: local server not running ({m.get('url', '')}). Start it: {start_cmd(model)}"
    if isinstance(e, openai.APITimeoutError):
        return f"{lab}: no answer before the timeout. The worker may still be starting or busy: try again in a minute."
    if isinstance(e, openai.APIConnectionError):
        return f"{lab}: cannot reach {m.get('url', 'the endpoint')} ({type(e.__cause__ or e).__name__}). Check the network and the endpoint URL."
    if isinstance(e, openai.APIStatusError):
        body = e.body if e.body is not None else (e.response.text if e.response is not None else "")
        if isinstance(body, dict):
            body = body.get("error") or body.get("message") or body.get("detail") or body
            body = body.get("message", body) if isinstance(body, dict) else body
        detail = " ".join(str(body or e.message or "").split())[:300]
        hint = http_hint(e.status_code)
        return _no_key(f"{lab}: HTTP {e.status_code}" + (f" ({detail})" if detail else "") + (f". {hint[0].upper()}{hint[1:]}." if hint else ""))
    return _no_key(f"{lab}: {type(e).__name__}: {e}")


@lru_cache(maxsize=None)
def paper_inference_config(model, split, setting, opt):
    # configs/test_experiments/<paper run>/inference/<setting>/test_<split>_<opt>_32.yaml: prompt and sampling settings
    p = REPO / "configs/test_experiments" / PAPER_GROUP[model] / "inference" / setting / f"test_{split}_{opt}_32.yaml"
    cfg = yaml.safe_load(open(p))
    # live.py builds the add_header_to_prompt prompt (decomp_header_source_prompt), as all Decaf paper runs did
    assert cfg.get("add_header_to_prompt") and not cfg.get("do_idioms_prompt") and not cfg.get("do_stripped_edit_prompt"), p
    assert cfg["input_column"] == input_column(setting, opt), p
    return cfg


def input_column(setting, opt):
    return f"strip_decompile_-{opt}" if setting == "stripped" else f"decompile_-{opt}.source"


def eval_config(split, setting, opt):
    # as in the stored evaluated_results_n=32/evaluation_config.yaml of the 1.3b/6.7b runs (the 22B eval configs have the
    # same evaluator settings)
    stripped = setting == "stripped"
    return EvalConfig(input_jsonl="", output_dir="", generations_column="generations",
                      data_type="synthetic" if split == "synth" else "real",
                      compiler_flags=f"-{opt} -fno-inline -fkeep-static-functions -fno-builtin -lm -pipe",
                      add_psyche_c_deps=True, extract_deps_strategy="deps_first", use_exebench_deps=False,
                      eval_stripped_bytes=stripped, exec_use_ref_func_name=stripped)


def rerank_config(split, setting, n):
    # as in configs/test_experiments/ours_base_*/rerank/*/rerank_*_{byte_dist,log_prob}.yaml; top_k=n keeps the full order
    stripped = setting == "stripped"
    return SearchConfig(results_file="", verifier_model_path="", output_dir="live", split="synthetic" if split == "synth" else "real",
                        verification_strategy="asm_dist", max_samples=n, top_k=n,
                        dist_field="reloc_norm_stripped_dist" if stripped else "reloc_norm_dist")


def eval_candidate(row, text, split, setting, opt, full=True):
    # runs in a worker process; the same per-generation path as scripts/evaluator.py.
    # full=False is the compile step: the evaluator with skip_execution, i.e. the one object compile of the candidate and
    # its byte distance, without the I/O tests (which compile the candidate once more inside each test case's harness).
    # A candidate that fails it gets the I/O fields the full evaluator reports for a compile failure (no test passes,
    # nothing ran), so the 10 to 30 harness compiles are skipped; one that compiles is evaluated again with full=True.
    t = time.time()
    cfg = eval_config(split, setting, opt)
    if not full:
        cfg.skip_execution = True
    r = process_row({**row, "generations": [text]}, cfg).get(0)
    if r is not None and not full:
        r.update(io_correct=False, io_percentage=0.0, run_failed=False)
    return r, time.time() - t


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
                    ents.append(dict(id=len(ents), row_index=r.get("row_index"), fname=r["fname"], path=r.get("path"),
                                     n_lines=r["func_def"].count("\n") + 1,
                                     n_tests=(r.get("reference_output") or {}).get("total_test_cases"), has=has))
            self.offsets[split], self.entries[split] = offs, ents

    def row(self, split, fn_id):
        with open(TEST_SETS[split], "rb") as f:
            f.seek(self.offsets[split][fn_id])
            return json.loads(f.readline())


class Prompts:
    def __init__(self, catalog, models):
        self.catalog = catalog
        self.tok = {m: AutoTokenizer.from_pretrained(HF_ID[m] if m in HF_ID else MODELS[m]["path"]) for m in models}
        self.max_tokens_cache, self.lock = {}, threading.Lock()

    def build(self, model, row, setting, opt, split="synth"):
        cfg = paper_inference_config(model, split, setting, opt)
        b = prepare_batch_inputs([row], input_column(setting, opt), opt)
        if not b:
            return None
        prompt = decomp_header_source_prompt(b[0]["header"], b[0]["input_data"])
        # VLLMSampler._truncate_prompt as of the paper runs (commit a96759ec): encode() adds BOS and decode() keeps it, so
        # the prompt string starts with the BOS text, as in the stored results.jsonl; max_prompt_tokens = max_model_len // 2
        tok = self.tok[model]
        return tok.decode(tok.encode(prompt)[:cfg["max_model_len"] // 2])

    def max_tokens(self, model, split, setting, opt):
        # VLLMSampler.sample_batch: max_tokens = cfg max_tokens - longest prompt in the batch - 32, and the batch was the
        # whole split. Computed with each model's own tokenizer and config.
        key = (model, split, setting, opt)
        with self.lock:
            if key not in self.max_tokens_cache:
                cfg = paper_inference_config(model, split, setting, opt)
                lens = []
                for i in range(len(self.catalog.entries[split])):
                    p = self.build(model, self.catalog.row(split, i), setting, opt, split)
                    if p is not None:
                        lens.append(len(self.tok[model].encode(p)))
                self.max_tokens_cache[key] = int(cfg["max_tokens"] - max(lens) - BUFFER_TOKENS)
            return self.max_tokens_cache[key]


class EndpointTracker:
    """What this server knows about one hosted endpoint: its Runpod /health (polled on demand, cached a few seconds,
    the key stays here), the requests this server sent, and an estimate of the worker time they keep billed.

    Billing model of the estimate: a worker is up from the first request after it went idle (cold start included) until
    IDLE_TIMEOUT_S after the last request ended. Overlapping windows are merged. Only this server's own requests count."""

    def __init__(self, model, url, key):
        self.model, self.key = model, key
        base = url.rstrip("/")
        base = base[: -len("/openai/v1")] if base.endswith("/openai/v1") else base
        self.health_url = base + "/health"
        self.endpoint_id = base.rsplit("/", 1)[-1]
        self.lock = threading.RLock()  # snapshot() holds it while calling warm_seconds()
        self.inflight, self.kinds = 0, {}
        self.starting_since = None  # a request waits for a cold worker since this time
        self.last_cold_start_s = None
        self.billed_from, self.billed_until, self.closed_s = None, 0.0, 0.0
        self.session_until = None   # live session: the page keeps the worker warm until then
        self.last_request_start = self.last_request_end = None
        self.health, self.health_t, self.health_err = None, 0.0, None
        self.last_error = None      # (time, plain message) of this server's last failed request

    # ---- Runpod /health ----
    def get_health(self, max_age=4.0):
        if time.time() - self.health_t < max_age:
            return self.health, self.health_err
        req = urllib.request.Request(self.health_url, headers={"Authorization": f"Bearer {self.key}"})
        try:
            with urllib.request.urlopen(req, timeout=6) as r:
                h, err = json.loads(r.read()), None
        except urllib.error.HTTPError as e:  # status, the server's message and a hint; never the headers
            try:
                body = " ".join(e.read(300).decode("utf-8", "replace").split())
            except Exception:
                body = ""
            hint = http_hint(e.code)
            h, err = None, _no_key(f"HTTP {e.code}" + (f" ({body})" if body else "") + (f": {hint}" if hint else ""))
        except Exception as e:
            reason = getattr(e, "reason", "") or ("timed out" if isinstance(e, TimeoutError) else "")
            h, err = None, f"cannot reach Runpod: {type(e).__name__}" + (f" ({reason})" if reason else "")
        with self.lock:
            self.health, self.health_err, self.health_t = h, err, time.time()
        return h, err

    def _worker_up(self):
        w = (self.health or {}).get("workers") or {}
        return (w.get("idle", 0) or 0) + (w.get("running", 0) or 0) + (w.get("ready", 0) or 0) > 0

    # ---- requests sent by this server ----
    def begin(self, kind):
        now = time.time()
        with self.lock:
            if self.inflight == 0 and (self.billed_from is None or now > self.billed_until):
                self._close()
                self.billed_from = now
                if not self._worker_up() and self.starting_since is None:
                    self.starting_since = now
            self.inflight += 1
            self.kinds[kind] = self.kinds.get(kind, 0) + 1
            self.last_request_start = now

    def first_response(self):
        with self.lock:
            self.last_error = None
            if self.starting_since is not None:
                self.last_cold_start_s = time.time() - self.starting_since
                self.starting_since = None

    def end(self, kind, ok=True):
        now = time.time()
        with self.lock:
            self.inflight -= 1
            self.kinds[kind] -= 1
            self.billed_until = max(self.billed_until, now + IDLE_TIMEOUT_S)
            self.last_request_end = now
            if self.starting_since is not None:  # failed before any response
                self.starting_since = None if self.inflight == 0 else self.starting_since

    def _close(self):
        # a billed stretch ended (the worker idled out): add it to the shared ledger (ae/spend.py)
        if self.billed_from is not None:
            sec = max(0.0, self.billed_until - self.billed_from)
            self.closed_s += sec
            self.billed_from = None
            try:
                spend.add("lab", self.model, sec)
            except OSError as e:
                print(f"spend ledger: {e}", flush=True)

    def flush(self, final=False):
        """Ledger the current stretch once the worker has idled out; at exit, the whole planned stretch."""
        with self.lock:
            if self.billed_from is not None and self.inflight == 0 and (final or time.time() > self.billed_until):
                self._close()

    def pending_usd(self, now=None):
        # the open (not yet ledgered) stretch, up to now
        now = now or time.time()
        with self.lock:
            if self.billed_from is None:
                return 0.0
            until = now if self.inflight else min(now, self.billed_until)
            return max(0.0, until - self.billed_from) * PRICE_PER_HOUR.get(self.model, 0) / 3600

    def warm_seconds(self, now=None):
        now = now or time.time()
        with self.lock:
            cur = 0.0
            if self.billed_from is not None:
                until = now if self.inflight else min(now, self.billed_until)
                cur = max(0.0, until - self.billed_from)
            return self.closed_s + cur

    def spend(self, now=None):
        return self.warm_seconds(now) * PRICE_PER_HOUR.get(self.model, 0) / 3600

    def snapshot(self):
        h, err = self.get_health()
        now = time.time()
        with self.lock:
            bu = max(self.billed_until, now + IDLE_TIMEOUT_S) if self.inflight else self.billed_until
            su = self.session_until if self.session_until and self.session_until > now else None
            return dict(endpoint_id=self.endpoint_id, health=h, health_error=err, inflight=self.inflight, session_until=su,
                        inflight_kinds={k: v for k, v in self.kinds.items() if v},
                        starting_since=self.starting_since, last_cold_start_s=self.last_cold_start_s,
                        billed_until=bu if self.billed_from is not None else None,
                        last_request_end=self.last_request_end, last_request_start=self.last_request_start,
                        warm_seconds=round(self.warm_seconds(now), 1), spend_usd=round(self.spend(now), 4),
                        price_per_hour=PRICE_PER_HOUR.get(self.model), cold_hint=COLD_HINT.get(self.model, ""),
                        last_error=self.last_error)


def session_spend():
    return sum(t.spend() for t in TRACKERS.values())


def budget_left():
    # shared budget: DECAF_BUDGET_USD minus the ledger (lab sessions and CLI runs) minus open stretches not yet ledgered
    return spend.left(sum(t.pending_usd() for t in TRACKERS.values()))


def flusher():
    while True:
        time.sleep(10)
        for t in TRACKERS.values():
            t.flush()


def tiny_request(model, kind):
    """A 1-token completion: starts a cold worker (Start) or resets its idle timer (keep-warm ping)."""
    t, m = TRACKERS[model], MODELS[model]  # t.begin(kind) was called by the request handler
    ok = False
    try:
        client = OpenAI(base_url=m["url"], api_key=m["key"], timeout=1200, max_retries=0)
        client.completions.create(model=m["name"], prompt="int", max_tokens=1, temperature=0)
        t.first_response()
        ok = True
    except Exception as e:
        msg = explain_error(e, model)
        t.last_error = (time.time(), msg)
        print(f"{kind}: {msg}", flush=True)
    finally:
        t.end(kind, ok)


class StoredRuns:
    """Stored paper candidates and picks for a function, from the Reader index (ae_explorer_cache/index.json, built by
    index_results.py). Only the per-method outcome flags in the index are used; no result file is read."""

    def __init__(self, path):
        self.path, self.idx, self.by_row, self.lock = path, None, {}, threading.Lock()

    def _load(self):
        with self.lock:
            if self.idx is None:
                self.idx = json.load(open(self.path)) if self.path and os.path.isfile(self.path) else {"views": []}
        return self.idx

    def lookup(self, model, split, setting, opt, row_index):
        idx = self._load()
        want = (LABEL.get(model), setting.capitalize(), f"{split.capitalize()}-{opt}")
        v = next((v for v in idx["views"] if (v["model"], v["setting"], v["split"]) == want and v["pool"] == "N=32"), None)
        if v is None:
            return None
        with self.lock:
            if v["id"] not in self.by_row:
                self.by_row[v["id"]] = {f["row_index"]: i for i, f in enumerate(v["funcs"])}
        fid = self.by_row[v["id"]].get(row_index)
        if fid is None:
            return None
        f = v["funcs"][fid]
        b = 3 if v["bm_field"] == "reloc_exact_match" else 2
        clean = lambda x: None if isinstance(x, float) and not math.isfinite(x) else x
        methods = [dict(id="n1", label="N=1", key="0", io=f["n1"][0], comp=f["n1"][1], bm=f["n1"][b], cd=clean(f["n1"][4])),
                   dict(id="oracle", label=f"Oracle@{f['n']}", key=None, io=f["orc"][0], comp=f["orc"][1], bm=f["orc"][b],
                        cd=clean(f["orc"][4]))]
        for m in v["methods"]:
            if m["kind"] != "rerank" or "[" in m["label"]:
                continue
            p = (f.get("picks") or {}).get(m["id"])
            pk = p and p.get("pick")
            if pk:
                methods.append(dict(id=m["id"], label=m["label"], key=pk[0], io=pk[1], comp=pk[2], bm=pk[b + 1], cd=clean(pk[5])))
        # the stored 22B stripped Synth evaluations skipped the I/O tests (skip_execution in their eval configs)
        ecfg = REPO / "configs/test_experiments" / PAPER_GROUP[model] / "eval" / setting / f"eval_test_{split}_{opt}_32.yaml"
        io_not_run = bool(ecfg.is_file() and (yaml.safe_load(open(ecfg)) or {}).get("skip_execution"))
        return dict(view=v["id"], fid=fid, model=v["model"], setting=v["setting"], split=v["split"], pool=v["pool"], io_not_run=io_not_run,
                    n=f["n"], n_pass=f["cnt"][0], n_comp=f["cnt"][1], n_bm=f["cnt"][b], methods=methods,
                    eval_file=v["eval_file"])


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
    prompt = prompts.build(model, row, setting, opt, split)
    if prompt is None:
        run.emit("error", message=f"no {setting} {opt} Ghidra output for this function")
        return run.finish()
    cfg = paper_inference_config(model, split, setting, opt)
    temperature, top_p = cfg["temperature"], cfg["top_p"]
    max_tokens = prompts.max_tokens(model, split, setting, opt)
    n_tests = (row.get("reference_output") or {}).get("total_test_cases")
    run.emit("prompt", text=prompt, max_tokens=max_tokens, temperature=temperature, top_p=top_p, n=n,
             model=MODELS[model]["path"], n_tests=n_tests,
             config=str(Path("configs/test_experiments") / PAPER_GROUP[model] / "inference" / setting / f"test_{split}_{opt}_32.yaml"))

    results, timings, lock = {}, {"prompt_s": time.time() - t0}, threading.Lock()
    all_done = threading.Event()
    ref_sent, evaluated = [], set()

    def on_compile(i, text, fut):
        # step 1: one compile of the candidate; the I/O tests (step 2) run only if it compiles
        try:
            r, dt = fut.result()
        except Exception as e:
            r, dt = None, 0.0
            print(f"compile {i}: {type(e).__name__}: {e}", flush=True)
        ok = r is not None and not r["compilation_failed"]
        with lock:
            if r is None:
                run.emit("compile", i=i, ok=False, stderr_tail="evaluator raised an exception (see live_app.log)")
            else:
                err = r.get("compilation_errors") or ""
                run.emit("compile", i=i, ok=ok, stderr_tail=str(err)[-800:], compile_s=round(dt, 2))
        if ok:
            pool.io.submit(eval_candidate, row, text, split, setting, opt, True).add_done_callback(
                lambda f, i=i, t1=dt: on_eval(i, f, t1))
        else:
            on_eval(i, None, dt, compiled=r)

    def on_eval(i, fut, t1=0.0, compiled=None):
        # step 2 (fut): the full paper evaluation; or, for a candidate that failed step 1, its step-1 result (compiled)
        if fut is None:
            r, dt = compiled, t1
        else:
            try:
                r, dt = fut.result()  # dt: the I/O step alone (the test-case compiles and runs)
            except Exception as e:
                r, dt = None, 0.0
                print(f"eval {i}: {type(e).__name__}: {e}", flush=True)
        with lock:
            if r is None:
                if fut is not None:
                    run.emit("io", i=i, **{"pass": False}, passed=None, total=n_tests or 0, run_failed=True, io_percentage=0.0)
            else:
                total = n_tests or 0
                run.emit("io", i=i, **{"pass": bool(r["io_correct"])}, passed=round(r["io_percentage"] * total / 100) if total else None,
                         total=total, run_failed=bool(r["run_failed"]), io_percentage=r["io_percentage"],
                         io_s=round(dt, 2) if fut is not None else None)
                dist_field = rerank_config(split, setting, n).dist_field
                exact = r.get("reloc_exact_match_stripped" if stripped else "reloc_exact_match", False)
                gen_asm = r.get("stripped_decompiled_object_disassembly" if stripped else "decompiled_object_disassembly")
                if not ref_sent:
                    ref_sent.append(1)
                    run.emit("ref_asm", text=r.get("stripped_ref_disassembly" if stripped else "reference_func_asm") or "")
                run.emit("bytedist", i=i, score=finite(r[dist_field]), exact=bool(exact), gen_asm=gen_asm or "",
                         c_dist=finite(r.get("c_dist")), eval_s=round(dt + (t1 if fut is not None else 0.0), 2))
                results[i] = r
            evaluated.add(i)
            if len(evaluated) == n:
                timings["eval_end_s"] = time.time() - t0
                all_done.set()

    tracker = TRACKERS.get(model)
    if tracker:
        tracker.begin("run")
        run.emit("endpoint", cold=tracker.starting_since is not None)
    texts, pending, ntok, t_first = [""] * n, [""] * n, [0] * n, [None] * n
    lp_sum, lp_len, have_lp = [0.0] * n, [0] * n, [True] * n
    try:
        # timeout covers a hosted endpoint's cold start (several minutes when it has scaled to zero)
        client = OpenAI(base_url=MODELS[model]["url"], api_key=MODELS[model]["key"], timeout=1200, max_retries=0)
        # no stop sequences: the paper runs never passed them to vllm
        stream = client.completions.create(model=MODELS[model]["name"], prompt=prompt, n=n, temperature=temperature, top_p=top_p,
                                           max_tokens=max_tokens, logprobs=1, stream=True)
        last_flush = time.time()
        for chunk in stream:
            now = time.time()
            if tracker and "ttft_s" not in timings:
                tracker.first_response()
            for c in chunk.choices:
                i = c.index
                if t_first[i] is None:
                    t_first[i] = now - t0
                    timings.setdefault("ttft_s", now - t0)
                texts[i] += c.text
                pending[i] += c.text
                lps = c.logprobs.token_logprobs if c.logprobs and c.logprobs.token_logprobs is not None else None
                if lps is None:
                    have_lp[i] = False if c.text else have_lp[i]
                    ntok[i] += 1
                else:
                    lp_sum[i] += sum(x for x in lps if x is not None)
                    lp_len[i] += len(lps)
                    ntok[i] += len(lps)
                if c.finish_reason:
                    if pending[i]:
                        run.emit("token", i=i, delta=pending[i], n_tokens=ntok[i])
                        pending[i] = ""
                    gen_s = now - t0 - t_first[i]
                    text = clean_vllm_output_text(texts[i])
                    lp = dict(cumulative_logprob=lp_sum[i], token_length=lp_len[i]) if have_lp[i] and lp_len[i] else None
                    run.emit("done_gen", i=i, text=text, n_tokens=ntok[i], finish_reason=c.finish_reason,
                             gen_s=round(gen_s, 2), tok_per_s=round(ntok[i] / gen_s, 1) if gen_s > 0 else None,
                             logprob=lp, logprob_lp=logprob_lp_rerank(lp_sum[i], lp_len[i]) if lp else None)
                    pool.compile.submit(eval_candidate, row, text, split, setting, opt, False).add_done_callback(
                        lambda f, i=i, text=text: on_compile(i, text, f))
            if now - last_flush > 0.05:
                for i in range(n):
                    if pending[i]:
                        run.emit("token", i=i, delta=pending[i], n_tokens=ntok[i])
                        pending[i] = ""
                last_flush = now
    except Exception as e:
        if tracker:
            tracker.last_error = (time.time(), explain_error(e, model))
        raise
    finally:
        if tracker:
            tracker.end("run")
    timings["gen_end_s"] = time.time() - t0
    all_done.wait()

    t_r = time.time()
    cfg_rr = rerank_config(split, setting, n)
    order, _ = process_row_asm_dist_verification({"results": dict(sorted(results.items()))}, None, cfg_rr)
    order += [i for i in range(n) if i not in order]
    # Log Prob: process_row_logprob_lp_rerank of eval_rerank.py (length-penalised cumulative log-prob, alpha 0.6)
    lp_order = None
    if all(have_lp) and all(lp_len):
        lps = [dict(cumulative_logprob=lp_sum[i], token_length=lp_len[i]) for i in range(n)]
        keys, _ = process_row_logprob_lp_rerank({"logprobs": lps, "results": {str(i): None for i in range(n)}}, None, cfg_rr)
        lp_order = [int(k) for k in keys]
    timings["rerank_s"] = time.time() - t_r
    pick = order[0]
    run.emit("rerank", order=order, pick=pick, scores={i: finite(results[i][cfg_rr.dist_field]) for i in results},
             lp_order=lp_order, lp_pick=lp_order[0] if lp_order else None)
    if pick in results:
        pick_io, _, _, _, _, rel, rel_s = check_best_of_n_results(results, [pick])
    else:
        pick_io, rel, rel_s = False, False, False
    any_io = check_best_of_n_results(results, list(results))[0] if results else False
    timings["total_s"] = time.time() - t0
    run.emit("summary", any_io=bool(any_io), pick_io=bool(pick_io), pick_bytematch=bool(rel_s if stripped else rel),
             n_compiled=sum(not r["compilation_failed"] for r in results.values()),
             n_io=sum(bool(r["io_correct"]) for r in results.values()), n=n,
             spend_usd=round(session_spend(), 4) if TRACKERS else None, left_usd=round(budget_left(), 4) if TRACKERS else None,
             timings={k: round(v, 2) for k, v in timings.items()})
    run.finish()


def check_servers():
    if REMOTE:  # not probed with a request: any completion may start a billed worker (Live lab shows /health instead)
        return {m: True for m in MODELS}
    return {m: local_up(v["url"]) for m, v in MODELS.items()}


def local_up(url):
    try:
        urllib.request.urlopen(url.replace("/v1", "/health"), timeout=2)
        return True
    except Exception:
        return False


def make_handler(catalog, prompts, pool, runs, stored):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            pass

        def send_json(self, obj, code=200):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def send_page(self, name):
            body = (STATIC / name).read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            if u.path in ("/", "/lab", "/lab.html"):
                self.send_page("lab.html")
            elif u.path == "/live.html":
                self.send_page("live.html")
            elif u.path == "/api/config":
                self.send_json(dict(models={m: dict(name=v["name"], path=v["path"], label=LABEL.get(m, m),
                                                    endpoint_id=TRACKERS[m].endpoint_id if m in TRACKERS else None,
                                                    url=None if REMOTE else v["url"], start_cmd=None if REMOTE else start_cmd(m))
                                            for m, v in MODELS.items()},
                                    up=check_servers(), remote=REMOTE, browse_url=BROWSE_URL, browse_cmd=BROWSE_CMD,
                                    workers=WORKERS,
                                    idle_timeout_s=IDLE_TIMEOUT_S, price_per_hour=PRICE_PER_HOUR, budget_usd=spend.budget_usd(),
                                    keepwarm_ping_s=KEEPWARM_PING_S, session_s=SESSION_S, extend_s=EXTEND_S,
                                    hidden_teardown_s=HIDDEN_TEARDOWN_S, cold_hint=COLD_HINT,
                                    temperature=0.8, top_p=1.0, max_model_len=4096))
            elif u.path == "/api/endpoints":
                now = time.time()
                left = budget_left() if REMOTE else None
                self.send_json(dict(now=now, remote=REMOTE, idle_timeout_s=IDLE_TIMEOUT_S, up=None if REMOTE else check_servers(),
                                    models={m: t.snapshot() for m, t in TRACKERS.items()},
                                    spend_usd=round(session_spend(), 4), budget_usd=spend.budget_usd(),
                                    left_usd=None if left is None else round(left, 4), over_budget=REMOTE and left <= 0))
            elif u.path == "/api/functions":
                self.send_json(catalog.entries[q.get("split", "synth")])
            elif u.path == "/api/function":
                row = catalog.row(q["split"], int(q["fn_id"]))
                setting, opt = q.get("setting", "stripped"), q.get("opt", "O0")
                d = row.get(input_column(setting, opt).split(".")[0]) or {}
                self.send_json(dict(fname=row["fname"], path=row.get("path"), row_index=row.get("row_index"), source=row["func_def"],
                                    ghidra_source=d.get("source"), ghidra_header=d.get("header"),
                                    hexrays=row.get(f"hex-rays_{opt}"), n_tests=(row.get("reference_output") or {}).get("total_test_cases")))
            elif u.path == "/api/stored":
                try:
                    e = catalog.entries[q["split"]][int(q["fn_id"])]
                    self.send_json(stored.lookup(q["model"], q["split"], q["setting"], q["opt"], e["row_index"]) or {})
                except (KeyError, ValueError, IndexError) as e:
                    self.send_json({"error": f"{type(e).__name__}: {e}"}, 400)
            elif u.path.startswith("/api/stream/"):
                self.stream(runs.get(u.path.rsplit("/", 1)[1]))
            else:
                self.send_json({"error": "not found"}, 404)

        def budget_block(self, p):
            # over the session budget, every billed request needs an explicit confirmation from the page
            if REMOTE and budget_left() <= 0 and not p.get("confirm_over_budget"):
                self.send_json({"error": f"the estimated budget of ${spend.budget_usd():.2f} is used up "
                                         f"(estimated spend so far ${spend.budget_usd() - budget_left():.2f})", "over_budget": True}, 402)
                return True
            return False

        def do_POST(self):
            path = urlparse(self.path).path
            p = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            if path in ("/api/session", "/api/ping"):
                m = p.get("model")
                if m not in TRACKERS:
                    return self.send_json({"error": "not a hosted model"}, 400)
                t = TRACKERS[m]
                now = time.time()
                action = p.get("action", "ping") if path == "/api/session" else "ping"
                if action == "teardown":
                    # nothing can be sent to stop it (the reviewer key cannot stop workers): the session ends, the page
                    # stops its pings, and Runpod stops the worker IDLE_TIMEOUT_S after the last request
                    with t.lock:
                        t.session_until = None
                    s = t.snapshot()
                    return self.send_json(dict(ok=True, billed_until=s["billed_until"], now=now))
                if action == "extend":
                    with t.lock:
                        if not (t.session_until and t.session_until > now):
                            return self.send_json({"error": "no live session"}, 400)
                        t.session_until += EXTEND_S
                    return self.send_json(dict(ok=True, session_until=t.session_until))
                if action == "ping":
                    if not (t.session_until and t.session_until > now):
                        return self.send_json({"error": "no live session: pings only keep a session warm"}, 409)
                    if budget_left() <= 0:
                        with t.lock:
                            t.session_until = None
                        return self.send_json({"error": "estimated budget used up: session ended", "over_budget": True}, 402)
                elif action == "start":
                    if self.budget_block(p):
                        return
                    with t.lock:
                        if not (t.session_until and t.session_until > now):
                            t.session_until = now + SESSION_S
                else:
                    return self.send_json({"error": "unknown action"}, 400)
                with t.lock:
                    busy = t.inflight > 0
                    last = max(t.last_request_start or 0, t.last_request_end or 0)
                    recent = now - last < KEEPWARM_PING_S / 2
                if busy or (action == "ping" and recent):
                    return self.send_json(dict(ok=True, session_until=t.session_until,
                                               skipped="a request is already in flight" if busy else "a request was sent moments ago"))
                t.begin(action)  # before replying, so the page's next /api/endpoints already shows the request
                threading.Thread(target=tiny_request, args=(m, action), daemon=True).start()
                return self.send_json(dict(ok=True, session_until=t.session_until))
            if path != "/api/run":
                return self.send_json({"error": "not found"}, 404)
            params = dict(model=p.get("model", next(iter(MODELS))), split=p.get("split", "synth"), setting=p.get("setting", "stripped"),
                          opt=p.get("opt", "O0"), fn_id=int(p.get("fn_id", 0)), n=int(p.get("n", 8)))
            if (params["model"] not in MODELS or params["split"] not in TEST_SETS or params["n"] not in (1, 8, 16, 32)
                    or params["setting"] not in ("stripped", "unstripped") or params["opt"] not in ("O0", "O2")):
                return self.send_json({"error": "bad parameters"}, 400)
            if self.budget_block(p):
                return
            if not REMOTE and not check_servers()[params["model"]]:
                m = params["model"]
                return self.send_json({"error": f"{LABEL.get(m, m)}: local server not running. Start it: {start_cmd(m)}"}, 503)
            run_id = uuid.uuid4().hex[:12]
            runs[run_id] = run = Run(params)

            def target():
                try:
                    run_pipeline(run, catalog, prompts, pool)
                except openai.OpenAIError as e:  # endpoint / server errors: one plain line, no traceback
                    msg = explain_error(e, params["model"])
                    print(f"run: {msg}", flush=True)
                    run.emit("error", message=msg)
                    run.finish()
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


def configure_models(args):
    """Fill MODELS / TRACKERS: --backend-url (one endpoint), else the hosted endpoints in ae/endpoints.env, else
    (or with --local) local vLLM."""
    global REMOTE
    if args.local:
        return configure_local(args.local)
    env = read_endpoints_file(args.endpoints_file)
    key = env.get("REMOTE_ENDPOINT_API_KEY")
    if args.backend_url:
        hosted = {args.backend_size: (args.backend_url, args.backend_model)}
    else:
        hosted = {m: (env[v], HF_ID[m]) for m, v in ENDPOINT_VAR.items() if env.get(v) and "<" not in env[v]}
    if not hosted:
        raise SystemExit(f"no hosted endpoint found: put {' and '.join(ENDPOINT_VAR.values())} and REMOTE_ENDPOINT_API_KEY "
                         f"in data/endpoints.env (the file from HotCRP), or pass --endpoints-file; looked in {args.endpoints_file} "
                         "and the environment. For your own local vLLM servers use --local.")
    if not key or "<" in key:
        raise SystemExit("hosted endpoints need the key REMOTE_ENDPOINT_API_KEY (in ae/endpoints.env or the environment)")
    REMOTE = True
    for m, (url, name) in hosted.items():
        MODELS[m] = dict(name=name, url=url.rstrip("/"), path=HF_ID.get(m, name), key=key)
        TRACKERS[m] = EndpointTracker(m, url, key)
    return (f"hosted endpoints, serving {', '.join(LABEL.get(m, m) for m in MODELS)} (Decaf-6.7B: --local only): "
            + ", ".join(v["url"] for v in MODELS.values()) + " (key not shown)")


def configure_local(which):
    """--local: the local vLLM servers that answer now (or the sizes given, e.g. --local 1.3b,22b). Prints, per model,
    whether its server is up and the command that starts it."""
    if which == "auto":
        sizes = [m for m, v in LOCAL_MODELS.items() if local_up(v["url"])] or list(LOCAL_DEFAULT)
    else:
        sizes = [x.strip().lower() for x in which.split(",") if x.strip()]
        bad = [x for x in sizes if x not in LOCAL_MODELS]
        if bad or not sizes:
            raise SystemExit(f"--local: unknown model {', '.join(bad) or which!r}; choose from {', '.join(LOCAL_MODELS)}")
    for m in sizes:
        MODELS[m] = LOCAL_MODELS[m]
    up = check_servers()
    lines = [f"local vLLM, serving {', '.join(LABEL[m] for m in MODELS)}:"]
    for m, v in MODELS.items():
        lines.append(f"  {LABEL[m]:<11} {v['url']}  " + ("running" if up[m] else f"NOT RUNNING: start it with  {start_cmd(m)}"))
    if not any(up.values()):
        lines.append("  no local server answers yet; the page shows each model as not running until its server is up "
                     "(vLLM takes about a minute to load).")
    return "\n".join(lines)


def main():
    global BROWSE_URL, BROWSE_CMD, WORKERS
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 inside a container with a published port")
    ap.add_argument("--port", type=int, default=8776)
    ap.add_argument("--workers", type=int, default=16, help="CPU processes for compile / run / byte distance")
    ap.add_argument("--data-root", default=DATA, help="directory holding exebench_mining/merged_test_sets/ (env DECAF_DATA_ROOT)")
    ap.add_argument("--endpoints-file", default=os.environ.get("DECAF_ENDPOINTS_FILE", str(REPO / "ae" / "endpoints.env")
                    if (REPO / "ae" / "endpoints.env").exists() or not (REPO / "data" / "endpoints.env").exists()
                    else str(REPO / "data" / "endpoints.env")),
                    help="KEY=VALUE file with DECAF_ENDPOINT_1_3B, DECAF_ENDPOINT_22B, REMOTE_ENDPOINT_API_KEY (env wins)")
    ap.add_argument("--local", nargs="?", const="auto", default=None, metavar="SIZES",
                    help="use local vLLM servers (live_ctl.sh start-vllm) instead of the hosted endpoints: with no value, the ones "
                         "that answer now (1.3b :8801, 6.7b :8802, 22b :8803; 1.3b and 6.7b if none answers); or a list, e.g. --local 1.3b,22b")
    ap.add_argument("--backend-url", default=None,
                    help="one OpenAI-compatible endpoint (e.g. https://api.runpod.ai/v2/<id>/openai/v1) instead of endpoints.env; "
                         "API key from env REMOTE_ENDPOINT_API_KEY")
    ap.add_argument("--backend-model", default="Decaf-Decompile/decaf-gen-1.3b",
                    help="with --backend-url: model name the endpoint serves")
    ap.add_argument("--backend-size", default="1.3b", choices=sorted(HF_ID), help="with --backend-url: which Decaf model it serves")
    ap.add_argument("--browse-url", default="http://127.0.0.1:8775/", help="target of the 'Stored results' links")
    ap.add_argument("--index", default=None, help="Reader index for the stored paper picks (default <data-root>/ae_explorer_cache/index.json)")
    args = ap.parse_args()
    BROWSE_URL = args.browse_url
    WORKERS = args.workers
    BROWSE_CMD = ("python ae/explorer/browse_server.py" + (f" --data-root {args.data_root}" if args.data_root != DATA else "")
                  + (" --host 0.0.0.0" if args.host == "0.0.0.0" else ""))
    set_data_root(args.data_root)
    print(configure_models(args), flush=True)
    if REMOTE:
        print(f"idle timeout {IDLE_TIMEOUT_S:.0f} s, session {SESSION_S / 60:.0f} min, $/h {PRICE_PER_HOUR}; estimated budget left "
              f"${budget_left():.2f} of ${spend.budget_usd():.2f} (ledger {spend.ledger_path()})", flush=True)
        threading.Thread(target=flusher, daemon=True).start()
        atexit.register(lambda: [t.flush(final=True) for t in TRACKERS.values()])
    catalog = Catalog()
    prompts = Prompts(catalog, list(MODELS))
    stored = StoredRuns(args.index or os.path.join(args.data_root, "ae_explorer_cache", "index.json"))
    # two pools: the one-compile check of each finished candidate never waits behind the I/O tests (10 to 30 harness
    # compiles each, about 2 min) of earlier candidates
    n_compile = args.workers  # 32 compile checks: about 10 s on 16 workers, 40 s on 4
    pool = SimpleNamespace(compile=ProcessPoolExecutor(max_workers=n_compile, initializer=os.nice, initargs=(10,)),
                           io=ProcessPoolExecutor(max_workers=args.workers, initializer=os.nice, initargs=(10,)))
    # start the workers now, before the server socket exists: forked later, they would hold the port after a crash
    list(pool.compile.map(time.sleep, [0.5] * n_compile))
    list(pool.io.map(time.sleep, [0.5] * args.workers))
    # SIGTERM (live_ctl.sh stop) exits normally, so the spend of an open stretch reaches the ledger (atexit)
    import signal
    signal.signal(signal.SIGTERM, lambda *a: sys.exit(0))
    runs = {}
    # warm the batch-wide max_tokens so the first run of each setting does not wait on it
    combos = [(m, sp, s, o) for m in MODELS for sp in TEST_SETS for s in ("stripped", "unstripped") for o in ("O0", "O2")]
    threading.Thread(target=lambda: [prompts.max_tokens(*c) for c in combos], daemon=True).start()
    threading.Thread(target=stored._load, daemon=True).start()
    print(f"live lab on http://{args.host}:{args.port}/  (Ctrl+C stops it)", flush=True)
    ThreadingHTTPServer((args.host, args.port), make_handler(catalog, prompts, pool, runs, stored)).serve_forever()


if __name__ == "__main__":
    main()
