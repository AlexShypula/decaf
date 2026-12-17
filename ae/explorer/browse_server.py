"""Browse stored Decaf results: source, Ghidra/Hex-Rays, all N candidates, their scores and the rerankers' picks.

Serves ae/explorer/static/index.html and a small JSON API from the index built by index_results.py.
Rows are read from the result files by seek, one line per request. Stdlib only.

    python ae/explorer/browse_server.py --data-root <data dir>   # http://127.0.0.1:8775/
"""
import argparse
import json
import math
import os
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
# row fields sent to the UI as they are; everything else (I/O vectors, wrappers, per-token log-probs) stays on disk
ROW_FIELDS = ("row_index", "fname", "path", "func_def", "func_head_types", "real_deps", "synth_deps", "input_type",
              "input_data", "header", "prompt", "opt_level", "hex-rays_O0", "hex-rays_O2", "disassembly_-O0",
              "disassembly_-O2", "number_of_generations", "generations", "timestamp")
SHARED_CAND_FIELDS = ("reference_func", "reference_func_asm", "stripped_ref_disassembly")
SKIP_CAND_FIELDS = ("hexdump_ref_bytes", "hexdump_ref_object_bytes", "hexdump_stripped_ref_object_bytes",
                    "stripped_ref_hexdump_bytes", "hexdump_decompiled_object_bytes",
                    "hexdump_stripped_decompiled_object_bytes")


def lp_score(cumulative_logprob, token_length, alpha=0.6):
    # length-penalised log-prob, as scripts/eval_rerank.py::logprob_lp_rerank (not imported: that module loads vLLM)
    return cumulative_logprob / (((5 + token_length) ** alpha) / (6 ** alpha))


def clean(x):
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [clean(v) for v in x]
    return x


def read_line(path, off, length):
    with open(path, "rb") as f:
        f.seek(off)
        return json.loads(f.read(length))


class Index:
    def __init__(self, path, data_root, live_url):
        t = time.time()
        self.idx = json.load(open(path))
        self.data_root = data_root
        self.live_url = live_url
        self.views = {v["id"]: v for v in self.idx["views"]}
        print("loaded %s: %d views in %.1fs" % (path, len(self.views), time.time() - t), flush=True)

    def view_list(self):
        keep = ("id", "model", "setting", "split", "pool", "eval_file", "n_rows", "bm_field", "hexrays_rows", "methods")
        return clean({"built": self.idx["built"], "live_url": self.live_url, "views": [{k: v[k] for k in keep} for v in self.idx["views"]]})

    def functions(self, vid):
        v = self.views[vid]
        out = []
        for i, f in enumerate(v["funcs"]):
            picks = {m: (p["pick"][:6] if p["pick"] else None) for m, p in (f.get("picks") or {}).items()}
            out.append([i, f["row_index"], f["fname"], f["n"], f["n1"], f["orc"], f["cnt"], f["src_lines"],
                        f["hexrays"], picks])
        return clean({"view": vid, "cols": ["fid", "row_index", "fname", "n", "n1", "orc", "cnt", "src_lines",
                                            "hexrays", "picks"], "rows": out})

    def function(self, vid, fid, method=None):
        v = self.views[vid]
        f = v["funcs"][fid]
        row = read_line(os.path.join(self.data_root, v["eval_file"]), f["off"], f["len"])
        rec = {k: row.get(k) for k in ROW_FIELDS if k in row}
        for k in ("decompile_-O0", "decompile_-O2", "strip_decompile_-O0", "strip_decompile_-O2"):
            if isinstance(row.get(k), dict):
                rec[k] = row[k].get("source")
        res = row.get("results") or {}
        keys = sorted(res, key=int)
        shared = {}
        cands = []
        lps = row.get("logprobs") or []
        for k in keys:
            r = dict(res[k])
            for s in SHARED_CAND_FIELDS:
                if s in r:
                    shared.setdefault(s, r.pop(s))
            for s in SKIP_CAND_FIELDS:
                r.pop(s, None)
            r["key"] = k
            i = int(k)
            if i < len(lps) and isinstance(lps[i], dict) and "cumulative_logprob" in lps[i]:
                r["logprob_lp"] = lp_score(lps[i]["cumulative_logprob"], lps[i]["token_length"])
                r["cumulative_logprob"] = lps[i]["cumulative_logprob"]
                r["token_length"] = lps[i]["token_length"]
            cands.append(r)
        rec["shared"] = shared
        rec["candidates"] = cands
        rec["index"] = {k: f[k] for k in ("row_index", "fname", "n", "n1", "orc", "cnt", "hexrays")}
        rec["picks"] = {m: {"order": p["order"], "vscore": p["vscore"], "pick": p["pick"]}
                        for m, p in (f.get("picks") or {}).items()}
        # numeric per-candidate fields that exist only in the selected rerank file (e.g. clang_* byte distances)
        meth = next((m for m in v["methods"] if m["id"] == method and m["kind"] == "rerank"), None)
        if meth and method in (f.get("picks") or {}):
            p = f["picks"][method]
            rr = read_line(os.path.join(self.data_root, meth["file"]), p["off"], p["len"])
            have = set(cands[0]) if cands else set()
            extra = {}
            for k, r in (rr.get("results") or {}).items():
                e = {a: b for a, b in r.items() if a not in have and isinstance(b, (int, float)) and not isinstance(b, bool)}
                if e:
                    extra[k] = e
            rec["rerank_extra"] = {"method": method, "fields": extra}
        rec["fid"] = fid
        rec["view"] = vid
        return clean(rec)


def make_handler(index):
    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=os.path.join(HERE, "static"), **kw)

        def log_message(self, fmt, *args):
            if "/api/" in (args[0] if args else ""):
                super().log_message(fmt, *args)

        def send_json(self, obj, code=200):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            if not u.path.startswith("/api/"):
                if u.path == "/":
                    self.path = "/index.html"
                return super().do_GET()
            try:
                if u.path == "/api/views":
                    return self.send_json(index.view_list())
                if u.path == "/api/functions":
                    return self.send_json(index.functions(q["view"]))
                if u.path == "/api/function":
                    return self.send_json(index.function(q["view"], int(q["fid"]), q.get("method")))
                return self.send_json({"error": "unknown endpoint"}, 404)
            except (KeyError, IndexError, ValueError) as e:
                return self.send_json({"error": "%s: %s" % (type(e).__name__, e)}, 400)

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=os.environ.get("DECAF_DATA_ROOT", "/workspaces/decompile_search/data"),
                    help="directory holding exebench_mining/ (env DECAF_DATA_ROOT)")
    ap.add_argument("--index", default=None, help="default: <data-root>/ae_explorer_cache/index.json")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8775)
    ap.add_argument("--live-url", default="http://127.0.0.1:8776/", help="target of the Live generation nav link")
    args = ap.parse_args()
    index = Index(args.index or os.path.join(args.data_root, "ae_explorer_cache", "index.json"), args.data_root, args.live_url)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(index))
    print("serving on http://%s:%d/" % (args.host, args.port), flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
