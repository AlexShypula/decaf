"""Build the byte-offset index that ae/explorer/browse_server.py serves from.

A "view" is one candidate pool (a detailed_results.jsonl) for model x setting x split, plus every
reranked_results.jsonl computed from it. For each row the index keeps the line's byte offset and the
per-method outcome flags, so the server can filter and summarise without touching the big files and
read a single row by seek when asked. Starts from ae/paper_cells.csv and adds the N=32 pools and
reranking/{byte_dist,log_prob,vanilla} runs that sit next to the paper's files. CPU only, stdlib only.

    python ae/explorer/index_results.py --data-root <data dir>   # files that are not present are skipped
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import re
import sys
import time
from collections import OrderedDict
from multiprocessing import Pool

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts"))
from make_tables import BM_FIELDS, truthy  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = {"ghidra_no_header": "Ghidra", "llm4decompile": "LLM4Decompile", "idioms_gemma": "Idioms Gemma",
          "ours_base_1.3b": "Decaf-1.3B", "ours_base_6.7b": "Decaf-6.7B", "ours_base_merged_v2": "Decaf-22B"}
MODEL_ORDER = list(MODELS.values())
RERANKERS = {"byte_dist": "Byte Dist", "log_prob": "Log Prob", "vanilla": "Decaf ReRanker"}
EVAL_RE = re.compile(r"exebench_mining/(?P<exp>[^/]+)/(?P<model>[^/]+)/(?P<setting>stripped|unstripped)/"
                     r"test_(?P<ds>real|synth)_(?P<opt>O\d)(?P<pool>[^/]*)/(?P<evaldir>[^/]+)/detailed_results\.jsonl$")


def flags(r):
    # outcome of one candidate as the paper scripts read it (see scripts/make_tables.py)
    return [bool(r.get("io_correct", False)), not r.get("compilation_failed", True),
            bool(r.get(BM_FIELDS[0], False)), bool(r.get(BM_FIELDS[1], False)), r.get("c_dist", float("inf"))]


def scan_pool(path):
    rows = []
    with open(path, "rb") as f:
        off = 0
        for line in f:
            d = json.loads(line)
            res = d.get("results") or {}
            keys = sorted(res, key=int)
            fl = [flags(res[k]) for k in keys]
            n1 = fl[0] if fl else [False, False, False, False, float("inf")]
            orc = [any(x[i] for x in fl[:32]) for i in range(4)] + [min([x[4] for x in fl[:32]] or [float("inf")])]
            cnt = [sum(x[i] for x in fl) for i in range(4)]
            lp = d.get("logprobs") or []
            rows.append({"off": off, "len": len(line), "row_index": d.get("row_index"), "fname": d.get("fname"),
                         "path": d.get("path"), "n": len(keys), "n1": n1, "orc": orc, "cnt": cnt,
                         "src_lines": (d.get("func_def") or "").count("\n") + 1,
                         "hexrays": any(d.get(k) for k in ("hex-rays_O0", "hex-rays_O2")),
                         "has_lp": bool(lp) and isinstance(lp[0], dict) and "cumulative_logprob" in lp[0]})
            off += len(line)
    return rows


def scan_rerank(path):
    rows = []
    with open(path, "rb") as f:
        off = 0
        for line in f:
            d = json.loads(line)
            idx = [str(i) for i in (d.get("reranked_indices") or [])]
            rr = d.get("reranked_results") or {}
            r = rr.get(idx[0]) if idx else None
            # rerank rule of scripts/make_tables.py::scan_rerank: pick is reranked_indices[0], truthy() fields
            pick = None if r is None else [idx[0], truthy(r.get("io_correct")), not r.get("compilation_failed", True),
                                           truthy(r.get(BM_FIELDS[0])), truthy(r.get(BM_FIELDS[1])), r["c_dist"]]
            rows.append({"off": off, "len": len(line), "row_index": d.get("row_index"), "fname": d.get("fname"),
                         "order": idx, "vscore": {k: rr[k].get("verification_score") for k in idx
                                                  if rr[k].get("verification_score") is not None},
                         "pick": pick})
            off += len(line)
    return rows


def scan(job):
    os.nice(10)
    kind, path, cache_file = job
    st = os.stat(path)
    stamp = [st.st_size, int(st.st_mtime)]
    if os.path.exists(cache_file):
        c = json.load(open(cache_file))
        if c["stamp"] == stamp:
            return path, c["rows"], 0.0
    t = time.time()
    rows = scan_pool(path) if kind == "pool" else scan_rerank(path)
    json.dump({"path": path, "stamp": stamp, "rows": rows}, open(cache_file, "w"))
    return path, rows, time.time() - t


def method_label(rel):
    # .../evaluated_results_n=32/reranking_clang_O2/byte_dist/reranked_results.jsonl
    parts = rel.split("/")
    base = RERANKERS.get(parts[-2], parts[-2])
    tag = parts[-3][len("reranking"):].strip("_")
    return base if not tag else "%s [%s]" % (base, tag)


def collect(data_root, cells):
    pools = OrderedDict()   # rel eval path -> view dict
    reranks = OrderedDict()  # rel rerank path -> rel eval path

    def add_pool(rel):
        if rel in pools or not os.path.exists(os.path.join(data_root, rel)):
            return rel in pools
        m = EVAL_RE.search(rel)
        pool = m.group("pool").lstrip("_")
        pools[rel] = {"model": MODELS.get(m.group("model"), m.group("model")), "model_dir": m.group("model"),
                      "setting": m.group("setting").capitalize(),
                      "split": "%s-%s" % (m.group("ds").capitalize(), m.group("opt")),
                      "pool": "N=1 (Ghidra)" if not pool else ("N=" + pool.replace("_", " ")),
                      "eval_file": rel}
        return True

    for c in cells:
        rel = c["result_file"]
        if c["kind"] in ("eval_n1", "oracle"):
            add_pool(rel)
        elif c["kind"] == "rerank":
            ev = rel.split("/reranking")[0] + "/detailed_results.jsonl"
            if os.path.exists(os.path.join(data_root, rel)) and add_pool(ev):
                reranks[rel] = ev
    # the N=32 pool next to every paper pool, and the standard reranking runs of each pool
    for rel in list(pools):
        m = EVAL_RE.search(rel)
        sib = glob.glob(os.path.join(data_root, rel.split("/test_")[0], "test_%s_%s_32" % (m.group("ds"), m.group("opt")),
                                     "evaluated_results_n=32", "detailed_results.jsonl"))
        for s in sib:
            add_pool(os.path.relpath(s, data_root))
    for rel in list(pools):
        for r in sorted(RERANKERS):
            rr = os.path.join(os.path.dirname(rel), "reranking", r, "reranked_results.jsonl")
            if os.path.exists(os.path.join(data_root, rr)):
                reranks.setdefault(rr, rel)
    return pools, reranks


def summarize(view, bm_field):
    b = 2 + BM_FIELDS.index(bm_field)  # flags: io, comp, bm_stripped, bm, c_dist
    fs = view["funcs"]
    n = len(fs)
    out = OrderedDict()
    for mid, key in (("n1", "n1"), ("oracle", "orc")):
        xs = [f[key] for f in fs]
        out[mid] = {"Acc": 100 * sum(x[0] for x in xs) / n, "BM": 100 * sum(x[b] for x in xs) / n,
                    "Comp": 100 * sum(x[1] for x in xs) / n, "Edit": 100 * sum(x[4] for x in xs) / n, "n": n}
    for m in view["methods"]:
        if m["kind"] != "rerank":
            continue
        rows = m.pop("_rows")
        picks = [r["pick"] for r in rows if r["pick"] is not None]
        nr = len(rows)
        # pick flags: [key, io, comp, bm_stripped, bm, c_dist]
        out[m["id"]] = {"Acc": 100 * sum(p[1] for p in picks) / nr, "BM": 100 * sum(p[b + 1] for p in picks) / nr,
                        "Comp": 100 * sum(p[2] for p in picks) / nr,
                        "Edit": 100 * sum(p[5] for p in picks) / len(picks) if picks else None, "n": nr}
    for m in view["methods"]:
        m["summary"] = out.get(m["id"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=os.environ.get("DECAF_DATA_ROOT", "/workspaces/decompile_search/data"),
                    help="directory holding exebench_mining/ (env DECAF_DATA_ROOT)")
    ap.add_argument("--cells", default=os.path.join(HERE, "..", "paper_cells.csv"))
    ap.add_argument("--out", default=None, help="default: <data-root>/ae_explorer_cache/index.json")
    ap.add_argument("--jobs", type=int, default=12)
    args = ap.parse_args()
    out = args.out or os.path.join(args.data_root, "ae_explorer_cache", "index.json")
    cache_dir = os.path.join(os.path.dirname(out), "files")
    os.makedirs(cache_dir, exist_ok=True)

    cells = list(csv.DictReader(open(args.cells)))
    pools, reranks = collect(args.data_root, cells)
    jobs = [("pool", os.path.join(args.data_root, p)) for p in pools] + \
           [("rerank", os.path.join(args.data_root, r)) for r in reranks]
    jobs = [(k, p, os.path.join(cache_dir, hashlib.sha1(p.encode()).hexdigest()[:16] + ".json")) for k, p in jobs]
    print("%d pools, %d rerank files (result files not under --data-root are skipped)" % (len(pools), len(reranks)))
    if not pools:
        raise SystemExit("no result files found under %s" % args.data_root)
    t0 = time.time()
    scanned = {}
    with Pool(args.jobs) as pool:
        for i, (p, rows, dt) in enumerate(pool.imap_unordered(scan, jobs)):
            scanned[os.path.relpath(p, args.data_root)] = rows
            print("[%d/%d] %5.1fs %6d rows %s" % (i + 1, len(jobs), dt, len(rows), os.path.relpath(p, args.data_root)),
                  flush=True)

    paper = {}
    for c in cells:
        key = (c["result_file"], "oracle" if c["kind"] == "oracle" else c["kind"])
        paper.setdefault(key, {})[c["metric"]] = float(c["paper_value"])
        if c["metric"] == "BM" and c["bm_field"]:
            paper[key]["_bm_field"] = c["bm_field"]

    views = []
    for rel, v in pools.items():
        funcs = scanned[rel]
        byrow = {}
        for i, f in enumerate(funcs):
            byrow.setdefault((f["row_index"], f["fname"]), i)
        v["methods"] = [{"id": "n1", "label": "N=1", "kind": "eval", "file": rel, "paper": paper.get((rel, "eval_n1"))},
                        {"id": "oracle", "label": "Oracle@%d" % min(32, max(f["n"] for f in funcs)), "kind": "eval",
                         "file": rel, "paper": paper.get((rel, "oracle"))}]
        for rr, ev in reranks.items():
            if ev != rel:
                continue
            mid = "rr%d" % len(v["methods"])
            rows = scanned[rr]
            matched = 0
            for r in rows:
                i = byrow.get((r["row_index"], r["fname"]))
                if i is None:
                    continue
                matched += 1
                funcs[i].setdefault("picks", {})[mid] = {"off": r["off"], "len": r["len"], "order": r["order"],
                                                         "vscore": r["vscore"], "pick": r["pick"]}
            v["methods"].append({"id": mid, "label": method_label(rr), "kind": "rerank", "file": rr,
                                 "paper": paper.get((rr, "rerank")), "rows": len(rows), "matched": matched,
                                 "_rows": rows})
        bm = [m["paper"]["_bm_field"] for m in v["methods"] if m["paper"] and "_bm_field" in m["paper"]]
        # paper BM cells name their field; otherwise stripped binaries use the stripped exact match
        v["bm_field"] = bm[0] if bm else (BM_FIELDS[0] if v["setting"] == "Stripped" else BM_FIELDS[1])
        v["funcs"] = funcs
        v["n_rows"] = len(funcs)
        v["hexrays_rows"] = sum(f["hexrays"] for f in funcs)
        summarize(v, v["bm_field"])
        for m in v["methods"]:
            if m["paper"]:
                m["paper"].pop("_bm_field", None)
        views.append(v)

    order = {m: i for i, m in enumerate(MODEL_ORDER)}
    views.sort(key=lambda v: (order.get(v["model"], 99), v["setting"] != "Stripped", v["split"], v["pool"]))
    for i, v in enumerate(views):
        v["id"] = "v%d" % i
    json.dump({"built": time.strftime("%Y-%m-%d %H:%M:%S"), "data_root": args.data_root, "views": views},
              open(out, "w"))
    print("wrote %s (%.1f MB) in %.0fs" % (out, os.path.getsize(out) / 1e6, time.time() - t0))


if __name__ == "__main__":
    main()
