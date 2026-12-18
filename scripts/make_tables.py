"""Recompute every cell of the submitted paper's tables from the stored per-row results.

Reads ae/paper_cells.csv (one row per NDSS table cell, in paper order) and writes, per table,
<out>/<table>.csv (recomputed vs paper) and <out>/<table>.tex (recomputed values in the paper's layout).
An optional `note` column in paper_cells.csv is printed next to cells that do not match.
CPU only, standard library only. Each result file is streamed once; scans are cached in <out>/scan_cache.json.

    python scripts/make_tables.py --data-root /workspaces/decompile_search/data --out ae/tables
"""
import argparse
import csv
import json
import os
from collections import Counter, OrderedDict
from decimal import Decimal, ROUND_HALF_UP
from multiprocessing import Pool

BM_FIELDS = ("reloc_exact_match_stripped", "reloc_exact_match")


def truthy(x):
    return x is True or x in ("True", "true")


def scan_eval(path):
    # scripts/evaluator.py::compute_best_of_n_stats: the first N candidates by int key
    n = 0
    tot = {N: Counter() for N in (1, 32)}
    with open(path) as f:
        for line in f:
            res = json.loads(line)["results"] or {}
            keys = sorted(res, key=int)
            n += 1
            for N in (1, 32):
                cands = [res[k] for k in keys[:N]]
                t = tot[N]
                t["Acc"] += any(r.get("io_correct", False) for r in cands)
                # opt-in OR rule (--acc-rule or): io_correct or byte-identical object (eval_rerank.py's field)
                t["AccOR"] += any(r.get("io_correct", False) or r.get("object_exact_match", False) for r in cands)
                t["Comp"] += any(not r.get("compilation_failed", True) for r in cands)
                for b in BM_FIELDS:
                    t[b] += any(r.get(b, False) for r in cands)
                t["Edit"] += min([r.get("c_dist", float("inf")) for r in cands] or [float("inf")])
    return {str(N): {k: 100 * x / n for k, x in tot[N].items()} for N in (1, 32)}


def scan_rerank(path):
    # paper-era eval_rerank.py rule: the pick is reranked_indices[0]; Acc is io_correct only
    n = picked = 0
    t = Counter()
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            n += 1
            idx = row.get("reranked_indices") or []
            r = (row.get("reranked_results") or {}).get(str(idx[0])) if idx else None
            if r is None:
                continue
            picked += 1
            t["Acc"] += truthy(r.get("io_correct"))
            t["AccOR"] += truthy(r.get("io_correct")) or truthy(r.get("object_exact_match"))
            t["Comp"] += not r.get("compilation_failed", True)
            for b in BM_FIELDS:
                t[b] += truthy(r.get(b))
            t["Edit"] += r["c_dist"]
    out = {k: 100 * x / n for k, x in t.items() if k != "Edit"}
    out["Edit"] = 100 * t["Edit"] / picked  # rows without a pick are left out of the mean edit distance
    return out


def scan_juliet(path):
    # f1_all of scripts/decompeval/sarif_function_level.py: failed builds and missing functions count as not flagged
    tot = Counter()
    for c in json.load(open(path))["per_cwe"].values():
        tot.update(c)
    tp, fp = tot["tp"], tot["fp"]
    fn = tot["fn"] + tot["bf_bad"] + tot["mi_bad"]
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"P": 100 * p, "R": 100 * r, "F1": 100 * f1}


SCANNERS = {"eval_n1": scan_eval, "oracle": scan_eval, "rerank": scan_rerank, "juliet": scan_juliet}


def scan(job):
    kind, path = job
    return path, SCANNERS[kind](path)


ACC_RULE = "io"  # "io" = paper rule; "or" = io_correct OR object_exact_match (set by --acc-rule)


def value_of(cell, res):
    m = cell["metric"]
    if m == "Acc" and ACC_RULE == "or" and cell["kind"] != "juliet":
        m = "AccOR"
    if cell["kind"] in ("eval_n1", "oracle"):
        res = res[cell["n"]]
    return res[cell["bm_field"]] if m == "BM" else res[m]


def status_of(x, paper):
    if Decimal(repr(x)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP) == Decimal(repr(paper)):
        return "match"
    # paper values were often rounded to 2 decimals first, then to 1
    if abs(round(x, 2) - paper) <= 0.05 + 1e-9:
        return "within_rounding"
    return "differs"


def write_tex(path, table, cells):
    cols = list(OrderedDict.fromkeys((c["split"], c["metric"]) for c in cells))
    rows = list(OrderedDict.fromkeys((c["group"], c["row"]) for c in cells))
    val = {(c["group"], c["row"], c["split"], c["metric"]): c["recomputed"] for c in cells}
    splits = list(OrderedDict.fromkeys(s for s, _ in cols))
    lines = ["% recomputed by scripts/make_tables.py; NDSS submission table " + table,
             "\\begin{tabular}{ll" + "c" * len(cols) + "}", "\\toprule",
             "& & " + " & ".join("\\multicolumn{%d}{c}{%s}" % (sum(s == sp for s, _ in cols), sp) for sp in splits)
             + " \\\\",
             "Split & Method & " + " & ".join(m for _, m in cols) + " \\\\", "\\midrule"]
    prev = None
    for g, r in rows:
        if prev is not None and g != prev:
            lines.append("\\midrule")
        xs = [val.get((g, r, s, m), "") for s, m in cols]
        xs = ["--" if x in ("", None) else "%.1f" % x for x in xs]
        lines.append(" & ".join([g if g != prev else "", r] + xs) + " \\\\")
        prev = g
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    with open(path, "w") as f:
        f.write("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="/workspaces/decompile_search/data")
    ap.add_argument("--cells", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "../ae/paper_cells.csv"))
    ap.add_argument("--out", default="ae/tables")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--acc-rule", choices=("io", "or"), default="io",
                    help="io (default, paper): Acc = I/O tests pass; or: Acc = I/O tests pass OR byte-identical object")
    args = ap.parse_args()
    global ACC_RULE
    ACC_RULE = args.acc_rule
    os.makedirs(args.out, exist_ok=True)

    cells = list(csv.DictReader(open(args.cells)))
    for c in cells:
        c["path"] = os.path.join(args.data_root, c["result_file"])
        c["paper_value"] = float(c["paper_value"])

    cache_file = os.path.join(args.out, "scan_cache.json")
    cache = json.load(open(cache_file)) if os.path.exists(cache_file) else {}
    stamp = {}
    jobs = []
    missing = set()
    for c in cells:
        p = c["path"]
        if p in stamp or p in missing:
            continue
        if not os.path.exists(p):
            missing.add(p)
            continue
        st = os.stat(p)
        stamp[p] = [st.st_size, int(st.st_mtime)]
        if cache.get(p, {}).get("stamp") != stamp[p] or (
                c["kind"] != "juliet" and "AccOR" not in str(cache[p]["result"])):
            jobs.append((c["kind"], p))
    if jobs:
        print("scanning %d result files" % len(jobs))
        with Pool(args.jobs) as pool:
            for p, res in pool.imap_unordered(scan, jobs):
                cache[p] = {"stamp": stamp[p], "result": res}
                json.dump(cache, open(cache_file, "w"))

    tables = OrderedDict()
    for c in cells:
        if c["path"] in missing:
            c["recomputed"], c["delta"], c["status"] = None, None, "missing"
        else:
            x = value_of(c, cache[c["path"]]["result"])
            c["recomputed"], c["delta"], c["status"] = x, round(x - c["paper_value"], 3), status_of(x, c["paper_value"])
        tables.setdefault(c["ndss_table"], []).append(c)

    total = Counter()
    for table, tc in tables.items():
        with open(os.path.join(args.out, table + ".csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["group", "row", "column", "recomputed", "paper", "delta", "status", "result_file"])
            for c in tc:
                x = "" if c["recomputed"] is None else round(c["recomputed"], 3)
                w.writerow([c["group"], c["row"], c["column"], x, c["paper_value"], c["delta"], c["status"],
                            c["result_file"]])
        write_tex(os.path.join(args.out, table + ".tex"), table, tc)
        counts = Counter(c["status"] for c in tc)
        total.update(counts)
        print("Table %-5s %s" % (table, ", ".join("%s %d" % kv for kv in sorted(counts.items()))))
        for c in tc:
            if c["status"] in ("within_rounding", "differs", "missing"):
                x = "missing" if c["recomputed"] is None else "%.2f" % c["recomputed"]
                note = "  [%s]" % c["note"] if c.get("note") else ""
                print("    %s: %s | %s | %s  paper %.1f  recomputed %s%s" % (c["status"], c["group"], c["row"],
                                                                           c["column"], c["paper_value"], x, note))
    print("All   " + ", ".join("%s %d" % kv for kv in sorted(total.items())))
    for p in sorted(missing):
        print("missing result file: " + p)


if __name__ == "__main__":
    main()
