"""Write a slim copy of the stored result files: everything the paper tables and the results browser read, minus
bulky fields nothing reads (per-token log-probs, hexdumps, I/O vectors, raw dataset copies).

Added for artifact evaluation. The full result files total ~155 GB (12 GB slim); most of it is per-token log-probs,
six hexdumps per candidate, the reference function and its disassembly repeated in all 32 candidates, and rerank
files that repeat the whole candidate pool. The slim files keep the same paths, names, row order, JSON values and
plain JSONL format, so scripts/make_tables.py and ae/explorer read them unchanged with --data-root pointed at the slim
bundle (make_tables.py gives byte-identical tables on both, which --check verifies; the browser's index must be
rebuilt, as byte offsets change). They are not inputs for re-running scripts/eval_rerank.py, which needs the dropped
hexdumps and log-probs. Plain JSONL rather than per-file compression keeps the browser's seek-by-offset reads working;
compress the bundle as a whole for transfer (tar + gzip is ~10x, xz ~20x).

detailed_results.jsonl (one row per function, `results` = the N candidates)
  kept   row fields the browser shows (source, deps, prompt, Ghidra and Hex-Rays output, -O0/-O2 disassembly,
         generations), the Ghidra `source` of each decompile_* field, logprobs as {cumulative_logprob,
         token_length, average_logprob} per sample, and every candidate field except the six hexdumps.
         reference_func / reference_func_asm / stripped_ref_disassembly are kept once, in the first candidate,
         when they are the same in all candidates up to the evaluator's /tmp build directory named in objdump's
         header line (otherwise they stay in every candidate; the manifest counts such rows).
  dropped logprobs.token_log_probs, hexdump_* / *_hexdump_bytes, sample (copy of the dataset row), extracted_functions
         (= the candidates' generated_func), asm, real/synth I/O pairs and wrappers, reference_output, -O1/-O3
         disassembly, function bytes and ranges, decompile headers, timings and per-stage success flags.
reranked_results.jsonl (one row per function)
  kept   row_index, fname, path, reranked_indices, reranked_results with every non-text field (scores and
         outcome flags of the reranked candidates, verification_score) plus error_type, and, from `results`, the
         numeric fields that the candidate pool does not have (e.g. clang_* byte distances of the clang reranks).
  dropped the copy of the candidate pool (row fields and full candidate records, which are in detailed_results).
*.json (Juliet per-CWE counts) are copied as they are.

    python ae/slim_results.py --src /workspaces/decompile_search/data --dst /data1/decaf_ae_slim --jobs 6
    python ae/slim_results.py --src ... --dst ... --check     # make_tables.py on both roots, diff the CSVs

Writes <dst>/<same relative path> for every file of ae/paper_cells.csv and of the browser's index
(ae/explorer/index_results.py::collect), and <dst>/slim_manifest.json (sizes, rows, sha256). Stdlib only, CPU only.
"""
import argparse
import csv
import filecmp
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)

ROW_FIELDS = ("row_index", "fname", "func_name", "path", "func_def", "func_head", "func_head_types", "signature",
              "real_deps", "synth_deps", "input_type", "input_data", "header", "prompt", "opt_level", "hex-rays_O0",
              "hex-rays_O2", "disassembly_-O0", "disassembly_-O2", "sample_index", "number_of_generations",
              "generations", "generated_decompiled_source", "timestamp")
DECOMPILE_FIELDS = ("decompile_-O0", "decompile_-O2", "strip_decompile_-O0", "strip_decompile_-O2")
LOGPROB_FIELDS = ("cumulative_logprob", "token_length", "average_logprob")
SHARED_CAND_FIELDS = ("reference_func", "reference_func_asm", "stripped_ref_disassembly")
HEXDUMP_FIELDS = ("hexdump_ref_bytes", "hexdump_ref_object_bytes", "hexdump_stripped_ref_object_bytes",
                  "stripped_ref_hexdump_bytes", "hexdump_decompiled_object_bytes",
                  "hexdump_stripped_decompiled_object_bytes")
RERANK_ROW_FIELDS = ("row_index", "fname", "path", "reranked_indices")
# objdump's header names the evaluator's temporary build directory, which differs per candidate
TMP_HEADER = re.compile(r"^\s*/tmp/[^\s/]+/(\S+):(\s+file format)", re.M)


def same_text(v):
    return TMP_HEADER.sub(r"/tmp/*/\1:\2", v) if isinstance(v, str) else v


def dumps(x):
    return json.dumps(x, separators=(",", ":"))


def slim_eval_row(d, stats):
    out = {k: d[k] for k in ROW_FIELDS if k in d}
    for k in DECOMPILE_FIELDS:
        if k in d:
            v = d[k]
            out[k] = {"source": v.get("source")} if isinstance(v, dict) else v
    if "logprobs" in d:
        lps = d["logprobs"]
        out["logprobs"] = [{k: lp[k] for k in LOGPROB_FIELDS if k in lp} if isinstance(lp, dict) else lp
                           for lp in lps] if isinstance(lps, list) else lps
    res = d.get("results")
    if isinstance(res, dict):
        keys = sorted(res, key=int)
        cands = {k: {a: b for a, b in res[k].items() if a not in HEXDUMP_FIELDS} for k in res}
        for s in SHARED_CAND_FIELDS:
            vals = [cands[k][s] for k in keys if s in cands[k]]
            if len(vals) == len(keys) and len(keys) > 1 and all(same_text(v) == same_text(vals[0]) for v in vals):
                for k in keys[1:]:
                    del cands[k][s]
            elif len(keys) > 1 and vals:
                stats["shared_not_deduped"] += 1
        out["results"] = cands
    else:
        out["results"] = res
    return out


def slim_rerank_row(d, std_fields):
    out = {k: d[k] for k in RERANK_ROW_FIELDS if k in d}
    rr = d.get("reranked_results")
    if isinstance(rr, dict):
        out["reranked_results"] = {k: {a: b for a, b in r.items() if not isinstance(b, (str, list, dict))
                                       or a == "error_type"} for k, r in rr.items()}
    else:
        out["reranked_results"] = rr
    extra = {}
    for k, r in (d.get("results") or {}).items():
        e = {a: b for a, b in r.items() if a not in std_fields and isinstance(b, (int, float))
             and not isinstance(b, bool)}
        if e:
            extra[k] = e
    if extra:
        out["results"] = extra
    return out


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def convert(job):
    os.nice(10)
    rel, src_root, dst_root, std_fields = job
    src, dst = os.path.join(src_root, rel), os.path.join(dst_root, rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    t = time.time()
    stats = {"shared_not_deduped": 0}
    rows = 0
    if rel.endswith("detailed_results.jsonl") or rel.endswith("reranked_results.jsonl"):
        kind = "eval" if rel.endswith("detailed_results.jsonl") else "rerank"
        with open(src) as f, open(dst, "w") as g:
            for line in f:
                d = json.loads(line)
                g.write(dumps(slim_eval_row(d, stats) if kind == "eval" else slim_rerank_row(d, std_fields)) + "\n")
                rows += 1
    else:
        kind = "copy"
        shutil.copyfile(src, dst)
    st = os.stat(src)
    return rel, {"kind": kind, "rows": rows, "src_bytes": st.st_size, "src_mtime": int(st.st_mtime),
                 "bytes": os.path.getsize(dst), "sha256": sha256(dst), "seconds": round(time.time() - t, 1),
                 **({"shared_not_deduped": stats["shared_not_deduped"]} if kind == "eval" else {})}


def file_list(src_root, cells_path):
    cells = list(csv.DictReader(open(cells_path)))
    files = {c["result_file"]: "paper" for c in cells}
    sys.path.insert(0, os.path.join(HERE, "explorer"))
    from index_results import collect  # the browser's view set: N=32 pools and their reranking runs
    pools, reranks = collect(src_root, cells)
    for rel in list(pools) + list(reranks):
        files.setdefault(rel, "browser")
    return files


def check(src_root, dst_root, work):
    # make_tables.py on the full files and on the slim files; the CSV and .tex outputs must be identical
    outs = {}
    for name, root in (("full", src_root), ("slim", dst_root)):
        outs[name] = os.path.join(work, "tables_" + name)
        subprocess.run([sys.executable, os.path.join(REPO, "scripts", "make_tables.py"), "--data-root", root,
                        "--out", outs[name], "--jobs", "6"], check=True, stdout=subprocess.DEVNULL)
    names = sorted(f for f in os.listdir(outs["full"]) if f.endswith((".csv", ".tex")))
    _, diff, err = filecmp.cmpfiles(outs["full"], outs["slim"], names, shallow=False)
    print("make_tables outputs: %d identical, %d differ %s, %d missing %s" % (len(names) - len(diff) - len(err),
                                                                          len(diff), diff, len(err), err))
    return not diff and not err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/workspaces/decompile_search/data", help="data root of the full result files")
    ap.add_argument("--dst", required=True, help="output root; files keep their path relative to --src")
    ap.add_argument("--cells", default=os.path.join(HERE, "paper_cells.csv"))
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--check", action="store_true", help="only compare make_tables.py on --src and --dst")
    ap.add_argument("--check-dir", default=None, help="where --check writes both table sets (default <dst>/_check)")
    args = ap.parse_args()
    if args.check:
        sys.exit(0 if check(args.src, args.dst, args.check_dir or os.path.join(args.dst, "_check")) else 1)

    files = file_list(args.src, args.cells)
    man_path = os.path.join(args.dst, "slim_manifest.json")
    man = json.load(open(man_path)) if os.path.exists(man_path) else {"files": {}}
    todo = []
    for rel in files:
        src = os.path.join(args.src, rel)
        if not os.path.exists(src):
            print("missing: " + rel)
            continue
        st, m = os.stat(src), man["files"].get(rel)
        dst = os.path.join(args.dst, rel)
        if m and m["src_bytes"] == st.st_size and m["src_mtime"] == int(st.st_mtime) and \
                os.path.exists(dst) and os.path.getsize(dst) == m["bytes"]:
            continue
        todo.append(rel)
    # candidate fields of the pool, so reranked_results.jsonl keeps only the extra ones (clang_* distances etc.)
    std = set()
    for rel in files:
        if rel.endswith("detailed_results.jsonl") and os.path.exists(os.path.join(args.src, rel)):
            with open(os.path.join(args.src, rel)) as f:
                res = json.loads(f.readline()).get("results") or {}
            for r in res.values():
                std.update(r)
    todo.sort(key=lambda r: -os.path.getsize(os.path.join(args.src, r)))
    print("%d files, %d to convert" % (len(files), len(todo)), flush=True)
    t0 = time.time()
    with Pool(args.jobs) as pool:
        for i, (rel, info) in enumerate(pool.imap_unordered(convert, [(r, args.src, args.dst, std) for r in todo])):
            info["set"] = files[rel]
            man["files"][rel] = info
            man["total_bytes"] = sum(m["bytes"] for m in man["files"].values())
            man["total_src_bytes"] = sum(m["src_bytes"] for m in man["files"].values())
            json.dump(man, open(man_path, "w"), indent=1, sort_keys=True)
            print("[%d/%d] %6.0fs %7.1f MB -> %6.1f MB %s" % (i + 1, len(todo), time.time() - t0, info["src_bytes"] / 1e6,
                                                           info["bytes"] / 1e6, rel), flush=True)
    print("total %.2f GB (from %.1f GB) in %s" % (man.get("total_bytes", 0) / 1e9, man.get("total_src_bytes", 0) / 1e9,
                                                   man_path))


if __name__ == "__main__":
    main()
