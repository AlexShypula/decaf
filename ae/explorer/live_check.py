"""Checks for the live demo.

  prompt  : the prompt live.py builds must equal the stored prompt of a paper run, byte for byte (CPU only, no endpoint)
            python ae/explorer/live_check.py prompt --model 1.3b --split synth --setting stripped --opt O0 --rows 50
            python ae/explorer/live_check.py prompt --model 22b --split real --setting stripped --opt O2 --rows 50
  run     : one run through the SSE endpoint, printing timings and results
            python ae/explorer/live_check.py run --model 6.7b --fn_id 0 --n 8
Run inside the container with PYTHONPATH=<root>:<root>/src/idioms (the prompt check imports live.py and reads the
stored results.jsonl of the paper run under DECAF_DATA_ROOT, default /workspaces/decompile_search/data).
"""
import argparse
import json
import os
import time
import urllib.request

DATA = os.environ.get("DECAF_DATA_ROOT", "/workspaces/decompile_search/data")
# stored generations of the paper runs (prompt column); 22B = ours_base_merged_v2
RUNS = {"1.3b": "exebench_mining/post_rebuttal_experiments/ours_base_1.3b/{setting}/test_{split}_{opt}_32/results.jsonl",
        "6.7b": "exebench_mining/post_rebuttal_experiments/ours_base_6.7b/{setting}/test_{split}_{opt}_32/results.jsonl",
        "22b": "exebench_mining/test_experiments/ours_base_merged_v2/{setting}/test_{split}_{opt}_32/results.jsonl"}


def check_prompt(args):
    from ae.explorer.live import Catalog, Prompts, set_data_root
    set_data_root(DATA)
    catalog = Catalog()
    prompts = Prompts(catalog, [args.model])
    n = same = 0
    path = os.path.join(DATA, RUNS[args.model].format(**vars(args)))
    print("stored prompts:", path)
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            # sample_index is the row's position in the test-set file (prepare_batch_inputs)
            fn_id = r["sample_index"]
            assert catalog.entries[args.split][fn_id]["fname"] == r["fname"]
            ours = prompts.build(args.model, catalog.row(args.split, fn_id), args.setting, args.opt, args.split)
            n += 1
            same += ours == r["prompt"]
            if ours != r["prompt"]:
                print("MISMATCH", fn_id, r["fname"])
            if n >= args.rows:
                break
    print(f"prompt identical for {same}/{n} rows ({args.model} {args.split} {args.setting} {args.opt})")
    if not args.skip_max_tokens:
        print("batch-wide max_tokens:", prompts.max_tokens(args.model, args.split, args.setting, args.opt))
    if same != n:
        raise SystemExit(1)


def check_run(args):
    body = json.dumps(dict(model=args.model, split=args.split, setting=args.setting, opt=args.opt, fn_id=args.fn_id, n=args.n)).encode()
    req = urllib.request.Request(f"{args.url}/api/run", data=body, headers={"Content-Type": "application/json"})
    t0 = time.time()
    run = json.loads(urllib.request.urlopen(req).read())
    stream = urllib.request.urlopen(f"{args.url}/api/stream/{run['run_id']}", timeout=1800)
    first_token, failed = None, False
    counts = {}
    event = None
    for raw in stream:
        line = raw.decode().rstrip("\n")
        if line.startswith("event: "):
            event = line[7:]
        elif line.startswith("data: "):
            d = json.loads(line[6:])
            counts[event] = counts.get(event, 0) + 1
            if event == "token" and first_token is None:
                first_token = time.time() - t0
            elif event == "prompt":
                print(f"prompt: {len(d['text'])} chars, max_tokens={d['max_tokens']}, n_tests={d['n_tests']}")
            elif event == "done_gen":
                print(f"  gen {d['i']:2d}: {d['n_tokens']} tok, {d['finish_reason']}, {d['tok_per_s']} tok/s")
            elif event == "bytedist":
                print(f"  eval {d['i']:2d}: byte dist {d['score']} exact={d['exact']} ({d['eval_s']} s)")
            elif event in ("compile", "io") and not args.quiet:
                print(f"  {event} {d}" if event == "io" else f"  compile {d['i']:2d}: ok={d['ok']}")
            elif event == "error":
                print(event, d)
                failed = True
            elif event in ("rerank", "summary"):
                print(event, {k: v for k, v in d.items() if k != "scores"})
        elif line == "" and event == "end":
            break
    ft = f"{first_token:.2f} s" if first_token is not None else "none"
    print(f"client: first token {ft}, total {time.time() - t0:.1f} s, events {counts}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["prompt", "run"])
    ap.add_argument("--model", default="1.3b")
    ap.add_argument("--split", default="synth")
    ap.add_argument("--setting", default="stripped")
    ap.add_argument("--opt", default="O0")
    ap.add_argument("--rows", type=int, default=50)
    ap.add_argument("--fn_id", type=int, default=0)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--url", default="http://127.0.0.1:8776")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--skip-max-tokens", action="store_true", help="prompt: do not compute the batch-wide max_tokens")
    args = ap.parse_args()
    check_prompt(args) if args.what == "prompt" else check_run(args)
