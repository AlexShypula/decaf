"""Copy the rows of a result file whose function (path, fname) is in an input file, in the input file's order.

Added for artifact evaluation; used by ae/run_subset.sh to line up a new run with the stored paper run.

    python -m ae.select_rows <input.jsonl> <results.jsonl> <out.jsonl>
"""
import json
import sys


def key(row):
    return row.get("path"), row.get("fname")


def select_rows(input_path, src_path, dst_path):
    want = [key(json.loads(line)) for line in open(input_path)]
    wanted = set(want)
    found = {}
    with open(src_path) as f:
        for line in f:
            k = key(json.loads(line))
            if k in wanted and k not in found:
                found[k] = line
    missing = [k for k in want if k not in found]
    if missing:
        raise SystemExit("%d of %d functions not found in %s, e.g. %s" % (len(missing), len(want), src_path, missing[0]))
    with open(dst_path, "w") as g:
        g.writelines(found[k] for k in want)
    return len(want)


if __name__ == "__main__":
    print("rows:", select_rows(*sys.argv[1:4]))
