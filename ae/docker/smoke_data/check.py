"""Compare the smoke evaluation (ae/docker/smoke_data/eval.yaml) with the stored paper evaluation of the same rows."""
import json
import sys

out = sys.argv[1] if len(sys.argv) > 1 else "/tmp/smoke_eval/detailed_results.jsonl"
expected = json.load(open("ae/docker/smoke_data/expected.json"))["rows"]
got = [json.loads(line) for line in open(out)]
assert len(got) == len(expected), (len(got), len(expected))
bad = 0
for e, g in zip(expected, got):
    assert (g.get("path"), g.get("fname")) == (e["path"], e["fname"]), (g.get("fname"), e["fname"])
    for metric in ("io_correct", "reloc_exact_match_stripped"):
        new = {k: bool(v.get(metric)) for k, v in g["results"].items()}
        diff = [k for k in set(e[metric]) | set(new) if new.get(k) != e[metric].get(k)]
        print("%-28s %-27s stored %d/%d  this run %d/%d  differing samples %d"
              % (e["fname"], metric, sum(e[metric].values()), len(e[metric]), sum(new.values()), len(new), len(diff)))
        bad += len(diff)
print("EVALUATOR CHECK", "MATCH" if bad == 0 else "MISMATCH (%d samples)" % bad)
sys.exit(1 if bad else 0)
