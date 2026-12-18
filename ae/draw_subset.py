"""Draw a random subset of test-set functions for ae/reproduce.sh --subset N.

    python ae/draw_subset.py SETTING SPLIT OPT N SEED OUT_FILE

Writes N test-set indices (0..999), one per line, in draw order. Seed 0 on stripped Real-O2 gives the fixed list we
used for our own repeat runs (ae/subsets/real_O2_stripped_100.txt; its first 50 are real_O2_stripped_50.txt), so
the default `--subset 50` matches the runs reported in ae/README.md. Any other seed or split draws
random.Random(SEED).sample(range(1000), N).
"""
import os
import random
import sys

setting, split, opt, n, seed, out = sys.argv[1:7]
n, seed = int(n), int(seed)
if not 1 <= n <= 1000:
    sys.exit("--subset must be between 1 and 1000")
here = os.path.dirname(os.path.abspath(__file__))
fixed = os.path.join(here, "subsets", "real_O2_stripped_100.txt")
if (setting, split, opt, seed) == ("stripped", "real", "O2", 0) and n <= 100:
    ids = [int(l.split("\t")[0]) for l in open(fixed) if l.strip()][:n]
else:
    ids = random.Random(seed).sample(range(1000), n)
os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
with open(out, "w") as f:
    f.writelines("%d\n" % i for i in ids)
print(out)
