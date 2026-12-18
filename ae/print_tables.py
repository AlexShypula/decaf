"""Print the tables recomputed by scripts/make_tables.py (ae/tables/<table>.csv) as plain-text grids.

    python ae/print_tables.py [ae/tables]

Shows the recomputed values only, in the paper's row and column order, for side-by-side checking against the paper.
"""
import csv
import os
import sys

ORDER = ["III", "IV", "V", "VI", "VII", "VIII", "text"]
TITLE = {"text": "Numbers quoted in the text", "VIII": "Table VIII (candidates recompiled with clang)"}


def fmt(x):
    return "--" if x == "" else "%.1f" % float(x)


def show(path, name):
    rows, cols, val = [], [], {}
    for r in csv.DictReader(open(path)):
        key = (r["group"], r["row"])
        if key not in rows:
            rows.append(key)
        col = r["column"].replace(" (Clang)", "")
        if col not in cols:
            cols.append(col)
        val[key, col] = fmt(r["recomputed"])
    gw = max(len(k[0]) for k in rows)
    rw = max(len(k[1]) for k in rows)
    widths = [max(len(c), 5) for c in cols]
    print(TITLE.get(name, "Table " + name))
    print(" " * gw + "  " + " " * rw + "  " + "  ".join(c.rjust(w) for c, w in zip(cols, widths)))
    group = None
    for k in rows:
        g = k[0] if k[0] != group else ""
        group = k[0]
        print(g.ljust(gw) + "  " + k[1].ljust(rw) + "  " + "  ".join(val.get((k, c), "").rjust(w) for c, w in zip(cols, widths)))
    print()


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else "ae/tables"
    for name in ORDER:
        p = os.path.join(d, name + ".csv")
        if os.path.exists(p):
            show(p, name)


if __name__ == "__main__":
    main()
