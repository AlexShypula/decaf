"""Estimated spend on the hosted endpoints, shared by the Live lab and the command-line runs.

A small JSON ledger (default ~/.decaf_ae/spend.json, override DECAF_SPEND_LEDGER) holds one entry per billed stretch
of worker time: {time, source, model, seconds_warm, usd_estimate}. The budget is DECAF_BUDGET_USD (environment, else
ae/endpoints.env, default 33). All figures are estimates (warm seconds x a GPU price per hour); the account balance
itself is only visible to the authors.

    python -m ae.spend show
    python -m ae.spend add --source reproduce --model 22b --seconds 1830
    from ae import spend; spend.add("lab", "1.3b", 612.0); spend.left()
"""
import argparse
import fcntl
import json
import os
import re
import sys
import time
from contextlib import contextmanager
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ENDPOINTS_FILE = os.environ.get("DECAF_ENDPOINTS_FILE", str(REPO / "ae" / "endpoints.env"))
# $/h of one worker, for the estimate; override with DECAF_PRICE_PER_HOUR_<MODEL> (e.g. DECAF_PRICE_PER_HOUR_1_3B)
DEFAULT_PRICE = {"1.3b": 0.63, "22b": 5.89, "llm4d": 5.89, "reranker": 5.89}
DEFAULT_BUDGET_USD = 33.0
_KEYS = re.compile(r"^\s*(DECAF_ENDPOINT_[A-Z0-9_]+|DECAF_BUDGET_USD|REMOTE_ENDPOINT_API_KEY)\s*=\s*(.*)$")


def read_endpoints_file(path=None):
    """KEY=VALUE lines of ae/endpoints.env with the rules of ae/reproduce.sh: no shell evaluation, one pair of
    surrounding quotes stripped, a variable set in the environment wins. Reads DECAF_ENDPOINT_*, DECAF_BUDGET_USD and
    REMOTE_ENDPOINT_API_KEY."""
    path = path or ENDPOINTS_FILE
    out = {}
    if path and os.path.isfile(path):
        with open(path) as f:
            for line in f:
                m = _KEYS.match(line.rstrip("\n"))
                if not m:
                    continue
                k, v = m.group(1), m.group(2).rstrip()
                for q in ('"', "'"):
                    v = v[1:] if v.startswith(q) else v
                    v = v[:-1] if v.endswith(q) else v
                out[k] = v
    for k, v in os.environ.items():
        if v and _KEYS.match(f"{k}="):
            out[k] = v
    return out


def ledger_path():
    return Path(os.environ.get("DECAF_SPEND_LEDGER", str(Path.home() / ".decaf_ae" / "spend.json")))


def price_per_hour(model):
    var = "DECAF_PRICE_PER_HOUR_" + re.sub(r"[^A-Z0-9]", "_", model.upper())
    try:
        return float(os.environ.get(var, DEFAULT_PRICE.get(model, DEFAULT_PRICE["22b"])))
    except ValueError:
        raise SystemExit(f"{var} must be a number")


def budget_usd():
    v = read_endpoints_file().get("DECAF_BUDGET_USD")
    try:
        return float(v) if v else DEFAULT_BUDGET_USD
    except ValueError:
        raise SystemExit("DECAF_BUDGET_USD must be a number")


@contextmanager
def _locked():
    p = ledger_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(str(p) + ".lock", "a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            yield p
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)


def _read(p):
    try:
        with open(p) as f:
            d = json.load(f)
        return d if isinstance(d, list) else []
    except (FileNotFoundError, json.JSONDecodeError):
        return []


def entries():
    with _locked() as p:
        return _read(p)


def add(source, model, seconds):
    """Append one stretch of warm worker time; returns the entry."""
    e = dict(time=time.strftime("%Y-%m-%dT%H:%M:%S"), source=source, model=model, seconds_warm=round(float(seconds), 1),
             usd_estimate=round(float(seconds) * price_per_hour(model) / 3600, 4))
    with _locked() as p:
        d = _read(p)
        d.append(e)
        tmp = p.with_suffix(".tmp")
        with open(tmp, "w") as f:
            json.dump(d, f, indent=1)
        os.replace(tmp, p)
    return e


def total():
    return sum(e.get("usd_estimate", 0) for e in entries())


def left(pending_usd=0.0):
    """Budget left after the ledger and pending_usd (spend not yet written, e.g. a worker that is still up)."""
    return budget_usd() - total() - pending_usd


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m ae.spend", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add", help="record warm worker time")
    a.add_argument("--source", default="reproduce", help="lab | reproduce")
    a.add_argument("--model", required=True, help="1.3b | 22b | llm4d | reranker")
    a.add_argument("--seconds", type=float, required=True, help="seconds the worker was up (cold start + work + idle timeout)")
    sub.add_parser("show", help="print the ledger, the total and the budget left")
    args = ap.parse_args(argv)
    if args.cmd == "add":
        e = add(args.source, args.model, args.seconds)
        print(f"recorded {e['seconds_warm']:.0f} s of {e['model']} (~${e['usd_estimate']:.2f}); "
              f"estimated budget left ${left():.2f} of ${budget_usd():.2f}")
        return
    d = entries()
    for e in d:
        print(f"{e['time']}  {e['source']:<9} {e['model']:<8} {e['seconds_warm']:>8.0f} s  ${e['usd_estimate']:.2f}")
    print(f"estimated spend ${total():.2f} · budget ${budget_usd():.2f} · left ${left():.2f}  (estimates; ledger {ledger_path()};"
          " the account balance is only visible to the authors)")


if __name__ == "__main__":
    main(sys.argv[1:])
