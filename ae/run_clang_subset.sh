#!/usr/bin/env bash
# Table VIII (clang recompilation stress test) on a subset of functions, compared with the stored paper run.
# Added for artifact evaluation. It only writes configs and calls the original scripts:
#   scripts/reprocess_byte_asm_fast.py (recompile the stored Decaf-22B candidates with clang -O2 and -Os)
#   -> scripts/eval_rerank.py (Byte Dist, Log Prob, Decaf ReRanker) -> scan functions of scripts/make_tables.py
#
#   ae/run_clang_subset.sh --subset ae_runs/subsets/x.txt --rerank-endpoint https://api.runpod.ai/v2/<id>
#   ae/run_clang_subset.sh --subset ae_runs/subsets/x.txt --devices 0,1      # Decaf ReRanker on local GPUs
#   ae/run_clang_subset.sh ... --rerank "byte_dist log_prob"                  # CPU only
#   ae/run_clang_subset.sh ... --dry-run                                     # write the configs, run nothing
#
# The candidates are the stored paper generations, so no generator runs. Every Decaf ReRanker cell of Table VIII uses
# the stripped reranker (for unstripped candidates too), which is the one on the hosted endpoint.
# Run from inside the container, where the repo is /workspaces/decompile_search and the data is in its data/ folder.
set -euo pipefail

SETTING=stripped                     # stripped | unstripped
SPLIT=real                           # real | synth (Table VIII is O2 only)
SUBSET=""                            # file of test-set indices, one per line (ae/draw_subset.py)
RERANK="byte_dist log_prob vanilla"  # any of: byte_dist log_prob vanilla (vanilla = Decaf ReRanker, 32B)
RERANK_ENDPOINT=""                   # vanilla on a hosted endpoint (https://api.runpod.ai/v2/<id>); unset = local GPUs
DEVICES=0                            # local: CUDA devices for the 32B reranker (2x48 or 1x80 GB)
JOBS=8                               # clang worker processes
OUT=""                               # default ae_runs/clang_<setting>_<split>_<subset>_<time>
DRY_RUN=0
RESUME=0                             # --resume: reuse the clang recompilation already in --out

while [[ $# -gt 0 ]]; do
    case "$1" in
        --setting) SETTING="$2"; shift 2 ;;
        --split) SPLIT="$2"; shift 2 ;;
        --subset) SUBSET="$2"; shift 2 ;;
        --rerank) RERANK="$2"; shift 2 ;;
        --rerank-endpoint) RERANK_ENDPOINT="$2"; shift 2 ;;
        --devices) DEVICES="$2"; shift 2 ;;
        --jobs) JOBS="$2"; shift 2 ;;
        --out) OUT="$2"; shift 2 ;;
        --dry-run) DRY_RUN=1; shift ;;
        --resume) RESUME=1; shift ;;
        -h|--help) sed -n '2,15p' "$0"; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

die() { echo "error: $*" >&2; exit 1; }
[[ "$SETTING" == stripped || "$SETTING" == unstripped ]] || die "--setting must be stripped or unstripped"
[[ "$SPLIT" == real || "$SPLIT" == synth ]] || die "--split must be real or synth"
[[ -n "$SUBSET" && -f "$SUBSET" ]] || die "--subset FILE is required (ae/draw_subset.py writes one)"
for m in $RERANK; do [[ "$m" == byte_dist || "$m" == log_prob || "$m" == vanilla ]] || die "unknown rerank method: $m"; done
[[ -z "$RERANK_ENDPOINT" || "$DRY_RUN" == 1 || -n "${REMOTE_ENDPOINT_API_KEY:-}" ]] || die "set REMOTE_ENDPOINT_API_KEY"

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SUBSET="$(cd "$(dirname "$SUBSET")" && pwd)/$(basename "$SUBSET")"
cd "$REPO"
export PYTHONPATH="$REPO:$REPO/src/idioms${PYTHONPATH:+:$PYTHONPATH}"
if [[ -z "${TMP_ROOT:-}" && -f "$REPO/.dotenv" ]]; then
    TMP_ROOT="$(sed -n 's/^TMP_ROOT=//p' "$REPO/.dotenv" | tail -n 1 | tr -d "\"'")"
fi
export TMP_ROOT="${TMP_ROOT:-/tmp/}"
ulimit -c 0
PY="${PYTHON:-python}"

# The paper's configs. Table VIII reranks unstripped candidates with the stripped reranker
# (rerank_clang/unstripped_clang_stripped_rerank/), for all three methods.
CFG="configs/test_experiments/ours_base_merged_v2"
INF_CFG="$CFG/inference/$SETTING/test_${SPLIT}_O2_32.yaml"
EVAL_CFG="$CFG/eval/$SETTING/eval_test_${SPLIT}_O2_32.yaml"
CLANG_CFG="$CFG/clang_reprocess/${SETTING}_test_${SPLIT}_O2_32.yaml"
RR_DIR="$CFG/rerank_clang/stripped"
[[ "$SETTING" == unstripped ]] && RR_DIR="$CFG/rerank_clang/unstripped_clang_stripped_rerank"
RR_CFGS=""
for o in O2 Os; do for m in $RERANK; do
    f="$RR_DIR/rerank_${SPLIT}_O2_32_${SETTING}_${m}_clang_${o}.yaml"
    [[ -f "$f" ]] || die "missing paper config $f"
    RR_CFGS="$RR_CFGS $o:$m=$f"
done; done
for f in "$INF_CFG" "$EVAL_CFG" "$CLANG_CFG"; do [[ -f "$f" ]] || die "missing paper config $f"; done

[[ -n "$OUT" ]] || OUT="ae_runs/clang_$(basename "$SUBSET" .txt)_$(date +%Y%m%d-%H%M%S)"
if [[ "$RESUME" == 1 ]]; then
    [[ -s "$OUT/reprocessed_clang.jsonl" && -f "$OUT/input.jsonl" ]] || die "--resume needs --out with a finished recompilation"
else
    [[ ! -e "$OUT/reprocessed_clang.jsonl" ]] || die "$OUT already holds a run; pass a new --out (or --resume)"
fi
mkdir -p "$OUT/configs"

# 1. The chosen functions' stored evaluation rows (32 stored candidates each) and the configs: copies of the paper
#    configs with paths and devices changed.
"$PY" - "$OUT" "$INF_CFG" "$EVAL_CFG" "$CLANG_CFG" "$SUBSET" "$JOBS" "$DEVICES" "$RERANK_ENDPOINT" "$RESUME" $RR_CFGS <<'PY'
import os, sys, yaml
from ae.select_rows import select_rows
(out, inf_cfg, eval_cfg, clang_cfg, subset, jobs, devices, rerank_endpoint, resume), rr_cfgs = sys.argv[1:10], sys.argv[10:]


def local(p):
    return p if os.path.exists(p) or not p.startswith("/workspaces/decompile_search/") else \
        os.path.relpath(p, "/workspaces/decompile_search")


src = yaml.safe_load(open(inf_cfg))["input_file"]
src = local(src[0] if isinstance(src, list) else src)
ids = [int(l.split("\t")[0]) for l in open(subset) if l.strip()]
rows = open(src).readlines()
assert max(ids) < len(rows), "index past the end of %s" % src
with open(os.path.join(out, "input.jsonl"), "w") as f:
    f.writelines(rows[i] for i in ids)
stored_eval = local(os.path.join(yaml.safe_load(open(eval_cfg))["output_dir"], "detailed_results.jsonl"))
select_rows(os.path.join(out, "input.jsonl"), stored_eval, os.path.join(out, "stored_eval.jsonl"))
# The downloaded (slim) result files leave out the ExeBench fields the reference build needs (real_exe_wrapper,
# real_io_pairs, ...); take them from the test-set row and keep everything the stored row has.
import json
merged = []
for t, s in zip(open(os.path.join(out, "input.jsonl")), open(os.path.join(out, "stored_eval.jsonl"))):
    t, s = json.loads(t), json.loads(s)
    assert (t["path"], t["fname"]) == (s["path"], s["fname"])
    t.update(s)
    merged.append(json.dumps(t) + "\n")
open(os.path.join(out, "stored_eval.jsonl"), "w").writelines(merged)

cl = yaml.safe_load(open(clang_cfg))
cl.update(input_jsonl=os.path.join(out, "stored_eval.jsonl"), output_jsonl=os.path.join(out, "reprocessed_clang.jsonl"),
          n_jobs=int(jobs), limit=None, start_from=None, debug=False)
yaml.safe_dump(cl, open(os.path.join(out, "configs", "clang_reprocess.yaml"), "w"), sort_keys=False)
for item in rr_cfgs:
    om, path = item.split("=", 1)
    o, m = om.split(":")
    rr = yaml.safe_load(open(path))
    rr.update(results_file=os.path.join(out, "reprocessed_clang.jsonl"),
              output_dir=os.path.join(out, "rerank_clang_%s" % o, m))
    if m == "vanilla":
        rr["verifier_model_path"] = "Decaf-Decompile/decaf-reranker-32b-stripped"
        if rerank_endpoint:
            rr.update(verifier_remote_endpoint=rerank_endpoint, verifier_devices=[])
        else:
            rr["verifier_devices"] = devices.split(",")
    yaml.safe_dump(rr, open(os.path.join(out, "configs", "rerank_clang_%s_%s.yaml" % (o, m)), "w"), sort_keys=False)
PY
N_RUN="$(wc -l < "$OUT/input.jsonl" | tr -d ' ')"

# Each stage writes its full output to $OUT/logs/<stage>.log and shows a one-line progress status here (ae/logrun.sh).
# DECAF_VERBOSE=1 prints everything instead.
source "$REPO/ae/logrun.sh"
export PYTHONUNBUFFERED=1
step() {  # LABEL LOG REQUESTS cmd...
    if [[ "$DRY_RUN" == 1 ]]; then shift 3; echo "+ $*"; else logrun "$@"; fi
}
echo "run directory: $OUT"
echo "Table VIII subset: Decaf-22B $SETTING ${SPLIT}-O2, $N_RUN functions from $SUBSET, the stored 32 candidates each"

# 2. Recompile every stored candidate with clang -O2 and -Os and measure byte distances.
if [[ "$RESUME" == 1 ]]; then
    echo "resume: reusing $OUT/reprocessed_clang.jsonl"
else
    step "1/2 clang recompile" "$OUT/logs/clang_reprocess.log" 0 \
        "$PY" scripts/reprocess_byte_asm_fast.py --config_path "$OUT/configs/clang_reprocess.yaml"
fi

# 3. Rerank the 32 candidates by their clang builds.
RR_SECONDS=0
for o in O2 Os; do for m in $RERANK; do
    T0=$SECONDS
    step "2/2 rerank clang -$o $m" "$OUT/logs/rerank_clang_${o}_${m}.log" 0 \
        "$PY" scripts/eval_rerank.py --config "$OUT/configs/rerank_clang_${o}_${m}.yaml"
    [[ "$m" == vanilla ]] && RR_SECONDS=$((RR_SECONDS + SECONDS - T0))
done; done

IDLE_S=${DECAF_IDLE_TIMEOUT_S:-60}
if [[ "$DRY_RUN" != 1 && -n "$RERANK_ENDPOINT" && "$RR_SECONDS" -gt 0 ]]; then
    "$PY" -m ae.spend add --source reproduce --model reranker --seconds $((RR_SECONDS + IDLE_S)) || true
fi

# 4. Score the new run and the stored paper run (the files behind the Table VIII cells) on the same functions.
[[ "$DRY_RUN" == 1 ]] && { echo "dry run: configs written to $OUT/configs, nothing executed"; exit 0; }
"$PY" - "$OUT" "$SPLIT" "$SETTING" "$N_RUN" "$RERANK" <<'PY'
import csv, os, sys
from scripts.make_tables import scan_rerank
from ae.select_rows import select_rows
out, split, setting, n, rerank = sys.argv[1:6]
names = {"byte_dist": "Byte Dist", "log_prob": "Log Prob", "vanilla": "Decaf ReRanker"}
paper, paper_file = {}, {}
for c in csv.DictReader(open("ae/paper_cells.csv")):
    if c["ndss_table"] == "VIII" and c["group"] == setting.capitalize():
        paper[(c["row"], c["split"], c["metric"])] = c["paper_value"]
        paper_file[(c["row"], c["split"])] = os.path.join("data", c["result_file"])

print("\nTable VIII, Decaf-22B %s, %s functions of %s-O2, candidates recompiled with clang" % (setting, n, split.capitalize()))
print("%-16s %-6s %-5s %9s %16s %16s" % ("method", "clang", "metric", "this run", "stored, same fns", "paper, all 1000"))
for o in ("O2", "Os"):
    col = "%s-%s (Clang)" % (split.capitalize(), o)
    for m in rerank.split():
        new_path = os.path.join(out, "rerank_clang_%s" % o, m, "reranked_results.jsonl")
        stored_src = paper_file.get((names[m], col))
        stored_sub = os.path.join(out, "compare", "stored_%s_%s.jsonl" % (o, m))
        os.makedirs(os.path.dirname(stored_sub), exist_ok=True)
        # the stored rows of the functions this run reranked, in this run's order
        stored = scan_rerank(stored_sub) if stored_src and os.path.exists(stored_src) and \
            select_rows(new_path, stored_src, stored_sub) else None
        new = scan_rerank(new_path)
        for metric in ("Acc", "Edit", "Comp"):
            s = "%16.1f" % stored[metric] if stored else "%16s" % "not stored"
            print("%-16s %-6s %-5s %9.1f %s %16s" % (names[m], "-" + o, metric, new[metric], s,
                                                     paper.get((names[m], col, metric), "--")))
print("\nAcc, Comp: higher is better. Edit: normalized C edit distance x100, lower is better.")
print("The candidates are the stored ones: Byte Dist and Log Prob should match \"stored, same fns\" exactly, the")
print("Decaf ReRanker within a function or two (its scores can tie).")
PY

if [[ -n "$RERANK_ENDPOINT" ]]; then echo; "$PY" -m ae.spend show | tail -1 || true; fi
