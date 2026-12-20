#!/usr/bin/env bash
# Regenerate and score a subset of one paper configuration, then compare it with the stored paper run.
# Added for artifact evaluation. It only writes configs and calls the original scripts:
#   scripts/inference.py -> scripts/evaluator.py -> scripts/eval_rerank.py -> scan functions of scripts/make_tables.py
#
#   ae/run_subset.sh --gen remote --endpoint https://.../v1                  # hosted Decaf-1.3B, 20 functions
#   ae/run_subset.sh --gen local --devices 0 --model 6.7b --n 50             # local vLLM on GPU 0
#   ae/run_subset.sh --gen stored                                            # CPU only: re-evaluate the stored paper generations
#   ae/run_subset.sh --model 22b --split real --opt O2 --subset ae/subsets/real_O2_stripped_50.txt \
#       --gen remote --endpoint https://.../v1 --rerank "byte_dist log_prob vanilla" --rerank-endpoint https://...
#                                                                            # claim C1: 22B or LLM4Decompile (--model llm4d)
#   ae/run_subset.sh ... --dry-run                                           # write the configs, print the commands, run nothing
#
# Sampling is stochastic (32 samples at T=0.8, as in the paper), so a fresh run differs slightly from the stored run.
#
# Run from inside the container, where the repo is /workspaces/decompile_search and the data is in its data/ folder.
set -euo pipefail

MODEL=1.3b                  # 1.3b | 6.7b | 22b | llm4d (LLM4Decompile-22B-v2)
SETTING=stripped            # stripped | unstripped
SPLIT=synth                 # synth | real
OPT=O0                      # O0 | O2
N_FUNCS=20                  # functions to run (the test sets have 1000)
START=0                     # index of the first function
SUBSET=""                   # file of test-set indices (first tab-separated column), instead of --start/--n
GEN=remote                  # remote (hosted endpoint) | local (vLLM on a local GPU) | stored (reuse the paper's generations)
ENDPOINT=""                 # remote: OpenAI-compatible base URL; the key is read from REMOTE_ENDPOINT_API_KEY
MODEL_ID=""                 # default: the model's Hugging Face id (or pass a local checkpoint dir)
DEVICES=0                   # local: CUDA devices for the generator (and the 32B reranker if RERANK has vanilla)
RERANK="byte_dist log_prob" # any of: byte_dist log_prob vanilla (vanilla = Decaf ReRanker, 32B)
RERANK_ENDPOINT=""          # vanilla on a hosted endpoint (https://api.runpod.ai/v2/<id>); unset = local GPU (2x48 or 1x80 GB)
JOBS=8                      # evaluator worker processes
OUT=""                      # default ae_runs/<config>_<time>
DRY_RUN=0
COMPARE_ONLY=0              # --compare-only: only score an existing --out run against the stored run (step 5)

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model) MODEL="$2"; shift 2 ;;
        --setting) SETTING="$2"; shift 2 ;;
        --split) SPLIT="$2"; shift 2 ;;
        --opt) OPT="$2"; shift 2 ;;
        --n) N_FUNCS="$2"; shift 2 ;;
        --start) START="$2"; shift 2 ;;
        --subset) SUBSET="$2"; shift 2 ;;
        --gen) GEN="$2"; shift 2 ;;
        --endpoint) ENDPOINT="$2"; shift 2 ;;
        --model-id) MODEL_ID="$2"; shift 2 ;;
        --devices) DEVICES="$2"; shift 2 ;;
        --rerank) RERANK="$2"; shift 2 ;;
        --rerank-endpoint) RERANK_ENDPOINT="$2"; shift 2 ;;
        --jobs) JOBS="$2"; shift 2 ;;
        --out) OUT="$2"; shift 2 ;;
        --dry-run) DRY_RUN=1; shift ;;
        --compare-only) COMPARE_ONLY=1; shift ;;
        -h|--help) sed -n '2,17p' "$0"; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

die() { echo "error: $*" >&2; exit 1; }
case "$MODEL" in
    1.3b|6.7b) GROUP="ours_base_$MODEL"; ROW="Decaf-${MODEL^^}"; DEF_ID="Decaf-Decompile/decaf-gen-$MODEL" ;;
    22b) GROUP="ours_base_merged_v2"; ROW="Decaf-22B"; DEF_ID="Decaf-Decompile/decaf-gen-22b" ;;
    llm4d) GROUP="llm4decompile"; ROW="LLM4Decompile"; DEF_ID="LLM4Binary/llm4decompile-22b-v2" ;;
    *) die "--model must be 1.3b, 6.7b, 22b or llm4d" ;;
esac
[[ "$SETTING" == stripped || "$SETTING" == unstripped ]] || die "--setting must be stripped or unstripped"
[[ "$SPLIT" == synth || "$SPLIT" == real ]] || die "--split must be synth or real"
[[ "$OPT" == O0 || "$OPT" == O2 ]] || die "--opt must be O0 or O2"
[[ "$GEN" == remote || "$GEN" == local || "$GEN" == stored ]] || die "--gen must be remote, local or stored"
[[ "$N_FUNCS" =~ ^[0-9]+$ && "$N_FUNCS" -ge 1 && "$START" =~ ^[0-9]+$ ]] || die "--n and --start must be integers, --n >= 1"
[[ -z "$SUBSET" || -f "$SUBSET" ]] || die "subset file not found: $SUBSET"
for m in $RERANK; do [[ "$m" == byte_dist || "$m" == log_prob || "$m" == vanilla ]] || die "unknown rerank method: $m"; done
if [[ "$GEN" == remote ]]; then
    [[ -n "$ENDPOINT" ]] || die "--gen remote needs --endpoint URL"
fi
if [[ "$GEN" == remote || -n "$RERANK_ENDPOINT" ]]; then
    [[ "$DRY_RUN" == 1 || -n "${REMOTE_ENDPOINT_API_KEY:-}" ]] || die "set REMOTE_ENDPOINT_API_KEY"
fi

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[[ -z "$SUBSET" ]] || SUBSET="$(cd "$(dirname "$SUBSET")" && pwd)/$(basename "$SUBSET")"
cd "$REPO"
# evaluator.py needs both the repo root and src/idioms (else: No module named 'idioms.data')
export PYTHONPATH="$REPO:$REPO/src/idioms${PYTHONPATH:+:$PYTHONPATH}"
# scratch dir for compiled candidates (src/utils/exebench.py): environment, else .dotenv, else /tmp/
if [[ -z "${TMP_ROOT:-}" && -f "$REPO/.dotenv" ]]; then
    TMP_ROOT="$(sed -n 's/^TMP_ROOT=//p' "$REPO/.dotenv" | tail -n 1 | tr -d "\"'")"
fi
export TMP_ROOT="${TMP_ROOT:-/tmp/}"
# crashing candidates must not write core files (a core file holds a copy of the environment, API keys included)
ulimit -c 0
PY="${PYTHON:-python}"

# The paper's configs for this model and split. Everything not overridden below (prompt column, T=0.8, top_p 1.0,
# max_model_len 4096, compiler flags, byte-distance fields, ...) is taken from them unchanged.
CFG="configs/test_experiments/$GROUP"
INF_CFG="$CFG/inference/$SETTING/test_${SPLIT}_${OPT}_32.yaml"
EVAL_CFG="$CFG/eval/$SETTING/eval_test_${SPLIT}_${OPT}_32.yaml"
for f in "$INF_CFG" "$EVAL_CFG"; do [[ -f "$f" ]] || die "missing paper config $f"; done
RR_CFGS=""
for m in $RERANK; do
    f="$CFG/rerank/$SETTING/rerank_${SPLIT}_${OPT}_32_${SETTING}_${m}.yaml"
    # 22B stripped Real-O2 Decaf ReRanker: the published run has no surviving config under rerank/; the one under
    # rerank_comprehensive/ reproduces it
    [[ -f "$f" ]] || f="$CFG/rerank_comprehensive/$SETTING/rerank_${SPLIT}_${OPT}_32_${SETTING}_${m}.yaml"
    [[ -f "$f" ]] || die "no paper config for the $m rerank of $GROUP $SETTING ${SPLIT}_${OPT}"
    RR_CFGS="$RR_CFGS $m=$f"
done

[[ -n "$MODEL_ID" ]] || MODEL_ID="$DEF_ID"
TAG="n${N_FUNCS}_s${START}"
[[ -z "$SUBSET" ]] || TAG="$(basename "$SUBSET" .txt)"
[[ -n "$OUT" ]] || OUT="ae_runs/${MODEL}_${SETTING}_${SPLIT}_${OPT}_${TAG}_${GEN}_$(date +%Y%m%d-%H%M%S)"
# inference.py appends to results.jsonl, so never reuse a run directory
if [[ "$COMPARE_ONLY" == 1 ]]; then
    [[ -s "$OUT/eval/detailed_results.jsonl" ]] || die "--compare-only needs --out with a finished evaluation"
else
    [[ ! -e "$OUT/gen/results.jsonl" ]] || die "$OUT already holds a run; pass a new --out"
fi
mkdir -p "$OUT/configs"

# 1. Write the run's input (the chosen test-set rows) and configs: copies of the paper configs with paths, subset and
#    devices changed.
"$PY" - "$OUT" "$INF_CFG" "$EVAL_CFG" "$N_FUNCS" "$START" "$SUBSET" "$GEN" "$ENDPOINT" "$MODEL_ID" "$DEVICES" \
       "$JOBS" "$SETTING" "$RERANK_ENDPOINT" $RR_CFGS <<'PY'
import os, sys, yaml
(out, inf_cfg, eval_cfg, n, start, subset, gen, endpoint, model_id, devices, jobs, setting,
 rerank_endpoint), rr_cfgs = sys.argv[1:14], sys.argv[14:]
inf = yaml.safe_load(open(inf_cfg))
assert inf["temperature"] == 0.8 and inf["top_p"] == 1.0 and inf["num_samples"] == 32, inf_cfg
src = inf["input_file"]
src = src[0] if isinstance(src, list) else src
if src.startswith("/workspaces/decompile_search/") and not os.path.exists(src):
    src = os.path.relpath(src, "/workspaces/decompile_search")
ids = ([int(l.split("\t")[0]) for l in open(subset) if l.strip()] if subset else
       list(range(int(start), int(start) + int(n))))
rows = open(src).readlines()
assert max(ids) < len(rows), "index past the end of %s" % src
with open(os.path.join(out, "input.jsonl"), "w") as f:
    f.writelines(rows[i] for i in ids)
inf.update(input_file=os.path.join(out, "input.jsonl"), output_dir=os.path.join(out, "gen"), limit=None, start_from=0,
           model_name=model_id, devices=devices)
if gen == "remote":
    # devices "": inference.py exports CUDA_VISIBLE_DEVICES=devices; the remote sampler needs no GPU
    inf.update(remote_endpoint=endpoint, devices="")
yaml.safe_dump(inf, open(os.path.join(out, "configs", "inference.yaml"), "w"), sort_keys=False)
ev = yaml.safe_load(open(eval_cfg))
ev.update(input_jsonl=os.path.join(out, "gen", "results.jsonl"), output_dir=os.path.join(out, "eval"),
          n_jobs=int(jobs), limit=None, start_from=0)
yaml.safe_dump(ev, open(os.path.join(out, "configs", "eval.yaml"), "w"), sort_keys=False)
for item in rr_cfgs:
    m, path = item.split("=", 1)
    rr = yaml.safe_load(open(path))
    rr.update(results_file=os.path.join(out, "eval", "detailed_results.jsonl"), output_dir=os.path.join(out, "rerank", m))
    if m == "vanilla":
        rr["verifier_model_path"] = "Decaf-Decompile/decaf-reranker-32b-" + setting
        if rerank_endpoint:
            rr.update(verifier_remote_endpoint=rerank_endpoint, verifier_devices=[])
        else:
            rr["verifier_devices"] = devices.split(",")
    yaml.safe_dump(rr, open(os.path.join(out, "configs", "rerank_%s.yaml" % m), "w"), sort_keys=False)
PY
N_RUN="$(wc -l < "$OUT/input.jsonl" | tr -d ' ')"

# hosted generation: one request per function and 32/max_batch_size batch (progress counts the answered requests)
GEN_REQ=0
[[ "$GEN" != remote ]] || GEN_REQ="$("$PY" -c 'import sys, yaml; c = yaml.safe_load(open(sys.argv[1])); b = c.get("max_batch_size")
print(int(sys.argv[2]) * (c["num_samples"] // b if b else 1))' "$OUT/configs/inference.yaml" "$N_RUN")"

# Each stage writes its full output (warnings, failing candidates' compiler errors, ...) to $OUT/logs/<stage>.log and
# shows a one-line progress status here (ae/logrun.sh). DECAF_VERBOSE=1 prints everything instead.
source "$REPO/ae/logrun.sh"
export PYTHONUNBUFFERED=1
step() {  # LABEL LOG REQUESTS cmd...
    if [[ "$DRY_RUN" == 1 ]]; then shift 3; echo "+ $*"; else logrun "$@"; fi
}
echo "run directory: $OUT"
echo "subset: $ROW $SETTING $SPLIT-$OPT, $N_RUN functions${SUBSET:+ from $SUBSET}, 32 samples each at T=0.8, generation: $GEN"

if [[ "$COMPARE_ONLY" != 1 ]]; then
# 2. Generate (or copy the stored generations of the same functions).
if [[ "$GEN" == stored ]]; then
    STORED_GEN="$("$PY" -c 'import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))["output_dir"])' "$INF_CFG")/results.jsonl"
    [[ -f "$STORED_GEN" ]] || STORED_GEN="${STORED_GEN#/workspaces/decompile_search/}"
    [[ -f "$STORED_GEN" ]] || die "stored generations not found: $STORED_GEN"
    echo "+ copy the rows of the same functions from $STORED_GEN to $OUT/gen/results.jsonl"
    if [[ "$DRY_RUN" != 1 ]]; then
        mkdir -p "$OUT/gen"
        "$PY" -m ae.select_rows "$OUT/input.jsonl" "$STORED_GEN" "$OUT/gen/results.jsonl"
    fi
else
    T0=$SECONDS
    step "1/3 generate" "$OUT/logs/generate.log" "$GEN_REQ" "$PY" scripts/inference.py --config_path "$OUT/configs/inference.yaml"
    GEN_SECONDS=$((SECONDS - T0))
fi

# 3. Compile, run the I/O tests and measure distances for every candidate.
step "2/3 evaluate" "$OUT/logs/evaluate.log" 0 "$PY" scripts/evaluator.py --config_path "$OUT/configs/eval.yaml"
[[ "$DRY_RUN" == 1 ]] || eval_summary "$OUT/eval/detailed_results.jsonl"

# 4. Rerank the 32 candidates.
RR_SECONDS=0
for m in $RERANK; do
    T0=$SECONDS
    step "3/3 rerank $m" "$OUT/logs/rerank_$m.log" 0 "$PY" scripts/eval_rerank.py --config "$OUT/configs/rerank_$m.yaml"
    [[ "$m" == vanilla ]] && RR_SECONDS=$((RR_SECONDS + SECONDS - T0))
done

fi  # COMPARE_ONLY

# Estimated spend on the hosted endpoints (wall time of the remote steps + the endpoint idle timeout), recorded in
# the ledger shared with the Live lab (ae/spend.py). Estimates only; the account balance is visible to the authors.
IDLE_S=${DECAF_IDLE_TIMEOUT_S:-60}
if [[ "$DRY_RUN" != 1 && "$GEN" == remote ]]; then
    "$PY" -m ae.spend add --source reproduce --model "$MODEL" --seconds $((GEN_SECONDS + IDLE_S)) || true
fi
if [[ "$DRY_RUN" != 1 && -n "$RERANK_ENDPOINT" && "$RR_SECONDS" -gt 0 ]]; then
    "$PY" -m ae.spend add --source reproduce --model reranker --seconds $((RR_SECONDS + IDLE_S)) || true
fi

# 5. Score the new run and the stored paper run on the same functions with the scan functions of make_tables.py.
[[ "$DRY_RUN" == 1 ]] && { echo "dry run: configs written to $OUT/configs, nothing executed"; exit 0; }
"$PY" - "$OUT" "$EVAL_CFG" "$SPLIT" "$OPT" "$SETTING" "$ROW" "$N_RUN" $RR_CFGS <<'PY'
import csv, json, os, sys, yaml
from scripts.make_tables import scan_eval, scan_rerank
from ae.select_rows import select_rows
(out, eval_cfg, split, opt, setting, row, n), rr_cfgs = sys.argv[1:8], sys.argv[8:]
n = int(n)
bm = "reloc_exact_match_stripped" if setting == "stripped" else "reloc_exact_match"
inp = os.path.join(out, "input.jsonl")


def stored_path(p):
    return p if os.path.exists(p) or not p.startswith("/workspaces/decompile_search/") else \
        os.path.relpath(p, "/workspaces/decompile_search")


def subset(src, dst):
    # the rows of src for this run's functions, in the order of this run's input
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    select_rows(inp, stored_path(src), dst)
    return dst


def mean_acc(path):
    # mean I/O accuracy over all candidates: a lower-variance view than N=1 (not a paper metric)
    per_row = []
    for r in map(json.loads, open(path)):
        res = list((r["results"] or {}).values())
        per_row.append(sum(bool(x.get("io_correct")) for x in res) / len(res) if res else 0.0)
    return 100 * sum(per_row) / len(per_row)


new_eval = subset(os.path.join(out, "eval", "detailed_results.jsonl"), os.path.join(out, "compare", "new_eval.jsonl"))
stored_eval = subset(os.path.join(yaml.safe_load(open(eval_cfg))["output_dir"], "detailed_results.jsonl"),
                     os.path.join(out, "compare", "stored_eval.jsonl"))

paper, paper_file = {}, {}
group, col_split = setting.capitalize(), "%s-%s" % (split.capitalize(), opt)
for c in csv.DictReader(open("ae/paper_cells.csv")):
    if (c["group"], c["split"]) == (group, col_split):
        paper.setdefault((c["row"], c["metric"]), (c["paper_value"], c["note"]))
        if c["kind"].startswith("rerank"):
            paper_file.setdefault(c["row"], os.path.join("data", c["result_file"]))
names = {"byte_dist": "Byte Dist", "log_prob": "Log Prob", "vanilla": "Decaf ReRanker"}

lines = [("N=1 (first sample)", row, scan_eval(new_eval)["1"], scan_eval(stored_eval)["1"]),
         ("Oracle@32", None, scan_eval(new_eval)["32"], scan_eval(stored_eval)["32"])]
for item in rr_cfgs:
    m, path = item.split("=", 1)
    # the stored rerank behind the paper cell (ae/paper_cells.csv), else the paper config's output
    src = paper_file.get("%s + %s" % (row, names[m])) or \
        os.path.join(stored_path(yaml.safe_load(open(path))["output_dir"]), "reranked_results.jsonl")
    stored = scan_rerank(subset(src, os.path.join(out, "compare", "stored_%s.jsonl" % m))) if os.path.exists(src) else None
    new = scan_rerank(subset(os.path.join(out, "rerank", m, "reranked_results.jsonl"),
                             os.path.join(out, "compare", "new_%s.jsonl" % m)))
    lines.append((names[m], "%s + %s" % (row, names[m]), new, stored))

print("\n%s, %s, %s: %d of 1000 functions, 32 samples per function at T=0.8" % (row, setting, col_split, n))
print("%-20s %-5s %9s %16s %16s" % ("method", "metric", "this run", "stored, same fns", "paper, all 1000"))
for name, prow, new, stored in lines:
    for metric in ("Acc", "BM", "Edit", "Comp"):
        k = bm if metric == "BM" else metric
        p, note = paper.get((prow, metric), ("--", ""))
        s = "%16.1f" % stored[k] if stored else "%16s" % "not stored"
        print("%-20s %-5s %9.1f %s %16s%s" % (name, metric, new[k], s, p, "  [%s]" % note if note else ""))
print("%-20s %-5s %9.1f %16.1f %16s" % ("mean over 32", "Acc", mean_acc(new_eval), mean_acc(stored_eval), "--"))
print("\nAcc, BM, Comp: higher is better. Edit: normalized C edit distance x100, lower is better.")
print("With %d functions one function is %.1f points." % (n, 100.0 / n))
print("Sampling is stochastic: a fresh run differs from the stored run by sampling noise; N=1 (one T=0.8 sample) is")
print("the noisiest line. ae/README.md (section 'Decaf-22B with reranking') lists the spread we measured over repeated runs.")
PY

if [[ "$GEN" == remote || -n "$RERANK_ENDPOINT" ]]; then echo; "$PY" -m ae.spend show | tail -1 || true; fi
