#!/usr/bin/env bash
# One command per paper result, for artifact evaluation. Run inside the container from the repo root.
#
#   ae/reproduce.sh tables        every cell of Tables III-VIII from the stored outputs          (CPU, ~2 min)
#   ae/reproduce.sh 22b           Decaf-22B + reranking, fresh run                              (endpoints + CPU)
#   ae/reproduce.sh llm4d         LLM4Decompile + reranking, fresh run                          (endpoints + CPU)
#   ae/reproduce.sh 1.3b          Decaf-1.3B + Byte Dist / Log Prob, fresh run                  (endpoint + CPU)
#   ae/reproduce.sh clang         Table VIII: stored 22B candidates recompiled with clang, reranked (endpoint + CPU)
#   ae/reproduce.sh juliet        Table V (Juliet / CodeQL), all 238 functions                   (CPU, ~9 min)
#   ae/reproduce.sh juliet-quick  Juliet on 20 functions: checks the pipeline, not the numbers  (CPU, ~2 min)
#   ae/reproduce.sh endpoints     which endpoint variables are set (the key shows its last 4 characters only)
#
# Options for 22b, llm4d, 1.3b, clang (default: all 1,000 functions of stripped Real-O2, ~95-130 h on 8 cores per model;
# clang takes --setting and --split only, since Table VIII is O2):
#          --subset N        N functions drawn at random instead of all 1,000 (--subset 50: ~5-6 h on 8 cores)
#          --seed S          seed of the draw (default 0; seed 0 on stripped Real-O2 is the list of our own runs)
#          --setting stripped|unstripped   --split real|synth   --opt O2|O0     (default stripped real O2)
#          -j, --jobs N      CPU worker processes for compiling and testing (default: all cores, nproc)
#          --local DEVICES   generate (and run the Decaf ReRanker) on local GPUs instead of the hosted endpoints
#          --dry-run         print what would run
# Hosted endpoints: put the endpoints.env file from the HotCRP submission in the data folder (data/endpoints.env)
# or at ae/endpoints.env, or point DECAF_ENDPOINTS_FILE at it. Its format is in ae/endpoints.env.example. Variables already set in the environment win.
set -euo pipefail

TARGET="${1:-}"; shift || true
LOCAL=""; DRY=""; NSUB=""; SEED=0; SETTING=stripped; SPLIT=real; OPT=O2; JOBS_ARG=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --local) LOCAL="$2"; shift 2 ;;
        --dry-run) DRY="--dry-run"; shift ;;
        --subset) NSUB="$2"; shift 2 ;;
        --seed) SEED="$2"; shift 2 ;;
        --setting) SETTING="$2"; shift 2 ;;
        --split) SPLIT="$2"; shift 2 ;;
        --opt) OPT="$2"; shift 2 ;;
        -j|--jobs) JOBS_ARG="$2"; shift 2 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
DATA="${DECAF_DATA_ROOT:-$REPO/data}"
JOBS="${JOBS_ARG:-${JOBS:-$(nproc)}}"
ENDPOINTS_FILE="${DECAF_ENDPOINTS_FILE:-$REPO/ae/endpoints.env}"
# inside the container, the mounted data folder keeps the file across container restarts
[[ -n "${DECAF_ENDPOINTS_FILE:-}" || -f "$ENDPOINTS_FILE" || ! -f "$DATA/endpoints.env" ]] || ENDPOINTS_FILE="$DATA/endpoints.env"
KEY_FROM_ENV="${REMOTE_ENDPOINT_API_KEY:+1}"
# read KEY=VALUE lines (no shell evaluation); the environment takes precedence
if [[ -f "$ENDPOINTS_FILE" ]]; then
    while IFS= read -r line || [[ -n "$line" ]]; do
        [[ "$line" =~ ^[[:space:]]*(DECAF_ENDPOINT_[A-Z0-9_]+|REMOTE_ENDPOINT_API_KEY)[[:space:]]*=[[:space:]]*(.*)$ ]] || continue
        k="${BASH_REMATCH[1]}"; v="${BASH_REMATCH[2]}"
        v="${v%"${v##*[![:space:]]}"}"; v="${v#\"}"; v="${v%\"}"; v="${v#\'}"; v="${v%\'}"
        [[ -n "${!k:-}" ]] || export "$k=$v"
    done < "$ENDPOINTS_FILE"
fi
need() {
    [[ -n "$DRY" || -n "${!1:-}" ]] && return
    echo "error: $1 is not set. Put the endpoints.env file from HotCRP at data/endpoints.env (ae/README.md, 'Set up the endpoints file')," >&2
    echo "       or run on local GPUs with --local DEVICES." >&2
    exit 1
}

# generation on the hosted endpoint named by $1 (or local GPUs with --local); sets GEN and RR
# The wrong environment gets a one-line explanation instead of a stack trace (DECAF_SKIP_ENV_CHECK=1 skips this).
check_env() {
    [[ "${DECAF_SKIP_ENV_CHECK:-0}" == 1 ]] && return
    if [[ ! -d /opt/exebench || ! -x /opt/ghidra/support/analyzeHeadless ]]; then
        echo "error: run this inside the Decaf container: see ae/README.md, 'Get the container' and 'Start the container'." >&2
        exit 1
    fi
    if [[ ! -d "$DATA/exebench_mining" ]]; then
        echo "error: no data in $DATA. Start the container with your data directory mounted:" >&2
        echo "       docker run ... -v \"\$DATA_DIR\":/workspaces/decompile_search/data ... (ae/README.md, 'Download the data')." >&2
        exit 1
    fi
    [[ -n "$LOCAL" && -z "$DRY" ]] || return 0
    if ! python -c 'import importlib.util, sys; sys.exit(importlib.util.find_spec("vllm") is None)' 2>/dev/null; then
        echo "error: --local needs the GPU image: ae/docker/pull_docker.sh gpu, then docker run --gpus all ... decaf-ae:gpu bash" >&2
        echo "       (ae/README.md, 'Local GPUs'). Without --local the run uses the hosted endpoints." >&2
        exit 1
    fi
    if ! nvidia-smi -L > /dev/null 2>&1; then
        echo "error: --local found no GPU in the container. Start it with docker run --gpus all ... decaf-ae:gpu bash." >&2
        exit 1
    fi
}
case "$TARGET" in tables|llm4d|22b|1.3b|clang|juliet|juliet-quick) check_env ;; esac

GEN=(); RR=()
setup_gen() {
    if [[ -n "$LOCAL" ]]; then GEN=(--gen local --devices "$LOCAL"); return; fi
    need "$1"; need REMOTE_ENDPOINT_API_KEY
    GEN=(--gen remote --endpoint "${!1:-<$1>}")
    if [[ "${2:-}" == reranker ]]; then
        local rv=DECAF_ENDPOINT_RERANKER
        [[ "$SETTING" == unstripped ]] && rv=DECAF_ENDPOINT_RERANKER_UNSTRIPPED
        need "$rv"
        RR=(--rerank-endpoint "${!rv:-<$rv>}")
    fi
}
run() { echo "+ $*"; "$@"; }

case "$TARGET" in
    tables)
        [[ -n "$DRY" ]] && { echo "+ python scripts/make_tables.py --data-root $DATA --out ae/tables"; exit 0; }
        echo "+ python scripts/make_tables.py --data-root $DATA --out ae/tables > /dev/null"
        mkdir -p ae/tables
        python scripts/make_tables.py --data-root "$DATA" --out ae/tables > /dev/null
        echo; python ae/print_tables.py ae/tables
        cat <<'EOF'
These are the recomputed values of Tables III to VIII and the numbers quoted in the text; compare them with the paper.
Each table with the paper value next to every cell: ae/tables/<table>.csv.
Details: ae/README.md, "Differences from the submitted paper".
EOF
        ;;
    llm4d|22b|1.3b)
        [[ "$SETTING" =~ ^(stripped|unstripped)$ && "$SPLIT" =~ ^(real|synth)$ && "$OPT" =~ ^(O0|O2)$ ]] || \
            { echo "error: --setting stripped|unstripped, --split real|synth, --opt O0|O2" >&2; exit 2; }
        if [[ -n "$NSUB" ]]; then
            SUBFILE="ae_runs/subsets/${SETTING}_${SPLIT}_${OPT}_${NSUB}_seed${SEED}.txt"
            python ae/draw_subset.py "$SETTING" "$SPLIT" "$OPT" "$NSUB" "$SEED" "$SUBFILE" > /dev/null
            SEL=(--subset "$SUBFILE")
        else
            SEL=(--start 0 --n 1000)
        fi
        case "$TARGET" in
            22b) ep=DECAF_ENDPOINT_22B ;; llm4d) ep=DECAF_ENDPOINT_LLM4D ;; 1.3b) ep=DECAF_ENDPOINT_1_3B ;;
        esac
        RERANK="byte_dist log_prob"
        if [[ "$TARGET" == 1.3b ]]; then
            setup_gen "$ep"
        elif [[ "$SETTING" == unstripped && -z "$LOCAL" && -z "${DECAF_ENDPOINT_RERANKER_UNSTRIPPED:-}" && -z "$DRY" ]]; then
            # unstripped runs need the unstripped reranker (DECAF_ENDPOINT_RERANKER_UNSTRIPPED); without it, skip that line
            setup_gen "$ep"
            echo "note: DECAF_ENDPOINT_RERANKER_UNSTRIPPED is not set, so this unstripped run skips the Decaf ReRanker (use --local for it)."
        else
            setup_gen "$ep" reranker; RERANK="byte_dist log_prob vanilla"
        fi
        run ae/run_subset.sh --model "$TARGET" --setting "$SETTING" --split "$SPLIT" --opt "$OPT" "${SEL[@]}" \
            "${GEN[@]}" --rerank "$RERANK" "${RR[@]}" --jobs "$JOBS" $DRY
        [[ -n "$DRY" ]] || { echo; echo "Look at: 'this run' vs 'stored, same fns'. With --subset 50: reranked and Oracle Acc within about 6 points,"
        echo "N=1 within about 20, and Decaf ReRanker Acc far above N=1 Acc (ae/README.md, section 'Decaf-22B with reranking')."; } ;;
    clang)
        # Table VIII: the stored Decaf-22B candidates recompiled with clang -O2/-Os and reranked; no generator runs
        [[ "$SETTING" =~ ^(stripped|unstripped)$ && "$SPLIT" =~ ^(real|synth)$ && "$OPT" == O2 ]] || \
            { echo "error: clang takes --setting stripped|unstripped and --split real|synth (Table VIII is O2 only)" >&2; exit 2; }
        SUBFILE="ae_runs/subsets/${SETTING}_${SPLIT}_O2_${NSUB:-1000}_seed${SEED}.txt"
        python ae/draw_subset.py "$SETTING" "$SPLIT" O2 "${NSUB:-1000}" "$SEED" "$SUBFILE" > /dev/null
        if [[ -n "$LOCAL" ]]; then
            RR=(--devices "$LOCAL")
        else
            need DECAF_ENDPOINT_RERANKER; need REMOTE_ENDPOINT_API_KEY
            RR=(--rerank-endpoint "${DECAF_ENDPOINT_RERANKER:-<DECAF_ENDPOINT_RERANKER>}")
        fi
        run ae/run_clang_subset.sh --setting "$SETTING" --split "$SPLIT" --subset "$SUBFILE" "${RR[@]}" --jobs "$JOBS" $DRY
        ;;
    endpoints)
        # which endpoint variables are set, without printing the key; sends no request
        if [[ -f "$ENDPOINTS_FILE" ]]; then echo "endpoints file: $ENDPOINTS_FILE"
        else echo "endpoints file: none (looked for ae/endpoints.env and data/endpoints.env)"; fi
        for k in DECAF_ENDPOINT_22B DECAF_ENDPOINT_LLM4D DECAF_ENDPOINT_1_3B DECAF_ENDPOINT_RERANKER \
                 DECAF_ENDPOINT_RERANKER_UNSTRIPPED REMOTE_ENDPOINT_API_KEY; do
            v="${!k:-}"
            if [[ -z "$v" ]]; then printf '  %-36s NOT SET\n' "$k"
            elif [[ "$k" == REMOTE_ENDPOINT_API_KEY ]]; then
                printf '  %-36s set, ends in %s%s\n' "$k" "${v: -4}" "${KEY_FROM_ENV:+ (from the environment, not the file)}"
            else printf '  %-36s set\n' "$k"; fi
        done ;;
    juliet)
        [[ -n "$DRY" ]] && { echo "+ ae/run_juliet.sh"; exit 0; }
        run ae/run_juliet.sh
        echo; echo "Expected last line:  MATCHES the paper" ;;
    juliet-quick)
        [[ -n "$DRY" ]] && { echo "+ ae/run_juliet.sh --subset 20"; exit 0; }
        run ae/run_juliet.sh --subset 20 ;;
    *)
        sed -n '2,21p' "$0"; exit 2 ;;
esac
