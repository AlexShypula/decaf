# Sourced by ae/run_subset.sh and ae/run_clang_subset.sh. Runs one stage with its full output in a log file and shows
# a one-line progress status on the terminal instead (stage, done/total, time left). DECAF_VERBOSE=1 shows everything.
#
#   logrun LABEL LOGFILE REQUESTS cmd...
#
# REQUESTS > 0: progress = answered requests to a hosted model (httpx "HTTP Request: POST ... 200" log lines) out of
# REQUESTS; otherwise the last tqdm progress bar in the log.

_fmt_s() { local s=$1; if (( s >= 3600 )); then printf '%dh%02dm' $((s / 3600)) $((s % 3600 / 60)); else printf '%dm%02ds' $((s / 60)) $((s % 60)); fi; }

# last tqdm bar in the log, as "desc: a/b (p%), about T left"
_tqdm_status() {
    tail -c 20000 "$1" 2>/dev/null | tr '\r' '\n' | LC_ALL=C grep -aE '\| *[0-9]+/[0-9]+ \[' | tail -n 1 |
        LC_ALL=C sed -E 's/^(.{0,60}).*: *([0-9]+)%\|[^|]*\| *([0-9]+\/[0-9]+) \[([^<]*)<([^,]*).*/\1: \3 (\2%), about \5 left/' |
        LC_ALL=C sed -E 's/^[[:space:]]+//'
}

logrun() {
    local label="$1" log="$2" total="$3"; shift 3
    echo "+ $*"
    mkdir -p "$(dirname "$log")"
    if [[ "${DECAF_VERBOSE:-0}" == 1 ]]; then
        echo "[$label] full output below and in $log"
        "$@" 2>&1 | tee "$log"
        return "${PIPESTATUS[0]}"
    fi
    echo "[$label] full output: $log"
    local t0=$SECONDS pid st=0 status="" t_first=0 n=0 last_print=0 cols
    # own process group, so Ctrl+C can stop the stage with all of its worker processes
    if [[ "$(type -t "$1")" == file ]] && command -v setsid >/dev/null; then setsid "$@" > "$log" 2>&1 &
    else "$@" > "$log" 2>&1 & fi
    pid=$!
    trap 'kill -TERM -- -'"$pid"' 2>/dev/null || kill -TERM '"$pid"' 2>/dev/null; echo; echo "[stopped] '"$label"'; log: '"$log"'"; exit 130' INT TERM
    cols=$(tput cols 2>/dev/null || echo 120); (( cols > 20 )) || cols=120
    while kill -0 "$pid" 2>/dev/null; do
        sleep 2
        local el=$((SECONDS - t0))
        if (( total > 0 )); then
            n=$(LC_ALL=C grep -ac 'HTTP Request: POST .*completions "HTTP/[0-9.]* 200' "$log" 2>/dev/null || true)
            n=${n:-0}
            if (( n == 0 )); then
                status="waiting for the hosted model's first answer ($(_fmt_s "$el"); a cold start takes 2-10 min)"
            else
                (( t_first > 0 )) || t_first=$el
                status="$n/$total functions ($((100 * n / total))%), $(_fmt_s "$el") elapsed"
                if (( n > 1 && n < total )); then
                    status="$status, about $(_fmt_s $(( (el - t_first) * (total - n) / (n - 1) ))) left"
                fi
            fi
        else
            status="$(_tqdm_status "$log" || true)"
            status="${status:-starting}, $(_fmt_s "$el") elapsed"
        fi
        if [[ -t 1 ]]; then
            printf '\r\033[K%s' "[$label] ${status:0:$((cols - ${#label} - 4))}"
        elif (( el - last_print >= 60 )); then
            echo "[$label] $status"; last_print=$el
        fi
    done
    wait "$pid" || st=$?
    trap - INT TERM
    if [[ -t 1 ]]; then printf '\r\033[K'; fi
    if (( st == 0 )); then
        echo "[$label] done in $(_fmt_s $((SECONDS - t0)))"
    else
        echo "[$label] FAILED (exit $st) after $(_fmt_s $((SECONDS - t0))). Last lines of $log:" >&2
        tail -n 15 "$log" >&2
    fi
    return "$st"
}

# one line per evaluation file: how many candidates compiled, linked, ran and passed every I/O test
eval_summary() {
    "${PY:-python}" - "$1" <<'PY' || true
import json, sys
c = dict(n=0, compile=0, link=0, run=0, io=0)
for line in open(sys.argv[1]):
    for r in (json.loads(line).get("results") or {}).values():
        t = lambda k: str(r.get(k)).lower() == "true"
        c["n"] += 1; c["compile"] += t("compilation_failed"); c["link"] += t("compile_and_link_failed")
        c["run"] += t("run_failed"); c["io"] += t("io_correct")
print("candidates: %(n)d, compilation failed %(compile)d, compile+link failed %(link)d, run failed %(run)d, "
      "all I/O tests passed %(io)d (normal for sampled candidates; details in the evaluator log)" % c)
PY
}
