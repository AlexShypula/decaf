#!/usr/bin/env bash
# Start/stop the live decompilation demo. Run from anywhere inside the repo checkout (e.g. in the container).
#   bash ae/explorer/live_ctl.sh start-vllm              # local vLLM: Decaf-1.3B on GPU $GPU_13 (:8801), Decaf-6.7B on GPU $GPU_67 (:8802)
#   bash ae/explorer/live_ctl.sh start-vllm 1.3b         # one model only: 1.3b, 6.7b or 22b (22B on GPU(s) $GPU_22, :8803;
#                                                         # GPU_22=0,1 runs it tensor-parallel over two GPUs)
#   bash ae/explorer/live_ctl.sh start-app [live.py args] # Live lab on the hosted endpoints in ae/endpoints.env (default);
#                                                         # add --local to use the local vLLM servers of start-vllm
#   bash ae/explorer/live_ctl.sh status | stop            # stop kills only the processes this script started
# Env: PY (python, default: python or python3 on PATH), GPU_13 / GPU_67 / GPU_22 (default 0 / 1 / 0), M13 / M67 / M22 (model id
#      or local dir), GPU_MEM (fraction of each GPU vLLM may use, default 0.85),
#      LIVE_PORT (default 8776), LIVE_HOST (default 127.0.0.1; 0.0.0.0 inside a container with a published port).
set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT=$(pwd)
LOGS=$ROOT/ae/explorer/logs
PIDS=$LOGS/pids.txt
PY=${PY:-$(command -v python || command -v python3 || echo python)}
VLLM=$(dirname "$PY")/vllm
M13=${M13:-Decaf-Decompile/decaf-gen-1.3b}
M67=${M67:-Decaf-Decompile/decaf-gen-6.7b}
M22=${M22:-Decaf-Decompile/decaf-gen-22b}
mkdir -p "$LOGS"

serve() {  # name gpu(s) port model; tensor parallel over the GPUs listed (e.g. 0,1)
  local tp; tp=$(echo "$2" | tr ',' '\n' | grep -c .)
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$2 setsid nohup "$VLLM" serve "$4" \
    --served-model-name "$1" --host 127.0.0.1 --port "$3" --tensor-parallel-size "$tp" \
    --max-model-len 4096 --gpu-memory-utilization "${GPU_MEM:-0.85}" --generation-config vllm \
    > "$LOGS/vllm_$1.log" 2>&1 < /dev/null &
  echo "vllm_$1 $!" >> "$PIDS"
  echo "starting $1 on GPU $2, port $3 (log: ae/explorer/logs/vllm_$1.log; up in about a minute)"
}

case "${1:-}" in
  start-vllm)
    case "${2:-both}" in
      both) serve decaf-1.3b "${GPU_13:-0}" 8801 "$M13"; serve decaf-6.7b "${GPU_67:-1}" 8802 "$M67" ;;
      1.3b) serve decaf-1.3b "${GPU_13:-0}" 8801 "$M13" ;;
      6.7b) serve decaf-6.7b "${GPU_67:-1}" 8802 "$M67" ;;
      22b)  serve decaf-22b "${GPU_22:-0}" 8803 "$M22" ;;
      *) echo "start-vllm: model must be 1.3b, 6.7b or 22b (none: 1.3b and 6.7b)"; exit 1 ;;
    esac
    ;;
  start-app)
    shift
    CUDA_VISIBLE_DEVICES="" PYTHONPATH=$ROOT:$ROOT/src/idioms setsid nohup nice -n 5 "$PY" ae/explorer/live.py \
      --host "${LIVE_HOST:-127.0.0.1}" --port "${LIVE_PORT:-8776}" "$@" > "$LOGS/live_app.log" 2>&1 < /dev/null &
    echo "live_app $!" >> "$PIDS"
    ;;
  stop)
    # setsid made each process a group leader, so kill the whole group
    [ -f "$PIDS" ] && while read -r name pid; do kill -- -"$pid" 2>/dev/null && echo "stopped $name ($pid)"; done < "$PIDS"
    : > "$PIDS"
    ;;
  status)
    [ -f "$PIDS" ] && while read -r name pid; do
      if kill -0 "$pid" 2>/dev/null; then echo "$name $pid alive"; else echo "$name $pid dead"; fi; done < "$PIDS"
    ;;
  *) echo "usage: $0 start-vllm [1.3b|6.7b|22b] | start-app [--local] [live.py args] | stop | status"; exit 1 ;;
esac
