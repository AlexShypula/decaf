#!/usr/bin/env bash
# Start/stop the live decompilation demo. Run from anywhere inside the repo checkout (e.g. in the container).
#   bash ae/explorer/live_ctl.sh start-vllm              # local vLLM: Decaf-1.3B on GPU $GPU_13 (:8801), Decaf-6.7B on GPU $GPU_67 (:8802)
#   bash ae/explorer/live_ctl.sh start-app [live.py args] # Live lab on the hosted endpoints in ae/endpoints.env (default);
#                                                         # add --local to use the local vLLM servers of start-vllm
#   bash ae/explorer/live_ctl.sh status | stop            # stop kills only the processes this script started
# Env: PY (python, default: python or python3 on PATH), GPU_13 / GPU_67 (default 0 / 1), M13 / M67 (model id or local dir),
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
mkdir -p "$LOGS"

serve() {  # name gpu port model
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$2 setsid nohup "$VLLM" serve "$4" \
    --served-model-name "$1" --host 127.0.0.1 --port "$3" \
    --max-model-len 4096 --gpu-memory-utilization 0.85 --generation-config vllm \
    > "$LOGS/vllm_$1.log" 2>&1 < /dev/null &
  echo "vllm_$1 $!" >> "$PIDS"
}

case "${1:-}" in
  start-vllm)
    serve decaf-1.3b "${GPU_13:-0}" 8801 "$M13"
    serve decaf-6.7b "${GPU_67:-1}" 8802 "$M67"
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
  *) echo "usage: $0 start-vllm|start-app [--local] [live.py args]|stop|status"; exit 1 ;;
esac
