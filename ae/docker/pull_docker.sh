#!/usr/bin/env bash
# Download the ready-made Docker image (instead of building it) and name it decaf-ae:cpu or decaf-ae:gpu.
#   ae/docker/pull_docker.sh cpu      everything except running models on your own GPUs (about 5.3 GB)
#   ae/docker/pull_docker.sh gpu      the cpu image plus vLLM, only needed for --local runs (about 14.8 GB)
set -euo pipefail
REPO="${DECAF_IMAGE_REPO:-docker.io/alexshypula/decompile_search}"
KIND="${1:-cpu}"
[[ "$KIND" == cpu || "$KIND" == gpu ]] || { echo "usage: $0 cpu|gpu" >&2; exit 2; }
docker pull "$REPO:decaf-ae-$KIND"
docker tag "$REPO:decaf-ae-$KIND" "decaf-ae:$KIND"
echo "ready: decaf-ae:$KIND"
