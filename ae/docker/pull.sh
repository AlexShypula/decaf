#!/usr/bin/env bash
# Pull the prebuilt artifact-evaluation image instead of building it, and tag it as the build scripts would.
#   ae/docker/pull.sh cpu      -> decaf-ae:cpu   (about 5.3 GB; everything except local GPU inference)
#   ae/docker/pull.sh gpu      -> decaf-ae:gpu   (the CPU image plus vLLM, for --local runs)
set -euo pipefail
KIND="${1:-cpu}"
[[ "$KIND" == cpu || "$KIND" == gpu ]] || { echo "usage: $0 cpu|gpu" >&2; exit 2; }
REMOTE="${DECAF_IMAGE_REPO:-docker.io/alexshypula/decompile_search}:decaf-ae-$KIND"
docker pull "$REMOTE"
docker tag "$REMOTE" "decaf-ae:$KIND"
echo "pulled $REMOTE as decaf-ae:$KIND ($(docker image inspect "decaf-ae:$KIND" --format '{{.Id}}'))"
