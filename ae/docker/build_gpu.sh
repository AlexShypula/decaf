#!/usr/bin/env bash
# Build the GPU artifact-evaluation image (ae/docker/Dockerfile.gpu) on top of the CPU image.
#   ae/docker/build_gpu.sh [tag]        default tag decaf-ae:gpu
set -euo pipefail
TAG="${1:-decaf-ae:gpu}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
docker image inspect decaf-ae:cpu > /dev/null 2>&1 || ae/docker/build.sh decaf-ae:cpu
t0=$(date +%s)
# the GPU layer needs no build context
# shellcheck disable=SC2086
nice -n 15 docker build ${EXTRA:-} --progress=plain -t "$TAG" - < ae/docker/Dockerfile.gpu
echo "built $TAG in $(( $(date +%s) - t0 )) s, $(docker image inspect "$TAG" --format '{{.Size}}') bytes"
