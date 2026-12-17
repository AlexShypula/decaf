#!/usr/bin/env bash
# Build the CPU artifact-evaluation image from the repo root.
#   ae/docker/build.sh [tag]            default tag decaf-ae:cpu
# Extra docker build options can be passed in EXTRA, e.g. EXTRA="--no-cache" or EXTRA="--cpuset-cpus=0-15".
# A cold build takes about 25 min (most of it apt from snapshot.ubuntu.com) and the image is about 5.3 GB.
set -euo pipefail
TAG="${1:-decaf-ae:cpu}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
t0=$(date +%s)
# shellcheck disable=SC2086
nice -n 15 docker build ${EXTRA:-} --progress=plain -f ae/docker/Dockerfile.cpu -t "$TAG" .
echo "built $TAG in $(( $(date +%s) - t0 )) s, $(docker image inspect "$TAG" --format '{{.Size}}') bytes"
