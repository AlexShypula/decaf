#!/usr/bin/env bash
# Entrypoint of the artifact-evaluation images. The ExeBench harness (headers and test wrappers the evaluator
# compiles against) lives in /opt/exebench. The README mounts the reviewer's data folder over data/, which would
# hide data/exebench, so link it into the mounted folder when it is missing.
link=/workspaces/decompile_search/data/exebench
if [[ ! -e "$link" && -w "$(dirname "$link")" ]]; then
    ln -s /opt/exebench "$link" 2>/dev/null || true
fi
exec "$@"
