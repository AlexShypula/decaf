#!/usr/bin/env bash
# Entrypoint of the artifact-evaluation images. The ExeBench harness (headers and test wrappers the evaluator
# compiles against) lives in /opt/exebench. The README mounts the reviewer's data folder over data/, which would
# hide data/exebench, so link it into the mounted folder when it is missing.
link=/workspaces/decompile_search/data/exebench
if [[ ! -e "$link" && -w "$(dirname "$link")" ]]; then
    ln -s /opt/exebench "$link" 2>/dev/null || true
fi
# With --user $(id -u):$(id -g) the uid usually has no name in the image; give it one so the prompt and tools that
# look up the user name (whoami, ssh, some Python libraries) work.
if ! whoami >/dev/null 2>&1 && [[ -w /etc/passwd ]]; then
    echo "decaf:x:$(id -u):$(id -g):decaf:/home/decaf:/bin/bash" >> /etc/passwd
fi
if ! getent group "$(id -g)" >/dev/null 2>&1 && [[ -w /etc/group ]]; then
    echo "decaf:x:$(id -g):" >> /etc/group
fi
exec "$@"
