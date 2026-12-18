#!/bin/bash
# Installation check of the CPU image. Runs inside the container and needs no network and no data mounts:
#   docker run --rm --network none decaf-ae:cpu ae/docker/install_check.sh
# Prints "INSTALL CHECK OK" and exits 0 if every check passed.
cd /workspaces/decompile_search
FAILED=""
check() { local name="$1"; shift; if "$@"; then echo "ok   $name"; else echo "FAIL $name"; FAILED="$FAILED $name"; fi; }

echo "== versions"
gcc --version | head -1; clang --version | head -1; objdump --version | head -1
llvm-readobj-19 --version | grep -i version; java -version 2>&1 | head -1
python --version; codeql version 2>&1 | head -1; gh codeql version 2>&1 | head -1
check ghidra test -x /opt/ghidra/support/analyzeHeadless
echo "== env"; echo "GHIDRA_INSTALL_DIR=$GHIDRA_INSTALL_DIR TMP_ROOT=$TMP_ROOT PYTHONPATH=$PYTHONPATH"
check exebench_harness test -d data/exebench/exebench

echo "== imports"
check imports python - <<'EOF'
import importlib, sys
bad = 0
for m in ["src.utils.exebench", "src.utils.byte_dist", "src.utils.c_code_dist", "src.utils.asm_dist",
          "scripts.driver", "scripts.evaluator", "scripts.eval_rerank", "src.models.vllm_sampler",
          "idioms.prepare", "idioms.evaluator", "idioms.data.dataset"]:
    try:
        importlib.import_module(m); print("OK  ", m)
    except BaseException as e:
        bad += 1; print("FAIL", m, "->", type(e).__name__, str(e).splitlines()[0] if str(e) else "")
import torch; print("torch", torch.__version__, "cuda", torch.cuda.is_available())
sys.exit(1 if bad else 0)
EOF

echo "== ghidra exporter on a tiny binary"
mkdir -p /tmp/smk && cd /tmp/smk
printf 'int add(int a,int b){return a+b;}\nint main(){return add(1,2)-3;}\n' > src.c && gcc -O0 -o t src.c
# the exporter writes ./t.c (decompiled C) and its header
time timeout 600 /workspaces/decompile_search/src/GhidraFunctionCPPExporter/export.bash /tmp/smk/t > export.out 2>&1
check ghidra_export grep -q "add" t.c
tail -3 export.out; head -15 t.c 2>/dev/null
cd /workspaces/decompile_search

echo "== evaluator: 2 functions x 6 stored Decaf-1.3B samples, compared with the stored paper evaluation"
time python scripts/evaluator.py --config_path ae/docker/smoke_data/eval.yaml > /tmp/smoke_eval.log 2>&1
check evaluator_run test -s /tmp/smoke_eval/detailed_results.jsonl || tail -20 /tmp/smoke_eval.log
check evaluator_matches_stored python ae/docker/smoke_data/check.py /tmp/smoke_eval/detailed_results.jsonl

echo "== pytest: fast files + 3 compile/Ghidra/run tests from test_exebench_io"
check pytest_fast python -m pytest -q -p no:cacheprovider tests/utils/test_c_code_dist.py tests/utils/test_byte_dist.py \
  tests/utils/test_asm_canonicalization.py tests/utils/test_asm_augmentation.py
check pytest_io python -m pytest -q -p no:cacheprovider --tb=short tests/utils/test_exebench_io.py \
  -k "test_comprehensive_evaluate_method_all_data or test_compare_outputs_io_identical or test_multiprocessing_consistency"

if [ -z "$FAILED" ]; then echo "INSTALL CHECK OK"; else echo "INSTALL CHECK FAILED:$FAILED"; exit 1; fi
