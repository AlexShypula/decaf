# Ceiling pipeline — run instructions

Everything through `prepare` is already done and on disk. Pick up from
`infer` on your GPU host, then run `analysis` anywhere with `gh codeql`
installed.

---

## (a) CPU host — already done in this session

- Compiled binaries:  `data/downstream/juliet-test-suite-c/bin_subset_ceiling/`  (416 binaries built + stripped)
- Generated config:   `configs/decaf_batch_juliet_ceiling.yaml`
- Prepare (Ghidra):   `data/downstream/juliet-test-suite-c/batch_output_ceiling/per_binary/`  (417 extractions)

## (b) GPU host — run the expensive stages

Before running, edit `configs/decaf_batch_juliet_ceiling.yaml` if your GPU
topology differs from the template — the fields to check:

```yaml
inference_devices: "4,5,6,7"      # e.g. change to "0,1" if 2 GPUs
tensor_parallel_size: 4           # match number of devices
verifier_devices: "4,5,6,7"
```

Then:

```bash
cd /workspaces/decompile_search
PYTHONPATH=. python3 -m scripts.decompeval.ceiling_pipeline \
    --subset-name ceiling \
    --skip-compile --skip-generate-config --skip-prepare --skip-analysis
```

Runs: `infer` → `evaluate` → `rerank` → `merge`.
The `infer` stage is the long one
(`LLM4Binary/llm4decompile-22b-v2`, 32 samples per function, 416 binaries).

## (c) Analysis — run back on CPU (or anywhere with gh codeql)

```bash
cd /workspaces/decompile_search
PYTHONPATH=. python3 -m scripts.decompeval.ceiling_pipeline \
    --subset-name ceiling \
    --skip-compile --skip-generate-config --skip-prepare \
    --skip-infer --skip-evaluate --skip-rerank --skip-merge
```

Outputs land under:
`data/downstream/juliet-test-suite-c/bin_subset_ceiling_O0_stripped_experiments/`

Including `comparison.md` with per-method / recovery-ratio numbers.

## Individual stage fallback (if a stage fails mid-run)

`ceiling_pipeline.py` is idempotent per stage — re-running with the stage
un-skipped resumes from where it left off. Each stage can also be invoked
directly against the generated config:

```bash
PYTHONPATH=. python3 scripts/decaf_batch_pipeline.py \
    --config configs/decaf_batch_juliet_ceiling.yaml \
    --stage infer        # or: prepare | evaluate | rerank | merge
```
