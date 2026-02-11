# Decaf: Decompilation with Automatic Feedback

## Artifact Repository

This repository contains the code, configurations, and scripts for reproducing the experiments in our paper.

> **Note:** Models are hosted on HuggingFace under an anonymized account due to size (~83GB Decaf-Gen, ~120GB Decaf-ReRanker). The provided download script will allow downloading of the data and models. We request reviewers not access commit history or external links to prevent deanonymization.

---

## Environment Setup

We recommend opening the repository as a **Dev Container** in VS Code.

1. Edit `.devcontainer/devcontainer.json` to mount your storage directory on the host machine.
2. After building the container, run `.devcontainer/conda_install.sh` to install all dependencies.
3. A `HF_TOKEN` from HuggingFace will need to be created and added to the environment and the `.dotenv` file in the project to authorize HuggingFace.

---

## Key Scripts

| Script | Description |
|--------|-------------|
| `scripts/download.sh` | Download models and data from HuggingFace |
| `scripts/inference.py` | LLM inference (vLLM) to sample from the LLMs for decompilation |
| `scripts/evaluator.py` | Evaluation for LLM generated decompilations: compilation, execution, edit distance, etc. |
| `scripts/eval_rerank.py` | Reranking using the different reranking methodologies |
| `scripts/eval_rerank_comprehensive.py` | Comprehensive reranking evaluation with neural reranker |
| `src/utils/exebench.py` | Core utility for compiling, executing, disassembling, and evaluating ExeBench examples |
| `src/training/trainer.py` | Supervised Fine-Tuning training |

---

## Experiment Drivers

The `scripts/merged_test_set_experiments/` directory contains shell scripts for running all experiment configurations across the different models evaluated for inference, evaluation, and reranking.

---

## Configurations

| Directory | Description |
|-----------|-------------|
| `configs/test_experiments/` | Inference, evaluation, and reranking configs |

---

## Testing

To verify the environment setup, run:

```bash
pytest tests/ --ignore=tests/models/ -v
```

This validates core functionality (compilation, execution, distance metrics) without requiring GPU resources.

---

## Reproduce

1. **Download models and data:**
   ```bash
   ./scripts/download.sh --all
   ```
   This fetches:
   - **Decaf-Gen-22b** — LLM generator model
   - **Decaf-ReRanker-32b-stripped** — Neural reranker for stripped binaries
   - **Decaf-ReRanker-32b-unstripped** — Neural reranker for unstripped binaries
   - **Test sets** — Real and Synth evaluation datasets

2. **Run experiments:** Execute the appropriate driver scripts in `scripts/merged_test_set_experiments/` or manually run the scripts with affiliated configs. For example:
   ```bash
   # Run inference for our model (n=32 samples)
   bash scripts/merged_test_set_experiments/ours_base_v2_n32_inference.sh

   # Run evaluation
   bash scripts/merged_test_set_experiments/ours_base_v2_n32_eval.sh

   # Run comprehensive reranking
   bash scripts/merged_test_set_experiments/ours_base_v2_n32_rerank_comprehensive.sh
   ```

You can also use `--models-only` or `--data-only` flags with `download.sh` to download selectively.
