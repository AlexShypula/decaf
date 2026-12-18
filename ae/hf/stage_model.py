"""Stage a training checkpoint for upload to the Hugging Face Hub.

Weights are cast shard by shard to the dtype the paper served them in (vLLM cast the fp32
checkpoints at load time: generators to bfloat16, the pooling rerankers to float16), so serving
the staged copy gives the same weights the paper ran. Trainer state (rng, scheduler) is left out.

    python ae/hf/stage_model.py --src <checkpoint dir> --dst <empty dir> --dtype bfloat16
    python ae/hf/stage_model.py --src <reranker checkpoint> --dst <dir> --dtype float16 --tokenizer-from Qwen/Qwen3-32B
"""
import argparse
import json
import os
import shutil

import torch
from safetensors.torch import load_file, save_file

KEEP = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
        "special_tokens_map.json", "tokenizer.model", "vocab.json", "merges.txt", "README.md")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--dtype", choices=["bfloat16", "float16"], required=True)
    ap.add_argument("--tokenizer-from", default=None, help="HF repo to take tokenizer files from when the checkpoint has none")
    args = ap.parse_args()
    dtype = getattr(torch, args.dtype)
    os.makedirs(args.dst)

    index = json.load(open(os.path.join(args.src, "model.safetensors.index.json")))
    total = 0
    for shard in sorted(set(index["weight_map"].values())):
        tensors = load_file(os.path.join(args.src, shard))
        tensors = {k: v.to(dtype) if v.is_floating_point() else v for k, v in tensors.items()}
        total += sum(v.numel() * v.element_size() for v in tensors.values())
        save_file(tensors, os.path.join(args.dst, shard), metadata={"format": "pt"})
        print("wrote", shard, flush=True)
    index["metadata"] = {"total_size": total}
    json.dump(index, open(os.path.join(args.dst, "model.safetensors.index.json"), "w"), indent=2)

    for name in KEEP:
        if os.path.exists(os.path.join(args.src, name)):
            shutil.copy(os.path.join(args.src, name), args.dst)
    config = json.load(open(os.path.join(args.dst, "config.json")))
    config["torch_dtype"] = args.dtype
    json.dump(config, open(os.path.join(args.dst, "config.json"), "w"), indent=2)

    if args.tokenizer_from:
        from huggingface_hub import snapshot_download
        tok_dir = snapshot_download(args.tokenizer_from, allow_patterns=["tokenizer*", "vocab.json", "merges.txt", "special_tokens_map.json"])
        for name in os.listdir(tok_dir):
            shutil.copy(os.path.join(tok_dir, name), args.dst)
    print("staged %.1f GB of %s weights in %s" % (total / 1e9, args.dtype, args.dst))


if __name__ == "__main__":
    main()
