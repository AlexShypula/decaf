"""Smoke-test a remote OpenAI-compatible vLLM endpoint (e.g. RunPod) serving a Decaf generator.

Sends stored paper prompts (from a results.jsonl) greedily, checks the response shape that
VLLMSamplerRemoteEndpoint relies on (token ids + per-token logprobs), and, if --local is given,
compares the outputs with a local vLLM server running the same model.

    export REMOTE_ENDPOINT_API_KEY=...        # never commit it
    python ae/runpod/smoke_generator.py --endpoint https://api.runpod.ai/v2/<ID>/openai/v1 \
        --results <.../test_synth_O0_32/results.jsonl> --local http://127.0.0.1:8801/v1
"""
import argparse
import json
import os
import time

from openai import OpenAI


def complete(client, model, prompt, max_tokens, temperature=0.0, n=1):
    t = time.time()
    resp = client.completions.create(model=model, prompt=prompt, max_tokens=max_tokens, temperature=temperature, top_p=1.0, n=n,
                                     logprobs=1, extra_body={"return_tokens_as_token_ids": True})
    return resp, time.time() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--results", required=True, help="stored results.jsonl whose 'prompt' field holds the paper prompts")
    ap.add_argument("--local", default=None, help="local vLLM server with the same model, for comparison")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--max-tokens", type=int, default=256)
    args = ap.parse_args()

    remote = OpenAI(base_url=args.endpoint, api_key=os.environ["REMOTE_ENDPOINT_API_KEY"], timeout=900)
    t = time.time()
    model = remote.models.list().data[0].id
    print("remote model: %s (%.1f s, includes cold start)" % (model, time.time() - t))
    local = OpenAI(base_url=args.local, api_key="EMPTY") if args.local else None
    local_model = local.models.list().data[0].id if local else None

    prompts = []
    with open(args.results) as f:
        for line in f:
            prompts.append(json.loads(line)["prompt"])
            if len(prompts) == args.k:
                break

    same = 0
    for i, p in enumerate(prompts):
        r, dt = complete(remote, model, p, args.max_tokens)
        c = r.choices[0]
        ids = [int(tok.split(":", 1)[1]) for tok in c.logprobs.tokens]  # the format VLLMSamplerRemoteEndpoint parses
        line = "prompt %d: %d tokens in %.1f s, finish=%s" % (i, len(ids), dt, c.finish_reason)
        if local:
            lc = complete(local, local_model, p, args.max_tokens)[0].choices[0]
            lids = [int(tok.split(":", 1)[1]) for tok in lc.logprobs.tokens]
            k = next((j for j, (a, b) in enumerate(zip(ids, lids)) if a != b), min(len(ids), len(lids)))
            diff = max([abs(a - b) for a, b in zip(c.logprobs.token_logprobs[:k], lc.logprobs.token_logprobs[:k])] or [0.0])
            same += ids == lids
            line += " | vs local: %s, first divergence at token %d, max |logprob diff| before it %.4f" % (
                "identical" if ids == lids else "differs", k, diff)
        print(line)
    if local:
        print("greedy outputs identical to local: %d/%d" % (same, len(prompts)))

    r, dt = complete(remote, model, prompts[0], args.max_tokens, temperature=0.8, n=4)
    print("sampled n=4 at T=0.8: %d choices in %.1f s" % (len(r.choices), dt))
    print("OK" if len(r.choices) == 4 else "FAIL: expected 4 choices")


if __name__ == "__main__":
    main()
