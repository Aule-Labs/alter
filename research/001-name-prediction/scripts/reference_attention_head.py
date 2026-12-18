"""Independent Hugging Face reference for one GPT-2 attention-head ablation.

This intentionally does not import Alter measurement or intervention helpers.
It is a small parity check for the fused Q/K/V value slice used by Alter.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--negative", required=True)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--head", type=int, required=True)
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_dir = str(Path(args.model).expanduser())
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False, use_safetensors=True, attn_implementation="eager")
    model.eval()
    target_ids = tokenizer.encode(args.target, add_special_tokens=False)
    negative_ids = tokenizer.encode(args.negative, add_special_tokens=False)
    if len(target_ids) != 1 or len(negative_ids) != 1:
        raise SystemExit("target and negative must each encode to exactly one token")
    encoded = tokenizer(args.prompt, return_tensors="pt", add_special_tokens=False)

    def measure() -> dict[str, float]:
        with torch.inference_mode():
            logits = model(**encoded).logits[:, -1, :].float()[0]
        return {
            "targetLogit": float(logits[target_ids[0]]),
            "negativeLogit": float(logits[negative_ids[0]]),
            "logitDifference": float(logits[target_ids[0]] - logits[negative_ids[0]]),
        }

    baseline = measure()
    block = model.transformer.h[args.layer]
    hidden = int(model.config.n_embd)
    heads = int(model.config.n_head)
    if args.head < 0 or args.head >= heads or hidden % heads:
        raise SystemExit("head is outside the model configuration")
    width = hidden // heads
    start = 2 * hidden + args.head * width

    def ablate(_module: object, _inputs: object, output: object) -> object:
        value = output[0] if isinstance(output, (tuple, list)) else output
        changed = value.clone()
        changed[:, :, start:start + width] = 0
        if isinstance(output, tuple):
            return (changed, *output[1:])
        if isinstance(output, list):
            return [changed, *output[1:]]
        return changed

    handle = block.attn.c_attn.register_forward_hook(ablate)
    try:
        modified = measure()
    finally:
        handle.remove()
    print(json.dumps({"baseline": baseline, "modified": modified, "delta": modified["logitDifference"] - baseline["logitDifference"]}, sort_keys=True))


if __name__ == "__main__":
    main()
