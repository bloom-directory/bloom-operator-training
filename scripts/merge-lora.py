"""Merge a trained LoRA adapter into its base model, for servers without PEFT.

A merged fp16 snapshot is a plain checkpoint that any OpenAI-compatible server
(LM Studio, llama.cpp after GGUF conversion) can load. It is the *lossy* form:
merging into an fp16 base rounds the LoRA delta onto the fp16 weight grid
(measured 2026-09-11 as envelope degradation), which is why serve-openai.py,
evaluate.py and policies.py now serve adapters unmerged instead. Use this only
for consumers that cannot load a PEFT adapter.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", default=None, help="default: <adapter>/../merged")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16"])
    args = ap.parse_args()

    out = Path(args.out) if args.out else (ROOT / args.adapter).parent / "merged"
    torch_dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        args.base, dtype=torch_dtype, attn_implementation="sdpa", device_map="cpu"
    )
    model = PeftModel.from_pretrained(model, args.adapter)
    model = model.merge_and_unload()
    model.save_pretrained(out)
    try:
        tok = AutoTokenizer.from_pretrained(args.adapter)
    except Exception:
        tok = AutoTokenizer.from_pretrained(args.base)
    tok.save_pretrained(out)
    print(f"merged {args.adapter} -> {out}")


if __name__ == "__main__":
    main()
