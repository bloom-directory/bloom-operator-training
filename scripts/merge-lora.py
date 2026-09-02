"""Merge a trained LoRA adapter into its base model.

Serving the adapter on its own means every server has to know about PEFT; a
merged fp16 snapshot is a plain Qwen3-0.6B checkpoint that any OpenAI-compatible
server (scripts/serve-openai.py, LM Studio, llama.cpp after GGUF conversion)
can load. Mirrors evaluate.py's load_policy so the merged weights are exactly
what evaluation scored.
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
    ap.add_argument("--adapter", default="runs/ceremony2/adapter")
    ap.add_argument("--out", default=None, help="default: <adapter>/../merged")
    args = ap.parse_args()

    out = Path(args.out) if args.out else (ROOT / args.adapter).parent / "merged"
    model = AutoModelForCausalLM.from_pretrained(
        args.base, dtype=torch.float16, attn_implementation="sdpa"
    )
    model = PeftModel.from_pretrained(model, args.adapter)
    model = model.merge_and_unload()
    tok = AutoTokenizer.from_pretrained(args.adapter)

    model.save_pretrained(out)
    tok.save_pretrained(out)
    print(f"merged {args.adapter} -> {out}")


if __name__ == "__main__":
    main()
