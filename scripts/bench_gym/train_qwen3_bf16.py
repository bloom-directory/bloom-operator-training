"""Clean, thinking-preserving BF16 LoRA SFT trainer for Qwen3-14B on real-Bloom trajectories.

Key properties:
- Pure BF16 base model + BF16 LoRA (no NF4->FP8 quantization mismatch).
- Preserves Qwen3 native thinking (`enable_thinking=True`) and matches `openai_agent.py`
  byte-for-byte: prior assistant turns omit `reasoning_content`, target turn trains on
  `<think>...</think>` + content + `<tool_call>...</tool_call><|im_end|>`.
- Computes logits only over completion positions (`logits_to_keep`) to stay <35GB on A100.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

BASH_TOOL = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Run a bash command in the container and return stdout, stderr, and exit code.",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "The bash command to execute."},
            },
            "required": ["command"],
        },
    },
}


def _strip_reasoning(msg: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in msg.items() if k != "reasoning_content"}


def _compact_messages(
    messages: list[dict[str, Any]],
    char_budget: int = 24000,
    keep_recent: int = 6,
    old_limit: int = 600,
) -> list[dict[str, Any]]:
    """Match bench/openai_agent.py and rl_grpo.py compaction so SFT sees identical context."""
    def _size(msgs: list[dict[str, Any]]) -> int:
        return sum(len(str(m.get("content") or "")) + len(json.dumps(m.get("tool_calls") or "")) for m in msgs)

    if _size(messages) <= char_budget:
        return messages
    cutoff = max(2, len(messages) - keep_recent)
    out: list[dict[str, Any]] = []
    for idx, m in enumerate(messages):
        if idx < cutoff and m.get("role") == "tool":
            c = str(m.get("content") or "")
            if len(c) > old_limit:
                head = old_limit // 2
                tail = old_limit - head
                m = {**m, "content": c[:head] + f"\n... [compacted {len(c) - old_limit} chars] ...\n" + c[-tail:]}
        out.append(m)
    return out


def build_turn_examples(tok, rows: list[dict[str, Any]], max_len: int = 16384) -> list[dict[str, Any]]:
    examples = []
    skipped_long = 0
    for row in rows:
        msgs = row.get("messages") or []
        for idx, m in enumerate(msgs):
            if m.get("role") != "assistant":
                continue
            prefix_msgs = [_strip_reasoning(pm) for pm in _compact_messages(msgs[:idx])]
            target_msg = dict(m)
            prompt_text = tok.apply_chat_template(
                prefix_msgs,
                tools=[BASH_TOOL],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
            )
            full_text = tok.apply_chat_template(
                prefix_msgs + [target_msg],
                tools=[BASH_TOOL],
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=True,
            )
            if not full_text.startswith(prompt_text):
                raise RuntimeError(
                    f"Prefix mismatch on {row.get('task_id')} turn {idx}:\n"
                    f"PROMPT TAIL: {prompt_text[-120:]!r}\n"
                    f"FULL AT LEN: {full_text[max(0, len(prompt_text)-120):len(prompt_text)+120]!r}"
                )
            comp_text = full_text[len(prompt_text):]
            prompt_ids = tok(prompt_text, add_special_tokens=False)["input_ids"]
            comp_ids = tok(comp_text, add_special_tokens=False)["input_ids"]
            if not comp_ids:
                continue
            if len(prompt_ids) + len(comp_ids) > max_len:
                skipped_long += 1
                continue
            examples.append({
                "task_id": row.get("task_id", ""),
                "turn": idx,
                "prompt_len": len(prompt_ids),
                "input_ids": prompt_ids + comp_ids,
                "comp_ids": comp_ids,
            })
    print(f"[sft] built {len(examples)} turn examples from {len(rows)} trajectories (skipped_long={skipped_long})", flush=True)
    return examples


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-14B")
    ap.add_argument("--data", required=True, help="Path to verified train JSONL")
    ap.add_argument("--out", required=True, help="Output directory for adapter")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--max-len", type=int, default=16384)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    rows = [json.loads(l) for l in Path(args.data).read_text().splitlines() if l.strip()]
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    examples = build_turn_examples(tok, rows, max_len=args.max_len)
    if not examples:
        raise SystemExit("no training examples")

    print(f"[sft] loading {args.model} in bfloat16...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="sdpa",
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=0.01,
    )
    total_steps = math.ceil(len(examples) * args.epochs / args.grad_accum)
    warmup_steps = max(1, int(0.05 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    device = next(model.parameters()).device
    t0 = time.time()
    epoch_losses: list[float] = []
    global_step = 0
    model.train()
    optimizer.zero_grad()

    for epoch in range(1, args.epochs + 1):
        rng = random.Random(args.seed + epoch)
        order = list(range(len(examples)))
        rng.shuffle(order)
        loss_sum = 0.0
        n_seen = 0
        accum_count = 0

        for step_idx, ex_idx in enumerate(order, 1):
            ex = examples[ex_idx]
            ids = torch.tensor([ex["input_ids"]], dtype=torch.long, device=device)
            n_comp = len(ex["comp_ids"])
            # Keep logits for the last (n_comp + 1) positions: positions [-n_comp-1 : -1] predict comp_ids
            out = model(input_ids=ids, logits_to_keep=n_comp + 1)
            logits = out.logits[0, :-1, :].float()
            targets = torch.tensor(ex["comp_ids"], dtype=torch.long, device=device)
            loss = F.cross_entropy(logits, targets)
            (loss / args.grad_accum).backward()

            loss_sum += float(loss.item())
            del out, logits, loss, ids, targets
            n_seen += 1
            accum_count += 1

            if accum_count >= args.grad_accum or step_idx == len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                torch.cuda.empty_cache()
                global_step += 1
                accum_count = 0
                if global_step % 10 == 0 or step_idx == len(order):
                    peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
                    print(
                        f"[sft] ep={epoch}/{args.epochs} step={global_step}/{total_steps} "
                        f"loss={loss_sum/n_seen:.4f} lr={scheduler.get_last_lr()[0]:.2e} peak_vram={peak_gb:.1f}GB",
                        flush=True,
                    )

        ep_loss = loss_sum / max(1, n_seen)
        epoch_losses.append(ep_loss)
        print(f"[sft] epoch {epoch} done: mean_loss={ep_loss:.4f} elapsed={time.time()-t0:.1f}s", flush=True)

    out_dir = Path(args.out)
    adapter_dir = out_dir / "adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_dir))
    tok.save_pretrained(str(adapter_dir))

    meta = {
        "model": args.model,
        "dtype": "bfloat16",
        "quantization": None,
        "enable_thinking": True,
        "trajectories": len(rows),
        "turn_examples": len(examples),
        "epochs": args.epochs,
        "steps": global_step,
        "lr": args.lr,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "epoch_losses": epoch_losses,
        "train_seconds": round(time.time() - t0, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
    }
    (out_dir / "train.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("[sft] DONE:", json.dumps(meta, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
