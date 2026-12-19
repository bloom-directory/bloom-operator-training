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
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--micro-batch", type=int, default=2, help="Length-bucketed micro-batch size (1=no padding)")
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--max-len", type=int, default=16384)
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    rows = [json.loads(l) for l in Path(args.data).read_text().splitlines() if l.strip()]
    # Split train/val by unique trajectory content so upsampled rows never leak into val
    seen_keys: list[str] = []
    key_to_rows: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        k = json.dumps(r.get("messages") or [], sort_keys=True)
        if k not in key_to_rows:
            seen_keys.append(k)
            key_to_rows[k] = []
        key_to_rows[k].append(r)
    rng_split = random.Random(args.seed)
    rng_split.shuffle(seen_keys)
    n_val = max(1, int(len(seen_keys) * args.val_frac)) if args.val_frac > 0 and len(seen_keys) >= 20 else 0
    val_keys = set(seen_keys[:n_val])
    val_rows = [key_to_rows[k][0] for k in seen_keys[:n_val]]
    train_rows = [r for k in seen_keys[n_val:] for r in key_to_rows[k]]

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    examples = build_turn_examples(tok, train_rows, max_len=args.max_len)
    val_examples = build_turn_examples(tok, val_rows, max_len=args.max_len) if val_rows else []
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
    total_vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024**3) if torch.cuda.is_available() else 0.0
    low_vram = 0.0 < total_vram_gb < 50.0
    if low_vram and args.micro_batch > 1:
        print(f"[sft] {total_vram_gb:.1f}GB GPU detected (<50GB): forcing micro_batch=1 + per-step empty_cache", flush=True)
        args.micro_batch = 1
    t0 = time.time()
    epoch_losses: list[float] = []
    val_losses: list[float] = []
    best_val = float("inf")
    out_dir = Path(args.out)
    adapter_dir = out_dir / "adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    global_step = 0
    optimizer.zero_grad()

    def _eval_val() -> float:
        if not val_examples:
            return 0.0
        model.eval()
        tot_nll = 0.0
        tot_tok = 0
        with torch.no_grad():
            for vex in val_examples:
                ids = torch.tensor([vex["input_ids"]], dtype=torch.long, device=device)
                n_comp = len(vex["comp_ids"])
                out = model(input_ids=ids, logits_to_keep=n_comp + 1)
                logits = out.logits[0, :-1, :].float()
                targets = torch.tensor(vex["comp_ids"], dtype=torch.long, device=device)
                tot_nll += float(F.cross_entropy(logits, targets, reduction="sum").item())
                tot_tok += n_comp
                del out, logits, ids, targets
        torch.cuda.empty_cache()
        model.train()
        return tot_nll / max(1, tot_tok)

    for epoch in range(1, args.epochs + 1):
        model.train()
        rng = random.Random(args.seed + epoch)
        order = list(range(len(examples)))
        rng.shuffle(order)
        nll_sum = 0.0
        tok_sum = 0

        # Exact token-weighted cross-entropy across each grad_accum macro-batch
        # Sort each macro-batch by length and run length-bucketed micro-batches to saturate GPU.
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        mb = max(1, int(args.micro_batch))
        for start in range(0, len(order), args.grad_accum):
            batch_idxs = sorted(order[start : start + args.grad_accum], key=lambda i: len(examples[i]["input_ids"]))
            batch_tokens = sum(len(examples[i]["comp_ids"]) for i in batch_idxs)
            if batch_tokens == 0:
                continue
            for mb_start in range(0, len(batch_idxs), mb):
                sub_idxs = batch_idxs[mb_start : mb_start + mb]
                sub_exs = [examples[i] for i in sub_idxs]
                max_seq = max(len(e["input_ids"]) for e in sub_exs)
                min_prompt = min(e["prompt_len"] for e in sub_exs)
                keep_n = max_seq - min_prompt + 1
                if len(sub_exs) > 1 and keep_n <= 2048:
                    ids_t = torch.full((len(sub_exs), max_seq), pad_id, dtype=torch.long, device=device)
                    mask_t = torch.zeros((len(sub_exs), max_seq), dtype=torch.long, device=device)
                    labels_t = torch.full((len(sub_exs), max_seq), -100, dtype=torch.long, device=device)
                    for row_i, ex in enumerate(sub_exs):
                        L = len(ex["input_ids"])
                        ids_t[row_i, :L] = torch.tensor(ex["input_ids"], dtype=torch.long, device=device)
                        mask_t[row_i, :L] = 1
                        pl = ex["prompt_len"]
                        cl = len(ex["comp_ids"])
                        labels_t[row_i, pl : pl + cl] = torch.tensor(ex["comp_ids"], dtype=torch.long, device=device)
                    out = model(input_ids=ids_t, attention_mask=mask_t, logits_to_keep=keep_n)
                    # out.logits has positions [max_seq - keep_n .. max_seq - 1]; shift by 1 for next-token targets
                    shift_logits = out.logits[:, :-1, :].float().reshape(-1, out.logits.size(-1))
                    shift_labels = labels_t[:, max_seq - keep_n + 1 :].reshape(-1)
                    loss_sum_ex = F.cross_entropy(shift_logits, shift_labels, ignore_index=-100, reduction="sum")
                    (loss_sum_ex / float(batch_tokens)).backward()
                    nll_sum += float(loss_sum_ex.item())
                    tok_sum += sum(len(e["comp_ids"]) for e in sub_exs)
                    del out, shift_logits, shift_labels, loss_sum_ex, ids_t, mask_t, labels_t
                else:
                    for ex in sub_exs:
                        ids = torch.tensor([ex["input_ids"]], dtype=torch.long, device=device)
                        n_comp = len(ex["comp_ids"])
                        out = model(input_ids=ids, logits_to_keep=n_comp + 1)
                        logits = out.logits[0, :-1, :].float()
                        targets = torch.tensor(ex["comp_ids"], dtype=torch.long, device=device)
                        loss_sum_ex = F.cross_entropy(logits, targets, reduction="sum")
                        (loss_sum_ex / float(batch_tokens)).backward()
                        nll_sum += float(loss_sum_ex.item())
                        tok_sum += n_comp
                        del out, logits, loss_sum_ex, ids, targets

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            if low_vram and torch.cuda.is_available():
                torch.cuda.empty_cache()
            global_step += 1
            if global_step % 10 == 0 or start + args.grad_accum >= len(order):
                peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
                print(
                    f"[sft] ep={epoch}/{args.epochs} step={global_step}/{total_steps} "
                    f"tok_loss={nll_sum/max(1,tok_sum):.4f} lr={scheduler.get_last_lr()[0]:.2e} peak_vram={peak_gb:.1f}GB",
                    flush=True,
                )

        ep_loss = nll_sum / max(1, tok_sum)
        epoch_losses.append(ep_loss)
        v_loss = _eval_val()
        if val_examples:
            val_losses.append(v_loss)
        print(
            f"[sft] epoch {epoch} done: train_tok_loss={ep_loss:.4f} val_tok_loss={v_loss:.4f} elapsed={time.time()-t0:.1f}s",
            flush=True,
        )
        if not val_examples or v_loss <= best_val:
            best_val = v_loss
            model.save_pretrained(str(adapter_dir))
            tok.save_pretrained(str(adapter_dir))
            print(f"[sft] saved best adapter (epoch={epoch}, val_loss={v_loss:.4f})", flush=True)

    meta = {
        "model": args.model,
        "dtype": "bfloat16",
        "quantization": None,
        "enable_thinking": True,
        "trajectories": len(rows),
        "train_trajectories": len(train_rows),
        "val_trajectories": len(val_rows),
        "turn_examples": len(examples),
        "epochs": args.epochs,
        "steps": global_step,
        "lr": args.lr,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "token_weighted_loss": True,
        "epoch_losses": epoch_losses,
        "val_losses": val_losses,
        "best_val_loss": best_val if val_examples else None,
        "train_seconds": round(time.time() - t0, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
    }
    (out_dir / "train.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("[sft] DONE:", json.dumps(meta, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
