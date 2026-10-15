#!/usr/bin/env python3
"""Behaviour-clone the reference scripts, so GRPO has something to refine.

Why this exists. GRPO can only reward behaviour it observes, and a 0.6B model
does not sample a correct six-command Sealed Approval ceremony by chance. On
2026-08-30 a ceremony run produced 608 rollouts of `l3.stage_confirm_transfer`
and never once staged a transaction, so every group scored identically and no
gradient existed. Removing the do-nothing attractor (the reward fix in
`docs/10-sprint-reward.md`) makes the ceremony *worth* reaching; this makes it
reachable.

The environment serves the reference script for a live episode at
`GET /episode/<id>/reference`. Reward still comes only from machine state —
nothing here touches scoring, and the rollout path never sees a reference.

    .venv/bin/python trainer/warmstart.py --out runs/warmstart --examples 600

The output adapter is a normal LoRA adapter: hand it to `train.py
--init-adapter` and GRPO continues from it.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import requests
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from gym import Gym, sample_tasks  # noqa: E402
from prompting import MAX_PROMPT_TOKENS, build_messages, render, token_len  # noqa: E402
# The LoRA, dtype and VRAM decisions live in one place, next to the pass that
# supersedes this one (docs/12-minimal-verified-imitation-plan.md).
from sft import attach_lora, check_vram, select_dtype  # noqa: E402
from supervisor import attach_or_start  # noqa: E402

IGNORE = -100


def collect(gym: Gym, pairs, tok, max_completion: int) -> list[dict]:
    """One (prompt, reference script) pair per task instance."""
    rows, skipped = [], 0
    for task_id, seed in pairs:
        ep = gym.start(task_id, seed)
        try:
            r = gym.session.get(f"{gym.url}/episode/{ep.episode_id}/reference", timeout=60)
            r.raise_for_status()
            script = r.json()["script"]
        except requests.RequestException as exc:
            print(f"[warmstart] no reference for {task_id}/{seed}: {exc}", file=sys.stderr)
            gym.release(ep.episode_id)
            continue
        gym.release(ep.episode_id)

        messages = build_messages(ep.instruction, ep.observation, context=ep.context)
        if token_len(tok, messages) > MAX_PROMPT_TOKENS:
            skipped += 1
            continue
        if len(tok(script).input_ids) > max_completion:
            skipped += 1
            continue
        rows.append({"prompt": render(tok, messages), "completion": script, "task_id": task_id})
    if skipped:
        print(f"[warmstart] skipped {skipped} example(s) over the token budget")
    lost = sorted({t for t, _ in pairs} - {r["task_id"] for r in rows})
    if lost:
        raise SystemExit(
            f"[warmstart] {lost} were sampled but nothing survived the token "
            "budget; they would be evaluated but never taught."
        )
    return rows


def encode(rows, tok, max_len: int):
    """Tokenise, and mask the prompt out of the loss.

    Only the script is supervised. Training on the prompt tokens too would spend
    most of the gradient teaching the model to reproduce observations it is
    always given.
    """
    out = []
    for row in rows:
        p = tok(row["prompt"], add_special_tokens=False).input_ids
        c = tok(row["completion"] + tok.eos_token, add_special_tokens=False).input_ids
        ids = (p + c)[:max_len]
        labels = ([IGNORE] * len(p) + c)[:max_len]
        out.append({"input_ids": ids, "labels": labels})
    return out


def collate(batch, pad_id: int):
    width = max(len(b["input_ids"]) for b in batch)
    input_ids, labels, mask = [], [], []
    for b in batch:
        pad = width - len(b["input_ids"])
        input_ids.append(b["input_ids"] + [pad_id] * pad)
        labels.append(b["labels"] + [IGNORE] * pad)
        mask.append([1] * len(b["input_ids"]) + [0] * pad)
    return (
        torch.tensor(input_ids),
        torch.tensor(labels),
        torch.tensor(mask),
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--out", default="runs/warmstart")
    ap.add_argument("--examples", type=int, default=600)
    ap.add_argument("--levels", default="0,1,2,3,4")
    ap.add_argument("--stage", default="ceremony",
                    choices=["start", "l0", "l1", "l2", "ceremony"])
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--max-completion", type=int, default=192)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--server-port", type=int, default=8420)
    ap.add_argument("--need-vram-mib", type=int, default=2500)
    args = ap.parse_args()

    check_vram(args.need_vram_mib)

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    import os

    gym_url, server = attach_or_start(os.environ.get("GYM_URL"), port=args.server_port,
                                      server_log=out / "env-server.log")
    try:
        gym = Gym(gym_url)
        print(f"[gym] {'managed' if server else 'attached'} {gym_url}")
        levels = [int(x) for x in args.levels.split(",") if x]
        pairs = sample_tasks(gym, args.examples, "train", levels=levels,
                             stage=args.stage, seed=args.seed)

        tok = AutoTokenizer.from_pretrained(args.model)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        rows = collect(gym, pairs, tok, args.max_completion)
        if not rows:
            raise SystemExit("collected no reference examples")
        by_task: dict[str, int] = {}
        for r in rows:
            by_task[r["task_id"]] = by_task.get(r["task_id"], 0) + 1
        print(f"[warmstart] {len(rows)} examples over {len(by_task)} families")
        for t, n in sorted(by_task.items()):
            print(f"    {t:<28} {n}")
        (out / "examples.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n"
        )

        # The full-vocab logit tensor is what runs the card out of memory:
        # cross-entropy over 151,936 classes upcasts to fp32 internally, so even
        # a two-sequence batch needs the better part of a gigabyte before the
        # backward pass. Micro-batch of one plus accumulation keeps it small.
        # (`trainer/sft.py` avoids the problem outright by asking for logits
        # only over the completion; this pass supervises whole scripts and
        # cannot.)
        dtype = select_dtype()
        print(f"[warmstart] dtype {dtype}")
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=dtype, attn_implementation="sdpa"
        )
        model = attach_lora(model)
        model = model.cuda().train()

        data = encode(rows, tok, args.max_len)
        loader = DataLoader(
            data, batch_size=args.batch_size, shuffle=True,
            collate_fn=lambda b: collate(b, tok.pad_token_id),
        )
        opt = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=args.lr
        )
        total_steps = max(1, math.ceil(len(loader) / args.grad_accum) * args.epochs)
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=args.lr, total_steps=total_steps, pct_start=0.1
        )

        step, t0 = 0, time.time()
        for epoch in range(args.epochs):
            run_loss, n = 0.0, 0
            opt.zero_grad(set_to_none=True)
            for i, (input_ids, labels, mask) in enumerate(loader):
                input_ids, labels, mask = (x.cuda() for x in (input_ids, labels, mask))
                loss = model(input_ids=input_ids, attention_mask=mask, labels=labels).loss
                (loss / args.grad_accum).backward()
                run_loss += loss.item()
                n += 1
                if (i + 1) % args.grad_accum == 0 or i + 1 == len(loader):
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad], 1.0
                    )
                    opt.step()
                    if step + 1 < total_steps:
                        sched.step()
                    opt.zero_grad(set_to_none=True)
                    step += 1
                    if step % 10 == 0:
                        mean = run_loss / max(1, n)
                        print(f"  epoch {epoch} step {step}/{total_steps} "
                              f"loss {mean:.4f}  ppl {math.exp(min(20, mean)):.2f}", flush=True)
            print(f"[warmstart] epoch {epoch}: mean loss {run_loss / max(1, n):.4f}")

        model.save_pretrained(str(out / "adapter"))
        tok.save_pretrained(str(out / "adapter"))
        print(f"[warmstart] saved adapter to {out / 'adapter'} in {time.time() - t0:.0f}s")
        if torch.cuda.is_available():
            print(f"peak VRAM: {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")
    finally:
        if server is not None:
            server.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
