"""Evaluate a policy on a held-out set of episodes.

Used for both the untrained baseline and post-training evaluation, so the two
numbers are produced by exactly the same code path — otherwise the Phase 4
gate compares two different things.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

sys.path.insert(0, str(Path(__file__).parent))
from gym import Gym, sample_tasks  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SYSTEM = (ROOT / "trainer" / "prompts" / "system.txt").read_text()


def load_policy(model_id: str, adapter: str | None, fp32: bool = False):
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.float32 if fp32 else torch.float16,
        attn_implementation="sdpa",   # Turing (sm_75): no FlashAttention-2
    )
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
        model = model.merge_and_unload()
    return tok, model.cuda().eval()


@torch.no_grad()
def generate(tok, model, prompts, max_new_tokens=256, temperature=0.0, batch_size=4):
    outs = []
    tok.padding_side = "left"
    for i in range(0, len(prompts), batch_size):
        chunk = prompts[i : i + batch_size]
        texts = [
            tok.apply_chat_template(
                p, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            for p in chunk
        ]
        enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
        kwargs = dict(max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id)
        if temperature and temperature > 0:
            kwargs.update(do_sample=True, temperature=temperature, top_p=0.95)
        else:
            kwargs.update(do_sample=False)
        gen = model.generate(**enc, **kwargs)
        for j in range(len(chunk)):
            outs.append(
                tok.decode(gen[j][enc.input_ids.shape[-1] :], skip_special_tokens=True)
            )
    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--levels", default="0,1")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--split", default="test", choices=["train", "validation", "test"])
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--stage", default="l1",
                    choices=["start", "l0", "l1", "l2", "ceremony"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--tasks", default=None,
                    help="comma-separated task ids to restrict to")
    args = ap.parse_args()
    if args.tasks:
        args.tasks = [t for t in args.tasks.split(",") if t]

    levels = [int(x) for x in args.levels.split(",") if x != ""]
    gym = Gym()
    print(f"[gym] {gym.health()}")

    # The fixed seed makes the evaluation set identical across runs, which is
    # what makes "+0.15 over baseline" a measurable claim.
    pairs = sample_tasks(gym, args.n, args.split, levels=levels,
                         stage=args.stage, seed=args.seed,
                         tasks_filter=args.tasks)

    tok, model = load_policy(args.model, args.adapter)

    # Render every prompt first, releasing each slot immediately. Holding all
    # N episodes open at once would deadlock against a pool of `workers`.
    metas = []
    for task_id, seed in pairs:
        ep = gym.start(task_id, seed)
        gym.release(ep.episode_id)
        metas.append(ep)
    prompts = [
        [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"{e.instruction}\n\n{e.observation}"},
        ]
        for e in metas
    ]
    scripts = generate(tok, model, prompts, temperature=args.temperature)

    workers = int(gym.health().get("workers_total", 1))

    def one(idx):
        ep, script = metas[idx], scripts[idx]
        g = Gym(gym.url)  # requests.Session is not thread-safe
        try:
            s = g.run(ep.task_id, ep.seed, script)
        except Exception as exc:  # noqa: BLE001
            print(f"[env] {ep.task_id}/{ep.seed}: {exc}", file=sys.stderr)
            s = {"reward": 0.0, "components": {}, "milestones": {}, "notes": [str(exc)]}
        return {
            "task_id": ep.task_id,
            "seed": ep.seed,
            "level": ep.level,
            "reward": s["reward"],
            "components": s.get("components", {}),
            "milestones": s.get("milestones", {}),
            "notes": s.get("notes", []),
            "script": script,
        }

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        rows = list(pool.map(one, range(len(metas))))

    rewards = [r["reward"] for r in rows]
    by_level = defaultdict(list)
    by_task = defaultdict(list)
    for r in rows:
        by_level[r["level"]].append(r["reward"])
        by_task[r["task_id"]].append(r["reward"])

    summary = {
        "model": args.model,
        "adapter": args.adapter,
        "split": args.split,
        "levels": levels,
        "n": len(rows),
        "eval_seed": args.seed,
        "stage": args.stage,
        "temperature": args.temperature,
        "mean_reward": statistics.fmean(rewards) if rewards else 0.0,
        "std_reward": statistics.pstdev(rewards) if len(rewards) > 1 else 0.0,
        "by_level": {str(k): statistics.fmean(v) for k, v in sorted(by_level.items())},
        "by_task": {k: statistics.fmean(v) for k, v in sorted(by_task.items())},
        "solved_frac": sum(1 for r in rewards if r >= 0.999) / len(rewards) if rewards else 0.0,
    }
    print(json.dumps(summary, indent=2))

    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
