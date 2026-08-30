"""GRPO trainer for Qwen3-0.6B against bloom-gym (docs/06-training.md).

Hard constraints of the target machine, restated because every choice follows
from them: RTX 2060 Max-Q, 6144 MiB, compute capability 7.5.
  * Turing has no bf16 -> fp16 only.
  * No FlashAttention-2 (needs sm_80+) -> attn_implementation="sdpa".
  * A colocated vLLM server plus the trainer does not fit in 6 GB -> no vLLM.
  * KV cache is the binding constraint, so the generation batch is small.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

sys.path.insert(0, str(Path(__file__).parent))
from gym import Gym, sample_tasks  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SYSTEM = (ROOT / "trainer" / "prompts" / "system.txt").read_text()

# docs/01-architecture.md: prompt budget 768 tokens, completion budget 256.
MAX_PROMPT_TOKENS = 768


def build_prompt(instruction: str, observation: str):
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"{instruction}\n\n{observation}"},
    ]


def build_dataset(gym: Gym, pairs, tokenizer, *, label: str):
    """One row per prompt. The episode used to render the prompt is released
    immediately; the reward function opens a fresh one per generation, because
    each generation mutates its episode's machine state."""
    rows, over_budget = [], 0
    for task_id, seed in pairs:
        ep = gym.start(task_id, seed)
        gym.release(ep.episode_id)
        prompt = build_prompt(ep.instruction, ep.observation)
        n = len(
            tokenizer.apply_chat_template(
                prompt, tokenize=True, add_generation_prompt=True, enable_thinking=False
            )
        )
        if n > MAX_PROMPT_TOKENS:
            over_budget += 1
            continue
        rows.append(
            {
                "prompt": prompt,
                "task_id": task_id,
                "seed": seed,
                "level": ep.level,
            }
        )
    if over_budget:
        print(f"[{label}] dropped {over_budget} prompt(s) over the {MAX_PROMPT_TOKENS}-token budget")
    print(f"[{label}] {len(rows)} prompts")
    return Dataset.from_list(rows)


def completion_text(completion):
    if isinstance(completion, list):
        return completion[0]["content"]
    return completion


def make_reward_fn(gym_url: str, log_path: Path | None):
    """The reward function. Never raises: an environment failure scores 0 and
    is logged, so a flaky worker cannot take down a training run."""
    gyms: dict[int, Gym] = {}

    def one(task_id: str, seed: int, script: str) -> float:
        # requests.Session is not thread-safe; give each worker thread its own.
        key = id(asyncio.current_task()) if False else os.getpid()
        g = gyms.get(key)
        if g is None:
            g = gyms[key] = Gym(gym_url)
        try:
            return float(g.run(task_id, seed, script)["reward"])
        except Exception as exc:  # noqa: BLE001
            print(f"[env] episode failed ({task_id}/{seed}): {exc}", file=sys.stderr)
            return 0.0

    async def bloom_reward(completions, task_id, seed, **kwargs):
        scripts = [completion_text(c) for c in completions]
        # The environment is CPU-bound and pooled; run the group concurrently
        # so the GPU is not idle waiting on serial HTTP round trips.
        rewards = await asyncio.gather(
            *(
                asyncio.to_thread(one, t, int(s), script)
                for t, s, script in zip(task_id, seed, scripts)
            )
        )
        rewards = list(rewards)

        # Zero-variance groups contribute exactly no gradient. This is the
        # second most likely failure mode and is invisible unless logged.
        log_metric = kwargs.get("log_metric")
        g = kwargs.get("num_generations") or _infer_group_size(task_id, seed)
        if g and len(rewards) % g == 0:
            groups = [rewards[i : i + g] for i in range(0, len(rewards), g)]
            dead = sum(1 for grp in groups if statistics.pstdev(grp) < 1e-4)
            if log_metric is not None:
                log_metric("zero_variance_group_frac", dead / len(groups))
                log_metric("reward_std", statistics.pstdev(rewards) if len(rewards) > 1 else 0.0)
            if dead / len(groups) > 0.5:
                print(
                    f"[curriculum] {dead}/{len(groups)} groups have zero reward variance — "
                    "the task mix is too hard or too easy (docs/04-task-suite.md)",
                    file=sys.stderr,
                )

        if log_path is not None:
            with log_path.open("a") as f:
                for t, s, script, r in zip(task_id, seed, scripts, rewards):
                    f.write(
                        json.dumps(
                            {"ts": time.time(), "task_id": t, "seed": int(s),
                             "reward": r, "script": script}
                        )
                        + "\n"
                    )
        return rewards

    return bloom_reward


def _infer_group_size(task_id, seed):
    """Group size from the repeated (task_id, seed) runs in the batch."""
    first = (task_id[0], seed[0])
    n = 0
    for t, s in zip(task_id, seed):
        if (t, s) != first:
            break
        n += 1
    return n or None


def load_tokenizer(model: str):
    tok = AutoTokenizer.from_pretrained(model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--levels", default="0,1")
    ap.add_argument("--stage", default="start", choices=["start", "l0", "l1", "l2", "ceremony"])
    ap.add_argument("--prompts", type=int, default=256)
    ap.add_argument("--steps", type=int, default=0, help="0 = one epoch over --prompts")
    ap.add_argument("--out", default="runs/l01")
    ap.add_argument("--num-generations", type=int, default=8)
    ap.add_argument("--generation-batch-size", type=int, default=16)
    # The binding memory constraint in the *training* pass is the full-vocab
    # logits tensor: batch x seq x 151936 x 2 bytes, materialised twice for the
    # backward. At 1000 tokens that is ~300 MiB per sequence, so the micro
    # batch has to stay small even though generation can afford more.
    ap.add_argument("--micro-batch", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-completion-length", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--beta", type=float, default=0.02)
    ap.add_argument("--fp32-base", action="store_true",
                    help="last-resort fp16 stability fallback (docs/06-training.md)")
    ap.add_argument("--seed", type=int, default=0)
    # Long runs get interrupted. Checkpoint often and be able to pick up where
    # the last one left off, so an interruption costs minutes, not the run.
    ap.add_argument("--save-steps", type=int, default=25)
    ap.add_argument("--resume", default=None,
                    help="checkpoint dir to resume from, or 'auto' for the latest in --out")
    ap.add_argument("--init-adapter", default=None,
                    help="LoRA adapter to continue training from (carries one "
                         "curriculum stage's learning into the next)")
    ap.add_argument("--tasks", default=None,
                    help="comma-separated task ids to restrict to")
    args = ap.parse_args()
    if args.tasks:
        args.tasks = [t for t in args.tasks.split(",") if t]

    levels = [int(x) for x in args.levels.split(",") if x != ""]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    gym = Gym()
    health = gym.health()
    print(f"[gym] {health}")

    tok = load_tokenizer(args.model)
    pairs = sample_tasks(gym, args.prompts, "train", levels=levels,
                         stage=args.stage, seed=args.seed,
                         tasks_filter=args.tasks)
    train = build_dataset(gym, pairs, tok, label="train")

    peft_config = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )

    config = GRPOConfig(
        output_dir=str(out),
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=10,
        per_device_train_batch_size=args.micro_batch,
        gradient_accumulation_steps=args.grad_accum,
        generation_batch_size=args.generation_batch_size,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        temperature=1.0,
        beta=args.beta,
        max_grad_norm=0.1,
        fp16=not args.fp32_base,
        bf16=False,                    # Turing: no bf16, ever
        gradient_checkpointing=True,
        use_vllm=False,                # does not fit alongside the trainer in 6 GB
        logging_steps=1,
        save_steps=args.save_steps,
        save_total_limit=None,         # every gate-passing adapter is worth keeping
        num_train_epochs=1,
        max_steps=args.steps or -1,
        report_to="none",
        seed=args.seed,
        chat_template_kwargs={"enable_thinking": False},
        model_init_kwargs={
            "dtype": "float32" if args.fp32_base else "float16",
            "attn_implementation": "sdpa",
        },
    )

    reward = make_reward_fn(gym.url, out / "rollouts.jsonl")
    # A curriculum only works if each stage starts where the last one ended.
    # With --init-adapter we load that adapter as the live policy and keep
    # training it, instead of creating a fresh one.
    if args.init_adapter:
        from peft import PeftModel
        from transformers import AutoModelForCausalLM

        base = AutoModelForCausalLM.from_pretrained(
            args.model,
            dtype="float32" if args.fp32_base else "float16",
            attn_implementation="sdpa",
        )
        model = PeftModel.from_pretrained(base, args.init_adapter, is_trainable=True)
        print(f"[curriculum] continuing from adapter {args.init_adapter}")
        trainer = GRPOTrainer(
            model=model,
            reward_funcs=reward,
            args=config,
            train_dataset=train,
            processing_class=tok,
        )
    else:
        trainer = GRPOTrainer(
            model=args.model,
            reward_funcs=reward,
            args=config,
            train_dataset=train,
            processing_class=tok,
            peft_config=peft_config,
        )
    resume = args.resume
    if resume == "auto":
        ckpts = sorted(out.glob("checkpoint-*"),
                       key=lambda p: int(p.name.split("-")[1]))
        resume = str(ckpts[-1]) if ckpts else None
        print(f"[resume] {'from ' + resume if resume else 'no checkpoint found, starting fresh'}")
    trainer.train(resume_from_checkpoint=resume)
    trainer.save_model(str(out / "adapter"))
    print(f"saved adapter to {out / 'adapter'}")
    if torch.cuda.is_available():
        print(f"peak VRAM: {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")


if __name__ == "__main__":
    main()
