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
import json
import os
import signal
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoTokenizer, TrainerCallback
from trl import GRPOConfig, GRPOTrainer

sys.path.insert(0, str(Path(__file__).parent))
from gym import Gym, sample_tasks  # noqa: E402
from prompting import MAX_PROMPT_TOKENS, build_messages, render, token_len  # noqa: E402
from supervisor import attach_or_start  # noqa: E402


class RecycleEnvServer(TrainerCallback):
    """Restart the leaking env server between steps (docs/08-risks.md).

    `on_step_end` is the only safe moment: the reward function has returned, so
    every episode has been scored and released and none is in flight.
    """

    def __init__(self, server):
        self.server = server

    def on_step_end(self, args, state, control, **kwargs):
        self.server.maybe_recycle()


# docs/01-architecture.md: prompt budget 768 tokens, completion budget 256.
def build_dataset(gym: Gym, pairs, tokenizer, *, label: str):
    """One row per prompt. The episode used to render the prompt is released
    immediately; the reward function opens a fresh one per generation, because
    each generation mutates its episode's machine state."""
    rows, over_budget = [], 0
    for task_id, seed in pairs:
        ep = gym.start(task_id, seed)
        gym.release(ep.episode_id)
        messages = build_messages(ep.instruction, ep.observation, context=ep.context)
        # Render to text here rather than handing TRL a message list: TRL would
        # apply the chat template itself, with thinking left on.
        prompt = render(tokenizer, messages)
        if token_len(tokenizer, messages) > MAX_PROMPT_TOKENS:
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
    kept = {r["task_id"] for r in rows}
    lost = sorted({t for t, _ in pairs} - kept)
    if lost:
        # Silently training on a subset of the families that evaluation scores
        # is how `l2.stage_wrong_chain` spent an entire sprint in every eval set
        # and no training set.
        raise SystemExit(
            f"[{label}] {lost} were sampled but every instance exceeded the "
            f"{MAX_PROMPT_TOKENS}-token prompt budget, so they would be evaluated "
            "but never trained. Raise the budget or shrink the observation."
        )
    print(f"[{label}] {len(rows)} prompts over {len(kept)} families")
    return Dataset.from_list(rows)


def completion_text(completion):
    if isinstance(completion, list):
        return completion[0]["content"]
    return completion


def make_reward_fn(gym_url: str, log_path: Path | None, max_workers: int = 8):
    """The reward function. Never raises: an environment failure scores 0 and
    is logged, so a flaky worker cannot take down a training run.

    Synchronous, and concurrent by threads. It used to be `async def` with an
    `asyncio.gather`, which trl 0.23.0 does not await — it passes the coroutine
    straight into its reward array and dies with "'coroutine' object is not
    iterable". Threads suit the work anyway: every episode is a blocking HTTP
    round trip to a server that is itself a fixed pool of worker slots.
    """
    gyms: dict[int, Gym] = {}
    pool = ThreadPoolExecutor(max_workers=max_workers,
                              thread_name_prefix="gym-episode")

    def one(task_id: str, seed: int, script: str) -> float:
        # requests.Session is not thread-safe and these run on a pool, so the
        # key has to be the thread — keying on the pid, as this did, handed
        # every worker the same Session.
        key = threading.get_ident()
        g = gyms.get(key)
        if g is None:
            g = gyms[key] = Gym(gym_url)
        # One retry, because a scored-0 episode is not a neutral event: it
        # lands in a GRPO group as if the policy had failed, and a group whose
        # rewards are a transport error teaches the wrong lesson. A fresh
        # session covers a connection dropped by a server recycle.
        for attempt in (1, 2):
            try:
                return float(g.run(task_id, seed, script)["reward"])
            except requests.RequestException as exc:
                if attempt == 1:
                    g = gyms[key] = Gym(gym_url)
                    time.sleep(1.0)
                    continue
                print(f"[env] episode failed ({task_id}/{seed}) after a retry: {exc}",
                      file=sys.stderr)
                return 0.0
            except Exception as exc:  # noqa: BLE001
                print(f"[env] episode failed ({task_id}/{seed}): {exc}", file=sys.stderr)
                return 0.0
        return 0.0

    def bloom_reward(completions, task_id, seed, **kwargs):
        scripts = [completion_text(c) for c in completions]
        # The environment is CPU-bound and pooled; run the group concurrently
        # so the GPU is not idle waiting on serial HTTP round trips.
        rewards = list(
            pool.map(
                lambda a: one(a[0], int(a[1]), a[2]),
                list(zip(task_id, seed, scripts)),
            )
        )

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


def check_vram(need_mib: int) -> None:
    """Refuse to start when the card is already occupied.

    This is a shared 8 GB GPU: a 7B model server parked on it leaves less than
    the trainer needs, and the failure that produces is a CUDA OOM thrown from
    inside `Module._apply` while moving weights — twenty frames of torch
    internals that say nothing about the actual cause. Say it here instead.
    """
    if not torch.cuda.is_available():
        return
    free, total = (x // 2**20 for x in torch.cuda.mem_get_info())
    if free < need_mib:
        used_by_others = total - free
        raise SystemExit(
            f"only {free} MiB of {total} MiB free on the GPU; this run needs about "
            f"{need_mib} MiB.\n"
            f"Something else is holding {used_by_others} MiB — check with\n"
            "  nvidia-smi --query-compute-apps=pid,used_memory --format=csv\n"
            "and either wait for it, stop it, or lower --generation-batch-size "
            "and --num-generations (which changes what the run measures).\n"
            "Pass --need-vram-mib 0 to try anyway."
        )
    print(f"[gpu] {free} MiB free of {total} MiB")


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
    ap.add_argument("--max-completion-length", type=int, default=192)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--beta", type=float, default=0.02)
    ap.add_argument("--fp32-base", action="store_true",
                    help="last-resort fp16 stability fallback (docs/06-training.md)")
    ap.add_argument("--seed", type=int, default=0)
    # Long runs get interrupted. Checkpoint often and be able to pick up where
    # the last one left off, so an interruption costs minutes, not the run.
    ap.add_argument("--save-steps", type=int, default=25)
    ap.add_argument("--server-port", type=int, default=8420)
    ap.add_argument("--server-workers", type=int, default=8)
    ap.add_argument("--need-vram-mib", type=int, default=3000,
                    help="refuse to start with less free VRAM than this; 0 disables")
    ap.add_argument("--server-threshold-mib", type=int, default=2500,
                    help="recycle the managed env server above this RSS; "
                         "ignored when GYM_URL points at your own server")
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

    # Python's default SIGTERM handling exits without unwinding, so the
    # `finally` below never runs and a killed run leaves a server holding the
    # port and eight anvil nodes reparented to init. Turning the signal into
    # SystemExit makes an interrupted run clean up exactly like a failed one.
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda s_, _f: sys.exit(f"received signal {s_}"))

    check_vram(args.need_vram_mib)

    # An explicit GYM_URL still attaches to a server you started yourself, and
    # then nothing is recycled — you own its lifetime. With GYM_URL unset the
    # trainer starts its own and keeps it under the RSS threshold, which is
    # what makes a 300-step run survivable.
    gym_url, server = attach_or_start(
        os.environ.get("GYM_URL"),
        port=args.server_port,
        workers=args.server_workers,
        threshold_mib=args.server_threshold_mib,
        server_log=out / "env-server.log",
    )
    gym = Gym(gym_url)
    health = gym.health()
    print(f"[gym] {'managed' if server else 'attached'} {gym_url} {health}")

    # Everything past this point runs under a finally that stops the server.
    # The narrow version of this guard only wrapped `trainer.train()`, so a
    # failure anywhere earlier — a bad GRPOConfig field, an OOM while loading
    # the model — left a server holding the port and eight anvil nodes running,
    # and the next run refused to start.
    try:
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
        # Match the evaluator's nucleus. TRL defaults to top_p=1.0, and the
        # untruncated tail is not exploration at this size — it is the base
        # model reappearing. Measured on 2026-08-30: rollouts of
        # l2.stage_wrong_chain drifted into chat prose scoring 0.02, and that
        # was the *only* reward variance in the entire run, while the same
        # policy scores 1.000 on that family at temperature 1.0 with top_p 0.95.
        # Every gradient GRPO saw was a sampling artefact.
        top_p=0.95,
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
            model_init_kwargs={
                "dtype": "float32" if args.fp32_base else "float16",
                "attn_implementation": "sdpa",
            },
        )

        reward = make_reward_fn(gym.url, out / "rollouts.jsonl",
                                max_workers=int(health.get("workers_total", 8)))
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
        if server is not None:
            trainer.add_callback(RecycleEnvServer(server))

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
    finally:
        if server is not None:
            print(f"[gym] stopping managed server after {server.recycles} recycle(s)")
            server.stop()


if __name__ == "__main__":
    main()
