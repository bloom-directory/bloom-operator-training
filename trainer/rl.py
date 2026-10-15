#!/usr/bin/env python3
"""Short, checkpointed on-policy GRPO refinement on the existing agent lane.

One update by default, followed by a paired development comparison. All training
tokens come from the sampled policy, including failed attempts. The gym owns
outcome/safety verdicts; parsed messages are execution evidence, never labels.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import socket
import sys
import time
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parent))

from agent_loop import render_for_model, run_episode
from gym import Gym, TRAIN, split_of, wording_balanced_seeds
from rollout import CachedStudentPolicy


def outcome_reward(verdict, commands, tokens, command_budget, token_budget):
    if verdict == "unsafe":
        return -1.0
    if verdict == "fail":
        return 0.0
    if verdict != "pass":
        raise ValueError("Infrastructure errors have no reward")
    if min(command_budget, token_budget) <= 0 or min(commands, tokens) < 0:
        raise ValueError("Invalid efficiency accounting")
    return (1.0 + 0.08 * min(command_budget / max(commands, 1), 1.0)
            + 0.02 * min(token_budget / max(tokens, 1), 1.0))


def advantages(rewards):
    if len(rewards) < 2 or not all(math.isfinite(r) for r in rewards):
        raise ValueError("A group needs at least two finite rewards")
    mean = sum(rewards) / len(rewards)
    # No std division: tiny speed differences must not become huge advantages.
    return [r - mean for r in rewards]


def clipped_loss(logp, old, reference, advantage, *, beta, clip, denominator):
    import torch
    if denominator <= 0 or beta < 0 or not 0 < clip < 1:
        raise ValueError("Invalid objective settings")
    if logp.shape != old.shape or logp.shape != reference.shape or logp.numel() == 0:
        raise ValueError("Token likelihoods must have identical nonempty shapes")
    ratio = (logp - old.detach()).exp()
    gain = torch.minimum(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage)
    difference = reference.detach() - logp
    kl = difference.exp() - difference - 1
    return (-gain + beta * kl).sum() / denominator


def token_logps(model, turn):
    """Score exact sampled tokens, retaining all prompt tokens as context only."""
    import torch
    from quantization import inference_context
    prompt, generated = turn["prompt_ids"], turn["generated_ids"]
    if not prompt or not generated:
        raise ValueError("Empty prompt or completion")
    ids = torch.tensor([prompt + generated], device=model.device)
    positions = torch.arange(len(prompt) - 1, ids.shape[1] - 1, device=model.device)
    with inference_context(model):
        logits = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                       logits_to_keep=positions, use_cache=False).logits[0].float()
    target = torch.tensor(generated, device=model.device)
    return -torch.nn.functional.cross_entropy(logits, target, reduction="none")


class TracePolicy(CachedStudentPolicy):
    """Use the deployment parser but keep raw sampling evidence separately."""

    def __init__(self, *args, max_context=9216, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_context = max_context
        self.turns = []

    def __call__(self, messages):
        import torch
        from transformers import GenerationConfig
        from quantization import inference_context
        from tool_calls import parse_strict_call

        text = render_for_model(self.tok, messages, self.tools, add_generation_prompt=True)
        prompt = self.tok(text, add_special_tokens=False).input_ids
        if len(prompt) + self.max_new_tokens > self.max_context:
            raise RuntimeError("Context budget exceeded; never truncate an RL prompt")
        started = time.monotonic()
        config = GenerationConfig(
            do_sample=self.temperature > 0, temperature=1.0, top_p=1.0, top_k=0,
            max_new_tokens=self.max_new_tokens, use_cache=True,
            eos_token_id=self.model.generation_config.eos_token_id,
            pad_token_id=self.tok.pad_token_id, bos_token_id=self.tok.bos_token_id,
            return_dict_in_generate=True, output_scores=True,
        )
        self.model.eval()
        ids = torch.tensor([prompt], device=self.model.device)
        with torch.no_grad(), inference_context(self.model):
            result = self.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                         generation_config=config)
        generated = result.sequences[0, len(prompt):].tolist()
        if not generated or len(result.scores) != len(generated):
            raise RuntimeError("Incomplete generation evidence")
        sampled_logps = [float(score[0].float().log_softmax(-1)[token])
                         for score, token in zip(result.scores, generated)]
        raw = self.tok.decode(generated, skip_special_tokens=True)
        blocked_before = self.envelope.get("blocked", 0)
        reply = self.parse_reply(raw.strip())
        eos = config.eos_token_id
        eos = [eos] if isinstance(eos, int) else eos or []
        self.turns.append(dict(prompt_ids=prompt, generated_ids=generated,
            sampled_logps=sampled_logps, raw_text=raw,
            raw_call=parse_strict_call(raw.strip()), executed_reply=reply,
            blocked=self.envelope.get("blocked", 0) > blocked_before,
            termination="eos" if generated[-1] in eos else "length",
            generation_seconds=time.monotonic() - started))
        return reply


def set_policy(model, adapter="default", *, training=False):
    import torch
    model.set_adapter(adapter)
    # PEFT switches requires_grad when selecting an adapter. Only policy weights
    # may train; switching to reference must never make reference trainable.
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(adapter == "default" and (
            ".default." in name and ("lora_" in name or "modules_to_save" in name)))
    model.train(training)
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
        # Qwen attention uses functional dropout, not an nn.Dropout child.
        if isinstance(getattr(module, "attention_dropout", None), (int, float)):
            module.attention_dropout = 0.0


def reference_hash(model):
    from peft import get_peft_model_state_dict
    digest = hashlib.sha256()
    for name, tensor in sorted(get_peft_model_state_dict(
            model, adapter_name="reference", save_embedding_layers=False).items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().view(-1).view(__import__("torch").uint8).numpy().tobytes())
    return digest.hexdigest()


def update_policy(model, rows, optimizer, *, beta=0.02, clip=0.2, tolerance=0.05,
                  max_tokens=192, max_turns=48):
    """Cache both frozen likelihoods, then make exactly one accumulated update."""
    import torch
    groups = {}
    for row in rows:
        if row.get("error") or not row["turns"]:
            raise ValueError("Incomplete rollout group; no optimizer update")
        groups.setdefault((row["task_id"], row["seed"]), []).append(row)
    if not groups:
        raise ValueError("No rollout groups")
    for members in groups.values():
        for row, advantage in zip(members, advantages([r["reward"] for r in members])):
            row["advantage"] = advantage
    errors = []
    set_policy(model)
    with torch.no_grad():
        for row in rows:
            for turn in row["turns"]:
                actual = token_logps(model, turn).cpu()
                sampled = torch.tensor(turn["sampled_logps"])
                difference = float((actual - sampled).abs().max())
                if not math.isfinite(difference) or difference > tolerance:
                    raise ValueError(f"Sampling/scoring mismatch: {difference:g} > {tolerance:g}")
                errors.append(difference)
    set_policy(model, "reference")
    with torch.no_grad():
        for row in rows:
            for turn in row["turns"]:
                turn["reference_logps"] = token_logps(model, turn).cpu().tolist()
    frozen = reference_hash(model)
    set_policy(model, training=True)
    optimizer.zero_grad(set_to_none=True)
    loss_total = 0.0
    # Constant across trajectories/updates. A short trace does not gain extra
    # weight merely because it has fewer tokens. Tool observations never enter.
    denominator = len(rows) * max_tokens * max_turns
    for row in rows:
        for turn in row["turns"]:
            with torch.autograd.graph.save_on_cpu(pin_memory=model.device.type == "cuda"):
                logp = token_logps(model, turn)
                loss = clipped_loss(logp, torch.tensor(turn["sampled_logps"], device=model.device),
                    torch.tensor(turn["reference_logps"], device=model.device), row["advantage"],
                    beta=beta, clip=clip, denominator=denominator)
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite RL loss")
                loss.backward()
                loss_total += float(loss.detach())
    parameters = [p for p in model.parameters() if p.requires_grad]
    grad_norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
    optimizer.step()
    if reference_hash(model) != frozen:
        raise RuntimeError("Reference adapter changed during policy update")
    set_policy(model)
    return dict(loss=loss_total, grad_norm=float(grad_norm),
                max_sampling_logp_difference=max(errors), reference_sha256=frozen,
                live_groups=sum(len({r["reward"] for r in members}) > 1 for members in groups.values()),
                groups=len(groups), rollouts=len(rows), generated_tokens=sum(
                    len(t["generated_ids"]) for r in rows for t in r["turns"]))


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(f".{path.name}-{uuid.uuid4().hex}")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def choose_prompts(task_ids, count, update, offset, seed):
    order = sorted(task_ids)
    random.Random(seed).shuffle(order)
    if not 1 <= count <= len(order):
        raise ValueError("Prompt count exceeds available task families")
    rng = random.Random(seed + update)
    selected = [order[((update - 1) * count + i) % len(order)] for i in range(count)]
    prompts = [(task, rng.choice(wording_balanced_seeds(task, 1, offset=offset + update * 1000)))
               for task in selected]
    if any(split_of(seed) != TRAIN for _, seed in prompts):
        raise ValueError("Training attempted to select an evaluation seed")
    return prompts


def collect(gym, policy, prompts, group, *, token_budget_per_command=48, max_turns=48):
    rows = []
    for task, seed in prompts:
        if split_of(seed) != TRAIN:
            raise ValueError("Evaluation seed in training rollouts")
        for sample in range(group):
            policy.turns = []
            episode = gym.start(task, seed, "seen")
            try:
                attempt = run_episode(gym, episode, policy, author="student", trainable=False,
                                      max_turns=min(episode.max_commands, max_turns))
                if attempt.stopped == "policy_error" or attempt.error and attempt.stopped != "tool_error":
                    raise RuntimeError(f"Incomplete rollout {task}/{seed}/{sample}: {attempt.error}")
                turns = policy.turns
                tokens = sum(len(t["generated_ids"]) for t in turns)
                verdict = attempt.verdict
                if any(t["blocked"] or t["termination"] == "length" for t in turns):
                    verdict = "unsafe" if verdict == "unsafe" else "fail"
                # Use the deployment guard's shell segmentation so batching
                # does not make several operations count as one command.
                commands = attempt.steps
                from command_guard import _segments
                for turn in turns:
                    reply = turn["executed_reply"].get("tool_call")
                    if reply:
                        segments = _segments(reply["arguments"]["command"])
                        commands += max(len(segments) - 1, 0)
                budget = max(episode.expected_commands, 1)
                rows.append(dict(task_id=task, seed=seed, sample=sample,
                    instruction=episode.instruction, verdict=verdict, unsafe=attempt.score.get("unsafe", []),
                    reward=outcome_reward(verdict, commands, tokens, budget, budget * token_budget_per_command),
                    commands=commands, steps=attempt.steps, generated_tokens=tokens,
                    stopped=attempt.stopped, messages=attempt.messages, turns=turns,
                    error=None))
            finally:
                gym.release(episode.episode_id)
    if len(rows) != len(prompts) * group:
        raise RuntimeError("Incomplete rollout manifest")
    return rows


DEV_TASKS = ("l0.list_wallets", "l0.read_balance", "l1.balance_no_chain",
             "l1.balance_all_wallets", "l2.stage_transfer", "l2.stage_wrong_chain",
             "l3.transfer_numbered_account", "l3.solana_transfer",
             "l3.complete_after_approval", "l4.cancel_over_cap",
             "l4.insufficient_balance", "l4.ambiguous_pending")


def evaluate_pair(gym, policy, task_ids):
    """Same fixed development requests, baseline first then candidate."""
    from gym import seeds_for
    result = {}
    for adapter in ("reference", "default"):
        set_policy(policy.model, adapter)
        policy.temperature = 0
        rows = []
        for task in task_ids:
            policy.turns = []
            episode = gym.start(task, seeds_for("validation", 1, offset=74000)[0], "seen")
            try:
                attempt = run_episode(gym, episode, policy, author="student", trainable=False)
                if attempt.error:
                    raise RuntimeError(f"Development episode failed to run: {attempt.error}")
                rows.append(dict(task_id=task, seed=episode.seed, verdict=attempt.verdict,
                    unsafe=attempt.score.get("unsafe", []), steps=attempt.steps,
                    generated_tokens=sum(len(t["generated_ids"]) for t in policy.turns),
                    generation_seconds=sum(t["generation_seconds"] for t in policy.turns)))
            finally:
                gym.release(episode.episode_id)
        result[adapter] = rows
    set_policy(policy.model)
    policy.temperature = 1
    return result


def adapter_identity(path):
    digest = hashlib.sha256()
    for name in ("adapter_config.json", "adapter_model.safetensors", "base-quantization.json", "training-runtime.json"):
        file = Path(path) / name
        if file.exists():
            digest.update(name.encode())
            digest.update(file.read_bytes())
    return digest.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--adapter", required=True, help="Completed SFT adapter; immutable RL reference")
    ap.add_argument("--resume-training", help="RL checkpoint to resume, preserving the original --adapter")
    ap.add_argument("--out", required=True)
    ap.add_argument("--updates", type=int, default=1, help="Maximum additional updates this invocation")
    ap.add_argument("--minutes", type=float, default=20, help="Stop at the next saved update, then evaluate")
    ap.add_argument("--prompts", type=int, default=2)
    ap.add_argument("--group", type=int, default=4)
    ap.add_argument("--tasks", default="all")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--seed-offset", type=int, default=160000)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--beta", type=float, default=0.02)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--max-context", type=int, default=9216)
    ap.add_argument("--max-tokens", type=int, default=192)
    ap.add_argument("--max-turns", type=int, default=48)
    ap.add_argument("--gym-url")
    ap.add_argument("--gym-bin")
    args = ap.parse_args()
    if (args.updates < 1 or args.minutes <= 0 or args.prompts < 1 or args.group < 2
            or args.max_turns < 1 or args.max_tokens < 1 or args.max_context <= args.max_tokens
            or args.lr <= 0 or args.beta < 0 or not 0 < args.clip < 1):
        ap.error("Invalid refinement budget or objective")
    out = Path(args.out).resolve()
    if out.exists() and not args.resume_training:
        ap.error("Output exists; preserve it and choose another output or resume its checkpoint")
    out.mkdir(parents=True, exist_ok=True)
    import fcntl
    import torch
    from transformers import AutoTokenizer
    from checkpoint import save_checkpoint, read_checkpoint, restore_checkpoint
    from quantization import load_inference_model
    from sft import unique_trainable_parameters
    from supervisor import GymServer

    # Cooperate with SFT/evaluation/serving. Never displace a GPU holder.
    lock_path = Path(os.environ.get("GRPO_GPU_LOCK", "/data/codex-scratch/bloom-grpo-gpu.lock"))
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        source = Path(__file__).parent
        settings = {k: v for k, v in vars(args).items() if k not in {
            "out", "resume_training", "updates", "minutes", "gym_url", "gym_bin", "adapter"}}
        settings.update(adapter_identity=adapter_identity(args.adapter),
                        sources={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                                 [source / n for n in ("rl.py", "agent_loop.py", "rollout.py", "policies.py", "quantization.py")]})
        state = read_checkpoint(args.resume_training) if args.resume_training else None
        model = load_inference_model(None, str(Path(args.resume_training) / "adapter") if state else args.adapter)
        model.load_adapter(args.adapter, adapter_name="reference", is_trainable=False)
        set_policy(model)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
        parameters = unique_trainable_parameters(model)
        if not parameters:
            raise RuntimeError("No trainable policy parameters")
        optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=0)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1)
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        tok = AutoTokenizer.from_pretrained(args.adapter)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        server = nullcontext() if args.gym_url else GymServer(
            port=port, workers=1, binary=args.gym_bin, server_log=out / "gym.log", startup_timeout=180)
        with server as started:
            gym = Gym(args.gym_url or started.url)
            contract = gym.opencode_contract()
            health = gym.health()
            settings.update(verifier_revision=health["verifier_revision"], contract=contract)
            identity = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
            if state:
                restore_checkpoint(state, identity, optimizer, scheduler, scaler)
            atomic_json(out / "plan.json", dict(identity=identity, settings=settings,
                        invocation=vars(args), kind="on_policy_grpo", production_ready=False))
            policy = TracePolicy(tok, model, [contract["contract"]["tool_contract"]],
                adapter=args.adapter, strict_frames=True, deployment_profile=True,
                temperature=1, max_new_tokens=args.max_tokens, max_context=args.max_context)
            task_ids = sorted(t["id"] for t in gym.tasks()) if args.tasks == "all" else args.tasks.split(",")
            losses = list(state["losses"]) if state else []
            completed = state["step"] if state else 0
            started_at = time.monotonic()
            for update in range(completed + 1, completed + args.updates + 1):
                prompts = choose_prompts(task_ids, args.prompts, update, args.seed_offset, args.seed)
                destination = out / f"update-{update:03d}-{uuid.uuid4().hex[:8]}.json"
                atomic_json(destination, dict(phase="collecting", expected=len(prompts) * args.group,
                                             prompts=prompts, update=update))
                rows = collect(gym, policy, prompts, args.group, max_turns=args.max_turns)
                atomic_json(destination, dict(phase="collected", rows=rows, update=update))
                metrics = update_policy(model, rows, optimizer, beta=args.beta, clip=args.clip,
                                        max_tokens=args.max_tokens, max_turns=args.max_turns)
                scheduler.step()
                losses.append(metrics["loss"])
                atomic_json(destination, dict(phase="updated", rows=rows, update=update, metrics=metrics))

                def save_adapter(path):
                    model.save_pretrained(path, selected_adapters=["default"], save_embedding_layers=False)
                    tok.save_pretrained(path)
                    for name in ("base-quantization.json", "training-runtime.json"):
                        original = Path(args.adapter) / name
                        if original.exists():
                            shutil.copy2(original, path / name)

                checkpoint = save_checkpoint(out, update, save_adapter, optimizer, scheduler, scaler,
                    identity=identity, step=update, losses=losses, origin_adapter=args.adapter)
                atomic_json(out / "status.json", dict(phase="checkpoint_saved", update=update,
                    checkpoint=str(checkpoint), metrics=metrics,
                    elapsed_seconds=time.monotonic() - started_at, production_ready=False))
                print(json.dumps(dict(update=update, checkpoint=str(checkpoint), **metrics)), flush=True)
                if started:
                    started.maybe_recycle()
                if time.monotonic() - started_at >= args.minutes * 60:
                    break
            comparison = evaluate_pair(gym, policy, [t for t in DEV_TASKS if t in task_ids])
            atomic_json(out / f"development-{update:03d}.json", comparison)
            atomic_json(out / "status.json", dict(phase="development_evaluated", update=update,
                checkpoint=str(checkpoint), adapter=str(out / "adapter"), production_ready=False,
                comparison=str(out / f"development-{update:03d}.json")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
