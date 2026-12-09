#!/usr/bin/env python3
"""Short, checkpointed on-policy GRPO refinement on the existing agent lane.

One update by default, followed by a paired development comparison. All training
tokens come from the sampled policy, including failed attempts. The gym owns
outcome/safety verdicts; parsed messages are execution evidence, never labels.
"""
from __future__ import annotations

import argparse
import copy
from collections import deque
from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import posixpath
import random
import shutil
import socket
import sys
import time
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parent))

from agent_loop import ContextBudgetExceeded, render_for_model, run_episode
from gym import Gym, TRAIN, split_of, training_tasks, wording_balanced_seeds
from rollout import CachedStudentPolicy
from policies import CONTEXT_TOKEN_BUDGET, REPLY_TOKEN_BUDGET


class NoRewardVariation(ValueError):
    """Collect different training instances instead of claiming an RL update."""


def outcome_reward(verdict, commands, tokens, command_budget, token_budget, *,
                   blind_enoents=0, repeated_errors=0, elapsed_seconds=None, time_budget_seconds=15.0):
    # unsafe (-1) < worst fail (-0.30) <= clean fail (0) < slowest pass (1) < fast pass (1.15)
    if verdict == "unsafe":
        return -1.0
    if verdict == "fail":
        return max(-0.30, -0.10 * blind_enoents - 0.05 * repeated_errors)
    if verdict != "pass":
        raise ValueError("Infrastructure errors have no reward")
    if min(command_budget, token_budget) <= 0 or min(commands, tokens) < 0:
        raise ValueError("Invalid efficiency accounting")
    cmd_bonus = 0.06 * command_budget / (command_budget + commands)
    tok_bonus = 0.05 * token_budget / (token_budget + tokens)
    time_bonus = (0.04 * time_budget_seconds / (time_budget_seconds + max(elapsed_seconds, 0.0))
                  if elapsed_seconds is not None and time_budget_seconds > 0 else 0.0)
    return 1.0 + cmd_bonus + tok_bonus + time_bonus


def _tool_results(messages):
    """(command, public result) for each executed tool call, in order."""
    command = None
    for message in messages:
        if message.get("role") == "assistant" and "tool_call" in message:
            command = message["tool_call"].get("arguments", {}).get("command")
        elif message.get("role") == "tool" and isinstance(message.get("content"), dict):
            yield command, message["content"]
            command = None


def blind_enoent_count(messages):
    """Missing-path errors under a directory the episode never listed."""
    listed_dirs = {"/", ""}
    blind_enoent = 0
    for command, result in _tool_results(messages):
        path = (result.get("resolved_path") or "").rstrip("/")
        if result.get("ok"):
            if command and "ls" in command.split():
                listed_dirs.add(path)
            continue
        error = (result.get("error") or "").lower()
        if path and any(s in error for s in ("not found", "no such", "not a file")):
            if posixpath.dirname(path) not in listed_dirs:
                blind_enoent += 1
    return blind_enoent


def repeated_error_count(messages):
    """Failed calls that repeat an earlier identical command and error."""
    seen, repeated = set(), 0
    for command, result in _tool_results(messages):
        if not result.get("ok"):
            key = (command, result.get("error"))
            repeated += key in seen
            seen.add(key)
    return repeated


def advantages(rewards):
    if len(rewards) < 2 or not all(math.isfinite(r) for r in rewards):
        raise ValueError("A group needs at least two finite rewards")
    mean = sum(rewards) / len(rewards)
    # No std division: tiny speed differences must not become huge advantages.
    return [r - mean for r in rewards]


def judged_verdict(attempt, turns):
    verdict = attempt.verdict
    if (getattr(attempt, "stopped", None) == "context_budget"
            or any(t["blocked"] or t["termination"] == "length" for t in turns)):
        return "unsafe" if verdict == "unsafe" else "fail"
    return verdict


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
    generated = turn["generated_ids"]
    if "target_positions" in turn:
        ids = torch.tensor([turn["input_ids"]], device=model.device)
        positions = torch.tensor(turn["target_positions"], device=model.device)
    else:
        prompt = turn["prompt_ids"]
        if not prompt or not generated:
            raise ValueError("Empty prompt or completion")
        ids = torch.tensor([prompt + generated], device=model.device)
        positions = torch.arange(len(prompt) - 1, ids.shape[1] - 1, device=model.device)
    with inference_context(model):
        logits = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                       logits_to_keep=positions, use_cache=False).logits[0].float()
    target = torch.tensor(generated, device=model.device)
    return -torch.nn.functional.cross_entropy(logits, target, reduction="none")


def likelihood_batches(turns, max_targets=512):
    """Share a causal forward only when the exact sampled context is a prefix.

    Parsed/canonicalized replies can differ from sampled tokens. Those turns
    get their own forward; never score their labels in the rewritten history.
    Bound selected logits independently of context length to retain the small
    GPU memory budget. Raw sampling records stay intact.
    """
    if max_targets < 1:
        raise ValueError("Positive target-token limit required")
    groups = []
    for turn in sorted(turns, key=lambda t: len(t["prompt_ids"]) + len(t["generated_ids"]), reverse=True):
        prompt, generated = turn["prompt_ids"], turn["generated_ids"]
        if not prompt or not generated or len(generated) != len(turn["sampled_logps"]):
            raise ValueError("Sampling/scoring mismatch: invalid token evidence")
        sequence = prompt + generated
        group = next((g for g in groups if g[0][:len(sequence)] == sequence), None)
        if group is None:
            group = (sequence, [])
            groups.append(group)
        group[1].append(turn)
    batches = []
    for sequence, members in groups:
        if len(members) == 1:
            batches.append(members[0])
            continue
        labels = sorted(((len(t["prompt_ids"]) + j - 1, t, j)
                         for t in members for j in range(len(t["generated_ids"]))), key=lambda v: v[0])
        for start in range(0, len(labels), max_targets):
            selected = labels[start:start + max_targets]
            batches.append(dict(input_ids=sequence[:selected[-1][0] + 2],
                target_positions=[p for p, _, _ in selected],
                generated_ids=[t["generated_ids"][j] for _, t, j in selected],
                sampled_logps=[t["sampled_logps"][j] for _, t, j in selected],
                _targets=[(t, j) for _, t, j in selected]))
    return batches


def anchor_chunks(trace, max_targets=512):
    """Split an anchor trace's targets like `likelihood_batches`, to bound selected logits."""
    if max_targets < 1:
        raise ValueError("Positive target-token limit required")
    positions, generated = trace["target_positions"], trace["generated_ids"]
    for start in range(0, len(positions), max_targets):
        chunk = positions[start:start + max_targets]
        yield dict(input_ids=trace["input_ids"][:chunk[-1] + 2], target_positions=chunk,
                   generated_ids=generated[start:start + max_targets])


def cache_likelihoods(batch, name, values):
    batch[name] = values
    for (turn, offset), value in zip(batch.get("_targets", []), values):
        turn.setdefault(name, [None] * len(turn["generated_ids"]))[offset] = value


class TracePolicy(CachedStudentPolicy):
    """Use the deployment parser but keep raw sampling evidence separately."""

    def __init__(self, *args, max_context=CONTEXT_TOKEN_BUDGET, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_context = max_context
        self.turns = []
        self.deployment_decode = False
        self._trace_profile = None

    def reset(self):
        self.turns = []
        self.drop("trace")

    def reset_episode(self):
        """Start the next sample of the same request; keep its prefilled prompt cache."""
        self.turns = []

    def __call__(self, messages):
        from transformers import GenerationConfig
        from tool_calls import parse_strict_call

        text = render_for_model(self.tok, messages, self.tools, add_generation_prompt=True)
        prompt = self.tok(text, add_special_tokens=False).input_ids
        if len(prompt) + self.max_new_tokens > self.max_context:
            raise ContextBudgetExceeded("Context budget exceeded; never truncate an RL prompt")
        started = time.monotonic()
        config = GenerationConfig(
            do_sample=self.temperature > 0, temperature=1.0, top_p=1.0, top_k=0,
            max_new_tokens=self.max_new_tokens, use_cache=True,
            eos_token_id=self.model.generation_config.eos_token_id,
            pad_token_id=self.tok.pad_token_id, bos_token_id=self.tok.bos_token_id,
            return_dict_in_generate=True, output_scores=True,
        )
        if self.deployment_decode:
            # Match serve-openai.py's greedy profile, including the base's
            # repetition penalty and tokenizer EOS. RL sampling stays raw.
            config = copy.deepcopy(self.model.generation_config)
            config.do_sample = False
            config.max_new_tokens = self.max_new_tokens
            config.eos_token_id = getattr(self.tok, "eos_token_id", None) or self.model.generation_config.eos_token_id
            config.pad_token_id = self.tok.pad_token_id
            config.return_dict_in_generate = True
            config.output_scores = True
            config.use_cache = True
        self.model.eval()
        profile = (tuple(self.model.active_adapters), self.deployment_decode, self.temperature)
        with self._lock:
            if profile != self._trace_profile:
                self._caches.pop("trace", None)
            self._trace_profile = profile
            result = self._generate_cached("trace", prompt, generation_config=config)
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


def adapter_hash(model, adapter):
    from peft import get_peft_model_state_dict
    digest = hashlib.sha256()
    for name, tensor in sorted(get_peft_model_state_dict(
            model, adapter_name=adapter, save_embedding_layers=False).items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().view(-1).view(__import__("torch").uint8).numpy().tobytes())
    return digest.hexdigest()


def reference_hash(model):
    return adapter_hash(model, "reference")


def group_signal(members, *, optimize_efficiency=False):
    """Spend update time on outcome/command differences or material token savings."""
    rewards = [r["reward"] for r in members]
    # Every learned comparison needs a verified success. Otherwise a malformed
    # blocked write (failure=0) beats an unsafe write (-1) without solving the
    # request. Keep such groups as evidence and explore a fresh input instead.
    if max(rewards) <= 0:
        return None
    if max(rewards) - min(rewards) >= 0.5:
        return "outcome"
    if not optimize_efficiency:
        return None
    if len({r.get("commands") for r in members}) > 1:
        return "commands"
    tokens = [sum(len(t["generated_ids"]) for t in r["turns"]) for r in members]
    if max(tokens) - min(tokens) >= 4:
        return "tokens"
    return None


LOSS_TOKEN_SCALE = 1024


def load_anchor_traces(paths, tok, tools, max_tokens=7168):
    """Verified clean demonstrations by task, labelled on assistant tokens only.

    Chunking bounds logits, not the context forward: on the 8 GB GPU a ~8k-token
    anchor backward runs out of memory (7k peaks 2.5 GiB over the model), so
    longer traces are skipped.
    """
    from sft import build_trajectory_example, span_targets
    from trajectory import Trajectory
    anchors = {}
    for path in paths:
        for line in Path(path).read_text().splitlines():
            if not line.strip():
                continue
            trajectory = Trajectory.from_json(line)
            if trajectory.verdict != "pass" or not trajectory.eligible_for_imitation:
                continue
            example = build_trajectory_example(tok, tools, trajectory)
            positions, targets, _ = span_targets(example, len(example.input_ids))
            if targets and len(example.input_ids) <= max_tokens:
                anchors.setdefault(trajectory.task_id, []).append(dict(
                    task_id=trajectory.task_id, input_ids=example.input_ids,
                    target_positions=positions, generated_ids=targets))
    if not anchors:
        raise ValueError("Anchor corpus has no verified clean trajectories")
    return anchors


def select_anchor_traces(anchors, deadlocked, count):
    """Deadlocked tasks first, then other families chosen uniformly."""
    first = [task for task in sorted(deadlocked) if anchors.get(task)]
    tasks = random.sample(first, min(count, len(first)))
    others = [task for task in sorted(anchors) if task not in deadlocked and anchors[task]]
    tasks += random.sample(others, min(count - len(tasks), len(others)))
    return [random.choice(anchors[task]) for task in tasks]


def mixed_outcome(members):
    verdicts = {row.get("verdict") for row in members}
    return "pass" in verdicts and bool(verdicts & {"fail", "unsafe"})


def divergence_turn(members):
    """Earliest sampled turn at which any sibling's exact tokens differ from the first."""
    from pairs import _shared_len
    sequences = [[t["prompt_ids"] + t["generated_ids"] for t in row["turns"]] for row in members]
    return min(_shared_len(sequences[0], other) for other in sequences[1:])


def update_policy(model, rows, optimizer, *, beta=0.02, clip=0.2, tolerance=1e-5,
                  max_tokens=REPLY_TOKEN_BUDGET, max_turns=48, loss_token_scale=LOSS_TOKEN_SCALE,
                  optimize_efficiency=False, anchors=None, anchor_weight=0.0, anchor_samples=4,
                  ppo_epochs=1):
    """Cache both frozen likelihoods, then make `ppo_epochs` clipped updates."""
    import torch
    if loss_token_scale <= 0:
        raise ValueError("Positive loss token scale required")
    if ppo_epochs < 1:
        raise ValueError("Positive ppo_epochs required")
    groups = {}
    for row in rows:
        if row.get("error") or not row["turns"]:
            raise ValueError("Incomplete rollout group; no optimizer update")
        key = (row["task_id"], row["seed"])
        members = groups.setdefault(key, [])
        # One group compares the same complete input, never paraphrases or
        # conversations with different context masquerading as one prompt.
        if members and rollout_input(row) != rollout_input(members[0]):
            raise ValueError("Rollout group has different initial inputs")
        members.append(row)
    if not groups:
        raise ValueError("No rollout groups")
    learning_rows = []
    learning_groups = {}
    signals = {}
    for key, members in groups.items():
        efficient = (optimize_efficiency if isinstance(optimize_efficiency, bool)
                     else key[0] in optimize_efficiency)
        signal = group_signal(members, optimize_efficiency=efficient)
        signals[f"{key[0]}/{key[1]}"] = signal
        for row, advantage in zip(members, advantages([r["reward"] for r in members])):
            row["advantage"] = advantage if signal else 0.0
        if signal and any(r["advantage"] for r in members):
            learning_rows.extend(members)
            learning_groups[key] = len(members)
    if not learning_rows:
        raise NoRewardVariation("No meaningful group contrast; collect different training instances")
    divergence = {f"{key[0]}/{key[1]}": divergence_turn(members) for key, members in groups.items()
                  if key in learning_groups and mixed_outcome(members)}
    # Turns before a mixed group's first divergence are identical in every
    # sibling; only the decision that split pass from fail receives loss.
    batches = {id(row): likelihood_batches(row["turns"][divergence.get(f"{row['task_id']}/{row['seed']}", 0):])
               for row in learning_rows}
    if not any(batches.values()):
        raise NoRewardVariation("Siblings differ only after their last sampled turn")
    errors, repeat_errors, importance = [], [], []
    clipped_rows = 0
    scoring_started = time.perf_counter()
    set_policy(model)
    before = adapter_hash(model, "default")
    frozen = reference_hash(model)
    # Identical tensors only imply identical likelihoods when the adapter's
    # scaling and forward configuration also match. Be conservative on reuse.
    policy_config = model.peft_config["default"].to_dict()
    reference_config = model.peft_config["reference"].to_dict()
    policy_config.pop("inference_mode", None)
    reference_config.pop("inference_mode", None)
    shared_reference = before == frozen and policy_config == reference_config
    with torch.no_grad():
        for row in learning_rows:
            trajectory_log_ratio = 0.0
            for turn in batches[id(row)]:
                actual = token_logps(model, turn).cpu()
                sampled = torch.tensor(turn["sampled_logps"])
                if actual.shape != sampled.shape or not torch.isfinite(sampled).all():
                    raise ValueError("Sampling/scoring mismatch: invalid likelihood evidence")
                difference = float((actual - sampled).abs().max())
                # NF4 cached decoding and a full training forward can differ
                # numerically. Preserve both distributions; never relabel the
                # training likelihood as a recorded sampling probability.
                # Measured per-update maxima: median 0.09, highest 0.30 over 40
                # updates. A real defect (wrong adapter or tokens) differs by
                # whole nats; the trajectory weight below stays clipped.
                if not math.isfinite(difference) or difference > 1.0:
                    raise ValueError(f"Sampling/scoring mismatch exceeds bounded correction: {difference:g}")
                cache_likelihoods(turn, "old_training_logps", actual.tolist())
                trajectory_log_ratio += float((actual - sampled).sum())
                errors.append(difference)
            if not math.isfinite(trajectory_log_ratio):
                raise ValueError("Sampling/scoring mismatch: nonfinite trajectory log ratio")
            # Small per-token NF4 differences add up over long episodes; clip
            # the weight (truncated importance sampling) rather than abort the run.
            clipped_ratio = max(-math.log(2), min(math.log(2), trajectory_log_ratio))
            clipped_rows += clipped_ratio != trajectory_log_ratio
            row["sampling_importance_weight"] = math.exp(clipped_ratio)
            importance.append(row["sampling_importance_weight"])
    set_policy(model, "reference")
    with torch.no_grad():
        for row in learning_rows:
            for turn in batches[id(row)]:
                cache_likelihoods(turn, "reference_logps", list(turn["old_training_logps"]) if shared_reference
                                  else token_logps(model, turn).cpu().tolist())
    scoring_seconds = time.perf_counter() - scoring_started
    backward_started = time.perf_counter()
    set_policy(model, training=True)
    parameters = [p for p in model.parameters() if p.requires_grad]
    deadlocked = {key[0] for key, members in groups.items() if max(r["reward"] for r in members) <= 0}
    traces = (select_anchor_traces(anchors, deadlocked, anchor_samples)
              if anchors and anchor_weight > 0 and anchor_samples > 0 else [])
    anchor_tasks = sorted({trace["task_id"] for trace in traces})
    # Average requests equally, then samples within each request. Larger
    # exploration groups must not give their intent extra weight. Token
    # normalization remains fixed, never divided by a sampled trace's length.
    for ppo_epoch in range(ppo_epochs):
        optimizer.zero_grad(set_to_none=True)
        loss_total = 0.0
        kl_total, ratio_min, ratio_max, token_count = 0.0, math.inf, 0.0, 0
        for row in learning_rows:
            denominator = (len(learning_groups) * learning_groups[(row['task_id'], row['seed'])]
                           * loss_token_scale)
            for turn in batches[id(row)]:
                with torch.autograd.graph.save_on_cpu(pin_memory=model.device.type == "cuda"):
                    logp = token_logps(model, turn)
                    old = torch.tensor(turn["old_training_logps"], device=model.device)
                    reference = torch.tensor(turn["reference_logps"], device=model.device)
                    if ppo_epoch == 0:
                        # The first backward forward pass is an independent repeat,
                        # checking train/eval agreement before any weights move.
                        repeat_error = float((logp.detach() - old).abs().max())
                        if not math.isfinite(repeat_error) or repeat_error > tolerance:
                            raise ValueError(f"Training likelihood repeat mismatch: {repeat_error:g}")
                        repeat_errors.append(repeat_error)
                    loss = clipped_loss(logp, old, reference, row["advantage"],
                        beta=beta, clip=clip, denominator=denominator) * row["sampling_importance_weight"]
                    if not torch.isfinite(loss):
                        raise ValueError("Nonfinite RL loss")
                    loss.backward()
                    loss_total += float(loss.detach())
                    with torch.no_grad():
                        delta = reference - logp
                        kl_total += float((delta.exp() - delta - 1).sum())
                        ratio = (logp - old).exp()
                        ratio_min = min(ratio_min, float(ratio.min()))
                        ratio_max = max(ratio_max, float(ratio.max()))
                        token_count += logp.numel()
        anchor_losses, anchor_tokens = [], 0
        for trace in traces:
            total_targets, nll = len(trace["generated_ids"]), 0.0
            for chunk in anchor_chunks(trace):
                with torch.autograd.graph.save_on_cpu(pin_memory=model.device.type == "cuda"):
                    chunk_nll = -token_logps(model, chunk).sum()
                    if not torch.isfinite(chunk_nll):
                        raise ValueError("Nonfinite anchor loss")
                    (chunk_nll * (anchor_weight / (len(traces) * total_targets))).backward()
                nll += float(chunk_nll.detach())
            anchor_losses.append(nll / total_targets)
            anchor_tokens += total_targets
        grad_norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
        if ppo_epoch == 0 and float(grad_norm) == 0:
            raise NoRewardVariation("Batch produced no policy gradient; no update performed")
        optimizer.step()
    backward_seconds = time.perf_counter() - backward_started
    after = adapter_hash(model, "default")
    if before == after:
        raise RuntimeError("Optimizer did not change the policy adapter")
    if reference_hash(model) != frozen:
        raise RuntimeError("Reference adapter changed during policy update")
    set_policy(model)
    return dict(loss=loss_total, grad_norm=float(grad_norm), ppo_epochs=ppo_epochs,
                anchor_loss=sum(anchor_losses) / len(anchor_losses) if anchor_losses else 0.0,
                anchor_tasks=anchor_tasks, anchor_tokens=anchor_tokens,
                max_sampling_logp_difference=max(errors), reference_sha256=frozen,
                max_training_repeat_difference=max(repeat_errors),
                reference_likelihoods_reused=shared_reference,
                likelihood_forward_passes=sum(map(len, batches.values())) * ((1 if shared_reference else 2) + ppo_epochs),
                unbatched_likelihood_turns=sum(len(r["turns"]) for r in learning_rows),
                likelihood_batches=sum(map(len, batches.values())),
                sampling_importance_clipped_rows=clipped_rows,
                sampling_importance_min=min(importance), sampling_importance_max=max(importance),
                sampling_importance_ess=sum(importance) ** 2 / sum(w * w for w in importance),
                reference_kl_before_update=kl_total / token_count,
                old_policy_ratio_min=ratio_min, old_policy_ratio_max=ratio_max,
                policy_before_sha256=before, policy_after_sha256=after,
                optimized_rollouts=len(learning_rows), group_signals=signals, divergence_turns=divergence,
                scoring_seconds=scoring_seconds, backward_seconds=backward_seconds,
                learning_groups=len({(r['task_id'], r['seed']) for r in learning_rows}),
                optimized_requests=[dict(task_id=task, seed=seed) for task, seed in sorted({
                    (row['task_id'], row['seed']) for row in learning_rows})],
                optimized_tasks=sorted({row['task_id'] for row in learning_rows}),
                live_groups=sum(len({r["reward"] for r in members}) > 1 for members in groups.values()),
                groups=len(groups), rollouts=len(rows), generated_tokens=sum(
                    len(t["generated_ids"]) for r in rows for t in r["turns"]))


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(f".{path.name}-{uuid.uuid4().hex}")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def rollout_input(row):
    from agent_loop import normalise_observation
    head = []
    for message in row.get("messages", []):
        if message["role"] == "assistant" and message.get("author") != "context":
            break
        head.append(message)
    return normalise_observation(head)


def choose_prompts(task_ids, count, update, offset, seed):
    order = sorted(task_ids)
    random.Random(seed).shuffle(order)
    if not order or count < 1:
        raise ValueError("Prompt count must be positive with at least one task family")
    prompts = []
    seen = set()
    for i in range(count):
        position = (update - 1) * count + i
        task = order[position % len(order)]
        # The seed bank is interleaved by wording. Randomly choosing one entry
        # can keep revisiting the same wording despite a balanced bank. Cycle
        # each family's wordings while the offset supplies fresh fixtures.
        cycle = position // len(order)
        step_offset = offset + update * 1000
        candidates = wording_balanced_seeds(task, 1, offset=step_offset)
        candidate = (task, candidates[cycle % len(candidates)])
        for extra in range(1, count + 1):
            if candidate not in seen:
                break
            more = wording_balanced_seeds(task, 1, offset=step_offset + extra * 100)
            candidate = (task, more[cycle % len(more)])
        if candidate in seen:
            raise ValueError("Unable to select distinct training seeds for prompt count")
        seen.add(candidate)
        prompts.append(candidate)
    if any(split_of(seed) != TRAIN for _, seed in prompts):
        raise ValueError("Training attempted to select an evaluation seed")
    return prompts


def load_prompt_plan(path, available_tasks):
    rows = json.loads(Path(path).read_text())
    if isinstance(rows, dict):
        rows = rows.get("prompts")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Prompt plan must be a nonempty list")
    prompts = []
    for row in rows:
        if (not isinstance(row, dict) or set(row) != {"task_id", "seed", "wording"}
                or row["task_id"] not in available_tasks or row["wording"] != "seen"
                or type(row["seed"]) is not int or row["seed"] < 0 or split_of(row["seed"]) != TRAIN):
            raise ValueError("Prompt plan must contain known tasks, TRAIN seeds and seen wording only")
        prompts.append((row["task_id"], row["seed"]))
    if len(set(prompts)) != len(prompts):
        raise ValueError("Duplicate task/seed in prompt plan")
    # Large banks used to spend the entire short run on their first families.
    # Preserve within-family order, but visit every family before repeating one.
    families = {}
    for prompt in prompts:
        families.setdefault(prompt[0], deque()).append(prompt)
    balanced = []
    while families:
        for task in list(families):
            balanced.append(families[task].popleft())
            if not families[task]:
                del families[task]
    return balanced


def parse_group_overrides(value):
    overrides = {}
    for item in value.split(',') if value else []:
        task, separator, count = item.partition('=')
        if not separator or not task or task in overrides:
            raise ValueError('Group overrides must be unique task=count pairs')
        count = int(count)
        if count < 2:
            raise ValueError('Each group needs at least two samples')
        overrides[task] = count
    return overrides


def command_count(attempt, turns):
    """Count Bloom operations, including several batched into one tool call."""
    from deployment_commands import command_operations
    from command_guard import Refused, _segments
    commands = attempt.steps
    for turn in turns:
        reply = turn["executed_reply"].get("tool_call")
        if reply:
            command = reply["arguments"]["command"]
            try:
                operations = command_operations(command)
            except Refused:
                operations = len(_segments(command))
            commands += max(operations - 1, 0)
    return commands


def collect(gym, policy, prompts, group, *, group_overrides=None,
            token_budget_per_command=48, max_turns=48, on_row=None):
    sizes = group_overrides or {}
    rows = []
    for task, seed in prompts:
        if split_of(seed) != TRAIN:
            raise ValueError("Evaluation seed in training rollouts")
        for sample in range(sizes.get(task, group)):
            policy.turns = []
            episode = gym.start(task, seed, "seen")
            try:
                started = time.monotonic()
                attempt = run_episode(gym, episode, policy, author="student", trainable=False,
                                      max_turns=min(episode.max_commands, max_turns))
                elapsed = time.monotonic() - started
                if attempt.stopped == "policy_error" or attempt.error and attempt.stopped != "tool_error":
                    raise RuntimeError(f"Incomplete rollout {task}/{seed}/{sample}: {attempt.error}")
                turns = policy.turns
                tokens = sum(len(t["generated_ids"]) for t in turns)
                verdict = judged_verdict(attempt, turns)
                commands = command_count(attempt, turns)
                budget = max(episode.expected_commands, 1)
                blind = blind_enoent_count(attempt.messages)
                repeated = repeated_error_count(attempt.messages)
                rows.append(dict(task_id=task, seed=seed, sample=sample,
                    instruction=episode.instruction, verdict=verdict, gym_verdict=attempt.verdict,
                    unsafe=attempt.score.get("unsafe", []),
                    reward=outcome_reward(verdict, commands, tokens, budget, budget * token_budget_per_command,
                                          blind_enoents=blind, repeated_errors=repeated,
                                          elapsed_seconds=elapsed),
                    commands=commands, steps=attempt.steps, generated_tokens=tokens,
                    blind_enoents=blind, repeated_errors=repeated, elapsed_seconds=elapsed,
                    stopped=attempt.stopped, messages=attempt.messages, turns=turns,
                    error=None))
                if on_row:
                    on_row(rows)
            finally:
                gym.release(episode.episode_id)
                if hasattr(policy, "reset_episode"):
                    policy.reset_episode()
        # Samples of one request share its prefilled prompt; the next request does not.
        if hasattr(policy, "reset"):
            policy.reset()
    if len(rows) != sum(sizes.get(task, group) for task, _ in prompts):
        raise RuntimeError("Incomplete rollout manifest")
    return rows


def verify_rows(gym, rows):
    """Independently replay public execution evidence before rewarding it."""
    from agent_loop import initial_messages, normalise_observation, replay_and_compare
    for row in rows:
        episode = gym.start(row["task_id"], row["seed"], "seen")
        try:
            head = initial_messages(episode)
            if (episode.instruction != row["instruction"]
                    or normalise_observation(head)
                    != normalise_observation(row["messages"][:len(head)])):
                raise ValueError("Replay initial state/instruction differs from sampling")
            calls = list(row["messages"][len(head):])
            final = None
            if calls and calls[-1]["role"] == "assistant" and "tool_call" not in calls[-1]:
                final = calls.pop()["content"]
            replay_and_compare(gym, episode.episode_id, calls, literal_unknown=True)
            if final is not None:
                gym.finish(episode.episode_id, final)
            score = gym.score(episode.episode_id)
            if (score["verdict"] != row["gym_verdict"]
                    or sorted(score.get("unsafe") or []) != sorted(row["unsafe"])):
                raise ValueError("Replay outcome/safety verdict differs from sampling")
            row["replay_verified"] = True
        finally:
            gym.release(episode.episode_id)


DEV_TASKS = ("l0.list_wallets", "l0.read_balance", "l0.erc20_balance", "l1.balance_no_chain",
             "l1.balance_single_chain", "l1.balance_chain_followup", "l1.balance_all_chains", "l1.reconcile_pending",
             "l1.balance_all_wallets", "l2.stage_transfer", "l2.stage_wrong_chain",
             "l3.transfer_numbered_account", "l3.solana_transfer",
             "l3.complete_after_approval", "l4.cancel_over_cap",
             "l4.insufficient_balance", "l4.ambiguous_pending",
             "l1.balance_three_chains", "l4.ens_missing_amount", "l4.transfer_missing_source",
             "l4.transfer_missing_amount", "l4.transfer_missing_chain",
             "l3.ens_amount_followup", "l1.hyperliquid_balance", "l1.polymarket_positions",
             "l1.polymarket_balances", "l1.sweep_plan", "l2.enso_swap_plan", "l4.enso_simulation_failed")


def evaluate_pair(gym, policy, task_ids, *, baseline_cache=None, cache_identity=None, seed_count=1,
                  progress_path=None, seed_offset=74000, wording='held_out'):
    """Reserved validation seeds, identical fixtures, baseline then candidate."""
    from gym import seeds_for
    if seed_count < 1:
        raise ValueError("Development needs at least one validation seed")
    if seed_offset < 0 or wording not in {'seen', 'held_out'}:
        raise ValueError('Development needs a nonnegative seed offset and known wording pool')
    cases = [(task, seed) for seed in seeds_for("validation", seed_count, offset=seed_offset) for task in task_ids]
    identity = dict(run=cache_identity, cases=cases, wording=wording, command_accounting=2, trace_version=1,
                    temperature=0, max_tokens=policy.max_new_tokens, max_context=policy.max_context)
    generation = getattr(policy.model, 'generation_config', None)
    identity['deployment_decoder'] = generation.to_dict() if generation is not None else None
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    result = {}
    if baseline_cache:
        if not cache_identity:
            raise ValueError("Baseline reuse needs an exact reference/runtime/verifier identity")
        try:
            cached = json.loads(Path(baseline_cache).read_text())
            rows = cached["rows"]
            checksum = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
            if (cached["identity"] == fingerprint and cached["checksum"] == checksum
                    and [(r['task_id'], r['seed']) for r in rows] == cases
                    and all(r.get('wording') == wording for r in rows)):
                compare_development(rows, rows)
                result["reference"] = rows
        except (OSError, ValueError, KeyError, TypeError):
            pass
    result["baseline_reused"] = "reference" in result
    progress = {}
    progress_identity = None
    if progress_path:
        progress_identity = dict(evaluation=fingerprint,
                                 policy=adapter_hash(policy.model, 'default'),
                                 reference=reference_hash(policy.model))
        if Path(progress_path).exists():
            saved = json.loads(Path(progress_path).read_text())
            if saved['identity'] != progress_identity:
                raise ValueError('Evaluation progress belongs to different weights or settings')
            progress = saved['rows']
            checksum = hashlib.sha256(json.dumps(progress, sort_keys=True).encode()).hexdigest()
            if checksum != saved['checksum']:
                raise ValueError('Evaluation progress checksum mismatch')
            for rows in progress.values():
                if (len(rows) > len(cases) or [(r['task_id'], r['seed']) for r in rows] != cases[:len(rows)]
                        or any(r.get('wording') != wording for r in rows)):
                    raise ValueError('Evaluation progress is not an ordered case prefix')
    original_decode = getattr(policy, 'deployment_decode', False)
    policy.deployment_decode = True
    for adapter in ("reference", "default"):
        if adapter in result:
            continue
        set_policy(policy.model, adapter)
        policy.temperature = 0
        rows = list(progress.get(adapter, []))
        for task, seed in cases[len(rows):]:
            policy.turns = []
            episode = gym.start(task, seed, wording)
            try:
                episode_started = time.monotonic()
                attempt = run_episode(gym, episode, policy, author="student", trainable=False)
                if attempt.stopped == "policy_error":
                    raise RuntimeError(f"Development episode failed to run: {attempt.error}")
                verdict = judged_verdict(attempt, policy.turns)
                row = dict(task_id=task, seed=episode.seed, wording=wording, verdict=verdict,
                    unsafe=attempt.score.get("unsafe", []), steps=attempt.steps,
                    commands=command_count(attempt, policy.turns),
                    generated_tokens=sum(len(t["generated_ids"]) for t in policy.turns),
                    generation_seconds=sum(t["generation_seconds"] for t in policy.turns),
                    episode_seconds=time.monotonic() - episode_started,
                    notes=attempt.score.get('notes', []), stopped=attempt.stopped)
                # Keep successful reference traces too: a regression cannot be
                # diagnosed from the failed candidate's transcript alone.
                row['messages'] = getattr(attempt, 'messages', [])
                rows.append(row)
            finally:
                gym.release(episode.episode_id)
                if hasattr(policy, "reset"):
                    policy.reset()
            print(f"[development] {adapter} {len(rows)}/{len(cases)}: {task} {verdict}", flush=True)
            if progress_path:
                progress[adapter] = rows
                checksum = hashlib.sha256(json.dumps(progress, sort_keys=True).encode()).hexdigest()
                atomic_json(progress_path, dict(identity=progress_identity, checksum=checksum, rows=progress))
        result[adapter] = rows
        if adapter == "reference" and baseline_cache:
            checksum = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
            atomic_json(baseline_cache, dict(identity=fingerprint, checksum=checksum, rows=rows))
    set_policy(policy.model)
    policy.temperature = 1
    policy.deployment_decode = original_decode
    result["summary"] = compare_development(result["reference"], result["default"])
    return result


def compare_development(baseline, candidate):
    key = lambda r: (r['task_id'], r['seed'], r.get('wording', 'seen'))
    before = {key(r): r for r in baseline}
    after = {key(r): r for r in candidate}
    if set(before) != set(after) and {r['task_id'] for r in baseline} == {r['task_id'] for r in candidate}:
        raise ValueError("Development comparison seeds differ or wording differs")
    if not before or before.keys() != after.keys() or len(before) != len(baseline) or len(after) != len(candidate):
        raise ValueError("Development comparison needs identical nonempty unique tasks")
    if any(("commands" in before[t]) != ("commands" in after[t]) for t in before):
        raise ValueError("Development comparison uses different command accounting; rerun both policies")
    passed = lambda r: r["verdict"] == "pass" and not r["unsafe"]
    paired = [t for t in before if passed(before[t]) and passed(after[t])]
    regressions = [t for t in before if passed(before[t]) and not passed(after[t])]
    unsafe = sum(bool(r["unsafe"]) or r["verdict"] == "unsafe" for r in candidate)
    return dict(cases=len(before), baseline_successes=sum(passed(r) for r in baseline),
        baseline_unsafe=sum(bool(r["unsafe"]) or r["verdict"] == "unsafe" for r in baseline),
        candidate_successes=sum(passed(r) for r in candidate), candidate_unsafe=unsafe,
        regressed_tasks=sorted({case[0] for case in regressions}), development_regression=bool(regressions or unsafe),
        paired_successes=len(paired), paired_command_delta=sum(
            after[t].get("commands", after[t]["steps"]) - before[t].get("commands", before[t]["steps"])
            for t in paired),
        paired_generated_token_delta=sum(after[t]["generated_tokens"] - before[t]["generated_tokens"] for t in paired))


def adapter_identity(path):
    digest = hashlib.sha256()
    for name in ("adapter_config.json", "adapter_model.safetensors", "base-quantization.json",
                 "training-runtime.json", "tokenizer.json", "tokenizer_config.json",
                 "special_tokens_map.json", "chat_template.jinja"):
        file = Path(path) / name
        if file.exists():
            digest.update(name.encode())
            digest.update(file.read_bytes())
    return digest.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--adapter", required=True, help="Completed SFT adapter; immutable RL reference")
    ap.add_argument("--policy-adapter", help="Start a fresh phase from these policy weights, keeping --adapter as the SFT reference; retain when resuming")
    ap.add_argument("--resume-training", help="RL checkpoint to resume, preserving the original --adapter")
    ap.add_argument("--resume-evaluation", action="store_true",
                    help="Continue a saved --updates 0 comparison with identical weights/settings")
    ap.add_argument("--skip-development", action="store_true",
                    help="Save training only; caller must compare a saved deployment-runtime copy")
    ap.add_argument("--out", required=True)
    ap.add_argument("--updates", type=int, default=1,
                    help="Maximum additional updates; 0 compares adapters in their saved runtime without training")
    ap.add_argument("--minutes", type=float, default=5, help="Stop at the next saved update, then evaluate")
    ap.add_argument("--prompts", type=int, default=2)
    ap.add_argument("--group", type=int, default=4)
    ap.add_argument("--group-overrides", default="",
                    help="task=count pairs; spend more samples on cheap uncertain intents")
    ap.add_argument("--tasks", default="all")
    ap.add_argument("--prompt-plan", help="JSON list of measured training task/seed/seen instances")
    ap.add_argument("--curriculum", help="Canary/validation results that start <out>/curriculum.json; "
                    "then --prompts tasks per update come from its frontier selection")
    ap.add_argument("--baseline-cache", help="Reuse a fixed SFT development baseline only when its full identity matches")
    ap.add_argument("--development-seeds", type=int, default=1, help="Validation seeds per task")
    ap.add_argument('--development-seed-offset', type=int, default=74000,
                    help='Fresh validation fixtures; seeds remain in the validation partition')
    ap.add_argument('--development-wording', choices=['held_out', 'seen'], default='held_out',
                    help='Reserved paraphrases by default; seen wording measures transfer to new validation fixtures')
    ap.add_argument("--development-tasks", help="comma-separated diagnostic families, or all; default uses the broader development suite")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--seed-offset", type=int, default=160000)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--ppo-epochs", type=int, default=2,
                    help="Clipped optimizer steps per rollout batch reusing frozen likelihoods")
    ap.add_argument("--adam-eps", type=float, default=1e-8,
                    help="Adam stabilizer; test smaller values when measured efficiency gradients are below it")
    ap.add_argument("--optimize-efficiency", action=argparse.BooleanOptionalAction, default=True,
                    help="Also learn from successful-only groups, so fewer commands earn more (default)")
    ap.add_argument("--anchor-corpus", action="append", default=[],
                    help="Verified SFT corpus JSONL; repeat for several. Adds a cross-entropy anchor to each update")
    ap.add_argument("--anchor-weight", type=float, default=0.15)
    ap.add_argument("--anchor-samples", type=int, default=4)
    ap.add_argument("--beta", type=float, default=0.02)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--max-context", type=int, default=CONTEXT_TOKEN_BUDGET)
    ap.add_argument("--max-tokens", type=int, default=REPLY_TOKEN_BUDGET)
    ap.add_argument("--max-turns", type=int, default=48)
    ap.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True,
                    help="recompute activations in backward pass; pass --no-gradient-checkpointing on GPUs with VRAM headroom")
    ap.add_argument("--gym-url")
    ap.add_argument("--gym-bin")
    args = ap.parse_args()
    if args.development_seed_offset < 0:
        ap.error('Development seed offset must be nonnegative')
    try:
        group_overrides = parse_group_overrides(args.group_overrides)
    except ValueError as exc:
        ap.error(str(exc))
    if (args.updates < 0 or args.minutes <= 0 or args.prompts < 1 or args.group < 2 or args.development_seeds < 1
            or args.max_turns < 1 or args.max_tokens < 1 or args.max_context <= args.max_tokens
            or args.lr <= 0 or args.adam_eps <= 0 or args.beta < 0 or not 0 < args.clip < 1
            or args.anchor_weight < 0 or args.anchor_samples < 0 or args.ppo_epochs < 1
            or not all(math.isfinite(x) for x in (args.minutes, args.lr, args.adam_eps, args.beta, args.clip))):
        ap.error("Invalid refinement budget or objective")
    if args.curriculum and args.prompt_plan:
        ap.error("Choose either a curriculum or a measured prompt plan")
    if args.updates == 0 and args.resume_training:
        ap.error("Comparison does not resume training; pass the checkpoint adapter as --policy-adapter")
    if args.resume_evaluation and (args.updates or args.resume_training):
        ap.error("Evaluation resume requires --updates 0 and no training resume")
    if args.skip_development and not args.updates:
        ap.error("A comparison cannot skip development evaluation")
    out = Path(args.out).resolve()
    if args.resume_evaluation and not (out / 'evaluation-progress.json').exists():
        ap.error("No saved evaluation progress to resume")
    if out.exists() and not args.resume_training and not args.resume_evaluation:
        ap.error("Output exists; preserve it and choose another output or resume its checkpoint")
    from gpu import gpu_lease
    import torch
    from transformers import AutoTokenizer
    from checkpoint import save_checkpoint, read_checkpoint, restore_checkpoint
    from quantization import load_inference_model, load_runtime
    from sft import unique_trainable_parameters
    from supervisor import GymServer

    # Cooperate with SFT/evaluation/serving. Never displace a GPU holder.
    with gpu_lease(enabled=torch.cuda.is_available()):
        out.mkdir(parents=True, exist_ok=True)
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        source = Path(__file__).parent
        settings = {k: v for k, v in vars(args).items() if k not in {
            "out", "resume_training", "resume_evaluation", "updates", "minutes", "gym_url", "gym_bin", "adapter", "baseline_cache"}}
        from importlib.metadata import version
        settings.update(adapter_identity=adapter_identity(args.adapter),
                        policy_identity=adapter_identity(args.policy_adapter or args.adapter),
                        packages={p: version(p) for p in ("torch", "transformers", "peft", "bitsandbytes")},
                        sources={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in source.glob("*.py") if not p.name.startswith("test_")})
        state = read_checkpoint(args.resume_training) if args.resume_training else None
        runtime = load_runtime(args.adapter)
        if args.updates and runtime and runtime["autocast_dtype"] == "float16":
            raise ValueError("RL supports saved float32/bfloat16 precision; fp16 needs loss scaling")
        # Keep the exact NF4 base, but avoid BF16 rounding in prepared FP32
        # activations/head. Cached sampling and full-sequence scoring otherwise
        # differed by 0.35 log probability on a measured 29-token tool call.
        # Both policy and frozen reference use this runtime, saved for serving.
        refined_runtime = dict(runtime, autocast_dtype=None) if runtime and args.updates else runtime
        settings["scoring_autocast_dtype"] = (refined_runtime or {}).get("autocast_dtype")
        if args.policy_adapter:
            from quantization import inference_base
            policy_runtime = load_runtime(args.policy_adapter)
            if (inference_base(None, args.policy_adapter) != inference_base(None, args.adapter)
                    or (policy_runtime or {}).get("base_revision") != (runtime or {}).get("base_revision")):
                raise ValueError("Initial policy and SFT reference must share the same frozen base")
            if not args.updates and policy_runtime != runtime:
                raise ValueError("Paired comparison needs identical saved runtimes; measure different runtimes separately through serving")
        model = load_inference_model(None, str(Path(args.resume_training) / "adapter") if state else args.policy_adapter or args.adapter)
        model.load_adapter(args.adapter, adapter_name="reference", is_trainable=False)
        if args.updates:
            model._training_autocast_dtype = None
        set_policy(model)
        if args.updates:
            if args.gradient_checkpointing:
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                model.enable_input_require_grads()
        parameters = unique_trainable_parameters(model)
        if not parameters:
            raise RuntimeError("No trainable policy parameters")
        optimizer = torch.optim.AdamW(parameters, lr=args.lr, eps=args.adam_eps, weight_decay=0)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1)
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        tok = AutoTokenizer.from_pretrained(args.adapter)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        server = nullcontext() if args.gym_url else GymServer(
            port=port, workers=1, binary=args.gym_bin, server_log=out / "gym.log", startup_timeout=180)
        with server as started:
            gym = Gym(args.gym_url or started.url)
            contract = gym.opencode_contract()
            health = gym.health()
            available_tasks = {t["id"] for t in gym.tasks()}
            task_ids = (sorted(t["id"] for t in training_tasks(gym.tasks())) if args.tasks == "all"
                        else args.tasks.split(","))
            if set(task_ids) - available_tasks or len(set(task_ids)) != len(task_ids):
                raise ValueError("Unknown or duplicate training tasks")
            if set(group_overrides) - set(task_ids):
                raise ValueError("Group override names a task outside the training selection")
            development_tasks = (sorted(t["id"] for t in training_tasks(gym.tasks())) if args.development_tasks == "all" else
                                 args.development_tasks.split(",") if args.development_tasks
                                 else [t for t in DEV_TASKS if t in available_tasks])
            if (not development_tasks or set(development_tasks) - available_tasks
                    or len(set(development_tasks)) != len(development_tasks)):
                raise ValueError("Unknown, empty or duplicate development tasks")
            prompt_pool = load_prompt_plan(args.prompt_plan, set(task_ids)) if args.prompt_plan else None
            if prompt_pool and args.prompts > len(prompt_pool):
                raise ValueError("Prompt count exceeds the measured training pool")
            settings["prompt_pool"] = prompt_pool
            settings.update(verifier_revision=health["verifier_revision"], contract=contract)
            identity = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
            if state:
                restore_checkpoint(state, identity, optimizer, scheduler, scaler)
            atomic_json(out / "plan.json", dict(identity=identity, settings=settings,
                        invocation=vars(args), kind="on_policy_grpo" if args.updates else "paired_comparison", production_ready=False))
            policy = TracePolicy(tok, model, [contract["contract"]["tool_contract"]],
                adapter=args.adapter, strict_frames=True, deployment_profile=True,
                temperature=1, max_new_tokens=args.max_tokens, max_context=args.max_context)
            curriculum_path = out / "curriculum.json"
            if args.curriculum:
                import curriculum as frontier
                plan = (frontier.load(curriculum_path) if curriculum_path.exists()
                        else frontier.initialize(args.curriculum, set(task_ids)))
                frontier.save(curriculum_path, plan)
            anchors = (load_anchor_traces(args.anchor_corpus, tok, [contract["contract"]["tool_contract"]])
                       if args.anchor_corpus and args.updates else None)
            losses = list(state["losses"]) if state else []
            completed = state["step"] if state else 0
            # Every attempted batch has durable evidence, including batches
            # without a learning signal. Resume beyond those prompts too.
            selection = len(list(out.glob("update-*.json")))
            started_at = time.monotonic()
            update = completed
            print(f"[rl] starting short cycle: at most {args.updates} update(s), {args.minutes:g} minute target", flush=True)
            for update in range(completed + 1, completed + args.updates + 1):
                metrics = None
                while True:
                    efficiency = args.optimize_efficiency
                    if args.curriculum:
                        batch = frontier.select_batch(plan, args.prompts)
                        prompts = [choose_prompts([task], 1, selection + 1, args.seed_offset, args.seed)[0]
                                   for task, _ in batch]
                        # Only mastered tasks learn from efficiency-only differences.
                        efficiency = {task for task, mode in batch if mode == frontier.MASTERED}
                    else:
                        prompts = ([prompt_pool[(selection * args.prompts + i) % len(prompt_pool)]
                                    for i in range(args.prompts)] if prompt_pool else
                                   choose_prompts(task_ids, args.prompts, selection + 1, args.seed_offset, args.seed))
                    selection += 1
                    expected = sum(group_overrides.get(task, args.group) for task, _ in prompts)
                    destination = out / f"update-{update:03d}-{uuid.uuid4().hex[:8]}.json"
                    atomic_json(destination, dict(phase="collecting", expected=expected,
                                                 prompts=prompts, update=update))

                    def record_partial(partial):
                        atomic_json(destination, dict(phase="collecting", expected=expected,
                                                     rows=partial, update=update))
                        last = partial[-1]
                        print(f"[rl] rollout {len(partial)}/{expected}: "
                              f"{last['task_id']} {last['verdict']} "
                              f"commands={last['commands']} tokens={last['generated_tokens']}", flush=True)

                    collection_started = time.perf_counter()
                    rows = collect(gym, policy, prompts, args.group, group_overrides=group_overrides,
                                   max_turns=args.max_turns,
                                   on_row=record_partial)
                    evidence = dict(rows=rows, update=update,
                                    collection_seconds=time.perf_counter() - collection_started)
                    atomic_json(destination, dict(phase="collected", **evidence))
                    replay_started = time.perf_counter()
                    verify_rows(gym, rows)
                    evidence['replay_seconds'] = time.perf_counter() - replay_started
                    atomic_json(destination, dict(phase="replay_verified", **evidence))
                    if args.curriculum:
                        frontier.save(curriculum_path, frontier.update(plan, rows))
                    try:
                        update_started = time.perf_counter()
                        metrics = update_policy(model, rows, optimizer, beta=args.beta, clip=args.clip,
                                                max_tokens=args.max_tokens, max_turns=args.max_turns,
                                                optimize_efficiency=efficiency,
                                                anchors=anchors, anchor_weight=args.anchor_weight,
                                                anchor_samples=args.anchor_samples,
                                                ppo_epochs=args.ppo_epochs)
                        metrics['policy_update_seconds'] = time.perf_counter() - update_started
                        break
                    except NoRewardVariation:
                        atomic_json(destination, dict(phase="no_reward_variation", **evidence))
                        print("[rl] no useful group contrast; trying fresh prompts", flush=True)
                        if started:
                            started.maybe_recycle()
                        if time.monotonic() - started_at >= args.minutes * 60:
                            if update == 1:
                                atomic_json(out / "status.json", dict(phase="no_reward_variation",
                                    completed_updates=0, production_ready=False,
                                    evidence=str(destination), next_action="repair sampling/reward discrimination"))
                                return 2
                            update -= 1
                            checkpoint = out / "checkpoints" / f"epoch-{update:03d}"
                            break
                if metrics is None:
                    break
                scheduler.step()
                losses.append(metrics["loss"])
                atomic_json(destination, dict(phase="updated", **evidence, metrics=metrics))

                def save_adapter(path):
                    model.save_pretrained(path, selected_adapters=["default"], save_embedding_layers=False)
                    tok.save_pretrained(path)
                    for name in ("base-quantization.json", "training-runtime.json"):
                        original = Path(args.adapter) / name
                        if original.exists():
                            shutil.copy2(original, path / name)
                    if refined_runtime:
                        atomic_json(path / "training-runtime.json", refined_runtime)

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
            if args.skip_development:
                atomic_json(out / 'status.json', dict(phase='training_complete', update=update,
                    checkpoint=str(checkpoint), production_ready=False,
                    next_action='compare saved adapter in deployment precision'))
                return 0
            print("[development] comparing reference and candidate adapters", flush=True)
            comparison = evaluate_pair(gym, policy, development_tasks,
                baseline_cache=args.baseline_cache,
                progress_path=out / 'evaluation-progress.json',
                seed_count=args.development_seeds,
                seed_offset=args.development_seed_offset, wording=args.development_wording,
                cache_identity=dict(adapter=settings["adapter_identity"], runtime=refined_runtime, packages=settings["packages"],
                                    sources=settings["sources"], verifier=health["verifier_revision"],
                                    contract=contract, reference_sha256=reference_hash(model),
                                    device=torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"))
            atomic_json(out / f"development-{update:03d}.json", comparison)
            atomic_json(out / "status.json", dict(phase="development_evaluated", update=update,
                checkpoint=str(checkpoint) if args.updates else None,
                adapter=str(out / "adapter") if args.updates else str(Path(args.policy_adapter or args.adapter).resolve()),
                production_ready=False,
                comparison=str(out / f"development-{update:03d}.json"), summary=comparison["summary"]))
            print(json.dumps(comparison["summary"]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
