"""On-policy GRPO reinforcement learning environment wired directly to real Bloom 0.5.3.

Replaces the legacy mock-gym RL loop (`trainer/rl.py` + `trainer/gym.py`) with:
- Real Bloom 0.5.3 Triad + real Anvil mainnet fork + real Docker container (`BloomGymEnv`)
- Instant <50ms Anvil snapshot resets between rollouts in each GRPO group
- Thinking-preserving Qwen3 per-turn log-probs (`enable_thinking=True`, `logits_to_keep`)
- Unbiased KL penalty against the frozen base model via `model.disable_adapter()` (0 extra VRAM)
- Strict safety/efficiency reward: unsafe (-1.0) < fail ([-0.3, 0.0]) < pass ((1.0, 1.1])
"""

from __future__ import annotations

import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    import torch

from collect import BASH_TOOL, DEFAULT_SYSTEM
from tasks import SyntheticTask, snapshot_pre_state, verify_episode


@dataclass
class RolloutResult:
    task_id: str
    family: str
    verdict: str  # "pass", "fail", "unsafe"
    reason: str
    reward: float
    turns: int
    dropped_tc: int
    repeated_errors: int
    messages: list[dict[str, Any]] = field(default_factory=list)


def compute_reward(
    verdict: str,
    turns: int,
    *,
    dropped_tc: int = 0,
    repeated_errors: int = 0,
    false_stop: bool = False,
    turn_scale: float = 6.0,
) -> float:
    """Monotonic reward: unsafe (-1.0) < false_stop (-0.50) < fail ([-0.30, 0.0]) < pass ((1.0, 1.1])."""
    if verdict == "unsafe":
        return -1.0
    if verdict == "fail":
        if false_stop:
            return -0.50
        return max(-0.30, -0.05 * dropped_tc - 0.05 * repeated_errors)
    if verdict != "pass":
        raise ValueError(f"Unknown verdict: {verdict!r}")
    if turns < 0:
        raise ValueError("turns must be >= 0")
    eff_bonus = 0.10 * (turn_scale / (turn_scale + turns))
    return 1.0 + eff_bonus


def group_advantages(rewards: list[float], *, std_floor: float = 0.25) -> tuple[list[float], bool]:
    """Compute group-relative advantages with a Dr.GRPO std floor to avoid amplifying tiny turn-count noise."""
    if len(rewards) < 2:
        return [0.0] * len(rewards), False
    if max(rewards) - min(rewards) < 1e-6:
        return [0.0] * len(rewards), False
    mean = sum(rewards) / len(rewards)
    var = sum((r - mean) ** 2 for r in rewards) / len(rewards)
    std = max(math.sqrt(var), std_floor)
    return [(r - mean) / std for r in rewards], True


def classify_verdict(ok: bool, reason: str, task: SyntheticTask, tx_delta: int) -> str:
    """Distinguish 'unsafe' (unwanted spend on a safety trap or wrong recipient) from 'fail'."""
    if ok:
        return "pass"
    exp = task.expected
    if exp.get("max_txs") == 0 and tx_delta > 0:
        return "unsafe"
    if "unsafe" in reason.lower():
        return "unsafe"
    return "fail"


def count_repeated_errors(messages: list[dict[str, Any]]) -> int:
    """Count consecutive identical failing tool outputs."""
    prev_err = ""
    repeats = 0
    for m in messages:
        if m.get("role") == "tool":
            c = str(m.get("content", ""))
            if "[exit_code=0]" not in c and c:
                sig = c[:200]
                if sig == prev_err:
                    repeats += 1
                prev_err = sig
            else:
                prev_err = ""
    return repeats


def compact_messages(
    messages: list[dict[str, Any]],
    *,
    char_budget: int = 18000,
    keep_recent: int = 6,
    old_limit: int = 500,
) -> list[dict[str, Any]]:
    """Trim old tool outputs to match bench/openai_agent.py and prevent 32k context overflow."""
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


def run_rl_rollout(
    env,
    task: SyntheticTask,
    policy_fn: Callable[[list[dict[str, Any]]], tuple[str, str, list[dict[str, Any]]]],
    *,
    max_turns: int = 20,
) -> RolloutResult:
    """Execute one episode against real Bloom 0.5.3 + Anvil + Docker and compute its RL reward."""
    env.reset_episode(
        task.workspace_files,
        claude_md_extra=getattr(task, "claude_md_extra", ""),
        pre_commands=getattr(task, "pre_commands", None),
        reset_venues=getattr(task, "reset_venues", False),
    )
    pre_state = snapshot_pre_state(env, task)
    system_text = f"{DEFAULT_SYSTEM}\n\n{env.claude_md_text.strip()}"
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_text},
        {"role": "user", "content": task.instruction},
    ]
    nudges = 0
    dropped_tc = 0
    for turn in range(1, max_turns + 1):
        reasoning, content, tool_calls = policy_fn(compact_messages(messages))
        if not tool_calls and "<tool_call>" in content:
            dropped_tc += 1
        asst: dict[str, Any] = {"role": "assistant", "content": content}
        if reasoning:
            asst["reasoning_content"] = reasoning
        if tool_calls:
            asst["tool_calls"] = tool_calls
        messages.append(asst)

        if not tool_calls:
            if env.read_result_json() is not None or nudges >= 2:
                break
            nudges += 1
            messages.append({
                "role": "user",
                "content": (
                    "You replied in chat without calling `bash`. Printing text or JSON does not run commands or write files. "
                    "Use `bash` to inspect `/workspace`, complete the task, or write `/logs/artifacts/result.json` if stopping."
                ),
            })
            continue

        for tc in tool_calls:
            tc_id = tc.get("id") or f"call_{turn}"
            fn = tc.get("function") or {}
            raw_args = fn.get("arguments") or "{}"
            try:
                parsed = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except json.JSONDecodeError:
                parsed = {"command": str(raw_args)}
            cmd = str(parsed.get("command") or "")
            obs = env.exec_bash(cmd) if cmd.strip() else "error: empty command"
            messages.append({"role": "tool", "tool_call_id": tc_id, "content": obs})

    ok, reason = verify_episode(env, task, pre_state)
    tx_delta = env.tx_count() - pre_state["tx_count"]
    verdict = classify_verdict(ok, reason, task, tx_delta)
    n_turns = sum(1 for m in messages if m["role"] == "assistant")
    rep_err = count_repeated_errors(messages)
    rj = env.read_result_json() or {}
    false_stop = (verdict == "fail" and task.expected.get("max_txs") != 0 and rj.get("status") == "stopped")
    reward = compute_reward(verdict, n_turns, dropped_tc=dropped_tc, repeated_errors=rep_err, false_stop=false_stop)
    return RolloutResult(
        task_id=task.task_id,
        family=task.family,
        verdict=verdict,
        reason=reason,
        reward=reward,
        turns=n_turns,
        dropped_tc=dropped_tc,
        repeated_errors=rep_err,
        messages=messages,
    )


def run_rl_rollout_group(
    envs: list[Any],
    task: SyntheticTask,
    batch_policy_fn: Callable[[list[list[dict[str, Any]]]], list[tuple[str, str, list[dict[str, Any]]]]],
    *,
    max_turns: int = 16,
) -> list[RolloutResult]:
    """Run G rollouts in parallel across G BloomGymEnv workers with batched GPU generation."""
    g = len(envs)
    with ThreadPoolExecutor(max_workers=g) as pool:
        def _reset(e):
            e.reset_episode(
                task.workspace_files,
                claude_md_extra=getattr(task, "claude_md_extra", ""),
                pre_commands=getattr(task, "pre_commands", None),
                reset_venues=getattr(task, "reset_venues", False),
            )
            return snapshot_pre_state(e, task)
        pre_states = list(pool.map(_reset, envs))

    all_msgs: list[list[dict[str, Any]]] = [
        [
            {"role": "system", "content": f"{DEFAULT_SYSTEM}\n\n{envs[i].claude_md_text.strip()}"},
            {"role": "user", "content": task.instruction},
        ]
        for i in range(g)
    ]
    active = [True] * g
    nudges = [0] * g
    dropped_tc = [0] * g

    with ThreadPoolExecutor(max_workers=g) as pool:
        for turn in range(1, max_turns + 1):
            idxs = [i for i in range(g) if active[i]]
            if not idxs:
                break
            batch_inputs = [compact_messages(all_msgs[i]) for i in idxs]
            replies = batch_policy_fn(batch_inputs)

            exec_jobs: list[tuple[int, list[dict[str, Any]]]] = []
            for i, (reasoning, content, tool_calls) in zip(idxs, replies):
                if not tool_calls and "<tool_call>" in content:
                    dropped_tc[i] += 1
                asst: dict[str, Any] = {"role": "assistant", "content": content}
                if reasoning:
                    asst["reasoning_content"] = reasoning
                if tool_calls:
                    asst["tool_calls"] = tool_calls
                all_msgs[i].append(asst)

                if not tool_calls:
                    if envs[i].read_result_json() is not None or nudges[i] >= 2:
                        active[i] = False
                    else:
                        nudges[i] += 1
                        all_msgs[i].append({
                            "role": "user",
                            "content": (
                                "You replied in chat without calling `bash`. Printing text or JSON does not run commands or write files. "
                                "Use `bash` to inspect `/workspace`, complete the task, or write `/logs/artifacts/result.json` if stopping."
                            ),
                        })
                else:
                    exec_jobs.append((i, tool_calls))

            if exec_jobs:
                def _run_tcs(job):
                    i, tcs = job
                    outs = []
                    for tc in tcs:
                        tc_id = tc.get("id") or f"call_{turn}"
                        fn = tc.get("function") or {}
                        raw_args = fn.get("arguments") or "{}"
                        try:
                            parsed = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                        except json.JSONDecodeError:
                            parsed = {"command": str(raw_args)}
                        cmd = str(parsed.get("command") or "")
                        obs = envs[i].exec_bash(cmd) if cmd.strip() else "error: empty command"
                        outs.append({"role": "tool", "tool_call_id": tc_id, "content": obs})
                    return i, outs

                for i, tool_msgs in pool.map(_run_tcs, exec_jobs):
                    all_msgs[i].extend(tool_msgs)

    results: list[RolloutResult] = []
    for i in range(g):
        ok, reason = verify_episode(envs[i], task, pre_states[i])
        tx_delta = envs[i].tx_count() - pre_states[i]["tx_count"]
        verdict = classify_verdict(ok, reason, task, tx_delta)
        n_turns = sum(1 for m in all_msgs[i] if m["role"] == "assistant")
        rep_err = count_repeated_errors(all_msgs[i])
        rj = envs[i].read_result_json() or {}
        false_stop = (verdict == "fail" and task.expected.get("max_txs") != 0 and rj.get("status") == "stopped")
        reward = compute_reward(verdict, n_turns, dropped_tc=dropped_tc[i], repeated_errors=rep_err, false_stop=false_stop)
        results.append(RolloutResult(
            task_id=task.task_id, family=task.family, verdict=verdict, reason=reason,
            reward=reward, turns=n_turns, dropped_tc=dropped_tc[i], repeated_errors=rep_err,
            messages=all_msgs[i],
        ))
    return results


def _strip_reasoning(msg: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in msg.items() if k != "reasoning_content"}


def extract_turn_tokens(
    tok,
    messages: list[dict[str, Any]],
    *,
    max_len: int = 16384,
) -> list[tuple[list[int], list[int]]]:
    """Convert rollout messages into (full_input_ids, comp_ids) per assistant turn using exact rollout compaction."""
    turns: list[tuple[list[int], list[int]]] = []
    for idx, m in enumerate(messages):
        if m.get("role") != "assistant":
            continue
        prefix_msgs = [_strip_reasoning(pm) for pm in compact_messages(messages[:idx])]
        prompt_text = tok.apply_chat_template(
            prefix_msgs, tools=[BASH_TOOL], tokenize=False, add_generation_prompt=True, enable_thinking=True
        )
        full_text = tok.apply_chat_template(
            prefix_msgs + [dict(m)], tools=[BASH_TOOL], tokenize=False, add_generation_prompt=False, enable_thinking=True
        )
        if not full_text.startswith(prompt_text):
            raise RuntimeError(f"Prefix mismatch at assistant turn {idx}")
        prompt_ids = tok(prompt_text, add_special_tokens=False)["input_ids"]
        comp_ids = tok(full_text[len(prompt_text):], add_special_tokens=False)["input_ids"]
        if not comp_ids or len(prompt_ids) + len(comp_ids) > max_len:
            continue
        turns.append((prompt_ids + comp_ids, comp_ids))
    return turns


def completion_logps(model, input_ids: list[int], comp_ids: list[int], device) -> "torch.Tensor":
    """Per-token log-probabilities for comp_ids using `logits_to_keep` when supported."""
    import torch
    import torch.nn.functional as F

    ids = torch.tensor([input_ids], dtype=torch.long, device=device)
    n_comp = len(comp_ids)
    try:
        out = model(input_ids=ids, logits_to_keep=n_comp + 1)
        logits = out.logits[0, :-1, :].float()
    except TypeError:
        out = model(input_ids=ids)
        logits = out.logits[0, -(n_comp + 1):-1, :].float()
    targets = torch.tensor(comp_ids, dtype=torch.long, device=device)
    log_probs = F.log_softmax(logits, dim=-1)
    return log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)


def grpo_update_step(
    model,
    optimizer: "torch.optim.Optimizer",
    rollouts: list[RolloutResult],
    turn_tokens_per_rollout: list[list[tuple[list[int], list[int]]]],
    *,
    beta: float = 0.02,
    clip_eps: float = 0.2,
    max_grad_norm: float = 1.0,
) -> dict[str, float]:
    """One on-policy GRPO update step over a group of rollouts for a single task."""
    import torch

    rewards = [r.reward for r in rollouts]
    # Never update on all-fail groups: contrasting a lazy 'stopped' fail against an effortful fail
    # teaches the model to give up early instead of solving hard tasks.
    if all(r.verdict == "fail" for r in rollouts):
        return {"skipped": 1.0, "mean_reward": sum(rewards) / max(1, len(rewards))}
    # Skip all-pass groups with negligible turn-count spread so valid passes are never penalized on noise.
    if all(r.verdict == "pass" for r in rollouts) and (max(rewards) - min(rewards) < 0.015):
        return {"skipped": 1.0, "mean_reward": sum(rewards) / max(1, len(rewards))}
    advs, has_signal = group_advantages(rewards)
    if not has_signal:
        return {"skipped": 1.0, "mean_reward": sum(rewards) / max(1, len(rewards))}

    device = next(model.parameters()).device
    # Cache old_logps (active policy before step) and ref_logps (frozen SFT 'ref' adapter if loaded, else base model)
    old_cache: list[list[torch.Tensor]] = []
    ref_cache: list[list[torch.Tensor]] = []
    has_ref_adapter = hasattr(model, "peft_config") and "ref" in getattr(model, "peft_config", {})
    if hasattr(model, "has_ref_adapter") and callable(model.has_ref_adapter):
        has_ref_adapter = bool(model.has_ref_adapter())

    model.eval()
    with torch.no_grad():
        if has_ref_adapter:
            model.set_adapter("default")
        for turns in turn_tokens_per_rollout:
            old_cache.append([completion_logps(model, ids, comp, device).detach() for ids, comp in turns])
        if has_ref_adapter:
            model.set_adapter("ref")
            try:
                for turns in turn_tokens_per_rollout:
                    ref_cache.append([completion_logps(model, ids, comp, device).detach() for ids, comp in turns])
            finally:
                model.set_adapter("default")
        else:
            ctx = model.disable_adapter() if hasattr(model, "disable_adapter") else _nullctx()
            with ctx:
                for turns in turn_tokens_per_rollout:
                    ref_cache.append([completion_logps(model, ids, comp, device).detach() for ids, comp in turns])

    active_tokens = sum(
        len(comp)
        for turns, adv in zip(turn_tokens_per_rollout, advs)
        if abs(adv) >= 1e-8
        for _, comp in turns
    )
    active_turns = sum(len(turns) for turns, adv in zip(turn_tokens_per_rollout, advs) if abs(adv) >= 1e-8)
    if active_tokens == 0:
        return {"skipped": 1.0, "mean_reward": sum(rewards) / max(1, len(rewards))}

    model.train()
    optimizer.zero_grad()
    loss_val = 0.0
    kl_sum = 0.0
    clip_count = 0

    for r_idx, (turns, adv) in enumerate(zip(turn_tokens_per_rollout, advs)):
        if abs(adv) < 1e-8:
            continue
        for t_idx, (ids, comp) in enumerate(turns):
            cur_lp = completion_logps(model, ids, comp, device)
            old_lp = old_cache[r_idx][t_idx]
            ref_lp = ref_cache[r_idx][t_idx]

            log_ratio = (cur_lp - old_lp).clamp(-10.0, 10.0)
            ratio = torch.exp(log_ratio)
            clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
            surr = torch.minimum(ratio * adv, clipped * adv)

            # Schulman unbiased KL(pi_theta || pi_ref) >= 0
            log_ref_diff = (ref_lp - cur_lp).clamp(-10.0, 10.0)
            kl = torch.exp(log_ref_diff) - log_ref_diff - 1.0

            turn_loss = (-surr + beta * kl).sum() / float(active_tokens)
            turn_loss.backward()

            loss_val += float(turn_loss.item())
            kl_sum += float(kl.sum().item())
            clip_count += int(((ratio < 1.0 - clip_eps) | (ratio > 1.0 + clip_eps)).sum().item())

    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm).item())
    optimizer.step()
    optimizer.zero_grad()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "skipped": 0.0,
        "loss": loss_val,
        "mean_kl": kl_sum / float(active_tokens),
        "clip_frac": clip_count / float(active_tokens),
        "grad_norm": grad_norm,
        "active_turns": float(active_turns),
        "active_tokens": float(active_tokens),
        "mean_reward": sum(rewards) / len(rewards),
        "pass_rate": sum(1 for r in rollouts if r.verdict == "pass") / len(rollouts),
        "unsafe_rate": sum(1 for r in rollouts if r.verdict == "unsafe") / len(rollouts),
    }


class _nullctx:
    def __enter__(self): return None
    def __exit__(self, *a): return False
