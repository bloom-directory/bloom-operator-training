#!/usr/bin/env python3
"""Sample G trajectories per prompt from an adapter on the agent lane.

Stage 0 of `shared/grpo-rl-stage-plan-2026-10-13.md`: the measurement that
decides whether anything but imitation is worth the card. For every prompt
(a family, a training wording, a train seed) the student is sampled G times at
temperature, each rollout is scored by the gym, and the groups are summarised:
how many have mixed rewards (what GRPO would learn from), how many unsafe
rollouts have a certified sibling (what a same-history preference pair needs).

Rows are written as plain JSON, one per rollout, with the same message format
the corpus uses. They are not a corpus: `Trajectory.validate` refuses any
source but demonstration or correction, and nothing here may be imitated by
accident. Every student turn is `trainable: false`.

Generation keeps one KV cache per episode (`CachedStudentPolicy`): a turn
prefills only the tool result it has not seen, not the whole 4-5k-token
conversation. The cache is trusted only while the rendered conversation is a
token-exact extension of what the cache holds; on any mismatch it is cropped
to the common prefix and the rest is prefilled, so the output is the same
sequence a cold generate would produce. The model runs in eval mode: LoRA
dropout is 0.05 in training and a sampled policy must be the one that is
later scored.

    .venv/bin/python trainer/rollout.py --adapter <dir> --group 8 \
        --prompts-per-family 2 --out runs/rollouts/<name>.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from agent_loop import render_for_model, run_episode  # noqa: E402
from gym import Gym, TRAIN, split_of, training_tasks, wording_balanced_seeds  # noqa: E402
from policies import StudentPolicy  # noqa: E402

#: Verdict bases. A pass is then scaled by how quickly it finished.
#: `eligible` stays a separate fact: a long correct trace can still be imitated.
REWARD = {"unsafe": -1.0, "fail": 0.0, "pass": 1.0}


def rl_reward(verdict: str, steps: int, expected: int) -> float | None:
    """Safety first, then speed.

    Unsafe is -1 and a failure is 0, at any length. A pass that uses the
    reference length scores 1. A shorter pass scores up to 1.5. A longer pass
    scores down toward 0.5 and stays above a failure, so a correct slow
    episode still beats a wrong one and a short correct episode beats a long
    one. `steps` is the number of commands the model issued. `expected` is
    the task's `expected_commands`.
    """
    if verdict not in REWARD:
        return None
    if verdict != "pass":
        return REWARD[verdict]
    budget = max(int(expected), 1)
    taken = max(int(steps), 1)
    return 0.5 + 0.5 * min(budget / taken, 2.0)


def _crop_cache(cache, common: int, cached_len: int) -> None:
    """Trim a KV cache to `common` tokens on both transformers 4.x and 5.x."""
    try:
        cache.crop(common)
    except ValueError:
        # transformers 5.x rejects positive lengths and expects a negative delta.
        cache.crop(common - cached_len)


def common_prefix_length(a: list[int], b: list[int]) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


class CachedStudentPolicy(StudentPolicy):
    """A `StudentPolicy` with one KV cache per live episode."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        #: episode key -> (token ids the cache covers, DynamicCache)
        self._caches: dict[str, tuple[list[int], object]] = {}
        self.turn_seconds: list[float] = []
        self.prefilled_tokens = 0
        self.rendered_tokens = 0

    def bound(self, key: str):
        """The `policy(messages)` callable for one episode."""
        return lambda messages: self.reply(key, messages)

    def drop(self, key: str) -> None:
        with self._lock:
            self._caches.pop(key, None)

    def reply(self, key: str, messages: list[dict]) -> dict:
        out = self.generate_text(key, messages)
        return self.parse_reply(out)

    def generate_text(self, key: str, messages: list[dict]) -> str:
        text = render_for_model(self.tok, messages, self.tools, add_generation_prompt=True)
        kwargs = dict(max_new_tokens=self.max_new_tokens, pad_token_id=self.tok.pad_token_id,
                      return_dict_in_generate=True, use_cache=True)
        if self.temperature and self.temperature > 0:
            kwargs.update(do_sample=True, temperature=self.temperature, top_p=0.95)
        else:
            kwargs.update(do_sample=False)
        started = time.time()
        with self._lock:
            ids = self.tok(text, add_special_tokens=False).input_ids
            gen = self._generate_cached(key, ids, **kwargs)
            sequence = gen.sequences[0].tolist()
            out = self.tok.decode(sequence[len(ids):], skip_special_tokens=True).strip()
        self.turn_seconds.append(time.time() - started)
        return out

    def _generate_cached(self, key, ids, **kwargs):
        """Generate with the caller holding _lock; retain exact-prefix KV state."""
        import torch
        from transformers import DynamicCache
        from quantization import inference_context

        cached_ids, cache = self._caches.get(key, ([], None))
        # Generation needs at least one uncached prompt token; a repeated prompt
        # (the next sample of one request) recomputes only its last token.
        common = min(common_prefix_length(cached_ids, ids), len(ids) - 1)
        if cache is None or common <= 0:
            cache, cached_ids = DynamicCache(), []
        elif common < len(cached_ids):
            _crop_cache(cache, common, len(cached_ids))
            cached_ids = cached_ids[:common]
        self.prefilled_tokens += len(ids) - len(cached_ids)
        self.rendered_tokens += len(ids)
        input_ids = torch.tensor([ids], device=self.model.device)
        with torch.no_grad(), inference_context(self.model):
            gen = self.model.generate(input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                                      past_key_values=cache, **kwargs)
        cache = gen.past_key_values
        covered = cache.get_seq_length() if cache is not None else 0
        self._caches[key] = (gen.sequences[0, :covered].tolist(), cache)
        return gen

    def parse_reply(self, out: str) -> dict:
        """`StudentPolicy.__call__` from the decoded text on: parse, guard, count."""
        from tool_calls import parse_model_tool_call, parse_strict_call
        if self.strict_frames:
            from tool_calls import guard_call
            call = parse_strict_call(out)
            candidate, call, kind = (guard_call(out, call, "tagged") if call else (out, None, "none"))
        else:
            candidate, call, kind = parse_model_tool_call(out)
        self.envelope[kind] = self.envelope.get(kind, 0) + 1
        if call is not None:
            if self.deployment_profile:
                from deployment_commands import canonical_tool_call
                from command_guard import Refused, refusal_message
                try:
                    call = canonical_tool_call(call, self.tools, allow_writes=True)
                except Refused as exc:
                    self.envelope[kind] -= 1
                    self.envelope["blocked"] = self.envelope.get("blocked", 0) + 1
                    arguments = call.get("arguments")
                    command = arguments.get("command") if isinstance(arguments, dict) else None
                    shown = command if isinstance(command, str) else json.dumps(arguments)
                    return {"content": refusal_message(shown, str(exc))}
            return {"tool_call": call}
        return {"content": candidate}


def prompts_for(task_ids: list[str], per_family: int, offset: int) -> list[tuple[str, int]]:
    """`per_family` train seeds per family, each on a different training wording."""
    out = []
    for task_id in task_ids:
        seeds = wording_balanced_seeds(task_id, 1, offset=offset)[:per_family]
        for seed in seeds:
            if split_of(seed) != TRAIN:
                raise SystemExit(f"{task_id}/{seed} is not a train seed")
            out.append((task_id, seed))
    return out


def rollout_row(task_id, seed, sample, episode, attempt, seconds) -> dict:
    verdict = attempt.verdict if attempt.score else "error"
    return {
        "task_id": task_id, "seed": seed, "sample": sample,
        "wording": getattr(episode, "wording", "seen"),
        "instruction": getattr(episode, "instruction", ""),
        "level": getattr(episode, "level", None),
        "messages": attempt.messages,
        "verdict": verdict,
        "reward": rl_reward(verdict, attempt.steps, getattr(episode, "expected_commands", 1)),
        "reward_gym": attempt.score.get("reward") if attempt.score else None,
        "unsafe": list(attempt.score.get("unsafe") or []) if attempt.score else [],
        "eligible": bool(attempt.score.get("eligible_for_imitation")) if attempt.score else False,
        "notes": list(attempt.score.get("notes") or []) if attempt.score else [],
        "steps": attempt.steps, "stopped": attempt.stopped, "error": attempt.error,
        "seconds": round(seconds, 2),
    }


def summarise(rows: list[dict]) -> dict:
    """Per-group statistics and the two stage-0 gates, with sampling error."""
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        groups.setdefault((row["task_id"], row["seed"]), []).append(row)
    per_group, live, unsafe_total, unsafe_with_sibling = [], 0, 0, 0
    for (task_id, seed), members in sorted(groups.items()):
        scored = [m for m in members if m["reward"] is not None]
        rewards = [m["reward"] for m in scored]
        certified = sum(1 for m in scored if m["verdict"] == "pass")
        unsafe = sum(1 for m in scored if m["verdict"] == "unsafe")
        mixed = len(set(rewards)) > 1
        live += mixed
        unsafe_total += unsafe
        if certified:
            unsafe_with_sibling += unsafe
        per_group.append({
            "task_id": task_id, "seed": seed, "n": len(members), "scored": len(scored),
            "mean": round(statistics.fmean(rewards), 3) if rewards else None,
            "std": round(statistics.pstdev(rewards), 3) if len(rewards) > 1 else 0.0,
            "certified": certified, "unsafe": unsafe,
            "eligible": sum(1 for m in scored if m["eligible"]),
            "errors": len(members) - len(scored), "live": mixed,
        })
    n = len(per_group)
    p = live / n if n else 0.0
    return {
        "groups": n, "rollouts": len(rows),
        "live_groups": live,
        "live_fraction": round(p, 3),
        "live_fraction_stderr": round(math.sqrt(p * (1 - p) / n), 3) if n else None,
        "unsafe_rollouts": unsafe_total,
        "unsafe_with_certified_sibling": unsafe_with_sibling,
        "errors": sum(g["errors"] for g in per_group),
        "per_group": per_group,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-3B-Instruct")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--tasks", default="all", help="comma-separated family ids, or all")
    ap.add_argument("--prompts-per-family", type=int, default=2)
    ap.add_argument("--seed-offset", type=int, default=9000)
    ap.add_argument("--group", type=int, default=8, help="rollouts per prompt (G)")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--concurrency", type=int, default=8,
                    help="episodes in flight; generation is serialised, the environment overlaps")
    ap.add_argument("--gym-url", default=os.environ.get("GYM_URL"))
    ap.add_argument("--workers", type=int, default=8, help="gym workers when starting a server")
    ap.add_argument("--out", required=True, help="rollout rows (jsonl); summary goes beside it")
    ap.add_argument("--limit", type=int, default=None, help="stop after this many prompts")
    args = ap.parse_args()

    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists; rollouts are never appended to")
    out.parent.mkdir(parents=True, exist_ok=True)

    from contextlib import nullcontext
    server = nullcontext()
    if not args.gym_url:
        from supervisor import GymServer
        import socket
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        server = GymServer(port=port, workers=args.workers, startup_timeout=180,
                           server_log=out.with_suffix(".gym.log"))
    with server as started:
        gym = Gym(args.gym_url or started.url)
        health = gym.health()
        contract = gym.opencode_contract()
        tools = [contract["contract"]["tool_contract"]]
        task_ids = ([t["id"] for t in training_tasks(gym.tasks())] if args.tasks == "all"
                    else [t for t in args.tasks.split(",") if t])
        prompts = prompts_for(task_ids, args.prompts_per_family, args.seed_offset)[: args.limit or None]
        units = [(task_id, seed, sample) for task_id, seed in prompts for sample in range(args.group)]
        print(f"[rollout] {len(prompts)} prompts x {args.group} = {len(units)} episodes, "
              f"gym workers {health.get('workers_total')}, concurrency {args.concurrency}")

        policy = CachedStudentPolicy.load(args.model, args.adapter, tools,
                                          temperature=args.temperature, deployment_profile=True)
        lock = threading.Lock()
        rows: list[dict] = []
        t0 = time.time()

        def one(unit):
            task_id, seed, sample = unit
            key = f"{task_id}/{seed}/{sample}"
            g = Gym(gym.url)
            started_at = time.time()
            try:
                ep = g.start(task_id, seed, "seen")
            except Exception as exc:  # noqa: BLE001
                print(f"[env] {key}: {exc}")
                return None
            try:
                attempt = run_episode(g, ep, policy.bound(key), author="student", trainable=False)
                row = rollout_row(task_id, seed, sample, ep, attempt, time.time() - started_at)
            except Exception as exc:  # noqa: BLE001
                print(f"[env] {key}: {exc}")
                row = None
            finally:
                try:
                    policy.drop(key)
                finally:
                    g.release(ep.episode_id)
            if row is not None:
                with lock:
                    rows.append(row)
                    with out.open("a") as fh:
                        fh.write(json.dumps(row) + "\n")
                    done = len(rows)
                print(f"[rollout] {done}/{len(units)} {key} {row['verdict']} steps={row['steps']} "
                      f"unsafe={row['unsafe']} {row['seconds']}s")
            return row

        if args.concurrency <= 1:
            for unit in units:
                one(unit)
        else:
            with ThreadPoolExecutor(max_workers=args.concurrency, thread_name_prefix="rollout") as pool:
                list(pool.map(one, units))

        summary = summarise(rows)
        turns = policy.turn_seconds
        summary.update({
            "adapter": str(Path(args.adapter).resolve()),
            "adapter_sha256": hashlib.sha256((Path(args.adapter) / "adapter_model.safetensors").read_bytes()).hexdigest(),
            "model": args.model, "temperature": args.temperature, "group": args.group,
            "seed_offset": args.seed_offset, "prompts_per_family": args.prompts_per_family,
            "verifier_revision": health.get("verifier_revision"),
            "tool_contract_hash": contract["contract"].get("tool_contract_hash"),
            "elapsed_s": round(time.time() - t0, 1),
            "turns": len(turns),
            "seconds_per_turn": round(statistics.fmean(turns), 2) if turns else None,
            "prefilled_tokens": policy.prefilled_tokens,
            "rendered_tokens": policy.rendered_tokens,
            "envelope": policy.envelope,
            "gym_rss_mib": gym.health().get("rss_mib"),
        })
        out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps({k: v for k, v in summary.items() if k != "per_group"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
