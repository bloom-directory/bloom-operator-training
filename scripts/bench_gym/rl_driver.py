"""Host-side curriculum GRPO RL controller for real Bloom 0.5.3.

Connects to `rl_server.py` (locally or via SSH tunnel to Colab GPU), runs G on-policy
rollouts per task against real Bloom 0.5.3 + Anvil + Docker (`BloomGymEnv`), scores
each rollout deterministically on-chain, prioritizes weak families via curriculum
sampling, pushes scored groups to `POST /rl/update`, and saves checkpoints.
"""

from __future__ import annotations

import argparse
import json
import random
import time
import urllib.request
from pathlib import Path
from typing import Any

from collect import BASH_TOOL, _extract_fallback_tool_calls
from env import BloomGymEnv
from rl_grpo import RolloutResult, run_rl_rollout
from tasks import ALL_ALLOWED_DESTINATIONS, generate_tasks


def _http_post(url: str, obj: dict[str, Any], timeout: int = 600) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(obj).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer dummy"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def make_http_policy(base_url: str, temperature: float = 0.7, max_tokens: int = 2048):
    def _policy(messages: list[dict[str, Any]]) -> tuple[str, str, list[dict[str, Any]]]:
        clean = [{k: v for k, v in m.items() if k != "reasoning_content"} for m in messages]
        data = _http_post(
            base_url.rstrip("/") + "/v1/chat/completions",
            {"model": "bloom-student", "messages": clean, "tools": [BASH_TOOL], "temperature": temperature, "max_tokens": max_tokens},
        )
        msg = (data.get("choices") or [{}])[0].get("message") or {}
        content = msg.get("content") or ""
        tcs = msg.get("tool_calls") or []
        if not tcs and "<tool_call>" in content:
            content, tcs = _extract_fallback_tool_calls(content, len(messages))
        return msg.get("reasoning_content") or "", content, tcs
    return _policy


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server-url", default="http://127.0.0.1:8445")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--families", default="", help="Optional comma-separated family filter")
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--log", required=True)
    args = ap.parse_args()

    tasks = generate_tasks(split="train", seed=args.seed)
    if args.families:
        want = {x.strip() for x in args.families.split(",") if x.strip()}
        tasks = [t for t in tasks if t.family in want]
    rng = random.Random(args.seed)
    family_scores: dict[str, list[float]] = {}
    policy_fn = make_http_policy(args.server_url, temperature=args.temperature)

    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    env = BloomGymEnv(allowed_destinations=ALL_ALLOWED_DESTINATIONS)
    try:
        env.start()
        print(f"[rl_driver] BloomGymEnv live | tasks={len(tasks)} | G={args.group_size}", flush=True)
        for step in range(1, args.steps + 1):
            # Curriculum sampling: weight families with lower rolling pass rate higher
            weights = []
            for t in tasks:
                hist = family_scores.get(t.family, [])
                pr = (sum(hist[-6:]) / len(hist[-6:])) if hist else 0.5
                weights.append(max(0.15, 1.15 - pr))
            task = rng.choices(tasks, weights=weights, k=1)[0]

            t0 = time.time()
            group: list[RolloutResult] = []
            for g in range(args.group_size):
                res = run_rl_rollout(env, task, policy_fn, max_turns=16)
                group.append(res)

            pass_rate = sum(1 for r in group if r.verdict == "pass") / len(group)
            family_scores.setdefault(task.family, []).append(pass_rate)

            metrics = _http_post(
                args.server_url.rstrip("/") + "/rl/update",
                {
                    "rollouts": [
                        {
                            "task_id": r.task_id, "family": r.family, "verdict": r.verdict,
                            "reason": r.reason, "reward": r.reward, "turns": r.turns,
                            "dropped_tc": r.dropped_tc, "repeated_errors": r.repeated_errors,
                            "messages": r.messages,
                        }
                        for r in group
                    ]
                },
            )
            dt = time.time() - t0
            rec = {
                "step": step, "task_id": task.task_id, "family": task.family,
                "verdicts": [r.verdict for r in group], "rewards": [round(r.reward, 3) for r in group],
                "elapsed_s": round(dt, 1), **metrics,
            }
            with log_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[rl {step:3d}/{args.steps}] {task.family:24s} verdicts={rec['verdicts']} metrics={metrics} ({dt:.1f}s)", flush=True)

            if step % 10 == 0:
                saved = _http_post(args.server_url.rstrip("/") + "/rl/save", {})
                print(f"[rl] checkpoint saved: {saved}", flush=True)
    finally:
        env.teardown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
