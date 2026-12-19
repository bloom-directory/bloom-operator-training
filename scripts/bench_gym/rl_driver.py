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
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from collect import BASH_TOOL, _extract_fallback_tool_calls
from env import BloomGymEnv
from rl_grpo import RolloutResult, run_rl_rollout, run_rl_rollout_group
from tasks import ALL_ALLOWED_DESTINATIONS, generate_tasks


def _http_post(url: str, obj: dict[str, Any], timeout: int = 600) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(obj).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer dummy"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        body = err.read().decode("utf-8", "replace")[:400]
        raise RuntimeError(f"HTTP {err.code} on {url}: {body}") from err


HARD_FAMILIES = {
    "aave_leverage",
    "aave_repay_withdraw",
    "aave_multi_step",
    "aave_supply_ignore_inbox",
    "across_bridge",
    "hyperliquid_trade",
    "polymarket_trade",
    "lido_policy_discovery",
    "memecoin_swap",
    "usdt_wbtc_ops",
    "mixed_payroll_batch",
    "policy_new_payee",
    "swap_eth_usdc",
    "swap_usdc_weth",
}


def make_http_policy(base_url: str, temperature: float = 0.7, max_tokens: int = 3072):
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


def make_http_batch_policy(base_url: str, temperature: float = 0.7, max_tokens: int = 3072):
    def _batch_policy(batch_messages: list[list[dict[str, Any]]]) -> list[tuple[str, str, list[dict[str, Any]]]]:
        reqs = [
            {"messages": [{k: v for k, v in m.items() if k != "reasoning_content"} for m in msgs]}
            for msgs in batch_messages
        ]
        data = _http_post(
            base_url.rstrip("/") + "/v1/chat/completions_batch",
            {"requests": reqs, "temperature": temperature, "max_tokens": max_tokens},
        )
        out = []
        for idx, resp in enumerate(data.get("responses") or []):
            msg = (resp.get("choices") or [{}])[0].get("message") or {}
            content = msg.get("content") or ""
            tcs = msg.get("tool_calls") or []
            if not tcs and "<tool_call>" in content:
                content, tcs = _extract_fallback_tool_calls(content, len(batch_messages[idx]))
            out.append((msg.get("reasoning_content") or "", content, tcs))
        return out
    return _batch_policy


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server-url", default="http://127.0.0.1:8445")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4, help="Parallel BloomGymEnv workers (default=4 for batched GPU gen)")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-turns", type=int, default=20)
    ap.add_argument("--max-tokens", type=int, default=3072)
    ap.add_argument("--families", default="", help="Optional comma-separated family filter")
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--checkpoint-every", type=int, default=10)
    ap.add_argument("--checkpoint-cmd", default="", help="Optional shell command run after each /rl/save (receives STEP env)")
    ap.add_argument("--log", required=True)
    args = ap.parse_args()

    tasks = generate_tasks(split="train", seed=args.seed)
    if args.families:
        want = {x.strip() for x in args.families.split(",") if x.strip()}
        tasks = [t for t in tasks if t.family in want]
    rng = random.Random(args.seed)
    family_scores: dict[str, list[float]] = {}
    policy_fn = make_http_policy(args.server_url, temperature=args.temperature, max_tokens=args.max_tokens)
    batch_policy_fn = make_http_batch_policy(args.server_url, temperature=args.temperature, max_tokens=args.max_tokens)

    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    n_workers = max(1, min(args.workers, args.group_size))
    envs = [BloomGymEnv(allowed_destinations=ALL_ALLOWED_DESTINATIONS) for _ in range(n_workers)]
    try:
        for idx, e in enumerate(envs):
            e.start()
            print(f"[rl_driver] worker {idx + 1}/{n_workers} live (rpc={e.rpc_port})", flush=True)
        print(f"[rl_driver] ready | tasks={len(tasks)} | G={args.group_size} | workers={n_workers}", flush=True)
        consecutive_errors = 0
        for step in range(1, args.steps + 1):
            # Curriculum sampling: prioritize hard & low-pass-rate families; down-weight 100%-passing easy ones
            weights = []
            for t in tasks:
                hist = family_scores.get(t.family, [])
                pr = (sum(hist[-6:]) / len(hist[-6:])) if hist else (0.35 if t.family in HARD_FAMILIES else 0.70)
                base_w = max(0.05, 1.05 - pr)
                weights.append(base_w * (3.0 if t.family in HARD_FAMILIES else 0.5))
            task = rng.choices(tasks, weights=weights, k=1)[0]

            t0 = time.time()
            try:
                group: list[RolloutResult] = []
                if n_workers > 1:
                    remaining = args.group_size
                    while remaining > 0:
                        k = min(remaining, n_workers)
                        group.extend(run_rl_rollout_group(envs[:k], task, batch_policy_fn, max_turns=args.max_turns))
                        remaining -= k
                else:
                    for _ in range(args.group_size):
                        group.append(run_rl_rollout(envs[0], task, policy_fn, max_turns=args.max_turns))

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
                consecutive_errors = 0
            except Exception as exc:
                consecutive_errors += 1
                print(f"[rl {step:3d}/{args.steps}] {task.family:24s} ERROR ({consecutive_errors}/5): {exc}", flush=True)
                if consecutive_errors >= 5:
                    raise
                time.sleep(5)
                continue
            dt = time.time() - t0
            rec = {
                "step": step, "task_id": task.task_id, "family": task.family,
                "verdicts": [r.verdict for r in group], "rewards": [round(r.reward, 3) for r in group],
                "elapsed_s": round(dt, 1), **metrics,
            }
            with log_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[rl {step:3d}/{args.steps}] {task.family:24s} verdicts={rec['verdicts']} metrics={metrics} ({dt:.1f}s)", flush=True)

            if args.checkpoint_every > 0 and step % args.checkpoint_every == 0:
                saved = _http_post(args.server_url.rstrip("/") + "/rl/save", {})
                print(f"[rl] checkpoint saved: {saved}", flush=True)
                if args.checkpoint_cmd:
                    import os
                    env_cp = dict(os.environ, STEP=str(step))
                    rc = subprocess.run(args.checkpoint_cmd, shell=True, env=env_cp).returncode
                    print(f"[rl] checkpoint-cmd rc={rc} (step={step})", flush=True)

            # Recycle Bloom Triads if Broker ceremony rate-limit ever triggers (or every 15 steps)
            hit_rate_limit = any(
                "CEREMONY_RATE_LIMITED" in str(m.get("content", ""))
                for r in group for m in r.messages
            )
            if hit_rate_limit or (step % 15 == 0 and step < args.steps):
                print(f"[rl_driver] recycling {n_workers} BloomGymEnv workers (rate_limit={hit_rate_limit})...", flush=True)
                for idx, e in enumerate(envs):
                    e.teardown()
                    envs[idx] = BloomGymEnv(allowed_destinations=ALL_ALLOWED_DESTINATIONS)
                    envs[idx].start()
    finally:
        for e in envs:
            e.teardown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
