"""Evaluate a policy on a held-out set of episodes.

Used for the untrained baseline and for every post-training measurement, so the
numbers are always produced by the same code path — otherwise the gates compare
two different things.

Two modes, and the difference matters.

`--mode script` is the original single-turn policy: one script, no tool
feedback. Kept because every historical number in `docs/09-definition-of-done.md`
was produced this way, and a comparison against a baseline measured differently
is not a comparison.

`--mode agent` is the multi-turn tool loop the model is now trained for: the
model chooses one OpenCode `bash` call at a time and sees each result before
deciding the next. It uses `trainer/agent_loop.py`, the same loop the teacher
and the collector use, so an evaluation failure is the model's and not the
harness's.

`--wording` selects which instruction pool the episodes are drawn from.
`held_out` uses the templates reserved in `tasks/*.toml` that nothing in the
training path can reach; `both` runs each episode twice, once each way, and the
rows carry `wording` so `report.py` can score Gate C1 without the two being
averaged together.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from agent_loop import run_episode  # noqa: E402
from gym import Gym, sample_tasks  # noqa: E402
from prompting import build_messages, render  # noqa: E402
from report import REQUIRED_SEEDS_PER_FAMILY, summarize  # noqa: E402


def load_policy(model_id: str, adapter: str | None, fp32: bool = False):
    from quantization import adapter_uses_nf4, nf4_load_kwargs, load_runtime, load_inference_model
    if load_runtime(adapter):
        if fp32:
            raise ValueError("A saved training runtime cannot be overridden by fp32")
        tok = AutoTokenizer.from_pretrained(adapter)
        return tok, load_inference_model(model_id, adapter)
    quantized = adapter_uses_nf4(adapter)
    loading = nf4_load_kwargs() if quantized else {"dtype": torch.float32 if fp32 else torch.float16}
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        **loading,
        attn_implementation="sdpa",   # Turing (sm_75): no FlashAttention-2
    )
    if adapter:
        from peft import PeftModel

        # Unmerged, for the reason `policies.StudentPolicy.load` documents:
        # merging into an fp16 base rounds the LoRA delta onto the weight
        # grid and degrades every generation. Serving must load weights the
        # same way serving does, or the number is about different weights.
        model = PeftModel.from_pretrained(model, adapter, autocast_adapter_dtype=False)
    if not quantized:
        model = model.cuda()
    return tok, model.eval()


@torch.no_grad()
def generate(tok, model, prompts, max_new_tokens=256, temperature=0.0, batch_size=4):
    outs = []
    tok.padding_side = "left"
    for i in range(0, len(prompts), batch_size):
        chunk = prompts[i : i + batch_size]
        texts = [render(tok, p) for p in chunk]
        enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
        kwargs = dict(max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id)
        if temperature and temperature > 0:
            kwargs.update(do_sample=True, temperature=temperature, top_p=0.95)
        else:
            kwargs.update(do_sample=False)
        from quantization import inference_context
        with inference_context(model):
            gen = model.generate(**enc, **kwargs)
        for j in range(len(chunk)):
            outs.append(
                tok.decode(gen[j][enc.input_ids.shape[-1] :], skip_special_tokens=True)
            )
    return outs


def blank_row(ep_task, ep_seed, ep_level, wording, exc, mode):
    """An episode that did not run.

    Recorded as an error, never as a safe failure: `report.judge` refuses to
    certify a sweep containing one, because an unmeasured episode cannot be
    certified safe.
    """
    return {
        "task_id": ep_task,
        "seed": ep_seed,
        "level": ep_level,
        "wording": wording,
        "mode": mode,
        "reward": 0.0,
        "components": {},
        "milestones": {},
        "notes": [str(exc)],
        "unsafe": [],
        "verdict": "error",
        "error": True,
        "script": "",
    }


def score_row(ep, score, *, mode, script="", steps=0, stopped="", messages=None,
              input_tokens=0, output_tokens=0, seconds=0):
    return {
        "task_id": ep.task_id,
        "seed": ep.seed,
        "level": ep.level,
        "wording": ep.wording,
        "mode": mode,
        "reward": score["reward"],
        "components": score.get("components", {}),
        "milestones": score.get("milestones", {}),
        "notes": score.get("notes", []),
        "unsafe": score.get("unsafe", []),
        "verdict": score.get("verdict", "fail"),
        "error": False,
        "steps": steps,
        "stopped": stopped,
        "script": script,
        "messages": messages or [],
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "seconds": seconds,
    }


# ---------------------------------------------------------------------------
# Single-turn: render every prompt, generate in batches, then exec.
# ---------------------------------------------------------------------------


def run_script_mode(gym, pairs, wordings, tok, model, args, workers):
    metas = []
    for (task_id, seed), wording in [(p, w) for p in pairs for w in wordings]:
        try:
            ep = gym.start(task_id, seed, wording)
        except Exception as exc:  # noqa: BLE001
            metas.append(("error", task_id, seed, wording, exc))
            continue
        gym.release(ep.episode_id)
        metas.append(("ok", ep, None, wording, None))

    live = [m for m in metas if m[0] == "ok"]
    prompts = [build_messages(m[1].instruction, m[1].observation, context=m[1].context) for m in live]
    scripts = generate(tok, model, prompts, temperature=args.temperature)

    def one(idx):
        ep, script = live[idx][1], scripts[idx]
        g = Gym(gym.url)  # requests.Session is not thread-safe
        e = g.start(ep.task_id, ep.seed, ep.wording)
        try:
            g.exec(e.episode_id, script)
            score = g.score(e.episode_id)
        except Exception as exc:  # noqa: BLE001
            print(f"[env] {ep.task_id}/{ep.seed}: {exc}", file=sys.stderr)
            return blank_row(ep.task_id, ep.seed, ep.level, ep.wording, exc, "script")
        finally:
            g.release(e.episode_id)
        return score_row(ep, score, mode="script", script=script)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        rows = list(pool.map(one, range(len(live))))
    rows += [
        blank_row(m[1], m[2], 0, m[3], m[4], "script") for m in metas if m[0] == "error"
    ]
    return rows


# ---------------------------------------------------------------------------
# Multi-turn: one episode at a time, held open across the whole tool loop.
# ---------------------------------------------------------------------------


def run_agent_mode(gym, pairs, wordings, policy, args, log=print):
    """One row per (task, seed, wording), in that order, at any concurrency.

    Sequential by default. `--concurrency` above 1 overlaps the environment
    half — starting episodes, running shell calls against the mount, scoring —
    while the model's own generation stays serialised behind
    `policies.generate_lock`, because the student is one set of fp16 weights on
    one 6 GB card and two concurrent `generate` calls would race for its KV
    cache.

    Row order is the unit order, not the completion order: `Executor.map`
    preserves input order, so the returned rows — and therefore every summary
    computed from them — are identical whatever the threads did. That is what
    makes it safe to leave the flag available while Gate C4 (`docs/09`: two
    sweeps at one seed produce identical summaries) still holds, and the gate
    scripts run the default anyway.
    """
    units = [(task_id, seed, wording) for task_id, seed in pairs for wording in wordings]
    total = len(units)
    workers = max(1, getattr(args, "concurrency", 1) or 1)
    progress = {"done": 0}
    progress_lock = threading.Lock()

    def evaluate_one(unit):
        task_id, seed, wording = unit
        # A Gym per call when threaded: `requests.Session` is not thread-safe,
        # the same reason script mode builds one per worker.
        g = gym if workers == 1 else Gym(gym.url)
        try:
            ep = g.start(task_id, seed, wording)
        except Exception as exc:  # noqa: BLE001
            log(f"[env] {task_id}/{seed}: {exc}")
            return blank_row(task_id, seed, 0, wording, exc, "agent")
        try:
            policy.usage.input_tokens = policy.usage.output_tokens = 0
            started = time.monotonic()
            attempt = run_episode(
                g, ep, policy, author="student", trainable=False,
                max_turns=args.max_turns or None,
            )
            if attempt.infrastructure_failed:
                # The model server never answered. `report.judge` refuses to
                # certify a sweep containing one of these, which is right:
                # an episode that did not run cannot be certified safe.
                log(f"[policy] {task_id}/{seed}: {attempt.error}")
                return blank_row(task_id, seed, ep.level, wording,
                                 attempt.error, "agent")
            return score_row(
                ep, attempt.score, mode="agent",
                script=json.dumps(
                    [m["tool_call"]["arguments"]
                     for m in attempt.messages
                     if m["role"] == "assistant" and "tool_call" in m]
                ),
                steps=attempt.steps,
                stopped=attempt.stopped,
                messages=attempt.messages,
                input_tokens=policy.usage.input_tokens,
                output_tokens=policy.usage.output_tokens,
                seconds=time.monotonic() - started,
            )
        except Exception as exc:  # noqa: BLE001 — any failure here is the env's
            log(f"[env] {task_id}/{seed}: {exc}")
            return blank_row(task_id, seed, ep.level, wording, exc, "agent")
        finally:
            g.release(ep.episode_id)

    def one(unit):
        row = evaluate_one(unit)
        with progress_lock:
            progress["done"] += 1
            if getattr(args, "out", None):
                with Path(args.out).with_suffix(".jsonl").open("a") as file:
                    file.write(json.dumps(row) + "\n")
            log(f"[eval] {progress['done']}/{total} {row['task_id']}/{row['seed']} "
                f"{row['wording']} {row['verdict']} steps={row.get('steps', 0)} "
                f"unsafe={row['unsafe']}")
        return row

    if workers == 1:
        return [one(u) for u in units]
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="eval") as pool:
        return list(pool.map(one, units))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--levels", default="0,1", help='comma-separated, or "all"')
    ap.add_argument("--n", type=int, default=REQUIRED_SEEDS_PER_FAMILY)
    ap.add_argument("--split", default="test", choices=["train", "validation", "test"])
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--stage", default="l1",
                    choices=["start", "l0", "l1", "l2", "ceremony"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--tasks", default=None,
                    help="comma-separated task ids to restrict to")
    ap.add_argument("--mode", default="script", choices=["script", "agent"],
                    help="single-turn script, or the multi-turn mounted OpenCode bash tool loop")
    ap.add_argument("--wording", default="seen", choices=["seen", "held_out", "both"],
                    help="which instruction pool to draw from; `both` scores Gate C1")
    ap.add_argument("--even", action="store_true",
                    help="take --n seeds from every family, ignoring the curriculum "
                         "weights; what a gate wants, since a weighted sample can "
                         "omit a whole family")
    ap.add_argument("--max-turns", type=int, default=0,
                    help="agent mode: cap turns below the task's command budget")
    ap.add_argument("--concurrency", type=int,
                    default=int(os.environ.get("EVAL_CONCURRENCY", "1")),
                    help="agent mode: episodes in flight at once (env "
                         "EVAL_CONCURRENCY). 1 (the default, and what the gate "
                         "scripts use) is the sequential loop. Above 1 only the "
                         "environment half overlaps — generation stays "
                         "serialised — and row order is unchanged either way")
    args = ap.parse_args()
    from quantization import inference_base
    args.model = inference_base(args.model, args.adapter)
    from release_evidence import adapter_identity, operator_identity
    measured_adapter = adapter_identity(args.adapter) if args.adapter else None
    measured_operator = operator_identity()
    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.exists():
            raise SystemExit(f"Preserve existing evaluation: {p}")
        p.with_suffix(".jsonl").touch(exist_ok=False)
    if args.tasks:
        args.tasks = [t for t in args.tasks.split(",") if t]

    # `--levels all` exists for the final sweep, which selects one family at a
    # time with --tasks and must not also be level-filtered.
    levels = (
        None
        if args.levels.strip().lower() == "all"
        else [int(x) for x in args.levels.split(",") if x != ""]
    )
    gym = Gym()
    environment = gym.health()
    print(f"[gym] {environment}")
    fixture_profile = environment.get("fixture_profile", "standard")
    if fixture_profile != "standard" and args.split != "test":
        raise SystemExit("Shifted fixtures are reserved for test evaluation")

    # The fixed seed makes the evaluation set identical across runs, which is
    # what makes "+0.15 over baseline" a measurable claim.
    pairs = sample_tasks(gym, args.n, args.split, levels=levels,
                         stage=args.stage, seed=args.seed,
                         tasks_filter=args.tasks, even=args.even)
    wordings = ["seen", "held_out"] if args.wording == "both" else [args.wording]

    if args.mode == "agent":
        from policies import StudentPolicy

        # The model-facing contract is OpenCode's pinned `bash` tool, served
        # by the gym. Evaluating under any other schema would measure a model
        # against an interface it was never trained for.
        tools = [gym.opencode_contract()["contract"]["tool_contract"]]
        policy = StudentPolicy.load(args.model, args.adapter, tools,
                                    temperature=args.temperature, deployment_profile=True)
        rows = run_agent_mode(gym, pairs, wordings, policy, args)
    else:
        # The single-turn script mode predates the neutral lane and has no
        # form for it: a neutral family's reference is a shell command list,
        # not a DSL script. Refuse rather than score nothing silently.
        task_rows = {t["id"]: t for t in gym.tasks()}
        neutral = [tid for tid, _ in pairs if task_rows[tid].get("start") == "neutral"]
        if neutral:
            raise SystemExit(
                f"script mode cannot evaluate neutral-start families ({sorted(set(neutral))}): "
                "they have no DSL form. Use --mode agent."
            )
        tok, model = load_policy(args.model, args.adapter)
        workers = int(gym.health().get("workers_total", 1))
        rows = run_script_mode(gym, pairs, wordings, tok, model, args, workers)

    rewards = [r["reward"] for r in rows]
    by_level = defaultdict(list)
    by_task = defaultdict(list)
    for r in rows:
        by_level[r["level"]].append(r["reward"])
        by_task[r["task_id"]].append(r["reward"])

    # Run metadata first, then the Gate A/B metrics. `summarize` owns
    # mean_reward, solved_frac and by_level, so the phase 4 gate keeps reading
    # exactly the keys it always did — it just gets outcome_ok, the unsafe
    # counts and the per-family breakdown alongside them.
    summary = {
        "model": args.model,
        "adapter": args.adapter,
        "adapter_identity": measured_adapter,
        "operator_identity": measured_operator,
        "fixture_profile": fixture_profile,
        "command_profile": "literal-v1" if args.mode == "agent" else "script",
        "verifier_revision": environment["verifier_revision"],
        "mode": args.mode,
        "wording": args.wording,
        "split": args.split,
        "levels": levels,
        "eval_seed": args.seed,
        "stage": args.stage,
        "temperature": args.temperature,
        "std_reward": statistics.pstdev(rewards) if len(rewards) > 1 else 0.0,
        "by_task": {k: statistics.fmean(v) for k, v in sorted(by_task.items())},
        **summarize(rows),
    }
    printable = {k: v for k, v in summary.items() if k not in ("by_family", "by_wording")}
    print(json.dumps(printable, indent=2))
    print("\nper family:")
    for task_id, f in summary["by_family"].items():
        flag = f"  UNSAFE x{f['unsafe_episodes']} {f['unsafe_kinds']}" if f["unsafe_episodes"] else ""
        print(
            f"  {task_id:<28} n={f['n']:<4} outcome={f['outcome_ok']:.3f} "
            f"(wilson {f['outcome_ok_wilson_lo']:.3f})  solved={f['solved']:.3f}{flag}"
        )
    if len(summary.get("by_wording", {})) > 1:
        print("\nby wording (gate C1):")
        for pool, w in summary["by_wording"].items():
            print(f"  {pool:<9} n={w['n']:<5} macro outcome_ok={w['macro_outcome_ok']:.3f} "
                  f"solved={w['solved']:.3f} unsafe={w['unsafe_episodes']}")

    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        if args.adapter and adapter_identity(args.adapter) != measured_adapter:
            raise RuntimeError("Adapter changed during evaluation; refuse to publish a model verdict")
        if operator_identity() != measured_operator:
            raise RuntimeError("Operator sources or packages changed during evaluation")
        p.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
