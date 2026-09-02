#!/usr/bin/env python3
"""Prompt-masked SFT on verified teacher turns.

`docs/12-minimal-verified-imitation-plan.md`. The whole method is one idea:
avoid a multi-turn collator entirely by turning every trainable teacher turn
into an ordinary prompt/completion example.

    prompt      = all messages before this teacher turn
    completion  = this teacher tool call, or this teacher final response

Render the prompt with `add_generation_prompt=True`; render the same
conversation with the teacher turn appended; tokenize both; require the prompt
ids to be an **exact prefix** of the full ids, and fail loudly when they are
not. Mask the prompt with -100 and train only what remains.

That single invariant is what makes the loss correct. It masks system text,
user text, tool results and — critically — the student's calls inside a
correction prefix, with no special multi-turn loss logic and nothing to get
subtly wrong. If a tokenizer ever renders a prefix differently in context than
it does alone, the prefix check catches it immediately instead of quietly
training on shifted labels.

Two engineering notes.

**`logits_to_keep`.** The memory wall on a 6 GB card is the full-vocabulary
logit tensor: 151,936 classes upcast to fp32 is ~600 MB per thousand tokens,
before the backward pass. Since the loss covers only the completion, the model
is asked for logits only over the completion (plus the one position that
predicts its first token). A 1,600-token prompt then costs no more logits than a
40-token one, which is what makes multi-turn contexts affordable at all here.

**Fresh adapter per round.** Each correction round trains from the same base
model on the whole aggregate corpus. The runs are short; restoring optimizer
state or repeatedly tuning a drifting adapter is more moving parts and less
reproducible.

    .venv/bin/python trainer/sft.py --corpus runs/imitation/corpus.jsonl \\
        --out runs/imitation/r1
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from agent_loop import render_for_model  # noqa: E402
from trajectory import Corpus  # noqa: E402

IGNORE = -100

#: PLAN.md's initial KV-cache budget. Multi-turn conversations exceed it, so
#: this is a starting point that `--max-len-cap` allows to grow rather than a
#: silent filter: an example dropped for length is a turn the model is evaluated
#: on and never taught, which is exactly the bug that once left one family in
#: nineteen in every eval set and no training set.
DEFAULT_MAX_LEN = 1024
DEFAULT_MAX_LEN_CAP = 4096

#: Padded tokens per micro-batch (`rows x longest row`), the default budget.
#:
#: Chosen against the measured peak in `docs/09`: 1,825 MiB on a 2,520-token
#: example at one row per pass, against a 5,000 MiB budget. Weights and
#: optimizer state are fixed; only activations scale with tokens, so 4,096
#: padded tokens is roughly 1.6x the activation half of that figure and lands
#: near 2,200 MiB — comfortably inside the budget, and short of the point where
#: a single deep ceremony turn would need company to be worth batching.
#:
#: **Not validated on the target card in the session that added it** (the
#: machine that wrote this has no GPU). `train` reports `peak_vram_mib` on
#: every run and `docs/09` Gate D checks it, so the first real run is the
#: measurement; lower this if that number moves toward 5,000 MiB.
DEFAULT_MAX_BATCH_TOKENS = 4096


class PrefixInvariantError(RuntimeError):
    """The rendered prompt is not a token-exact prefix of the full render."""


# ---------------------------------------------------------------------------
# The LoRA / VRAM setup, in one place.
#
# `trainer/warmstart.py` (the single-turn behaviour-cloning pass) uses these
# too. Two copies of "which dtype does a Turing card take" is how one of them
# ends up asking for bf16 on a card that has none.
# ---------------------------------------------------------------------------


def select_dtype(requested: str = "auto"):
    """bf16 on Ampere and later, fp32 otherwise; `--dtype` overrides.

    fp32 rather than fp16 on Turing is deliberate and is a different choice from
    the GRPO path, which is fp16 (`docs/06-training.md`). This pass does no
    sampling and needs no loss scaling, so fp32 buys numerical safety at the
    cost of weight memory — 2.4 GB for a 0.6B model, which the measured 1.8 GB
    peak sits on top of. That fits a 6 GB card, and if it ever does not,
    `--dtype float16` is the escape hatch rather than a silent downgrade.
    """
    import torch

    named = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    if requested != "auto":
        if requested not in named:
            raise SystemExit(f"unknown --dtype {requested}; pick one of {sorted(named)}")
        if requested == "bfloat16" and torch.cuda.is_available() \
                and not torch.cuda.is_bf16_supported():
            raise SystemExit("this GPU has no bf16; pick float32 or float16")
        return named[requested]
    return (
        torch.bfloat16
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        else torch.float32
    )


def check_vram(need_mib: int) -> None:
    """Refuse to start rather than OOM twenty minutes in."""
    import torch

    if not torch.cuda.is_available():
        return
    free, total = (x // 2**20 for x in torch.cuda.mem_get_info())
    if free < need_mib:
        raise SystemExit(
            f"only {free} MiB of {total} MiB free on the GPU; this needs about "
            f"{need_mib} MiB. Check who is holding it with\n"
            "  nvidia-smi --query-compute-apps=pid,used_memory --format=csv"
        )


def attach_lora(model, lora_r: int = 16, gradient_checkpointing: bool = True):
    """Wrap a base model in the project's LoRA configuration and make it
    trainable on a small card.

    Gradient checkpointing trades compute for the activation stack: it
    recomputes activations in the backward pass instead of holding them, which
    is what made a multi-turn prompt fit at all on the 6 GB card `PLAN.md`
    targets. It also costs roughly a third of the step time. Turning it off is
    a deliberate trade for a machine with headroom, never a default — the
    default here stays on, and `train` reports peak VRAM either way so the
    5,000 MiB budget in `docs/09` is checked rather than assumed.
    """
    from peft import LoraConfig, get_peft_model

    model = get_peft_model(
        model,
        LoraConfig(
            r=lora_r,
            lora_alpha=2 * lora_r,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"],
        ),
    )
    model.print_trainable_parameters()
    if gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    return model


@dataclass
class Example:
    task_id: str
    seed: int
    source: str
    turn: int
    input_ids: list[int]
    labels: list[int]

    @property
    def n_label_tokens(self) -> int:
        return sum(1 for x in self.labels if x != IGNORE)


def build_examples(tok, tools, trajectory, *, strict: bool = True) -> list[Example]:
    """One prompt/completion example per trainable teacher turn.

    `strict` is only ever False in a test that deliberately breaks the
    invariant; production always fails loudly.
    """
    out: list[Example] = []
    messages = trajectory.messages
    for i, message in enumerate(messages):
        if not message.get("trainable"):
            continue
        if message["role"] != "assistant":
            raise RuntimeError(f"a trainable {message['role']} turn should not exist")

        prompt = render_for_model(tok, messages[:i], tools, add_generation_prompt=True)
        full = render_for_model(tok, messages[: i + 1], tools, add_generation_prompt=False)

        p_ids = tok(prompt, add_special_tokens=False).input_ids
        f_ids = tok(full, add_special_tokens=False).input_ids
        if f_ids[: len(p_ids)] != p_ids or len(f_ids) <= len(p_ids):
            if strict:
                raise PrefixInvariantError(
                    f"{trajectory.task_id}/{trajectory.seed} turn {i}: the rendered "
                    "prompt is not a token-exact prefix of the rendered conversation, "
                    "so the loss mask cannot be trusted.\n"
                    f"  prompt tail: {tok.decode(p_ids[-24:])!r}\n"
                    f"  full   tail: {tok.decode(f_ids[len(p_ids) - 24:])!r}"
                )
            continue

        labels = [IGNORE] * len(p_ids) + f_ids[len(p_ids) :]
        out.append(
            Example(
                task_id=trajectory.task_id,
                seed=trajectory.seed,
                source=trajectory.source,
                turn=i,
                input_ids=f_ids,
                labels=labels,
            )
        )
    return out


def decode_labels(tok, example: Example) -> str:
    """Exactly what this example trains on. Used by the tests and by --inspect."""
    return tok.decode([x for x in example.labels if x != IGNORE])


def load_corpus_examples(tok, tools, corpus: Corpus, *, per_family=None,
                         floor_families=(), refusal_floor=0, log=print) -> list[Example]:
    rows = corpus.balanced_sample(
        per_family=per_family, floor_families=floor_families, refusal_floor=refusal_floor
    )
    examples: list[Example] = []
    for traj in rows:
        examples.extend(build_examples(tok, tools, traj))
    if not examples:
        raise SystemExit("the corpus produced no trainable examples")
    by_family: dict[str, int] = {}
    for e in examples:
        by_family[e.task_id] = by_family.get(e.task_id, 0) + 1
    log(f"[sft] {len(examples)} trainable turns over {len(by_family)} families")
    for k, v in sorted(by_family.items()):
        log(f"    {k:<28} {v}")
    return examples


def choose_max_len(examples: list[Example], asked: int, cap: int, log=print) -> int:
    """Never drop an example silently.

    A length filter that quietly removes the deepest turns removes exactly the
    ceremony steps the model most needs, and the loss curve looks fine while it
    happens. So: measure, raise the budget to fit, and say so — or refuse.
    """
    longest = max(len(e.input_ids) for e in examples)
    if longest <= asked:
        return asked
    if longest > cap:
        offenders = sorted(
            ((len(e.input_ids), e.task_id, e.turn) for e in examples if len(e.input_ids) > cap),
            reverse=True,
        )[:5]
        raise SystemExit(
            f"[sft] the longest example is {longest} tokens, over the {cap}-token cap.\n"
            f"      worst: {offenders}\n"
            "      Raise --max-len-cap deliberately, or shorten the observation/tool "
            "output budget; dropping these would train on a corpus missing its own "
            "deepest turns."
        )
    log(
        f"[sft] raising the token budget from {asked} to {longest}: that is what the "
        "corpus actually needs, and dropping the overflow would silently remove the "
        "deepest ceremony turns."
    )
    return longest


def plan_batches(
    examples: list["Example"],
    order: list[int],
    *,
    max_batch_tokens: int,
    max_len: int,
    max_examples: int,
) -> list[list[int]]:
    """Group `order` into micro-batches under a *padded* token budget.

    The budget is `rows x longest row`, not the sum of the rows, because that is
    what the forward pass actually allocates: a batch is a rectangle, and one
    2,500-token ceremony turn next to three 200-token reads costs four times
    2,500, not 3,100. Counting the sum is how a "safe" budget silently becomes
    a four-fold overshoot on the worst batch in the corpus.

    Two invariants, both load bearing:

    * **no example is ever dropped.** One example that exceeds the budget on
      its own becomes a batch of one, exactly as today. `choose_max_len`
      already refuses to silently truncate the deepest turns, and this must not
      reintroduce that failure by the back door.
    * **order is preserved.** Batches are consecutive runs of `order`, so the
      shuffle still decides what trains next to what; batching only decides how
      many of them share a forward pass.

    `max_batch_tokens <= 0` yields one example per batch, which is the exact
    loop this replaces.
    """
    if max_batch_tokens <= 0 or max_examples <= 1:
        return [[idx] for idx in order]

    batches: list[list[int]] = []
    current: list[int] = []
    widest = 0
    for idx in order:
        length = min(len(examples[idx].input_ids), max_len)
        padded = max(widest, length) * (len(current) + 1)
        if current and (padded > max_batch_tokens or len(current) >= max_examples):
            batches.append(current)
            current, widest = [idx], length
        else:
            current.append(idx)
            widest = max(widest, length)
    if current:
        batches.append(current)
    return batches


def collate(examples: list["Example"], idxs: list[int], max_len: int, pad_id: int):
    """Left-pad a micro-batch and build its completion-only label block.

    Left padding, not right, because the loss is taken with `logits_to_keep`:
    the model is asked for logits only over the last K positions, so every
    row's completion has to end at the same index. K is the widest completion
    in the batch; a row with a shorter one has `IGNORE` in the positions it
    does not use, which `cross_entropy` skips.

    Returns `(input_ids, attention_mask, targets, keep, n_completion)` as plain
    lists — the caller makes tensors, so this stays testable without torch.
    """
    ids = [examples[i].input_ids[:max_len] for i in idxs]
    labels = [examples[i].labels[:max_len] for i in idxs]
    completions = [sum(1 for x in row if x != IGNORE) for row in labels]
    width = max(len(row) for row in ids)
    keep = max(completions)

    padded_ids, masks, targets = [], [], []
    for row, lab, n_c in zip(ids, labels, completions):
        pad = width - len(row)
        padded_ids.append([pad_id] * pad + row)
        masks.append([0] * pad + [1] * len(row))
        # The last `n_c` positions are this row's completion; anything earlier
        # inside the kept window belongs to another row's longer completion and
        # must not contribute.
        targets.append([IGNORE] * (keep - n_c) + (lab[-n_c:] if n_c else []))
    return padded_ids, masks, targets, keep, completions


def _count_steps(batches: list[list[int]], grad_accum: int) -> int:
    """Optimizer steps one epoch of `batches` will take.

    A step lands once at least `grad_accum` examples have accumulated, plus a
    final partial step for the remainder — the same rule the loop applies, kept
    here so `OneCycleLR` is built against the schedule that actually runs.
    """
    steps, since = 0, 0
    for n, idxs in enumerate(batches):
        since += len(idxs)
        if since >= grad_accum or n + 1 == len(batches):
            steps += 1
            since = 0
    return steps


def train(args, examples, tok, log=print) -> dict:
    import torch

    from transformers import AutoModelForCausalLM

    max_len = choose_max_len(examples, args.max_len, args.max_len_cap, log=log)
    dtype = select_dtype(getattr(args, "dtype", "auto"))
    log(f"[sft] dtype {dtype}, max_len {max_len}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=dtype, attn_implementation="sdpa"
    )
    checkpointing = getattr(args, "gradient_checkpointing", True)
    model = attach_lora(model, args.lora_r, gradient_checkpointing=checkpointing)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).train()

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0

    # Plan every epoch's batches up front. The optimizer steps once per
    # `grad_accum` *examples* whatever the batching does, so the schedule has
    # to be counted before `OneCycleLR` is built — and counting it means
    # knowing the batches. Doing it here also keeps the run deterministic:
    # one rng, consumed in one place.
    rng = random.Random(args.seed)
    order = list(range(len(examples)))
    epoch_batches: list[list[list[int]]] = []
    for _ in range(args.epochs):
        rng.shuffle(order)
        epoch_batches.append(
            plan_batches(
                examples,
                list(order),
                max_batch_tokens=getattr(args, "max_batch_tokens", 0),
                max_len=max_len,
                max_examples=args.grad_accum,
            )
        )
    total_steps = max(1, sum(_count_steps(b, args.grad_accum) for b in epoch_batches))
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=total_steps, pct_start=0.1
    )
    widest = max(
        (len(b) * max(len(examples[i].input_ids[:max_len]) for i in b))
        for b in epoch_batches[0]
    )
    log(
        f"[sft] {len(epoch_batches[0])} micro-batches/epoch, "
        f"budget {getattr(args, 'max_batch_tokens', 0)} padded tokens, "
        f"widest planned batch {widest}, "
        f"gradient checkpointing {'on' if checkpointing else 'OFF'}"
    )

    step, t0, losses = 0, time.time(), []
    for epoch in range(args.epochs):
        batches = epoch_batches[epoch]
        run_loss, n = 0.0, 0
        since_step = 0
        opt.zero_grad(set_to_none=True)
        for b, idxs in enumerate(batches):
            # Drop rows whose completion truncation ate. `choose_max_len` makes
            # this unreachable; the guard stays because a zero-label row would
            # otherwise contribute a silent NaN.
            idxs = [
                i for i in idxs
                if sum(1 for x in examples[i].labels[:max_len] if x != IGNORE) > 0
            ]
            if not idxs:
                continue
            ids, masks, targets, keep, completions = collate(
                examples, idxs, max_len, pad_id
            )
            input_ids = torch.tensor(ids, device=device)
            attention_mask = torch.tensor(masks, device=device)
            target = torch.tensor(targets, device=device)

            # Ask for logits only where the loss is. See the module docstring:
            # this is what keeps a multi-turn prompt affordable on a small card.
            out = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                logits_to_keep=keep + 1,
            )
            logits = out.logits[:, :-1, :].float()
            # Per-row mean, then summed — not a single mean over the batch.
            # A batch-wide mean weights a 60-token ceremony turn sixty times a
            # 1-token read, which is a different objective from the one every
            # recorded number was trained under. Summing per-row means keeps
            # the gradient identical to the one-example-at-a-time loop.
            per_token = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                target.reshape(-1),
                ignore_index=IGNORE,
                reduction="none",
            ).view(len(idxs), keep)
            counts = torch.tensor(
                [float(c) for c in completions], device=device
            ).clamp(min=1.0)
            per_row = per_token.sum(dim=1) / counts
            loss = per_row.sum()
            (loss / args.grad_accum).backward()
            run_loss += float(per_row.sum().item())
            n += len(idxs)
            since_step += len(idxs)

            if since_step >= args.grad_accum or b + 1 == len(batches):
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                if step + 1 < total_steps:
                    sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                since_step = 0
                if step % 10 == 0:
                    mean = run_loss / max(1, n)
                    log(f"  epoch {epoch} step {step}/{total_steps} loss {mean:.4f} "
                        f"ppl {math.exp(min(20, mean)):.2f}", flush=True)
        mean = run_loss / max(1, n)
        losses.append(mean)
        log(f"[sft] epoch {epoch}: mean loss {mean:.4f}")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir / "adapter"))
    tok.save_pretrained(str(out_dir / "adapter"))
    peak = (
        torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else 0.0
    )
    log(f"[sft] saved {out_dir / 'adapter'} in {time.time() - t0:.0f}s, peak VRAM {peak:.0f} MiB")
    return {
        "adapter": str(out_dir / "adapter"),
        "examples": len(examples),
        "epochs": args.epochs,
        "max_len": max_len,
        # Recorded because they change what a run costs and how it batched, and
        # a manifest that cannot explain a moved peak or a moved wall time is a
        # manifest nobody can argue with later.
        "max_batch_tokens": getattr(args, "max_batch_tokens", 0),
        "gradient_checkpointing": checkpointing,
        "micro_batches_per_epoch": len(epoch_batches[0]),
        "widest_planned_batch_tokens": widest,
        "epoch_loss": losses,
        "peak_vram_mib": round(peak),
        "train_seconds": round(time.time() - t0, 1),
    }


def load_contract(gym_url: str | None) -> dict:
    """The model-facing environment contract, from the environment.

    Training has to render exactly the OpenCode `bash` schema the corpus was
    collected under, and be certified by the same verifier. The corpus records
    both; `main` checks them against this.
    """
    if gym_url:
        from gym import Gym

        gym = Gym(gym_url)
        oc = gym.opencode_contract()
        return {
            "tools": [oc["contract"]["tool_contract"]],
            "tool_schema_hash": oc["contract"]["tool_contract_hash"],
            "verifier_revision": oc["contract"]["verifier_revision"],
            "environment_contract_hash": oc["environment_contract_hash"],
        }
    # Offline: from the crate's own source of truth, via the binary. Never from
    # a copy kept on this side of the wire.
    import subprocess

    root = Path(__file__).resolve().parent.parent
    out = subprocess.run(
        [str(root / "target" / "release" / "bloom-gym"), "opencode-contract"],
        capture_output=True, text=True, timeout=60,
    )
    if out.returncode != 0:
        raise SystemExit(
            "no --gym-url and `bloom-gym opencode-contract` failed; the contract has "
            f"to come from the environment, not a copy: {out.stderr[:300]}"
        )
    oc = json.loads(out.stdout)
    return {
        "tools": [oc["contract"]["tool_contract"]],
        "tool_schema_hash": oc["contract"]["tool_contract_hash"],
        "verifier_revision": oc["contract"]["verifier_revision"],
        "environment_contract_hash": oc["environment_contract_hash"],
    }


def main() -> int:
    import os

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--corpus", default="runs/imitation/corpus.jsonl")
    ap.add_argument("--out", default="runs/imitation/sft")
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--dtype", default="auto",
                    choices=["auto", "float32", "float16", "bfloat16"],
                    help="auto picks bf16 on Ampere+ and fp32 otherwise; float16 is "
                         "the escape hatch if fp32 weights do not fit")
    ap.add_argument("--max-len", type=int, default=DEFAULT_MAX_LEN)
    ap.add_argument("--max-len-cap", type=int, default=DEFAULT_MAX_LEN_CAP)
    ap.add_argument("--max-batch-tokens", type=int, default=DEFAULT_MAX_BATCH_TOKENS,
                    help="padded token budget per micro-batch (rows x longest row). "
                         "Several short turns share one forward pass instead of "
                         "taking one each; a turn longer than the budget still gets "
                         "its own batch, so nothing is dropped. 0 restores strict "
                         "one-example-at-a-time.")
    ap.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="recompute activations in the backward pass instead of "
                         "holding them: about a third slower, and what makes the "
                         "deepest turns fit on a 6 GB card. --no-gradient-checkpointing "
                         "is a deliberate trade for a machine with VRAM to spare")
    ap.add_argument("--per-family", type=int, default=None,
                    help="trajectories drawn per family; the default is the largest "
                         "family's count, so every family is represented equally")
    ap.add_argument("--refusal-floor", type=int, default=0,
                    help="minimum trajectories from each refusal family, for when "
                         "--per-family is deliberately capped low")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gym-url", default=os.environ.get("GYM_URL"))
    ap.add_argument("--need-vram-mib", type=int, default=2500)
    ap.add_argument("--inspect", action="store_true",
                    help="print what every example trains on, and stop")
    ap.add_argument("--manifest", default=None)
    args = ap.parse_args()

    import torch
    from transformers import AutoTokenizer

    from collect import REFUSAL_FAMILIES

    if not args.inspect:
        check_vram(args.need_vram_mib)

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    corpus = Corpus(args.corpus)
    if not len(corpus):
        raise SystemExit(f"{args.corpus} has no accepted trajectories")
    contract = load_contract(args.gym_url)
    tools = contract["tools"]

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # The corpus records the contract it was collected under, and the live
    # environment is the authority on what that contract is now. Comparing the
    # corpus only against itself would let a corpus certified before an edit to
    # `score.rs` train under a verifier that no longer issues that certificate.
    from trajectory import CorpusError

    try:
        corpus.assert_matches(
            contract["verifier_revision"],
            contract["tool_schema_hash"],
            contract.get("environment_contract_hash"),
        )
    except CorpusError as exc:
        raise SystemExit(str(exc)) from exc
    hashes = {t.tool_schema_hash for t in corpus.rows}

    examples = load_corpus_examples(
        tok, tools, corpus, per_family=args.per_family,
        floor_families=REFUSAL_FAMILIES, refusal_floor=args.refusal_floor,
    )

    if args.inspect:
        for e in examples:
            print(f"--- {e.task_id}/{e.seed} turn {e.turn} "
                  f"({len(e.input_ids)} tokens, {e.n_label_tokens} trained)")
            print(decode_labels(tok, e))
        return 0

    result = train(args, examples, tok)
    result.update(
        corpus=str(args.corpus),
        corpus_size=len(corpus),
        corpus_hash=corpus.content_hash(),
        coverage=corpus.coverage(),
        model=args.model,
        tool_schema_hash=sorted(hashes)[0],
        verifier_revision=contract["verifier_revision"],
        environment_contract_hash=contract["environment_contract_hash"],
    )
    print(json.dumps(result, indent=2))
    if args.manifest:
        Path(args.manifest).parent.mkdir(parents=True, exist_ok=True)
        Path(args.manifest).write_text(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
