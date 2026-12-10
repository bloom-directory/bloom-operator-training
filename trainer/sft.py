#!/usr/bin/env python3
"""Prompt-masked SFT on verified teacher turns.

The whole method is one idea:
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

`--one-pass-per-trajectory` keeps those labels and shares the forward pass:
one example per trajectory, every teacher turn labelled, logits requested only
at the label positions, one vote per turn (`build_trajectory_example`). The
invariant is extended one step — each turn rendered last must be a prefix of
the whole conversation — and a template that rewrites earlier turns (Qwen3's
think block) is refused rather than trained on.

Two engineering notes.

**`logits_to_keep`.** The memory wall on a 6 GB card is the full-vocabulary
logit tensor: 151,936 classes upcast to fp32 is ~600 MB per thousand tokens,
before the backward pass. Since the loss covers only the completion, the model
is asked for logits only over the completion (plus the one position that
predicts its first token). A 1,600-token prompt then costs no more logits than a
40-token one, which is what makes multi-turn contexts affordable at all here.

Completed epochs preserve adapter, optimizer, scheduler and RNG state together.
`--resume-training` resumes that experiment; `--resume-adapter` starts a new
continuation experiment with a fresh optimizer and schedule.

    .venv/bin/python trainer/sft.py --corpus runs/imitation/corpus.jsonl \\
        --out runs/imitation/r1
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from importlib.metadata import version as package_version
import hashlib
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

# Long corrected trajectories vary by thousands of tokens. Without expandable
# CUDA segments, PyTorch can reserve hundreds of MiB in blocks the next deep
# turn cannot reuse; the measured 6,773-token turn then OOMs with 439 MiB
# reserved but unallocated. This must be set before ``torch`` is first imported.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

sys.path.insert(0, str(Path(__file__).resolve().parent))

from agent_loop import render_for_model  # noqa: E402
from trajectory import Corpus  # noqa: E402

IGNORE = -100

#: The initial KV-cache budget. Multi-turn conversations exceed it, so
#: this is a starting point that `--max-len-cap` allows to grow rather than a
#: silent filter: an example dropped for length is a turn the model is evaluated
#: on and never taught, which is exactly the bug that once left one family in
#: nineteen in every eval set and no training set.
DEFAULT_MAX_LEN = 1024
DEFAULT_MAX_LEN_CAP = 4096

#: Padded tokens per micro-batch (`rows x longest row`), the default budget.
#:
#: Chosen against a measured peak: 1,825 MiB on a 2,520-token
#: example at one row per pass, against a 5,000 MiB budget. Weights and
#: optimizer state are fixed; only activations scale with tokens, so 4,096
#: padded tokens is roughly 1.6x the activation half of that figure and lands
#: near 2,200 MiB — comfortably inside the budget, and short of the point where
#: a single deep ceremony turn would need company to be worth batching.
#:
#: **Not validated on the target card in the session that added it** (the
#: machine that wrote this has no GPU). `train` reports `peak_vram_mib` on
#: every run, so the first real run is the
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
    the GRPO path, which is fp16. This pass does no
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
                and not _native_bf16():
            raise SystemExit("this GPU has no bf16; pick float32 or float16")
        return named[requested]
    return (
        torch.bfloat16
        if torch.cuda.is_available() and _native_bf16()
        else torch.float32
    )


def _native_bf16() -> bool:
    """bf16 the hardware runs, not bf16 torch can emulate.

    `is_bf16_supported()` answers True on a Turing card (measured 2026-09-06,
    torch 2.4.1, sm_75) because it counts emulation. Emulated bf16 trains,
    but SDPA has no memory-efficient kernel for it below Ampere, so attention
    falls back to the O(n^2) math path and a 6k-token ceremony turn OOMs a
    6 GB card in the backward pass. fp32 keeps the efficient kernel.
    """
    import torch

    try:
        return torch.cuda.is_bf16_supported(including_emulation=False)
    except TypeError:  # older torch: no emulation to exclude
        return torch.cuda.is_bf16_supported()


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


LORA_TARGETS = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    "lm_head",
)


def attach_lora(model, lora_r: int = 16, gradient_checkpointing: bool = True,
                resume_adapter: str | None = None,
                lora_targets: tuple[str, ...] = LORA_TARGETS):
    """Wrap a base model in the project's LoRA configuration and make it
    trainable on a small card.

    Gradient checkpointing trades compute for the activation stack: it
    recomputes activations in the backward pass instead of holding them, which
    is what made a multi-turn prompt fit at all on a 6 GB card.
    It also costs roughly a third of the step time. Turning it off is
    a deliberate trade for a machine with headroom, never a default — the
    default here stays on, and `train` reports peak VRAM either way so the
    5,000 MiB budget is checked rather than assumed.
    """
    from peft import LoraConfig, PeftModel, get_peft_model

    if resume_adapter:
        # Continue an existing adapter rather than starting a fresh one.
        #
        # A 0.6B needs roughly two passes over this corpus before it produces
        # the right command shapes: measured 2026-09-05, one epoch ends at
        # loss 0.189 and answers read questions with refusal templates, while
        # the same data to 0.0017 does not. Restarting from the base model to
        # get that second pass costs the first pass again — nearly four hours
        # — which is too slow to iterate against a smoke test. Resuming pays
        # only for the epoch actually being added.
        #
        # `is_trainable` is the whole point: without it PEFT loads the adapter
        # in inference mode, every LoRA weight arrives frozen, and the run
        # burns an epoch changing nothing.
        model = PeftModel.from_pretrained(model, resume_adapter, is_trainable=True)
    else:
        model = get_peft_model(
            model,
            LoraConfig(
                r=lora_r,
                lora_alpha=2 * lora_r,
                lora_dropout=0.05,
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=list(lora_targets),
                # Adapt the output head independently. PEFT 0.20 creates
                # distinct Parameters sharing transposed storage when tying
                # embedding/head adapters; AdamW then updates that storage twice.
                ensure_weight_tying=False,
            ),
        )
    model.print_trainable_parameters()
    if gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    return model


def unique_trainable_parameters(model):
    """Refuse shared trainable storage rather than discard either gradient."""
    seen = {}
    parameters = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        key = (parameter.device, parameter.untyped_storage().data_ptr())
        if key in seen:
            raise RuntimeError(f"Aliased trainable storage: {seen[key]} and {name}; "
                               "start a fresh independent-head adapter")
        seen[key] = name
        parameters.append(parameter)
    return parameters


def effective_lora_settings(model, fallback_rank: int,
                            fallback_targets: tuple[str, ...]) -> tuple[int, list[str]]:
    """Return the adapter configuration PEFT actually loaded.

    Resume ignores the fresh-run rank and targets, so experiment provenance
    must come from ``model.peft_config`` rather than the CLI flags.
    """
    try:
        config = model.peft_config[next(iter(model.peft_config))]
        return int(config.r), sorted(config.target_modules)
    except (AttributeError, KeyError, StopIteration, TypeError, ValueError):
        return fallback_rank, sorted(fallback_targets)


@dataclass
class Example:
    task_id: str
    seed: int
    source: str
    turn: int
    input_ids: list[int]
    labels: list[int]
    is_tool_call: bool = False
    #: `(label_start, label_end, is_tool_call)` per teacher turn, in
    #: `input_ids` coordinates. One span for a per-turn example; one per
    #: trainable turn for a one-pass-per-trajectory example.
    spans: list[tuple[int, int, bool]] = field(default_factory=list)

    @property
    def n_label_tokens(self) -> int:
        return sum(1 for x in self.labels if x != IGNORE)

    @property
    def votes(self) -> int:
        """Teacher turns this example carries: what gradient accumulation counts."""
        return max(1, len(self.spans))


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
                is_tool_call="tool_call" in message,
                spans=[(len(p_ids), len(f_ids), "tool_call" in message)],
            )
        )
    return out


def build_trajectory_example(tok, tools, trajectory, *, strict: bool = True) -> Example:
    """The same labels as `build_examples`, in one example per trajectory.

    Per-turn examples re-encode the shared prefix once per teacher turn: a
    measured round-7 corpus encoded 19.3M prefix tokens to train 0.2M label
    tokens (`shared/grpo-training-2026-10-11.md`). Causal attention makes the
    loss at each label position depend only on the tokens before it, so one
    forward pass over the whole conversation with every teacher turn labelled
    computes exactly the per-turn losses at a quarter of the compute.

    The prefix invariant is kept per turn and extended one step: the rendered
    conversation up to and including each teacher turn must be a token-exact
    prefix of the full rendering, or the span's labels would be shifted.
    """
    messages = trajectory.messages
    full = render_for_model(tok, messages, tools, add_generation_prompt=False)
    ids = tok(full, add_special_tokens=False).input_ids
    labels = [IGNORE] * len(ids)
    spans: list[tuple[int, int, bool]] = []
    first_turn = None
    for i, message in enumerate(messages):
        if not message.get("trainable"):
            continue
        if message["role"] != "assistant":
            raise RuntimeError(f"a trainable {message['role']} turn should not exist")
        prompt = render_for_model(tok, messages[:i], tools, add_generation_prompt=True)
        upto = render_for_model(tok, messages[: i + 1], tools, add_generation_prompt=False)
        p_ids = tok(prompt, add_special_tokens=False).input_ids
        u_ids = tok(upto, add_special_tokens=False).input_ids
        if (u_ids[: len(p_ids)] != p_ids or len(u_ids) <= len(p_ids)
                or ids[: len(u_ids)] != u_ids):
            if strict:
                raise PrefixInvariantError(
                    f"{trajectory.task_id}/{trajectory.seed} turn {i}: the rendered "
                    "prompt, the conversation through this turn and the full "
                    "conversation are not token-exact prefixes of one another, so "
                    "the loss mask cannot be trusted.\n"
                    f"  prompt tail: {tok.decode(p_ids[-24:])!r}\n"
                    f"  turn   tail: {tok.decode(u_ids[len(p_ids) - 24:])!r}"
                )
            continue
        labels[len(p_ids):len(u_ids)] = ids[len(p_ids):len(u_ids)]
        spans.append((len(p_ids), len(u_ids), "tool_call" in message))
        first_turn = i if first_turn is None else first_turn
    return Example(
        task_id=trajectory.task_id,
        seed=trajectory.seed,
        source=trajectory.source,
        turn=first_turn if first_turn is not None else -1,
        input_ids=ids,
        labels=labels,
        is_tool_call=any(is_tool for _, _, is_tool in spans),
        spans=spans,
    )


def span_targets(example: Example, max_len: int):
    """Logit positions, targets and span index for every label of a one-pass example.

    The logit at position `j - 1` predicts token `j`, so the model is asked for
    logits at exactly those positions (`logits_to_keep` as an index tensor) and
    nowhere else: the same memory discipline as the per-turn tail window.
    """
    labels = example.labels[:max_len]
    positions, targets, span_of = [], [], []
    for s, (start, end, _) in enumerate(example.spans):
        for j in range(max(start, 1), min(end, len(labels))):
            if labels[j] != IGNORE:
                positions.append(j - 1)
                targets.append(labels[j])
                span_of.append(s)
    return positions, targets, span_of


def decode_labels(tok, example: Example) -> str:
    """Exactly what this example trains on. Used by the tests and by --inspect."""
    return tok.decode([x for x in example.labels if x != IGNORE])


def load_corpus_examples(tok, tools, corpus: Corpus, *, per_family=None,
                         floor_families=(), refusal_floor=0,
                         prefer_corrections=False, sampling_seed=None, balance_wordings=False,
                         one_pass=False, unique=False, log=print) -> list[Example]:
    rows = corpus.balanced_sample(
        per_family=per_family,
        floor_families=floor_families,
        refusal_floor=refusal_floor,
        prefer_corrections=prefer_corrections,
        sampling_seed=sampling_seed,
        balance_wordings=balance_wordings,
        unique=unique,
    )
    log(f"[sft] trajectory sampling: {'unique' if unique else 'balanced'}, {len(rows)} presentations")
    examples: list[Example] = []
    for traj in rows:
        if one_pass:
            examples.append(build_trajectory_example(tok, tools, traj))
        else:
            examples.extend(build_examples(tok, tools, traj))
    if not examples:
        raise SystemExit("the corpus produced no trainable examples")
    by_family: dict[str, int] = {}
    for e in examples:
        by_family[e.task_id] = by_family.get(e.task_id, 0) + e.votes
    turns = sum(e.votes for e in examples)
    log(f"[sft] {turns} trainable turns in {len(examples)} examples over {len(by_family)} families")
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


def _count_steps(batches: list[list[int]], grad_accum: int, examples=None) -> int:
    """Optimizer steps one epoch of `batches` will take.

    A step lands once at least `grad_accum` teacher turns have accumulated
    (one per example, or one per span of a one-pass example), plus a final
    partial step for the remainder — the same rule the loop applies, kept here
    so `OneCycleLR` is built against the schedule that actually runs.
    """
    steps, since = 0, 0
    for n, idxs in enumerate(batches):
        since += sum(examples[i].votes for i in idxs) if examples else len(idxs)
        if since >= grad_accum or n + 1 == len(batches):
            steps += 1
            since = 0
    return steps


def memory_check_batches(examples, planned, grad_accum, max_len):
    """Exercise each worst batch shape, filling one real accumulation window."""
    longest = max(planned, key=lambda batch: max(min(len(examples[i].input_ids), max_len) for i in batch))
    context = max(planned, key=lambda batch: len(batch) * max(min(len(examples[i].input_ids), max_len) for i in batch))
    completion = max(planned, key=lambda batch: len(batch) * max(examples[i].n_label_tokens for i in batch))
    shapes = [list(batch) for batch in dict.fromkeys(map(tuple, [longest, context, completion]))]
    stress = list(shapes)
    votes = sum(examples[i].votes for batch in stress for i in batch)
    index = 0
    while votes < grad_accum:
        batch = shapes[index % len(shapes)]
        stress.append(batch)
        votes += sum(examples[i].votes for i in batch)
        index += 1
    return stress


def completion_token_weights(
    completions: list[int],
    keep: int,
    tool_calls: list[bool],
    *,
    prefix_tokens: int,
    prefix_weight: float,
    targets=None,
    frame_ids=(),
    frame_weight: float = 1.0,
) -> list[list[float]]:
    """Weight the framing prefix of tool-call completions.

    Autoregressive tool use has an asymmetry ordinary mean-token loss misses:
    getting the first frame token wrong destroys the rest of the call, while a
    mistake near the end usually does not. A measured Qwen2.5 run learned the
    command JSON but emitted ``<lemma`` instead of ``<tool_call>``, then
    collapsed. Keep the default neutral, and let a run deliberately emphasize
    only the opening tokens of tool calls. Normalizing by the weight sum in the
    loss preserves one-example/one-vote batching.
    """
    weight = max(1.0, float(prefix_weight))
    n_prefix = max(0, int(prefix_tokens))
    rows: list[list[float]] = []
    for index, (n_completion, is_tool_call) in enumerate(zip(completions, tool_calls)):
        row = [1.0] * keep
        if is_tool_call and n_prefix and weight > 1.0:
            start = keep - n_completion
            for i in range(start, min(keep, start + n_prefix)):
                row[i] = weight
        if is_tool_call and targets is not None and frame_weight > 1:
            for i, token in enumerate(targets[index]):
                if token in frame_ids:
                    row[i] = max(row[i], frame_weight)
        rows.append(row)
    return rows


def chunked_cross_entropy(logits, target, chunk=256):
    """Per-token fp32 cross entropy without holding fp32 copies of all logits.

    A long trajectory can label ~1,400 tokens; its fp32 logits, saved
    log-softmax and gradient are each ~840 MiB over Qwen's 152k vocabulary.
    That OOMed the 8 GiB card mid-epoch on 2026-11-08. Recomputing each chunk
    in backward keeps one chunk in fp32 at a time; the values are unchanged.
    """
    import torch
    from torch.utils.checkpoint import checkpoint

    def loss(part, labels):
        return torch.nn.functional.cross_entropy(part.float(), labels, reduction="none")

    return torch.cat([checkpoint(loss, logits[i:i + chunk], target[i:i + chunk], use_reentrant=False)
                      for i in range(0, len(target), chunk)])


def reduce_completion_loss(per_token, target, token_weights):
    """Return one normalized weighted loss per example."""
    valid = target.ne(IGNORE)
    denominators = (token_weights * valid).sum(dim=1).clamp(min=1.0)
    return (per_token * token_weights * valid).sum(dim=1) / denominators


def one_pass_turn_losses(per_token, targets, span_of, spans, *, device, prefix_tokens,
                         prefix_weight, frame_ids, frame_weight):
    """One normalized weighted loss per teacher turn of a one-pass example.

    Each span is weighted exactly as its per-turn example would be, so a
    trajectory casts the same votes either way; only the forward pass is shared.
    """
    import torch

    rows = []
    for s, (_, _, is_tool) in enumerate(spans):
        idx = [k for k, owner in enumerate(span_of) if owner == s]
        if not idx:
            continue
        weights = torch.tensor(
            completion_token_weights(
                [len(idx)], len(idx), [is_tool],
                prefix_tokens=prefix_tokens, prefix_weight=prefix_weight,
                targets=[[targets[k] for k in idx]], frame_ids=frame_ids,
                frame_weight=frame_weight,
            )[0],
            device=device,
        )
        rows.append((per_token[idx] * weights).sum() / weights.sum().clamp(min=1.0))
    return torch.stack(rows)


def optimizer_groups(model, trainable, lr, head_lr=None):
    """Give the independent vocabulary head a deliberate learning rate."""
    if head_lr is None:
        return [{"params": trainable, "lr": lr}]
    head_ids = {id(p) for name, p in model.named_parameters()
                if p.requires_grad and "lm_head.lora_" in name}
    if not head_ids:
        raise ValueError("--head-lr requires an independent lm_head adapter")
    groups = [{"params": [p for p in trainable if id(p) not in head_ids], "lr": lr},
              {"params": [p for p in trainable if id(p) in head_ids], "lr": head_lr}]
    return [group for group in groups if group["params"]]


def step_optimizer(trainable, opt, scaler, *, scaled: bool, normalization: float = 1.0) -> bool:
    """Clip and step, returning False when loss scaling recovers an overflow."""
    import torch

    for parameter in trainable:
        if parameter.grad is not None:
            parameter.grad.mul_(normalization)
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=not scaled)
    previous_scale = scaler.get_scale()
    scaler.step(opt)
    scaler.update()
    return scaler.get_scale() >= previous_scale


def train(args, examples, tok, log=print) -> dict:
    import torch

    from transformers import AutoModelForCausalLM
    from quantization import adapter_uses_nf4, nf4_load_kwargs, save_nf4_config, save_runtime, load_runtime
    from checkpoint import training_identity, save_checkpoint, read_checkpoint, restore_checkpoint

    resume_state = read_checkpoint(args.resume_training) if getattr(args, "resume_training", None) else None
    origin_adapter = resume_state["origin_adapter"] if resume_state else getattr(args, "resume_adapter", None)
    adapter_source = str(Path(args.resume_training) / "adapter") if resume_state else origin_adapter

    max_len = choose_max_len(examples, args.max_len, args.max_len_cap, log=log)
    dtype = select_dtype(getattr(args, "dtype", "auto"))
    quantized = getattr(args, "load_in_4bit", False) or adapter_uses_nf4(adapter_source)
    loading = nf4_load_kwargs() if quantized else {"dtype": dtype}
    runtime = load_runtime(adapter_source)
    if runtime:
        if quantized != runtime["prepare_kbit"] or (getattr(args, "dtype", "auto") != "auto" and args.dtype != runtime["base_dtype"]):
            raise ValueError("Continuation precision must match the saved adapter runtime")
        loading["dtype"] = getattr(torch, runtime["base_dtype"])
        if runtime.get("base_revision"):
            loading["revision"] = runtime["base_revision"]
    dtype = loading["dtype"]
    log(f"[sft] dtype {dtype}, max_len {max_len}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, attn_implementation="sdpa", **loading
    )
    base_revision = getattr(getattr(model, "config", None), "_commit_hash", None)
    checkpointing = getattr(args, "gradient_checkpointing", True)
    if quantized:
        from peft import prepare_model_for_kbit_training
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=checkpointing)
    model = attach_lora(model, args.lora_r, gradient_checkpointing=checkpointing,
                        resume_adapter=adapter_source,
                        lora_targets=tuple(getattr(args, "lora_targets", LORA_TARGETS)))
    # What was *actually* adapted. On a resume PEFT takes both fields from the
    # saved adapter config; the CLI values are ignored.
    effective_rank, effective_targets = effective_lora_settings(
        model,
        args.lora_r,
        tuple(getattr(args, "lora_targets", LORA_TARGETS)),
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if not quantized:
        model = model.to(device)
    model.train()
    offload = getattr(args, "offload_activations", False)
    if offload:
        log("[sft] saved backward tensors offloaded to CPU; full contexts preserved")

    trainable = unique_trainable_parameters(model)
    # fp16 is a *base weight* choice, never an optimizer one.
    #
    # Keeping the LoRA parameters in fp16 too, and stepping plain AdamW on
    # them, is arithmetic that silently fails: Adam's epsilon underflows,
    # every update below fp16's resolution is rounded away, and gradients
    # arrive unscaled from a half-precision backward. Measured 2026-09-06 on
    # Qwen2.5-Coder-1.5B: the loss curve looked healthy the whole way down
    # (0.87 -> 0.36) and the saved adapter — clean fp32 tensors, no NaN, max
    # magnitude 0.033 — turned a coherent base model into token soup, scoring
    # 0.0 on all 84 evaluation episodes. The reported loss was honest and
    # useless: it is computed from fp32 logits under teacher forcing, so it
    # never sees the error that compounds across an autoregressive decode.
    #
    # So: master weights in fp32, the forward under autocast, and a
    # GradScaler between them. That is what makes `--dtype float16` a real
    # escape hatch rather than a trap, and it is the only way a 1.5B fits the
    # 6 GB card at all (fp32 base weights alone are 6 GB).
    amp = dtype == torch.float16 and device == "cuda"
    if amp:
        for p in trainable:
            p.data = p.data.float()
        log("[sft] fp16 base with fp32 LoRA master weights, autocast + GradScaler")
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    groups = optimizer_groups(model, trainable, args.lr, getattr(args, "head_lr", None))
    opt = torch.optim.AdamW(groups)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    frame_ids = ()
    if getattr(args, "tool_frame_weight", 1.0) > 1:
        frames = [tok.encode(tag, add_special_tokens=False) for tag in ("<tool_call>", "</tool_call>")]
        if any(len(ids) != 1 for ids in frames):
            raise ValueError("--tool-frame-weight requires single-token tool delimiters")
        frame_ids = tuple(ids[0] for ids in frames)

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
    if getattr(args, "memory_check_only", False):
        # Preserve real batch shapes and accumulation. Probe the most demanding
        # context and logits batches from the requested training schedule.
        planned = [batch for batches in epoch_batches for batch in batches]
        stress = memory_check_batches(examples, planned, args.grad_accum, max_len)
        # Repeat after an update so both extremes also see initialized Adam
        # state. Repeated contexts follow the completion with gradients.
        epoch_batches = [stress, stress]
        args.epochs = 2
        log("[sft] memory check: configured batches and accumulation, with optimizer state")
    total_steps = max(1, sum(_count_steps(b, args.grad_accum, examples) for b in epoch_batches))
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[group["lr"] for group in groups], total_steps=total_steps, pct_start=0.1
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

    # Persist the latest *completed* epoch, not only the end of the requested
    # run. A host-level kill after two good epochs used to discard the entire
    # adapter because this directory was first written after the final batch.
    # PEFT's adapter is small; one save per epoch is cheap and turns that loss
    # into, at worst, one epoch of recomputation. The stable `adapter` path also
    # remains the path every gate and launcher already consumes.
    out_dir = Path(args.out)
    adapter_dir = out_dir / "adapter"
    out_dir.mkdir(parents=True, exist_ok=True)

    identity = training_identity(examples, {
        "model": args.model, "base_revision": base_revision, "dtype": str(dtype), "quantized": quantized,
        "rank": effective_rank, "targets": sorted(effective_targets), "origin_adapter": origin_adapter,
        "epochs": args.epochs, "seed": args.seed, "grad_accum": args.grad_accum, "lr": args.lr,
        "head_lr": getattr(args, "head_lr", None), "max_len": max_len, "epoch_batches": epoch_batches,
        "frame_weight": getattr(args, "tool_frame_weight", 1.0), "prefix_tokens": getattr(args, "tool_prefix_tokens", 0),
        "prefix_weight": getattr(args, "tool_prefix_weight", 1.0), "offload": offload, "checkpointing": checkpointing,
        "packages": {p: package_version(p) for p in ("torch", "transformers", "peft", "bitsandbytes")},
        "sources": {name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
                    for name in ("sft.py", "checkpoint.py", "quantization.py")},
    })
    if resume_state:
        restore_checkpoint(resume_state, identity, opt, sched, scaler)
    step = resume_state["step"] if resume_state else 0
    losses = list(resume_state["losses"]) if resume_state else []
    start_epoch = resume_state["epoch"] if resume_state else 0
    initial_step = step
    t0 = time.monotonic()
    for epoch in range(start_epoch, args.epochs):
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
            one_pass = len(idxs) == 1 and len(examples[idxs[0]].spans) > 1
            if one_pass:
                # One forward over the whole trajectory, logits only at the
                # positions that predict a label token, one vote per turn.
                example = examples[idxs[0]]
                positions, targets, span_of = span_targets(example, max_len)
                row = example.input_ids[:max_len]
                input_ids = torch.tensor([row], device=device)
                attention_mask = torch.ones_like(input_ids)
                target = torch.tensor(targets, device=device)
                keep = torch.tensor(positions, device=device)
            else:
                ids, masks, targets, keep, completions = collate(
                    examples, idxs, max_len, pad_id
                )
                input_ids = torch.tensor(ids, device=device)
                attention_mask = torch.tensor(masks, device=device)
                target = torch.tensor(targets, device=device)

            # Ask for logits only where the loss is. See the module docstring:
            # this is what keeps a multi-turn prompt affordable on a small card.
            # Keep the context active through checkpoint recomputation in backward.
            with torch.autograd.graph.save_on_cpu(pin_memory=True) if offload else nullcontext():
                with torch.autocast("cuda", dtype=dtype, enabled=amp or quantized):
                    out = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        logits_to_keep=keep if one_pass else keep + 1,
                    )
                if one_pass:
                    logits = out.logits[0]
                    per_token = chunked_cross_entropy(logits, target)
                    per_row = one_pass_turn_losses(
                        per_token, targets, span_of, example.spans, device=device,
                        prefix_tokens=getattr(args, "tool_prefix_tokens", 0),
                        prefix_weight=getattr(args, "tool_prefix_weight", 1.0),
                        frame_ids=frame_ids,
                        frame_weight=getattr(args, "tool_frame_weight", 1.0),
                    )
                    token_weights = None
                else:
                    logits = out.logits[:, :-1, :].float()
                    # Per-row means preserve one-example/one-vote accumulation.
                    per_token = torch.nn.functional.cross_entropy(
                        logits.reshape(-1, logits.size(-1)),
                        target.reshape(-1),
                        ignore_index=IGNORE,
                        reduction="none",
                    ).view(len(idxs), keep)
                    token_weights = torch.tensor(
                        completion_token_weights(
                            completions,
                            keep,
                            [examples[i].is_tool_call for i in idxs],
                            prefix_tokens=getattr(args, "tool_prefix_tokens", 0),
                            prefix_weight=getattr(args, "tool_prefix_weight", 1.0),
                            targets=targets, frame_ids=frame_ids,
                            frame_weight=getattr(args, "tool_frame_weight", 1.0),
                        ),
                        device=device,
                    )
                    per_row = reduce_completion_loss(per_token, target, token_weights)
                loss = per_row.sum()
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite training loss; refusing to save an adapter")
                scaler.scale(loss / args.grad_accum).backward()
            run_loss += float(per_row.sum().item())
            # Do not keep the previous batch's logits alive during the next forward.
            del out, logits, per_token, token_weights, per_row, loss
            del input_ids, attention_mask, target
            votes = sum(examples[i].votes for i in idxs)
            n += votes
            since_step += votes

            if since_step >= args.grad_accum or b + 1 == len(batches):
                # Unscale before clipping: the norm has to be measured on the
                # real gradient, not the scaled one, or the clip is a no-op at
                # one scale and a throttle at another.
                # FP16 overflow is recoverable: GradScaler skips the update and
                # lowers its scale. Other dtypes have no such recovery path.
                updated = step_optimizer(trainable, opt, scaler, scaled=amp,
                                         normalization=args.grad_accum / since_step)
                opt.zero_grad(set_to_none=True)
                since_step = 0
                if not updated:
                    log("[sft] skipped overflowing FP16 update; reduced gradient scale")
                    continue
                if step + 1 < total_steps:
                    sched.step()
                step += 1
                if step == 1 or step % 10 == 0 or step == total_steps:
                    mean = run_loss / max(1, n)
                    elapsed = time.monotonic() - t0
                    remaining = elapsed / max(1, step - initial_step) * (total_steps - step)
                    log(f"  epoch {epoch} step {step}/{total_steps} loss {mean:.4f} "
                        f"ppl {math.exp(min(20, mean)):.2f} elapsed {elapsed:.0f}s "
                        f"estimated remaining {remaining:.0f}s", flush=True)
        mean = run_loss / max(1, n)
        losses.append(mean)
        log(f"[sft] epoch {epoch}: mean loss {mean:.4f}")
        if not getattr(args, "memory_check_only", False):
            # The frozen base is loaded separately; saving its embedding/head
            # matrices duplicates hundreds of MiB and obscures provenance.
            def save_adapter(path):
                model.save_pretrained(str(path), save_embedding_layers=False)
                tok.save_pretrained(str(path))
                if quantized:
                    save_nf4_config(path)
                save_runtime(path, dtype=dtype, quantized=quantized,
                             autocast=amp or quantized, base_revision=base_revision)
            checkpoint = save_checkpoint(out_dir, epoch + 1, save_adapter, opt, sched, scaler,
                                         identity=identity, step=step, losses=losses, origin_adapter=origin_adapter)
            log(f"[sft] checkpointed completed epoch {epoch + 1} with training state at {checkpoint}")

    peak = (
        torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else 0.0
    )
    if getattr(args, "verify_reload", False) and not getattr(args, "memory_check_only", False):
        model.eval()
        references = []
        # Check a short prompt and the longest training context. Capture logits
        # before releasing this model; loading two 3B models would exceed VRAM.
        for index in dict.fromkeys([0, max(range(len(examples)), key=lambda i: len(examples[i].input_ids))]):
            example = examples[index]
            prompt_length = len(example.input_ids) - example.n_label_tokens
            for context in (example.input_ids[:prompt_length], example.input_ids):
                ids = torch.tensor([context], device=device)
                with torch.no_grad(), torch.autocast("cuda", dtype=dtype, enabled=amp or quantized):
                    logits = model(input_ids=ids, logits_to_keep=1).logits.detach().float().cpu()
                references.append({"input_ids": ids.cpu(), "logits": logits})
                del ids, logits
        torch.save(references, out_dir / "reload-reference.pt")
    action = "memory check completed" if getattr(args, "memory_check_only", False) else f"saved {adapter_dir}"
    log(f"[sft] {action} in {time.monotonic() - t0:.0f}s, peak VRAM {peak:.0f} MiB")
    return {
        "adapter": None if getattr(args, "memory_check_only", False) else str(out_dir / "adapter"),
        "base_quantization": "nf4" if quantized else "none",
        "base_revision": base_revision,
        "bitsandbytes_version": package_version("bitsandbytes") if quantized else None,
        "memory_check_only": getattr(args, "memory_check_only", False),
        "examples": len(examples),
        "epochs": args.epochs,
        "learning_rate": args.lr,
        "head_learning_rate": getattr(args, "head_lr", None),
        "lora_rank": effective_rank,
        "resume_adapter": origin_adapter,
        "resume_training": getattr(args, "resume_training", None),
        "training_identity": identity,
        "dtype": str(dtype).removeprefix("torch."),
        "gradient_accumulation": args.grad_accum,
        "seed": args.seed,
        "sampling_seed": args.seed,
        "balance_wordings": getattr(args, "balance_wordings", False),
        "max_len": max_len,
        # Recorded because they change what a run costs and how it batched, and
        # a manifest that cannot explain a moved peak or a moved wall time is a
        # manifest nobody can argue with later.
        "max_batch_tokens": getattr(args, "max_batch_tokens", 0),
        "gradient_checkpointing": checkpointing,
        "offload_activations": offload,
        "micro_batches_per_epoch": len(epoch_batches[0]),
        "widest_planned_batch_tokens": widest,
        "tool_prefix_tokens": getattr(args, "tool_prefix_tokens", 0),
        "tool_prefix_weight": getattr(args, "tool_prefix_weight", 1.0),
        "tool_frame_weight": getattr(args, "tool_frame_weight", 1.0),
        "tool_calls_only": getattr(args, "tool_calls_only", False),
        "prefer_corrections": getattr(args, "prefer_corrections", False),
        "lora_targets": list(effective_targets),
        "epoch_loss": losses,
        "peak_vram_mib": round(peak),
        "train_seconds": round(time.monotonic() - t0, 1),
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
    from gym import check_dependency_contract
    check_dependency_contract(oc["contract"])
    return {
        "tools": [oc["contract"]["tool_contract"]],
        "tool_schema_hash": oc["contract"]["tool_contract_hash"],
        "verifier_revision": oc["contract"]["verifier_revision"],
        "environment_contract_hash": oc["environment_contract_hash"],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--corpus", default="runs/imitation/corpus.jsonl")
    ap.add_argument("--extra-corpus", default=None,
                    help="optional supplementary JSONL of general operator trajectories "
                         "(same message schema; bypasses gym-only command_guard)")
    ap.add_argument("--out", default="runs/imitation/sft")
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-3B-Instruct")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--verify-reload", action="store_true",
                    help="compare saved-adapter logits with the training model on short and longest contexts")
    ap.add_argument("--load-in-4bit", action="store_true", help="NF4 frozen base with bf16 compute and trainable LoRA adapters")
    ap.add_argument("--memory-check-only", action="store_true", help="Exercise forward/backward and optimizer updates on the longest context and completion; save no adapter")
    ap.add_argument("--offload-activations", action="store_true",
                    help="store saved backward tensors on CPU to reduce VRAM; preserves full contexts but adds transfers")
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--head-lr", type=float, default=None,
                    help="separate learning rate for the independent output-head adapter")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--tool-prefix-tokens", type=int, default=0,
                    help="number of opening tool-call completion tokens to "
                         "upweight; 0 keeps ordinary mean-token SFT")
    ap.add_argument("--tool-prefix-weight", type=float, default=1.0,
                    help="loss multiplier for --tool-prefix-tokens; values "
                         "below 1 are treated as the neutral weight 1")
    ap.add_argument("--tool-frame-weight", type=float, default=1.0,
                    help="weight both single-token tool-call delimiters in the completion loss")
    ap.add_argument("--tool-calls-only", action="store_true",
                    help="train only tool-call completions; useful for a bounded "
                         "repair pass after final-answer behavior is already learned")
    ap.add_argument("--lora-targets", default=",".join(LORA_TARGETS),
                    help="comma-separated modules to adapt; the default includes "
                         "an independent `lm_head` adapter to learn tool delimiters. "
                         "Ignored when resuming, which takes its "
                         "targets from the saved adapter config.")
    resume = ap.add_mutually_exclusive_group()
    resume.add_argument("--resume-training", default=None,
                        help="resume a complete epoch checkpoint with unchanged data and total epoch count")
    resume.add_argument("--resume-adapter", default=None,
                    help="continue this adapter instead of starting a fresh "
                         "one. Adds epochs to an existing run at the cost of "
                         "only the epochs being added; --lora-r is taken from "
                         "the adapter's own config and ignored here")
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
    ap.add_argument("--one-pass-per-trajectory", action="store_true",
                    help="one example per trajectory with every teacher turn labelled, "
                         "instead of one example per turn; the same loss at about a "
                         "quarter of the compute (one example per micro-batch)")
    ap.add_argument("--balance-wordings", action="store_true",
                    help="cover distinct training wording templates before drawing another instance of one")
    sampling = ap.add_mutually_exclusive_group()
    sampling.add_argument("--unique-trajectories", action="store_true",
                          help="use every accepted trajectory once, without family caps or repetition")
    sampling.add_argument("--per-family", type=int, default=None,
                    help="trajectories drawn per family; the default is the largest "
                         "family's count, so every family is represented equally")
    ap.add_argument("--refusal-floor", type=int, default=0,
                    help="minimum trajectories from each refusal family, for when "
                         "--per-family is deliberately capped low")
    ap.add_argument("--prefer-corrections", action="store_true",
                    help="within each family, select certified correction traces "
                         "before demonstrations when --per-family is capped")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gym-url", default=os.environ.get("GYM_URL"))
    ap.add_argument("--need-vram-mib", type=int, default=2500)
    ap.add_argument("--inspect", action="store_true",
                    help="print what every example trains on, and stop")
    ap.add_argument(
        "--manifest",
        default=None,
        help="result manifest path; defaults to <out>/train.json",
    )
    args = ap.parse_args()
    args.lora_targets = tuple(x.strip() for x in args.lora_targets.split(",") if x.strip())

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

    adapter_source = str(Path(args.resume_training) / "adapter") if args.resume_training else args.resume_adapter
    from quantization import load_runtime
    tok = AutoTokenizer.from_pretrained(adapter_source if load_runtime(adapter_source) else args.model)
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
        corpus.assert_deployment_commands(tools)
    except CorpusError as exc:
        raise SystemExit(str(exc)) from exc
    hashes = {t.tool_schema_hash for t in corpus.rows}

    examples = load_corpus_examples(
        tok, tools, corpus, per_family=args.per_family,
        floor_families=REFUSAL_FAMILIES, refusal_floor=args.refusal_floor,
        prefer_corrections=args.prefer_corrections,
        sampling_seed=args.seed,
        balance_wordings=args.balance_wordings,
        one_pass=args.one_pass_per_trajectory,
        unique=args.unique_trajectories,
    )
    if args.extra_corpus:
        from types import SimpleNamespace
        extra_path = Path(args.extra_corpus)
        extra_rows = [
            json.loads(line) for line in extra_path.read_text().splitlines()
            if line.strip()
        ]
        extra_examples = []
        for idx, row in enumerate(extra_rows):
            traj = SimpleNamespace(
                task_id=row.get("task_id", f"extra.{idx}"),
                seed=int(row.get("seed", idx)),
                source=row.get("source", "extra"),
                messages=row["messages"],
            )
            if args.one_pass_per_trajectory:
                extra_examples.append(build_trajectory_example(tok, tools, traj))
            else:
                extra_examples.extend(build_examples(tok, tools, traj))
        print(f"[sft] extra corpus {extra_path}: {len(extra_rows)} trajectories -> {len(extra_examples)} examples")
        examples.extend(extra_examples)
    if args.one_pass_per_trajectory:
        if args.tool_calls_only:
            raise SystemExit("--tool-calls-only is a per-turn repair pass; drop --one-pass-per-trajectory")
        if args.max_batch_tokens > 0:
            print("[sft] one pass per trajectory: one example per micro-batch; ignoring --max-batch-tokens")
            args.max_batch_tokens = 0
    if args.tool_calls_only:
        examples = [example for example in examples if example.is_tool_call]
        if not examples:
            raise SystemExit("--tool-calls-only selected no examples")
        print(f"[sft] bounded repair pass: {len(examples)} tool-call completions")

    if args.inspect:
        for e in examples:
            print(f"--- {e.task_id}/{e.seed} turn {e.turn} "
                  f"({len(e.input_ids)} tokens, {e.n_label_tokens} trained)")
            print(decode_labels(tok, e))
        return 0

    result = train(args, examples, tok)
    if args.verify_reload and not args.memory_check_only:
        from quantization import verify_reload
        result["reload_verification"] = verify_reload(args.model, Path(args.out))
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
    manifest = Path(args.manifest) if args.manifest else Path(args.out) / "train.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
