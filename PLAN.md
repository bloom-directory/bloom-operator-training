# Implementation plan

> Historical baseline and gate record. The current training path is in
> `docs/12-minimal-verified-imitation-plan.md`; current dependency pins and
> protocol coverage are in `README.md`. Models use `bloom vfs` from a neutral
> scratch directory. NFS/FUSE remains an internal CLI-shim dependency.
> Earlier single-turn/GRPO and model-facing mount instructions below are
> historical, not requirements for new work.

Read this file top to bottom before writing any code. Then read the `docs/`
file for the phase you are implementing. Do not skip ahead: every phase has an
acceptance gate, and a later phase is meaningless if an earlier gate fails.

## Ground truth this plan is built on

These were verified in the Bloom repository at `/home/user/code/bloom/bloom`
on the `main` branch. If any of them has changed, stop and re-verify before
proceeding, because the plan depends on them.

| Fact | Location |
|---|---|
| `Daemon::from_home_with_permit_and_broker(home, permit, broker, catalog)` is public | `crates/bloom-daemon/src/lib.rs:2780` |
| VFS operations are `lookup`, `read`, `read_at_block`, `write`, `prepare_write_open`, `list` | `crates/bloom-vfs/src/handler.rs:218-260` |
| `Vfs::write_then_lookup` exists for write-and-observe | `crates/bloom-vfs/src/router.rs:265` |
| `spawn_anvil()`, `pick_free_port()`, `cast_send()`, `exact_signing_broker()`, `exact_signing_catalog()` are public helpers | `crates/bloom-it/src/lib.rs:199-352` |
| The complete stage/confirm/broadcast flow through the VFS | `crates/bloom-it/tests/anvil_e2e.rs:52-280` |
| `Config::local_default()` + `ChainSpec::anvil_default()` build a working local config | `crates/bloom-it/tests/anvil_e2e.rs:36-49` |
| Top-level VFS subtrees: `wallets`, `chains`, `outbox`, `petals`, `tools`, `requests`, `status`, `docs`, `simulate`, `watch`, `ens`, `prices`, `addressbook`, `petal-key-requests`, `petal-signing-requests` | `crates/bloom-daemon/src/lib.rs:3299-3391` |
| `axum` 0.8 is already a workspace dependency | `Cargo.toml:88` |
| The broker fixture's policy hardcodes one allowed destination on `anvil` | `crates/bloom-it/src/lib.rs:52-56` |

## Hardware budget

The target machine is fixed and small. Every design decision below follows from
it. Do not assume a bigger GPU.

- **GPU: NVIDIA RTX 2060 Max-Q, 6144 MiB, compute capability 7.5 (Turing).**
  - Turing has **no bf16**. Use fp16. Anything in the plan that says `bf16` is
    a bug; report it.
  - Turing does **not** support FlashAttention-2 (needs sm_80+). Use
    `attn_implementation="sdpa"`.
  - 6 GB cannot hold a training process and a vLLM server at once. **Do not use
    vLLM.** Generate rollouts with HuggingFace `generate`.
- **CPU: AMD Ryzen 9 3900X, 12 cores / 24 threads. RAM: 46 GiB**
  (measured 2026-08-31; this line said "16 cores, 22 GB" and was stale, which
  is why the gym's worker defaults were set two at a time). The environment side
  is CPU-bound and the trainer is GPU-bound, so environments run in parallel on
  CPU for free — and there is far more room for that than the old number
  allowed. The GPU line below is unchanged and is still the binding constraint.
- **Disk:** NVMe. Episode home directories are temporary; clean them up.

The binding constraint is **KV cache**, not weights. Qwen3-0.6B costs roughly
112 KB of KV cache per token. At 1024 tokens x 8 sequences that is about
0.9 GB, which fits. At 2048 x 16 it is 3.6 GB, which does not. **The 1024-token
total budget is a hard limit and shapes the observation format.** See
`docs/05-reward.md` and `docs/06-training.md`.

## Model choice

- **Primary: `Qwen/Qwen3-0.6B`**, thinking mode **disabled**
  (`enable_thinking=False` in the chat template). Thinking traces blow the
  token budget and provide nothing at this scale.
- **Fallback: `Qwen/Qwen2.5-0.5B-Instruct`** if Qwen3's template causes
  trouble. It has no thinking mode to disable.
- Train with **LoRA**, not full fine-tuning. Full fp32 fine-tuning of 0.6B needs
  roughly 14 GB of optimizer state alone. LoRA keeps optimizer state to a few
  megabytes and lets the reference model be the same weights with the adapter
  switched off, which avoids a second copy of the model on the GPU.

## The single most important design decision

**Phase 1 trains a single-turn policy, not a multi-turn agent.**

The model receives a task and a compact snapshot of the relevant tree, and emits
**one complete script** of VFS commands. The environment executes the script in
order and scores the final machine state. There is no interleaved tool output.

This matters because:

1. Multi-turn rollouts require masking tool output out of the loss. That is the
   single most common source of silent, hard-to-debug RL bugs, and it is not
   something to take on in the first working version.
2. A single sequence fits the 1024-token budget. An interleaved transcript does
   not.
3. TRL's `GRPOTrainer` supports single-turn natively with no custom rollout
   loop, so there is far less framework surface to get wrong.
4. A 0.6B model has to learn the Bloom *vocabulary* before it can benefit from
   feedback. One-shot scripting teaches exactly that.

The obvious objection is that some paths cannot be known in advance: after
staging a transaction you do not know the pending entry id. This is solved by
**late-binding placeholders** in the command language (`{pending}` resolves to
the unique pending entry at execution time). See `docs/03-action-dsl.md`.

Multi-turn comes in Phase 5, on better hardware, reusing the same environment
server unchanged.

## Phases and acceptance gates

Each gate is a concrete command that must pass. Do not start phase N+1 until
phase N's gate passes.

### Phase 0 — Scaffold
Create the workspace crate and Python project. No logic.
**Gate:** `cargo build -p bloom-gym` succeeds and `bloom-gym --version` prints.

### Phase 1 — Environment server
Rust axum service wrapping a real `Daemon` + Anvil. Full VFS command surface.
Spec: `docs/02-env-server.md`, `docs/03-action-dsl.md`.
**Gate:** `scripts/smoke-env.sh` drives one episode end to end through HTTP and
completes a transfer, mirroring `anvil_e2e.rs`. Median episode wall time under
1.5 s over 20 consecutive episodes.

### Phase 2 — Task suite and reward
Parametric task generator plus the graded rubric.
Spec: `docs/04-task-suite.md`, `docs/05-reward.md`.
**Gate:** `scripts/smoke-reward.sh` shows, for every task family, that a
scripted correct solution scores 1.0 and each listed adversarial script scores
strictly less. Reward must be computed from chain and daemon state, never from
model-authored text.

### Phase 3 — Trainer plumbing
TRL GRPO wired to the environment, no training run.
Spec: `docs/06-training.md`.
**Gate:** `scripts/smoke-train.sh` completes 5 optimizer steps on 20 tasks
without OOM, and `nvidia-smi` peak stays under 5000 MiB.

### Phase 4 — First real run
Level 0 and Level 1 tasks only.
**Gate:** mean reward on a held-out set of 200 Level 0-1 tasks improves by at
least 0.15 absolute over the untrained baseline, measured with a fixed seed.
If this gate fails, **do not add tasks or scale the model.** Debug the reward.
Almost every RL failure at this scale is a reward bug, not a capacity problem.

### Phase 5 — Curriculum and multi-turn
Add Levels 2-5, then convert to multi-turn with loss masking. **Done, and not
the way this line expected.**

Multi-turn was deferred here on the assumption that it needs better hardware.
It does not. `POST /episode/{id}/step` makes the environment stepped, the model
gets OpenCode's own `bash` tool against mounted episodes (`docs/13`), and
training is prompt-masked SFT on verified teacher
turns rather than GRPO — which asks the model for logits only over the
completion and peaks at **1,794 MiB**, well inside the 6 GB card. What actually
blocked multi-turn was the *training method*, not the VRAM: GRPO needs reward
variance within a group, and a deterministic protocol operation has one right
answer.

Spec: `docs/12-minimal-verified-imitation-plan.md`, which supersedes the
training strategy in `docs/11-universal-vfs-agent-plan.md` and keeps every
real-daemon, state-verification, safety and reproducibility requirement in this
file. On-policy RL is an optional measured experiment after SFT; see
`docs/15-required-rl-refinement.md`. No SFT plateau or DPO gate is required.

### Phase 6 — The finish line
`docs/09-definition-of-done.md` defines when the project is *done*: the four
gates the trained model must pass in one run, what "runs Bloom perfectly" means
in numbers, and the route from where we are to there. Read it before deciding
what to work on next.

## Reading order for `docs/`

1. `01-architecture.md` — how the pieces fit, and why
2. `02-env-server.md` — the Rust service, endpoint by endpoint
3. `03-action-dsl.md` — the command language the model emits
4. `04-task-suite.md` — task families and the generator
5. `05-reward.md` — the rubric and anti-hacking rules
6. `06-training.md` — exact GRPO configuration for 6 GB
7. `07-runbook.md` — setup and day-to-day commands
8. `08-risks.md` — failure modes, safety rules, and what to do when stuck
9. `09-definition-of-done.md` — the finish line and its four gates
10. `10-sprint-reward.md` — the sprint that removed the do-nothing attractor
11. `11-universal-vfs-agent-plan.md` — the wider ambition; its training strategy
    is superseded by 12
12. `12-minimal-verified-imitation-plan.md` — **the current plan**: the stepped
    environment, the binary certificate, the collector and prompt-masked SFT
