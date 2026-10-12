# 07 — Runbook

## Prerequisites

Install Foundry (`anvil`, `cast`) using the official installer from
`https://getfoundry.sh`, then run `foundryup`. `bloom-it` looks for the binaries
in `~/.foundry/bin` first, then on `$PATH`.

```bash
anvil --version && cast --version

# Rust toolchain matching the Bloom workspace
cd /home/user/code/bloom/bloom && cat rust-toolchain.toml 2>/dev/null

# GPU sanity
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv
# PLAN.md was written for: RTX 2060 Max-Q, 6144 MiB, 7.5 (Turing: fp16, no FA2)
# The machine in use on 2026-08-30 is an RTX 3070, 8192 MiB, 8.6 (Ampere), with
# 46 GB RAM and 24 cores rather than 22 GB and 16. Everything still runs inside
# the smaller budget, and the gates are still written against it — but if you
# are deciding whether bf16 or FlashAttention-2 is available, check the card in
# front of you rather than the plan.

# Who else is on the GPU. An 8 GB card does not fit this trainer alongside
# another model server; check before starting a run rather than OOMing into one.
nvidia-smi --query-compute-apps=pid,used_memory --format=csv
```

## Python environment

See `docs/06-training.md` for the exact pins — and note the versions there were
corrected on 2026-08-30, because the previous set could not be installed. The
scripts all prefer `.venv/bin/python` when it exists and fall back to `python3`,
so no activation step is needed.

For the 3B operator on an 8 GiB Ampere card, use `trainer/sft.py --load-in-4bit`.
The unquantized base exhausted the RTX 3070 during the first long-context
forward pass. This option uses NF4 with double quantization and bf16 compute;
only the LoRA adapters train. Install `bitsandbytes==0.45.5` in the training
environment (tested dependency set: torch 2.4.1+cu121, transformers 4.56.1,
peft 0.20.0). This follows the [PEFT quantized training workflow](https://huggingface.co/docs/peft/developer_guides/quantization).

Run the same SFT command with `--memory-check-only` and a separate `--out`
first. It exercises the largest padded-context and completion batches from
the requested training schedule, preserving batching and gradient accumulation,
including backward passes and optimizer state. It saves no adapter and does
not truncate examples. GPU fit is established by that run, not by the flag alone. Saved
adapters carry `base-quantization.json`; evaluation and serving read it to
load the same frozen-base format. CPU fallback for an NF4 adapter is refused.

## Build

```bash
cd /home/user/code/bloom/bloom-grpo-gym
cargo build --release -p bloom-gym
```

## Day-to-day: verified imitation

This is the live path (`docs/12-minimal-verified-imitation-plan.md`). The whole
loop, one command, which starts and owns its own env server:

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python trainer/cycle.py --out runs/imitation --rounds 2 \
    --teacher openai --teacher-url http://127.0.0.1:8000/v1
```

Or one stage at a time, which is what you want while something is wrong:

```bash
# 1. verified demonstrations, five per family, empty prefix
.venv/bin/python trainer/collect.py demonstrate --out runs/imitation/corpus.jsonl \
    --per-family 5 --teacher openai --teacher-url http://127.0.0.1:8000/v1

# 2. prompt-masked SFT on the teacher turns only
.venv/bin/python trainer/sft.py --corpus runs/imitation/corpus.jsonl \
    --out runs/imitation/r0

# 3. see exactly what it will train on, without a GPU
.venv/bin/python trainer/sft.py --corpus runs/imitation/corpus.jsonl --inspect | head -40

# 4. what does the student actually get wrong, and can the teacher fix it?
.venv/bin/python trainer/collect.py correct --out runs/imitation/corpus.jsonl \
    --adapter runs/imitation/r0/adapter --round 1 \
    --teacher openai --teacher-url http://127.0.0.1:8000/v1

# 5. measure, both wordings, through the multi-turn loop
.venv/bin/python trainer/evaluate.py --adapter runs/imitation/r1/adapter \
    --mode agent --wording both --levels all --even --n 20 --split validation
```

**The teacher.** `--teacher openai` points at any OpenAI-compatible endpoint
serving `Qwen/Qwen3-Coder-30B-A3B-Instruct` — self-hosted, or a provider whose
terms permit training on its outputs. Pin the model and tokenizer revisions with
`--teacher-revision`; it is recorded on every trajectory.

`--teacher reference` replays the gym's own reference scripts through the same
loop instead. It needs no 30B model and makes the whole pipeline runnable and
testable offline, but it is a bootstrap, not a teacher: it only covers the
nineteen families that already ship a reference script, it cannot discover an
operation from documentation, and a Petal added later will have none. Do not use
it to claim the model learned Bloom from a teacher.

**Verify the corpus before trusting it.** `collect.py verify` replays every
accepted trajectory against a fresh episode and checks it still reaches the
verdict it was stored with. A line in the corpus asserts two things — that this
sequence of calls was made, and that the gym certified the resulting state — and
nothing else ever re-checks them; `sft.py` reads the corpus and trains. Changing
a task fixture or the verifier legitimately invalidates old trajectories, and
this is how you find out before training on them.

**The corpus is append-only and aggregate.** Every round retrains a fresh
adapter from the base model on everything collected so far. `corpus.jsonl` holds
the accepted trajectories; `corpus.rejected.jsonl` holds summaries of what did
not qualify, which is the only way to notice a family the teacher cannot solve
rather than merely one it was unlucky on.

## Day-to-day: GRPO (dormant)

GRPO is kept, not deleted. It made no measurable improvement
(`docs/10-sprint-reward.md`) and `docs/12-minimal-verified-imitation-plan.md`
lists the conditions under which it becomes justified again — none of which is
deterministic tool use.

One terminal, for a long run. The trainer starts its own env server and
recycles it whenever RSS crosses the threshold, which is what keeps a 300-step
run alive against the leak in `docs/08-risks.md`:
```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python trainer/train.py --levels 0,1 --steps 500 --out runs/l01
```

Two terminals, when you want to watch the environment or reuse one server
across several short runs. Setting `GYM_URL` means you own its lifetime and
nothing recycles it — fine for a smoke test, not for 300 steps:
```bash
./target/release/bloom-gym serve --port 8420 --workers 8 --log-dir runs/envlog
GYM_URL=http://127.0.0.1:8420 .venv/bin/python trainer/train.py --steps 20
```

Terminal 3 — watch:
```bash
watch -n2 nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv
tail -f runs/envlog/episodes.jsonl | jq -c '{task_id, reward, milestones}'
```

## Gates

```bash
# the environment
scripts/smoke-env.sh       # Phase 1: single-turn episodes drive a real daemon
scripts/smoke-step.sh      # the stepped environment: state, budget, replay, leases
scripts/smoke-reward.sh    # Phase 2: the reward is not gameable
scripts/soak-env.sh        # env server stays bounded over a long run
cargo test --release -p bloom-gym    # includes tests/verdict.rs, the certificate

# the trainer
.venv/bin/python -m unittest discover trainer   # label masking, replay, cuts
.venv/bin/python trainer/collect.py verify --out runs/imitation/corpus.jsonl
scripts/smoke-train.sh     # Phase 3

# the model
scripts/baseline.sh        # record the untrained baseline
scripts/correction-gate.sh # DoD 9: a correction round measurably helps
scripts/test-gate-final.sh # the final gate's judgement, on synthetic sweeps
scripts/gate-final.sh runs/imitation/r2/adapter   # the full sweep and verdict

# the harness smoke test (internal evidence only after docs/13), two terminals.
# The server takes the base weights from the adapter's own adapter_config.json
# and refuses a --model that disagrees; --expect-base makes the harness check
# too, because a LoRA on the wrong base loads cleanly and measures nothing.
.venv/bin/python scripts/serve-openai.py --adapter runs/imitation/r2/adapter
.venv/bin/python trainer/blackbox.py --model-url http://127.0.0.1:8430/v1 \
    --expect-base Qwen/Qwen3-0.6B

# the real OpenCode compatibility gate (docs/13, step 6): pinned OpenCode drives
# mounted gym episodes itself. Requires a mount-capable host: mount.nfs4 with
# root or passwordless sudo, or else FUSE (/dev/fuse plus fusermount3) — on a
# host with neither it fails with the reason rather than substituting anything.
scripts/gate-opencode.sh runs/imitation/r2/adapter

# the whole-Petal holdout gate (docs/13, step 7). Refuses to pass without a
# real held-out Petal fixture under petals/holdout/.
scripts/gate-petal-holdout.sh

# the pinned OpenCode contract, for offline inspection:
target/release/bloom-gym opencode-contract | jq
```

`gate-final.sh` defaults to `MODE=agent` (the mounted multi-turn lane) and
`WORDING=both`, which is what scores Gate C1. `MODE=script` reproduces the
single-turn numbers already recorded in `docs/09-definition-of-done.md`. The
agent sweep is sequential — one episode at a time, several generations per
episode — so budget a night for 46 families x 20 seeds x 2 wordings, and it
needs a mount-capable host: the gym's `MODE=agent` path drives
`POST /episode/{id}/shell`, which refuses on a host that can mount neither by
NFS nor by FUSE. `curl $GYM_URL/healthz | jq .workers_mounted,.mount_error`
answers that in one line, before the first episode.

## Deploying the agent on a real Machine

`scripts/install-agent.py` writes the OpenCode agent. The model reaches Bloom
only through `bloom vfs`, so it needs no mount, no particular working directory
and nothing machine-specific in its prompt. What it does need is a shell whose
`bloom` reaches a running Machine.

Do not leave that shell on the default `~/.bloom`. Usually nothing is listening
there, and a client that finds no Machine either fails outright or — on a binary
old enough to still serve `bloom vfs` in process — takes an exclusive lock on
the whole home for the life of the command, so a second concurrent writer fails
with `Bloom home is already open for writing`. Stand up a triad this gym owns
and source its env:

```sh
scripts/triad-up.sh                  # isolated home and ports, prints the path
source /tmp/gym-triad/logs/triad.env # in the shell that will launch OpenCode
.venv/bin/python scripts/install-agent.py
```

A client resolves its Machine as `--connect unix:<path>`, then
`BLOOM_IPC_SOCKET`, then `<BLOOM_HOME, else ~/.bloom>/run/bloom.sock`.
`triad.env` sets `BLOOM_HOME` and `BLOOM_RPC_ENDPOINT` together, which is why it
has to be sourced in the same shell that launches OpenCode rather than merely
somewhere. `bloom/DEVELOPMENT.md`, "Sharing a host with other candidates", has
the host-level rules; the one that bites is that ceremony port `18734` is fixed
in Bloom's own launcher, which is why `triad-up.sh` needs the pr196 and
`codex/eval-isolation` halves to sit beside another agent's triad.

## Debugging, in order

When training does not work, follow this order. It is ranked by how often each
is the actual cause.

**1. Read the episode log before touching a hyperparameter.**
```bash
jq -s 'sort_by(-.reward) | .[0:20] | .[] | {reward, script}' runs/envlog/episodes.jsonl
```
Look at the highest-reward scripts. If any of them obviously should not have
scored well, you have a reward bug. Fix that and nothing else.

**2. Check reward standard deviation per group.** If it is near zero, GRPO has
no gradient by construction. Add easier tasks or turn on zero-variance
filtering. This is not a learning-rate problem and no optimizer setting will
rescue it.

**3. Check the completion length distribution.** Collapse to a short constant
means a degenerate script is scoring well. Back to step 1.

**4. Check that the model can express the answer at all.** Run the base model
on 20 Level 0 tasks with temperature 0 and read the raw output. If it cannot
emit a syntactically valid one-line script, the problem is the system prompt or
the chat template, not RL. Fix the prompt.

**5. Only now consider hyperparameters.**

## Common failures

| Symptom | Cause | Fix |
|---|---|---|
| CUDA OOM at step 1 | KV cache | lower `num_generations` to 4, then `max_completion_length` to 192 |
| CUDA OOM after ~50 steps | fragmentation | `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` |
| Loss is NaN | fp16 | see `06-training.md` fp16 stability |
| `bf16 is not supported` | wrong dtype for Turing | `fp16=True, bf16=False` |
| FlashAttention import error | sm_75 | `attn_implementation="sdpa"` |
| Reward always exactly 0.0 | env unreachable or exec 500s | `curl localhost:8420/healthz`, read the env log |
| `ipc ... via unix:<path>` | no Machine on that endpoint | source the triad's `triad.env` in the shell that launches OpenCode |
| `Bloom home is already open for writing` | two writers on one Bloom home | run one Machine per home and let clients connect to its socket |
| Reward always exactly 1.0 | task too easy or rubric inverted | run `scripts/smoke-reward.sh` |
| Episodes leak, pool exhausts | trainer not calling DELETE | the 120 s renewable lease should cover it; check the reaper is running |
| `/exec` refuses with "already taken N step(s)" | mixing `/exec` and `/step` on one episode | pick one; `/exec` replaces the result list and would erase the turns |
| `ReplayMismatch` during a correction round | the recorded prefix no longer reproduces | expected if the task or verifier changed; the correction is discarded, which is the safe behaviour |
| `PrefixInvariantError` during SFT | the tokenizer renders a prefix differently in context | do not mask around it — the labels would be shifted; fix the rendering |
| SFT drops nothing but raises the token budget | multi-turn contexts exceed 1024 | expected; `--max-len-cap` bounds it |
| `proc-macro-error2 will be rejected by a future version of Rust` | a transitive dependency of `clap`'s derive macro | expected and not ours to fix; it is a future-incompat note, not a warning, so `clippy -D warnings` stays clean |
| `anvil` processes pile up after a sweep | an env server was killed without unwinding | fixed in `bloom-gym serve` (graceful SIGTERM); if you see it again, `pkill -f "anvil --chain-id 31337"` and check `scripts/smoke-step.sh`'s last assertion |
| Anvil ports collide | `pick_free_port` race | retry the bind up to 5 times |
| Env slow (>3 s/episode) | respawning anvil rather than resetting | use `anvil_reset`, not a new process |

## Housekeeping

- Episode home directories go under `$TMPDIR`; make sure they are deleted. A
  leaked temp dir per episode fills an NVMe faster than expected.
- `runs/envlog/episodes.jsonl` grows quickly. Rotate per run.
- Keep every LoRA checkpoint that passes a gate. They are a few megabytes each,
  and being able to bisect a regression is worth far more than the disk.
