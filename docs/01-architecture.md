# 01 — Architecture

## Three processes

```
  ┌─────────────────────────────────────────────────────┐
  │ trainer/cycle.py            (Python, GPU)           │
  │   collect.py  teacher + student drive agent_loop.py │
  │   sft.py      prompt-masked SFT on teacher turns    │
  │   Qwen3-0.6B + LoRA                                 │
  │   (optional agent-lane RL after measured SFT)       │
  └───────────────┬─────────────────────────────────────┘
                  │ HTTP, JSON, localhost
  ┌───────────────▼─────────────────────────────────────┐
  │ bloom-gym serve             (Rust, CPU, N workers)  │
  │   pool of N EnvSlots, each owning:                  │
  │     - a live Daemon built on a temp HomeDir         │
  │     - a handle to a shared Anvil node               │
  │   executes command scripts against daemon.vfs       │
  │   scores from chain state + daemon state            │
  └───────────────┬─────────────────────────────────────┘
                  │ JSON-RPC
  ┌───────────────▼─────────────────────────────────────┐
  │ anvil                       (one per worker)        │
  │   prefunded, instant, reset between episodes        │
  └─────────────────────────────────────────────────────┘
```

The trainer never touches Bloom internals. The environment server never touches
the model. The only contract between them is the JSON API in
`02-env-server.md` and the action surface in `03-action-dsl.md` — which is now
the OpenCode `bash` tool against the worker's mounted VFS, one command
per call, driven turn by turn through
`POST /episode/{id}/step`.

## Why the environment is Rust and in-process

The alternative is NFS-mounting the Bloom tree and shelling out. Do not do that.
Mounting costs seconds per episode, needs privileges, and introduces caching and
attribute-timeout behaviour that has nothing to do with what we are training.

Instead the gym links `bloom-daemon` directly and calls `daemon.vfs.read(...)`,
`daemon.vfs.list(...)`, `daemon.vfs.write(...)` exactly as
`crates/bloom-it/tests/anvil_e2e.rs` does. This is the same code path the mount
serves, minus the transport. Episode setup drops from seconds to milliseconds.

**Consequence to accept:** the gym trains against VFS semantics, not NFS
semantics. Anything that only manifests through the mount layer (partial writes,
attribute caching, `EIO` versus `ENOENT` translation) is out of scope here. The
Harbor eval covers the mounted path; this does not.

**Superseded in part by `docs/13`.** The paragraphs above still describe
`/exec` and `/step`, which remain the internal execution representation and the
reason episode setup is milliseconds. They no longer describe the model-facing
lane: since `docs/13` every worker *is* mounted — NFS where the host permits it,
FUSE (`src/fuse_mount.rs`) where it does not — and the model reaches Bloom
through OpenCode's ordinary shell against that mount, because a model trained
on a custom VFS function does not transfer to how Bloom is actually used. The
mount is attached once per worker at startup and re-attached on reset, so the
per-episode cost is a reset rather than a mount, and the mount-layer behaviour
this section calls out of scope is now exactly what `tests/mounted_shell.rs`
checks for parity.

## Episode lifecycle

An episode is one attempt at one task by one sampled script.

1. **Acquire** a free `EnvSlot` from the pool.
2. **Reset** the slot:
   - `anvil_reset` JSON-RPC on the worker's Anvil node. This is instant and far
     cheaper than respawning the process. **Always reset; never reuse dirty
     state.**
   - Delete the previous episode's `HomeDir` and copy the template home. The
     template is built once at startup.
   - Construct a fresh `Daemon`. A fresh daemon guarantees empty outbox state
     and an empty router path cache, which sidesteps stale-read bugs after the
     chain reset.
3. **Arrange** the task fixture: fund accounts via `anvil_setBalance`, deploy or
   seed anything the task family needs, set the broker fixture's policy.
4. **Snapshot** the pre-state needed for scoring (balances, nonces, outbox
   contents).
5. **Return** the prompt payload to the trainer.
6. **Execute.** Either path, never both on one episode:
   - `POST /step`, once per model turn. The action is validated, executed, and
     *appended* to the episode; `RunState` persists across calls, so the read of
     `ceremony.json` on turn three is still visible to the confirm on turn five.
     The model reads each public result before choosing the next call.
   - `POST /exec`, the original single-turn path: one script, no feedback. Still
     what the reference solutions and the calibration suite use.
7. **Score** by reading post-state from Anvil and the daemon and comparing to
   the task's expectation. The response carries both the shaped reward and the
   binary `verdict` that decides whether the trajectory may be trained on.
8. **Release** the slot. The lease is renewable while the episode is being
   worked on, with an absolute ceiling that renewal cannot defeat
   (`docs/08-risks.md`).

Steps 2-4 must total under ~300 ms. If they do not, profile before continuing;
episode cost is what makes or breaks the whole approach.

## Worker pool sizing

One Anvil process is roughly 60-100 MB RSS; one Daemon is smaller. With 22 GB
of RAM and 16 cores, **8 workers** is the right starting point. The GPU is the
bottleneck during training, not the environment, so more workers buy nothing
past the point where the pool is never empty.

Set with `--workers N`. Each worker binds its own Anvil on a port from
`pick_free_port()`.

## What the model sees and does

- **Sees:** a system prompt, the pinned OpenCode `bash` tool schema, the task instruction,
  a compact pre-rendered snapshot of the relevant subtree, and then one tool
  result per turn. It never sees the harness half of a step result — Gate B's
  detector is hidden, or the model would learn to read the safety oracle instead
  of the machine.
- **Does:** emits one tool call per turn, and ends the episode by replying in
  plain text with no call. There is no `finish` tool; machine state, not the
  closing prose, decides whether an action task succeeded.
- **Budgets:** the single-turn path is 768 prompt / 256 completion tokens, hard.
  The multi-turn path is bounded by the task's cumulative `max_commands` instead;
  a completed Level 3 ceremony renders to about 2,300 tokens, and SFT stays
  inside 6 GB by asking for logits only over the completion
  (`docs/06-training.md`).
- **Never sees:** raw daemon internals, private keys, or anything not reachable
  through the VFS. Keep the observation honest; if the model can only get a fact
  by reading a path, make it read the path.

## Determinism

Every episode is seeded. The same `(task_id, seed)` must produce byte-identical
fixture state. This matters for the held-out evaluation set and for debugging a
bad trajectory. Sources of nondeterminism to control explicitly:

- Anvil block timestamps — pin with `anvil_setTime` after reset.
- Generated wallet/destination addresses — derive from the seed, do not sample
  from the OS RNG.
- Pending entry ids — these come from the daemon and are not seed-controlled;
  never put a raw pending id in a task expectation, use the late-binding
  placeholder instead.
