# 01 — Architecture

## Three processes

```
  ┌─────────────────────────────────────────────────────┐
  │ trainer/train.py            (Python, GPU)           │
  │   Qwen3-0.6B + LoRA, TRL GRPOTrainer                │
  │   generates G=8 scripts per task, scores, updates   │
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
`02-env-server.md` and the command language in `03-action-dsl.md`.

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
6. **Execute** the model's script, one command at a time, recording per-command
   results.
7. **Score** by reading post-state from Anvil and the daemon and comparing to
   the task's expectation.
8. **Release** the slot.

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

- **Sees:** a system prompt describing the command language, then a task
  instruction, then a compact pre-rendered snapshot of the relevant subtree.
  Total prompt budget: **768 tokens**, hard.
- **Does:** emits a command script. Budget: **256 tokens**, hard.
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
