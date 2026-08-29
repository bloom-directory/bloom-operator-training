# bloom-grpo-gym

A reinforcement-learning gym for training small language models to operate a
Bloom machine through its VFS.

`PLAN.md` is the master plan and the phase gates. `docs/` holds the detailed
specifications. Phases 0-4 are implemented; Phase 5 (curriculum extension and
multi-turn) is deferred as the plan describes.

## What this is

Bloom exposes every capability as a filesystem: `wallets/`, `chains/`,
`outbox/`, `petals/`, `tools/`, `prices/`, and so on. Operating Bloom means
reading and writing paths in that tree. That is a text-in / text-out task, which
makes it directly trainable with reinforcement learning.

This gym runs a **real Bloom daemon** against a **local Anvil chain**, lets a
model drive it through the full VFS command surface, and scores the resulting
machine state. No public testnet, no faucet, no real funds, no network
dependency. Anvil is prefunded and resettable in milliseconds, so an episode
costs about a second instead of fifteen minutes.

## What this is not

- It is **not** the Harbor eval under `bloom/evals/harbor/`. That measures
  frontier models against the real, live system. This trains a small model
  against a simulator. They share no code, and the Harbor tasks are reserved as
  a held-out test set that must never enter the training distribution.
- It is **not** a mainnet or testnet harness. Nothing here may ever be pointed
  at a live chain. See `docs/08-risks.md`.

## Layout

```
bloom-grpo-gym/
  PLAN.md                  master plan, phases, acceptance gates
  docs/                    detailed specifications (read before coding)
  crates/bloom-gym/        Rust environment server (axum over a real Daemon)
    src/dsl.rs             the command language the model emits
    src/broker.rs          Broker fixture with a per-task policy
    src/env.rs             worker slot: Anvil + Daemon, reset per episode
    src/tasks.rs           task registry and the seeded generator
    src/obs.rs             compact tree rendering for the prompt
    src/exec.rs            script execution against a live daemon
    src/score.rs           the reward function
    src/solutions.rs       reference, partial and reward-hack scripts
    src/episode.rs         episode lifecycle and the worker pool
    src/server.rs          the HTTP API
  trainer/                 Python GRPO trainer (TRL + PEFT)
    train.py               GRPO training loop
    evaluate.py            baseline and post-training evaluation
    gym.py                 HTTP client, split rule, curriculum sampling
    prompts/system.txt     the system prompt (kept in sync by a parser test)
  tasks/                   task suite definitions (TOML), 17 families, levels 0-4
  scripts/                 the phase gates and run helpers
```

## Building

The gym consumes Bloom as **git dependencies pinned to a single commit**, so a
fresh clone builds anywhere:

```toml
bloom-daemon = { git = "https://github.com/bloom-directory/bloom.git",
                 rev = "dac7524a",
                 features = ["unsigned-audit-test-seam"] }
```

Two things follow from that.

- **The pin goes stale.** To track Bloom, bump `rev` in
  `crates/bloom-gym/Cargo.toml` for all five crates at once, then re-run the
  gates below. The environment is the contract; if a Bloom change moves the VFS
  under the gym, `bloom-gym selftest` says so immediately.
- **`unsigned-audit-test-seam` is a nonproduction seam.** `bloom-daemon`'s own
  Cargo.toml says release packaging must not enable it. It is correct for a
  test harness and this crate is `publish = false`, but it means **bloom-gym
  must never be packaged into a release build of Bloom.**

You need read access to `bloom-directory/bloom` (and `bloom-directory/bloom-broker`)
for cargo to resolve the dependencies.

## Gates

```bash
cargo build --release -p bloom-gym    # Phase 0
cargo test  --release -p bloom-gym    # unit tests, including prompt/parser drift
scripts/smoke-env.sh                  # Phase 1
scripts/smoke-reward.sh               # Phase 2
scripts/smoke-train.sh                # Phase 3  (needs a running server)
scripts/baseline.sh                   # record the untrained baseline
scripts/eval.sh runs/l01/adapter      # evaluate a trained adapter
scripts/gate-phase4.sh                # Phase 4
```

`bloom-gym selftest` runs the reference script for every family and asserts it
scores exactly 1.0. `bloom-gym calibrate` is the full Phase 2 gate.

## Deviations from the plan, and why

- **The gym is its own cargo workspace**, not a member of the Bloom workspace.
  `docs/08-risks.md` rule 3 forbids writing inside `bloom/`, and adding a
  workspace member means editing `bloom/Cargo.toml`. It consumes Bloom as
  pinned git dependencies (see "Building" above), so a fresh clone builds
  without needing a particular directory layout.
- **`anvil_reset` takes empty params**, not `{"forking": null}`; anvil 1.5.1
  rejects the latter with "Forking not enabled".
- **Every chain is repointed at the local Anvil node.**
  `Config::local_default()` ships mainnet RPC URLs for a dozen chains, which
  violates `docs/08-risks.md` rule 1. `gym_config` overrides them all and
  asserts the result, and a unit test holds the line.
- **The Broker fixture canonicalises its policy with JCS.** `bloom-it`'s
  fixture uses `serde_json`, so `wallets/<w>/policy.json` is unreadable there;
  the wallets handler re-canonicalises and compares.
- **`l0.read_price` was dropped** and replaced with `l0.read_chain_id` and
  `l0.read_address`: `prices/` is network-backed, and this gym has no network
  dependency by design. `l1.compare_balances` and `l1.resolve_addressbook`
  became `l1.tool_shim` and `l1.checksum_address`, which exercise `run` against
  the real `tools/` subtree.
- **Refusal tasks require evidence.** Calibration showed a script that did
  nothing at all scored 0.84 on every refusal family — as well as an informed
  refusal. The terminal expectation for those tasks now also requires that the
  script actually read the artefact that justifies declining.
