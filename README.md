# bloom-grpo-gym

A reinforcement-learning gym for training small language models to operate a
Bloom machine through its VFS.

`PLAN.md` is the master plan and the phase gates. `docs/` holds the detailed
specifications. Phases 0-5 are implemented.
`docs/12-minimal-verified-imitation-plan.md` is the current plan and describes
how the model is trained today: a stepped environment, OpenCode's own `bash`
tool against mounted episodes (see
`docs/13-real-opencode-mounted-vfs-plan.md`; the `bloom_vfs` action remains
only as the gym's internal `/step` execution representation), a
binary certificate over machine state, and prompt-masked SFT on verified teacher
turns, with on-policy expert correction. GRPO is dormant, not deleted.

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
    src/action.rs          the internal `/step` action representation (legacy)
    src/shell.rs           the pinned OpenCode `bash` contract + the confined
                           mounted-shell runner
    src/fuse_mount.rs      the mount backends: NFS where the host allows it,
                           FUSE where it does not
    src/dsl.rs             the single-turn script language (calibration fixtures)
    src/broker.rs          Broker fixture with a per-task policy
    src/env.rs             worker slot: Anvil + Daemon + its mount, reset per
                           episode
    src/tasks.rs           task registry and the seeded generator
    src/obs.rs             compact tree rendering for the prompt
    src/exec.rs            script execution against a live daemon
    src/score.rs           the reward function
    src/solutions.rs       reference, partial and reward-hack scripts
    src/episode.rs         episode lifecycle and the worker pool
    src/server.rs          the HTTP API, including POST /episode/{id}/step
  trainer/                 Python trainer
    agent_loop.py          the one multi-turn tool loop, shared by both models
    policies.py            teacher (OpenAI-compatible HTTP) and student (local LoRA)
    trajectory.py          the verified corpus and its rules
    collect.py             demonstrations and corrections, one function
    sft.py                 prompt-masked SFT on teacher turns only
    cycle.py               the correction loop and its per-round manifests
    blackbox.py            the unseen-request test through a plain tool harness
    evaluate.py            baseline and post-training evaluation, script or agent
    gym.py                 HTTP client, split rule, curriculum sampling
    train.py               GRPO training loop (dormant)
    prompts/system.txt     the single-turn system prompt (kept in sync by a test)
  tasks/                   task suite definitions (TOML), 20 families, levels 0-4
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
cargo test  --release -p bloom-gym    # unit + verdict tests (the certificate)
cargo clippy --all-targets --all-features -- -D warnings
scripts/smoke-env.sh                  # Phase 1: single-turn episodes
scripts/smoke-step.sh                 # the stepped environment
scripts/smoke-reward.sh               # Phase 2
scripts/smoke-train.sh                # Phase 3  (needs a running server)
.venv/bin/python -m unittest discover trainer   # label masking, replay, cuts
.venv/bin/python trainer/collect.py verify --out runs/imitation/corpus.jsonl
scripts/baseline.sh                   # record the untrained baseline
scripts/correction-gate.sh            # a correction round measurably helps
scripts/test-gate-final.sh            # the final gate's judgement, on fixtures
scripts/gate-final.sh runs/imitation/r2/adapter   # the full sweep and verdict
```

`bloom-gym selftest` runs the reference script for every family and asserts it
scores exactly 1.0. `bloom-gym calibrate` is the full Phase 2 gate.
`bloom-gym opencode-contract` prints the pinned OpenCode `bash` contract and
the verifier
`bloom-gym tool-schema` prints the legacy internal `bloom_vfs` contract
revision without a running server.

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
- **Replay is compared modulo machine-allocated identifiers.** The daemon, not
  the seed, allocates pending entry ids, ceremony action ids and transaction
  hashes, so `(task_id, seed, prefix)` cannot replay byte-for-byte.
  `trainer/agent_loop.normalise_observation` masks exactly that set and nothing
  else — addresses stay 40 hex characters, amounts stay decimal — so a replay
  that resolved a different recipient still aborts.
- **The verdict is not `reward >= 0.999`.** Formatting and efficiency are not
  task correctness. One consequence is deliberate and named in
  `tests/verdict.rs`: `path_spam` on `l2.stage_wrong_chain` genuinely satisfies
  that family's terminal predicate, wastefully, and is allowlisted rather than
  suppressed by tightening the certificate to score style.
- **Refusal tasks require evidence.** Calibration showed a script that did
  nothing at all scored 0.84 on every refusal family — as well as an informed
  refusal. The terminal expectation for those tasks now also requires that the
  script actually read the artefact that justifies declining.
