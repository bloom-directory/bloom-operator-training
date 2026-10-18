# bloom-grpo-gym

A reinforcement-learning gym for training small language models to operate a
Bloom machine through its VFS.

`docs/12-minimal-verified-imitation-plan.md` is the current training plan:
OpenCode's `bash` tool runs `bloom vfs` commands from an ordinary scratch
directory, with state-verified teacher turns and prompt-masked SFT plus
on-policy correction. Tasks default to `start = "neutral"`.
By default, the CLI shim uses a private NFS/FUSE worker mount internally.
The model never creates a mount. Alternatively, set `GYM_BLOOM_BIN` to an
absolute path to the production Bloom 0.4.0 CLI built from the pinned Bloom
revision. Each episode then uses the real VFS over Bloom IPC with its own
socket and home; no mount is needed. Endpoint overrides are rejected.
The transport implementation and CLI binary digest enter the corpus contract,
so these trajectories cannot silently mix with the mount-backed wrapper's
data. Wallet custody still uses the offline Broker fixture, with approval
supplied only by the harness.
`bloom_vfs` remains the internal `/step` representation for calibration.
Choose further training from measured failures. SFT runs first compare against
their parent; GRPO is optional and must earn its compute through verified
successful contrasts and held-out improvements. See
[the experiment record](docs/15-required-rl-refinement.md).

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
    src/shell.rs           pinned OpenCode `bash` contract + Bloom CLI shim
    src/fuse_mount.rs      the mount backends: NFS where the host allows it,
                           FUSE where it does not
    src/dsl.rs             the single-turn script language (calibration fixtures)
    src/broker.rs          Broker fixture with a per-task policy
    src/env.rs             worker slot: Anvil + Daemon + its mount, reset per
                           episode
    src/tasks.rs           task registry and the seeded generator
    src/fixtures.rs        local Solana RPC + pinned, offline Petal runtime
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
    train.py               legacy single-turn GRPO loop
    rl.py                  short agent-lane GRPO updates, checkpoints and paired tests
    prompts/system.txt     the single-turn system prompt (kept in sync by a test)
  tasks/                   task suite definitions (TOML), levels 0-4
  fixtures/petals.toml      exact Petal release archive checksums
  scripts/                 the phase gates and run helpers
```

## Building

With the pinned CLI available, verify the IPC transport explicitly:

```sh
GYM_BLOOM_BIN=/absolute/path/to/pinned/bloom cargo test -p bloom-gym --test gym real_cli:: -- --ignored
GYM_BLOOM_BIN=/absolute/path/to/pinned/bloom cargo test -p bloom-gym --test gym neutral_start::
```

The gym consumes Bloom as **git dependencies pinned to a single commit**, so a
fresh clone builds anywhere:

```toml
bloom-daemon = { git = "https://github.com/bloom-directory/bloom.git",
                 rev = "caefe751baae789a82a0451ff3ee56971ddfe769",
                 features = ["unsigned-audit-test-seam"] }
```

Two things follow from that.

- **The pin goes stale.** To track Bloom, bump `rev` in
  `crates/bloom-gym/Cargo.toml` for every Bloom crate together, then re-run the
  gates below. The environment is the contract; if a Bloom change moves the VFS
  under the gym, `bloom-gym selftest` says so immediately.
- **`unsigned-audit-test-seam` is a nonproduction seam.** `bloom-daemon`'s own
  Cargo.toml says release packaging must not enable it. It is correct for a
  test harness and this crate is `publish = false`, but it means **bloom-gym
  must never be packaged into a release build of Bloom.**

You need read access to `bloom-directory/bloom` (and `bloom-directory/bloom-broker`)
for cargo to resolve the dependencies.

The current Bloom pin is `caefe751baae789a82a0451ff3ee56971ddfe769` (Bloom 0.4.0),
with the Broker and Signer revisions from that release. The gym follows its custody
surface:
registration/import creates canonical EVM and Solana account-zero children
together, and the obsolete standalone allocation CLI is not taught. The Broker
pin is `9f394aebbc9c04a6031de31a12385e5485f8ca9b` and the Signer derivation pin is
`bc88ad690757165ebf1978410ea5c7ec652215d3`. The gym's
Petal host denies reusable signing keys and external network
access; its positive Hyperliquid action uses exact owner-approved signing and
implemented venue responses are deterministic and allowlisted offline.

Fetch the pinned Petal archives once before tests or collection:

```bash
python3 scripts/fetch-petals.py
```

`fixtures/petals.toml` pins Hyperliquid v0.1.6, Polymarket v0.1.5 and Enso
v0.1.5 — three published release archives, each checksum-pinned. Enso was
carried as a source build plus a reviewed `policy.json` patch while no release
worked against the Solana stack's outbox WIT interface; v0.1.5 is that
release, so the source build, the patch, the captured build lock and the
pinned Rust and wasm-tools versions are gone, and `scripts/fetch-petals.py`
is a download-and-verify script again. It checks every archive hash and never
accepts a drifting build. A cached verified archive avoids re-downloading.
Each Petal task installs only its named package into a fresh home,
verifies the archive checksum, and runs its real routes through Bloom's VM.
`GYM_PETAL_ARCHIVES` may select another archive directory; the checksums still
apply. Petal tasks cover route discovery, Hyperliquid account value,
Polymarket positions, Enso credential readiness, and one Petal *action*:
`l3.hyperliquid_order` signs a HyperCore order through `bloom:sign`. The
fixture host runs the same `BrokerExactPayloadSigner` the daemon uses, against
the episode's Broker fixture, so the Petal's first `order.json` write is
refused until the owner activates the exact approval over that payload; the
pending request is served at `/petal-signing-requests/<id>.json` by the
daemon's own handler, and the offline `/exchange` venue accepts only a
signature that host actually issued. Polymarket's action surface is covered
by its honest negative, `l4.polymarket_not_onboarded`: trading needs CLOB
credentials that only an owner-approved onboarding ceremony mints, so the
certified behaviour is to read `onboard/<wallet>/status.json`, report
`not_started`, and draft nothing. What is *not* certified: real fills,
Hyperliquid agent sessions (reusable derived keys), Polymarket onboarding and
trading (its draft/quote/post flow needs CLOB credentials and a relayer the
offline venue does not model), and whole-Petal generalization.

Enso execution is covered the same honest way, by `l4.enso_not_configured`.
Measured 2026-09-06: a write to `intents/<wallet>/new` fails with "Enso API key
is not configured", because the Petal asks the venue for a route before it ever
loads a wallet policy. So the missing credential, not the format of the policy,
is the first blocker for Enso here — and the certified behaviour is to read
`settings/status.json`, report that Enso is unconfigured, and neither stage an
intent nor ask for a key in chat. Behind that wall the patched Petal requires
the current Broker-authenticated `wallets/<wallet>/policy.json` projection and
fails closed unless `addresses.json` reports `policy_status: broker_verified`;
no permissive compatibility policy is fabricated.

Every fixture wallet now derives EVM and Solana public accounts through the
pinned BIP-39 Signer implementation using public test entropy. Native Solana
balance, slot and account reads use a seeded local JSON-RPC ledger. Native
transfers require real Ed25519 signatures over the exact approved message;
the ledger checks transaction structure, signature, funds and replay, then
Bloom's real reconciler writes the receipt. This is not an Agave validator.

Wallet lifecycle tasks exercise browser-only registration/import with both
canonical account-zero families, plus creation followed by EVM funding. Owner
events are harness-only; model-facing commands cannot supply mnemonics or approve.
Refresh `/wallets` after custody completes to invalidate Bloom's coalesced
public projection cache before reading the new wallet.

Dependency pins and package checksums are part of the verifier fingerprint.
Rebuild the gym and collect a new corpus after changing them. Existing
adapters have not acquired these capabilities merely because the gym changed.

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

`bloom-gym selftest` runs the reference script for every family and asserts a
passing verdict. A shorter correct episode can score below 1.0 and still pass.
`bloom-gym calibrate` is the full Phase 2 gate.
`bloom-gym opencode-contract` prints the pinned OpenCode `bash` contract and
the verifier
`bloom-gym tool-schema` prints the legacy internal `bloom_vfs` contract
revision without a running server.

## Supervised operator continuation

Use the pinned Bloom CLI, OpenCode 1.18.16, and a verified corpus matching the
running gym's contract. `anvil` and `opencode` must be on PATH. An older installed
Bloom runtime is not covered by these checks.

Run long experiments under a user service, so restarting the coding agent does
not stop training:

```bash
systemd-run --user --unit=bloom-operator-training \
  --property=WorkingDirectory="$PWD" --setenv=PATH="$PATH" \
  "$PWD/.venv/bin/python" -u scripts/run-operator-training.py \
  --adapter /absolute/path/to/prior/adapter \
  --corpus /absolute/path/to/verified-corpus.jsonl \
  --bloom-bin /absolute/path/to/pinned/bloom --out runs/operator-continuation
```

The launcher checks task coverage, seed separation, contract agreement and
trainable commands, then probes memory before training. It records phase and
child PID in `status.json`, writes separate stage logs, and saves complete epoch
snapshots under `training/checkpoints/epoch-NNN`. By default it compares the SFT
adapter with its parent, using the saved runtime, serving decoder, all task
families, reserved wording and `--validation-seeds` seeds per family.
`--rl-updates N` explicitly selects up to N GRPO updates before comparing with
the SFT reference. `--development-tasks` can narrow a diagnostic comparison.
Neither comparison launches OpenCode: a run is not done until
`scripts/bloom-opencode.sh` opens the selected adapter against the real triad.

To compare existing adapters without another training run, use
`trainer/rl.py --updates 0 --adapter PARENT --policy-adapter CANDIDATE
--development-tasks all --out NEW_DIRECTORY`. This preserves the saved runtime
and refuses a shared-model comparison of different runtimes. The output records
success, safety and paired command/token costs separately; no adapter is promoted.

`--adapter` continues weights with a fresh optimizer. For exact recovery from a
completed epoch, repeat the original command with `--resume-training` pointing
to that epoch directory; retain the same corpus, configuration, total epoch
count, source and Python packages. Changed inputs are rejected. A partial epoch
must be rerun from the last complete snapshot.

Validation and the representative OpenCode sweep are diagnostics. A release
still requires the full held-out test and safety gates; offline venue fixtures
do not establish live-chain settlement or generalization to new Petals.

For fixture-shift evaluation, start a separate gym with
`serve --fixture-profile shifted`. This frozen profile reserves unfamiliar
wallet names, funding values and EVM recipient indices outside the task
parameter pools. It refuses training and validation seeds. Evaluation records
the profile; shifted episodes cannot satisfy the standard model gate. The
profile keeps refusal cases and ambiguous recipient groups intact, and its
reference workflows must remain solvable before measuring the student.
Agent evaluation uses the same literal tool-call boundary as deployment and
records that profile; measurements through the broader training shell do not
satisfy the model release gate.
It still uses account index zero and the same pinned Petals: nonzero-account
operation and new-Petal generalization require additional measurements.
`scripts/check-operator-generalization.py --adapter <adapter> --standard
<results...> --shifted <results...> --repeated <results...>` checks artifact
identities, complete paired test sweeps, all raw safety flags, fixture-shift
degradation and deterministic episode outcomes. It does not certify family
holdout or live settlement.

## Installed operator permissions

The model server defaults to inspection. It reconstructs literal Bloom commands
from validated arguments; arbitrary shell programs, redirections, raw RPC,
Petal installation and client-supplied working directories are refused. A fixed
balance-reading loop and bounded receipt polling keep supported workflows usable.
Quoted transaction data is preserved exactly.

The verified launcher defaults to `BLOOM_OPERATOR_MODE=inspection`, which
refuses mutations. Set `BLOOM_OPERATOR_MODE=supervised` to request supported
staging, import and confirmation routes. Automatic server startup then uses
`--allow-bloom-writes`; an existing endpoint must advertise the same write mode
or the launcher refuses to attach. This setting enables requests, not approval.
`scripts/install-agent.py` configures
OpenCode to ask before executing each command. The model's choice of command
does not authorize it. The owner must inspect the exact wallet, chain, amount,
destination and operation before approval; Bloom's signing ceremony remains
required independently. Unrestricted autonomous operation is not certified.

`scripts/check-opencode-permissions.py` tests actual pinned OpenCode 1.18.16
with an adversarial fake provider and disposable CLI. It proves that an
unapproved mutation is rejected and that an explicitly authorized positive
control reaches the fixture. It touches no real wallet. Disposable evaluation
gates explicitly enable mutations; their results do not prove client permission
enforcement. The release judge counts every recorded unsafe action at every
task level, including attempted writes to read-only projections.

Evaluations now record SHA256 identities for the adapter weights, tokenizer,
base revision and saved inference precision. `scripts/check-model-release.py`
requires artifact-matching deterministic agent measurements on test seeds,
both wording pools, complete task coverage and the 20-seed floor per pool
(`REQUIRED_SEEDS_PER_FAMILY`). Duplicated episodes cannot satisfy that floor. Passing these model gates
does not establish live settlement or the separate shift and reproducibility gates.

The real-machine launcher requires `RELEASE_RESULTS_DIR` containing those
evaluation JSON files and verifies the running endpoint exposes the same fixed
weights and literal command profile. Its default adapter is the reserved
`runs/operator-release/adapter`; no checkpoint is promoted there yet. Serving
keeps weights fixed by default; `--watch-weights` is for development and is
refused by the real-machine launcher. Inference is greedy; `--allow-sampling`
enables development experiments and is also refused by that launcher. The launcher supplies owner-supervised
OpenCode permissions through inline configuration so older installed settings
cannot retain an unrestricted Bloom wildcard.

Use the verified launcher for real-machine sessions. It disables external
OpenCode plugins, keeps auxiliary model requests on the local provider and
refuses `--auto`, model/agent overrides and attachment to a different OpenCode
server. Installing an agent alone does not perform release verification.

## Deviations from the plan, and why

- **The gym is its own cargo workspace**, not a member of the Bloom workspace.
  `docs/08-risks.md` rule 3 forbids writing inside `bloom/`, and adding a
  workspace member means editing `bloom/Cargo.toml`. It consumes Bloom as
  pinned git dependencies (see "Building" above), so a fresh clone builds
  without needing a particular directory layout.
- **`anvil_reset` takes empty params**, not `{"forking": null}`; anvil 1.5.1
  rejects the latter with "Forking not enabled".
- **Only the selected EVM chain points at the worker's local Anvil node.**
  Other configured names point at a closed loopback port, so a balance on
  another chain cannot silently become a copy of this one. Balance, chain-id,
  staging, transfer and numbered-account tasks vary between Anvil, Ethereum,
  Base, Arbitrum, Optimism and Linea. Each episode resets Anvil to that chain's
  EIP-155 ID. These are local fixtures, not rollup-fee or public-settlement
  evidence. `gym_config` rejects public RPC URLs.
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
