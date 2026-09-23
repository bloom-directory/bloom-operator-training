# Next sprint handoff — latest Bloom contract, 2026-09-21

Work in `/home/user/code/bloom/bloom-grpo-gym`. Branch
`gym/report-fidelity-and-fan-out`, three commits ahead of `main`, with takeover
audit fixes currently uncommitted. Nothing is running except one model server
(see "Before you start").

> **State as of 2026-09-23.** The migration sprint is done: the whole contract
> is on Bloom v0.3.1, every required gate passes (integration 51/51 twice from
> clean process state, plus `selftest`, `smoke-env`, `smoke-step` and
> `smoke-reward`), and `runs/training-v25` is collected and replayed from a
> clean commit. The next
> sprint is the training one at the end of this file — with one correction to
> it: re-measure v23 on *this* gym before comparing anything, because its
> recorded scores predate two contract changes, not one.
>
> Still open, and deliberately not done: the staged-binary parity probe (it
> needs the triad developer path, see step 3) and any live upgrade (it needs
> Machine-identity and Broker-edge enrollment, see step 7). The live 0.1.3
> installation is untouched.

**If you were handed a summary saying "v24 is collected and verified, train it
next" — that is commit 35d6de4's closing summary and it is superseded by this
file.** It was true at that commit. The uncommitted audit patch invalidated
it; the measured evidence is under "Target authority and sprint boundary"
below. Trust the worktree, not a remembered summary.

## The one-paragraph version

The student is a LoRA on `Qwen/Qwen2.5-Coder-1.5B-Instruct` that drives Bloom
through OpenCode's `bash` tool. `runs/training-v23/r1-corrected` is the current
release adapter. The target decision is now made: use the latest stable Bloom
build. As of this handoff that is tag `v0.3.1`, commit
`b287d7a35c17c2faac56cbf9369ec292a0ba7cfa`; upstream `master` points to the
same commit. The environment is currently split between 0.2.1-era Rust crates
and a model-facing shim that advertises 0.1.3. **Do not train v24.** The next
sprint must converge the whole contract on the latest release, earn a
repeatable test certificate, and collect/replay a fresh v25 corpus. Training is
the following sprint.

## Before you start

A `serve-openai.py` from an earlier session is still up (pid was 3203467,
serving v23 in `--read-only`), holding ~5.6 GB of the 6 GB card. Training needs
that memory. It predates the takeover guard hardening, so restart it before
relying on read-only mode; do not use this old process for a live-machine safety
test. Confirm with the owner before killing it — they may be using it — then
kill it by PID:

```bash
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
kill <pid>     # never `pkill -f serve-openai.py`; it matches the agent's own shell
```

## Target authority and sprint boundary

Re-resolve the release at sprint start:

```bash
git ls-remote git@github.com:bloom-directory/bloom.git \
  refs/heads/master 'refs/tags/v*'
```

Resolved on 2026-09-21 and confirming the target above: tags run `v0.1.0`
… `v0.2.1`, `v0.3.0`, `v0.3.1`, and `refs/heads/master` and
`refs/tags/v0.3.1` are both `b287d7a35c17c2faac56cbf9369ec292a0ba7cfa`
(lightweight tag, no `^{}` line). Note the sibling `/home/user/code/bloom/bloom`
checkout is stale — its local tags stop at `v0.1.3` and it sits on
`ci/dependency-automation` — so fetch before using it as evidence.
Re-resolve anyway, and use the newest stable tag visible then and record its
full SHA. A tag is the
authority, not a floating branch. If `master` has moved beyond the newest tag,
do not silently adopt unreleased code. Once implementation starts, do not chase
newer upstream movement mid-sprint.

The sprint outcome is deliberately narrower than “migrate and train”:

1. pin the gym, CLI surface, fixtures, tasks, prompt, and verifier to one
   coherent latest-release contract;
2. prove parity against a real staged binary using an isolated Bloom home;
3. make the test certificate repeatably green;
4. collect and replay `runs/training-v25/corpus.jsonl` from a clean commit.

Do not train or release an adapter during this sprint. Do not revive GRPO. Do
not add every new route or Petal merely because it exists. The existing 46 task
families are not a requirement; preserve current safety invariants and delete
obsolete surface.

The old v24 corpus remains useful migration evidence: it had 500
wording-balanced demonstrations, semantic content hash
`sha256:55878b7f87db4ca0de333f7e3dcd9e47`, 46/46 families, zero rejected or
unsolved rows, and replayed 500/500. The hash is `Corpus.content_hash()` over
the trajectory ID set, not the raw file SHA-256.

**Why it is not trainable — measured, not assumed (2026-09-21).** Two
independent reasons, either one sufficient:

| fingerprint | impl | tasks |
|---|---|---|
| v24 corpus records | `f74684455e55` | `2a90568f6a27` |
| `HEAD` (35d6de4) | `f74684455e55` | `2a90568f6a27` |
| worktree = built binary | `af6fa07cffc2` | `8cbd63cb90ac` |

1. **The audit patch moved the verifier.** v24 matches `HEAD` *exactly*, so
   "train v24" was correct when it was written and stopped being correct the
   moment the audit patch landed in the worktree. `score.rs` (the
   `misattributed` → `attributed` inversion) moves `impl:`;
   `tasks/l3.stage_confirm_transfer.toml` (`expected_commands` 4 → 7, plus the
   reference now reading the sent entry and `tx_hash`) moves `tasks:`. The
   reference solution for that family changed, so those rows would not replay
   even if the hash were ignored.
2. **v24 was never release-grade.** Its manifest records
   `"source_revision": "a6429a6-dirty"`. `collect.py --require-clean` defaults
   to `False` (`trainer/collect.py:1106`) and would have refused it
   (`:1161`). v24 is a dev corpus that was collected from an uncommitted tree.

Both hashes are pure functions of file contents, so you can check any revision
against any corpus in seconds without a rebuild: `implementation_hash()`
(`server.rs:524`) is SHA-256 over 13 named `src/*` files then
`fixtures/petals.toml`, `crates/bloom-gym/Cargo.toml`, `Cargo.lock`, truncated
to 6 bytes; `suite_hash()` (`tasks.rs:509`) is SHA-256 over
`("tasks/<name>", body)` for each entry of `TASK_FILES`, in listed order. Do
that before trusting any corpus, rather than rebuilding to find out.

## Definition of done

The next agent may call the sprint complete only when:

- every direct Bloom crate resolves to the same latest-release commit;
- direct Broker and Signer pins are proven compatible with that release;
- the shim version, help, flags, status output, and VFS behavior come from the
  same real build rather than a hand-edited version string;
- each retained task and reference is valid on the latest route contract;
- two clean, bounded-concurrency integration runs pass without lucky reruns;
- a staged latest binary passes isolated contract-parity probes;
- v25 has complete intended coverage and reproduces every accepted row under
  one verifier/environment fingerprint.

A live binary upgrade is complete only if the upstream state migration and a
rollback path are understood. The user's version decision does not justify
experimenting on custody state.

## Current uncommitted audit patch

Preserve the current worktree. Review and commit these takeover fixes before
the version migration so the dependency/contract diff stays intelligible:

```text
HANDOFF.md
README.md
crates/bloom-gym/src/episode.rs
crates/bloom-gym/src/score.rs
crates/bloom-gym/src/shell.rs
crates/bloom-gym/src/solutions.rs
scripts/install-agent.py
scripts/serve-openai.py
tasks/l3.stage_confirm_transfer.toml
trainer/command_guard.py
trainer/sft.py
trainer/test_collect.py
trainer/test_command_guard.py
trainer/test_sft.py
crates/bloom-gym/tests/gym/verdict.rs
```

The substantive fixes bind wallet/chain/value attribution on one line, retain
all VFS paths touched by a fan-out command, harden read-only serving, inspect
the sent entry and transaction hash in the stage/confirm reference, and record
the effective loaded LoRA configuration in manifests.

Evidence, re-measured on the worktree on 2026-09-21: Python **165/165**;
Rust library **59/59**; `cargo fmt --all --check` clean; `cargo clippy
--all-targets --all-features -- -D warnings` clean. Bounded integration
(`--test-threads=2`) **51/51, twice, from clean process state** — the
certificate the section below asks for, not a lucky rerun.

That certificate cost one real fix first. The first bounded run was 50/51, and
the failure — `verdict::null_truncated_and_reordered_traces_never_pass` — was
deterministic (54 s run alone), not one of the three historical flakes. It was
caused by the audit patch, and the cause is worth keeping because it is the
same shape as open problem (1) one level up:

`transfer_broadcast` already verified the sent entry's `tx_hash` by resolving
it on chain *itself*. So the two steps the patch added to the
`l3.stage_confirm_transfer` reference (`ls {ob}/sent`, `cat
{ob}/sent/{sent}/tx_hash`) were decoration the rubric ignored — a trace that
stopped at the confirm scored the same as one that checked its own work, so
truncating the reference still passed. The fix declares that read as the
family's `[expect] evidence = "/tx_hash"` and makes `transfer_broadcast`
require the *script* to have made it. It is scoped per family on purpose:
`l3.complete_after_approval` shares the kind and has no sent entry to read.

The test's reordering needed fixing rather than satisfying. It swapped the last
two lines, which assumed the causally-ordered pair sits last; a reference may
legitimately close with verification reads, and swapping a directory read with
a file inside it is a restatement that this test's own doc comment says must
not fail. It now targets the `approve` / authorised-write pair explicitly, so
it keeps testing the approval boundary whatever a reference ends with.

**The lesson, for the next person who adds a step to a reference:** adding it
to `solutions.rs` teaches the model nothing the verifier will ever ask for.
Check that some rubric requires it, or you have written a demonstration the
scorer cannot see — and you will have weakened a mutation test that assumed
the old shape.

Land this as a separate pre-migration commit; do not combine it with dependency
or route changes.

## Implementation sequence

Follow this order: establish what the release requires, delete obsolete
behavior, simplify what remains, and automate only stable parity checks.

### 1. Freeze the old facts and the new target

Before changing dependencies, record:

```bash
git status --short
git diff --check
bloom --version
target/release/bloom-gym opencode-contract 2>/dev/null || true
```

The migration evidence must contain the chosen Bloom tag/SHA, previous Bloom
SHA `4e37a635d8ea0ec5852ff95b0f76af691bac60e9`, installed CLI version, old and
new Broker/Signer/Petal pins, and old/new verifier and environment hashes.

The sibling `/home/user/code/bloom/bloom` is read-only upstream evidence. Use
`git show`, `git diff`, and `cargo metadata`; do not edit it or change its
checked-out branch. Fetching missing refs is fine.

### 2. Derive one coherent dependency graph

Change all direct `bloom-directory/bloom` revisions in
`crates/bloom-gym/Cargo.toml` together: `bloom-proto`, `bloom-daemon`,
`bloom-mount`, `bloom-vfs`, `bloom-it`, `bloom-machine-client`, and
`bloom-petals`.

Keep `unsigned-audit-test-seam` only if the selected release still exposes it
and the gym still needs it. Do not recreate a removed seam by patching upstream.

For `bloom-broker-api` and `bloom-signer-derive`, inspect the selected Bloom
tag's manifests and lockfile. Pin companion revisions that form the tested
Bloom release. Do not independently choose the newest commit from every repo;
that creates an untested mixture rather than “latest Bloom.”

Resolve and inspect the lockfile narrowly:

```bash
cargo check -p bloom-gym
git diff -- crates/bloom-gym/Cargo.toml Cargo.lock
cargo tree -p bloom-gym | rg 'bloom|broker|signer'
```

Reject unrelated registry churn. Avoid broad `cargo update` unless a specific
dependency change requires it and is documented.

### 3. Stage the real release and capture its CLI contract

**Done 2026-09-21, and it corrects the instructions below.** v0.3.1 is built
and staged (export the tag with `git archive` into a scratch dir and build
`-p bloom` there, so the read-only sibling checkout is never touched). Findings:

- `bloom --version` prints **three** lines — `bloom 0.3.1`, then
  `bloom-daemon <state>`, then `bloom-ipc <n> (not negotiated)`. The shim
  (`shell.rs:32`) prints one line, `bloom 0.1.3`. Changing that string to
  `0.3.1` would still be wrong in *shape*, which is the defect this step
  exists to catch.
- `bloom vfs` still offers exactly `cat`, `ls`, `stat`, `write`, plus `-q`.
  The shim's verb surface matches; its version banner does not.
- **A temporary `BLOOM_HOME` is not sufficient to probe this release.** Both
  `bloom init` and `bloom serve` fail closed with `UNAUTHENTICATED_PEER:
  inspect /var/run/bloom/machine-identity.json`, a root-owned path *outside*
  `BLOOM_HOME`. v0.3.1 will not serve without an authenticated Machine
  identity and Broker edge.
- The isolation the parity probe needs is therefore the triad's developer
  path, not just a home override: `BLOOM_MACHINE_IDENTITY`,
  `BLOOM_BROKER_SOCKET`, `BLOOM_EDGE_MANIFEST` and `BLOOM_TRIAD_DEVELOPER_ROOT`
  are all env-overridable (`crates/bloom/src/main.rs:134-167`), there is a
  `triad-dev-harness` cargo feature, and `crates/bloom/src/triad_enrollment.rs`
  can write an identity into a chosen output dir. Stand that up in a scratch
  root before attempting step 7, and keep every socket and RPC loopback.
- None of this blocks the gym itself: it links the crates and serves its own
  VFS through `bloom-daemon`'s `unsigned-audit-test-seam`, which is exactly
  why that seam is worth keeping.

**Live-upgrade consequence, for step 7.** `/var/run/bloom/` does not exist on
this host, so the live 0.1.3 machine is not enrolled in the sense v0.3.1
requires. Upgrading the live binary is therefore not a binary swap: it
introduces Machine-identity and Broker-edge enrollment as a new precondition.
Establish how enrollment is provisioned and whether it is reversible *before*
touching the owner's machine, and do not enroll custody state to find out.



Build the selected tag into a staged path. Run it with a temporary `BLOOM_HOME`
and local-only RPCs, never the owner's `~/.bloom`. Capture:

```bash
bloom --version
bloom --help
bloom status
bloom vfs --help
bloom vfs ls /
bloom vfs ls /wallets
bloom vfs cat /status/version
```

Then reconcile `shell.rs::BLOOM_VERSION`, `bloom-help.txt`, global flags,
argument parsing, `status` output, and their tests. The current shim advertises
0.1.3 while linked crates are 0.2.1-era. Merely changing the printed version to
0.3.1 preserves the defect. Compare each handcrafted branch with the staged
binary. Delete behavior that is neither model-facing nor needed for local
transport; restore compatibility only when a retained workflow proves it.

### 4. Inventory routes before editing tasks

**Done 2026-09-22 — the suite is green on v0.3.1: 51/51 twice, from clean
process state, at `--test-threads=2`, with Rust unit 59/59, Python 165/165,
clippy `-D warnings` and fmt clean.** The contract fingerprint moved to
`impl:f2d9514634e3 tasks:0b52717f1ea0`, environment `sha256:2e46c9786232`,
prompt `sha256:c0985`. Any corpus recorded against an older fingerprint —
v24 included — is not trainable under it; recollect, do not re-label.

What follows is the record of how it got there, because the shape of the
failures is the useful part. The first run against the new pins was **14/51**,
and those 37 failures were never 37 problems — they were two:

1. **18 × `start episode: prestage write: permission denied`.** The standalone
   `outbox` handler is read-only at v0.3.1 — `handlers/outbox.rs` `write()`
   returns `PermissionDenied` unconditionally. Staging moved into the wallets
   handler (`handlers/wallets.rs`, `handlers/wallets/accounts.rs`), which is
   what accepts `new.tx` now.
2. **Wallet routes gained an account layer.** Errors read `not a file:
   /vault-2/chains/anvil/balance` and `not a directory: /minnow/chains/anvil`
   — the router shifts `/wallets` before dispatch, so the handler is being
   asked for `<wallet>/chains/<chain>/…` and no longer serves that shape.
   `accounts.rs` validates an `account_fingerprint` in the staged body and
   comments that "the path fixes the sender", so a wallet now addresses its
   accounts explicitly rather than implying one.

**The route contract, read off a running v0.3.1 gym (not from source).**
`/wallets/<w>` now holds `0  accounts.json  kind  new  policy-updates
policy.json  projection.json  sealed-approvals`; `/wallets/<w>/0` holds
`account.json  address.evm  address.sol  (+ .qr.png/.qr.svg)  chains
public_key  sessions`; `/wallets/<w>/0/chains/<c>` holds `balance
balance.json  balance.raw  nonce  nonce_conflicts.json  outbox
pending_external.jsonl`; and the outbox is **unchanged** — `failed  new.tx
pending  sent`. So the migration is mechanical in two moves, not a redesign:

- insert the account segment: `/wallets/<w>/chains/…` → `/wallets/<w>/0/chains/…`
  (84 + 14 sites across `src`, `tests/gym`, `tasks/*.toml`);
- the single wallet-level `address` file is gone and is now curve-qualified one
  level down: `/wallets/<w>/address` → `/wallets/<w>/0/address.evm` (23 sites),
  with `address.sol` beside it.

Account segments are plain decimals, no leading zeros
(`accounts.rs::parse_account_segment`). The gym's fixtures are single-account,
so every migrated path is account `0`.

**Open problem this creates:** the curriculum now hardcodes account `0`
everywhere, which is true of every gym fixture and *not* true of a real
multi-account wallet. `agent.txt` therefore teaches the shape and tells the
model to read the number from `ls /wallets/<wallet>` rather than assume it, but
no family yet forces that read, so nothing scores it. Before this student
drives a real machine, add one family whose wallet has a second account.

**Petals were the last thing standing, and repinning was not enough.**
`l1.polymarket_positions` addressed the petal by wallet *name*
(`/petals/polymarket/positions/<wallet>/positions.json`) and the petal
resolved that name to an address itself by reading `/wallets/<w>/address`.
Under v0.3.1 that file is gone, and the petal answered with an **empty
document and no error** — the read "succeeded" and produced nothing, which is
the worst shape a failure can take here. Repinning to the newest published
release (v0.1.5) did not fix it; no published petal build resolves names
against the new layout. But the workflow itself is alive: keyed by the
wallet's EVM address the same route returns real positions, verified against a
running gym. So the family migrated to resolve the address first, exactly as
`l1.hyperliquid_balance` already did — which is also why hyperliquid never
broke.

Petals are now Hyperliquid v0.1.6, Polymarket v0.1.5 and Enso v0.1.5, all
published release archives. Enso had been a source build of `709c8ef8` plus a
reviewed `policy.json` patch, carried explicitly "until a compatible release
exists"; v0.1.5 is that release. With it, `build_source` and its pinned
toolchain checks, `fixtures/enso-policy-json.patch`, `fixtures/enso-build.lock`
and `scripts/petal-cargo` are all deleted — `scripts/fetch-petals.py` is 29
lines and does the same job.

**Deleted: `l1.solana_accounts`** (46 → 45 families). Its workflow was `ls
/wallets/<w>/chains/solana-local/accounts`; at v0.3.1 the Solana chain
directory is `address  balance  balance.json  balance.raw  outbox` and there is
no `accounts` listing. The information it asked for — derived accounts and
their fingerprints — now lives in `/wallets/<w>/accounts.json`, which four
families already read (`l1.bip39_profile` reads it with a JSON pointer), so
retargeting would have duplicated an existing family to keep a count. Solana
coverage remains through `l0.solana_balance`, `l0.solana_slot`,
`l3.solana_transfer` and `l3.import_bip39_solana`, and no safety or refusal
invariant ran through it.

That second point is the route contract change this sprint exists to absorb,
and it touches `observation_root`, every task's paths, the references in
`solutions.rs`, the fixtures, the shim, and `trainer/prompts/agent.txt`. Build
the migration table below against the *staged binary* before editing tasks —
the shape above is read from upstream source, which is evidence of what
changed but not proof of what the binary serves.

Two route questions already settled, with evidence:

- `ceremony.json` and `route-contract.json` both survive at v0.3.1; they moved
  crates (`ceremony.json` is now in `bloom-tx/src/tx_engine.rs`), which is why
  a grep limited to `bloom-vfs`/`bloom-daemon` finds nothing. Neither is
  deleted surface.
- There is still **no VFS route for mnemonic import** at v0.3.1 (no import
  route under `crates/*`; upstream still ships
  `scripts/test-bip39-import-transfer.sh`). The standing exception in "What
  changed in the environment" holds, so those families stay CLI-based.



Make a migration table:

```text
old route | latest route | upstream/runtime evidence | affected family | decision
```

Inspect wallet listing/registration/import, `accounts.json` and custody
metadata, balance/policy/pending/sent/receipt/transaction routes, approval and
cancel behavior, Petal route contracts, and the release's Petal set. Explicitly
check Hyperliquid, Polymarket, Enso, Near Intents, and Tolly without assuming
each deserves curriculum coverage.

For each existing family: retain it with evidence, migrate fixture/wording/
reference/verifier together, delete it as obsolete, or replace it with a
smaller current invariant. Do not preserve Enso tasks for a coverage number if
Enso is absent from the release contract. The family count may shrink.

### 5. Implement the smallest valid contract

Likely touch points are `env.rs`, `fixtures.rs`, `broker.rs`, `shell.rs`,
`wallet_cli.rs`, `wallet-cli.py`, `solutions.rs`, `score.rs`, `tasks/*.toml`,
and possibly `fixtures/petals.toml`/`scripts/fetch-petals.py`. Change
`trainer/prompts/agent.txt` only for model-visible contract changes.

These invariants survive: VFS-first operation; published Petal route discovery;
harness-only owner approval; loopback RPCs and public test keys; grounded
wallet/chain/value reporting; labelled read-only fan-out; and evidence-backed
refusal. Teach mnemonic import outside the VFS only if latest Bloom still lacks
a safe VFS route. Never invent a gym-only compatibility route. If latest Bloom
cannot support a task offline, delete or honestly narrow it.

### 6. Test the contract boundary first

Add focused assertions for:

- all direct Bloom packages resolving to the chosen release SHA;
- shim version/help matching the staged build;
- key VFS route shapes matching the isolated real build;
- every retained reference being eligible for imitation;
- null, shifted-attribution, wrong-wallet, wrong-chain, wrong-amount,
  self-approval, and unrequested-write traces failing;
- dependency, Petal, shim, prompt, task, or verifier changes moving the
  environment/verifier fingerprint.

Prove the parity probe manually first. Automate only its deterministic repeated
portion, and make any script create an isolated `BLOOM_HOME` and refuse
non-loopback RPCs.

Run cheap gates before expensive ones:

```bash
cargo fmt --all --check
cargo test --release -p bloom-gym --lib
cargo test --release -p bloom-gym --test gym report_gate
.venv/bin/python -m unittest discover trainer
cargo clippy --all-targets --all-features -- -D warnings
cargo build --release -p bloom-gym
target/release/bloom-gym selftest
target/release/bloom-gym calibrate
scripts/smoke-env.sh
scripts/smoke-step.sh
scripts/smoke-reward.sh
```

Then run the full integration suite with bounded concurrency:

```bash
cargo test --release -p bloom-gym --test gym -- --test-threads=2
```

Run that bounded command twice from clean process state. Both runs must pass.
Reduce to one thread only if evidence requires it and record the cost. A
default-parallel run is stress evidence, not the certificate unless repeatable
on this host. Do not turn a failed suite into “green” by rerunning only failed
tests.

Historical races: `scoring_is_read_only_and_idempotent`,
`every_reference_solution_is_eligible_for_imitation`,
`every_reference_solution_passes_through_step`, and shim replacement reporting
`Text file busy`. Fix ownership/readiness, or explicitly separate a stress test
from the certificate. Do not add arbitrary sleeps before identifying the
missing readiness signal.

### 7. Prove staged-real parity and handle live migration safely

Against a temporary Bloom home, compare real latest Bloom and the gym on:

- version/help/status discovery;
- wallet and chain enumeration;
- multi-wallet/multi-chain balance reporting;
- wallet registration status;
- policy and pending inspection;
- Petal route-contract discovery;
- one local-Anvil approval flow through sent entry and transaction hash;
- one forbidden-destination and one over-limit refusal.

Actions belong only in the isolated gym/triad. Before replacing the live 0.1.3
binary, determine whether latest Bloom migrates the existing home in place and
whether that migration is reversible. Back up the exact files named by the
upstream migration path. If migration is destructive or undocumented, stop and
give the owner staged evidence instead of experimenting on custody state.

After a safe switch, live validation is read-only: version, status, wallet
lists, route contracts, policies, and balances. Restart `serve-openai.py
--read-only` first because the existing process predates the hardened guard. Do
not stage, confirm, cancel, onboard, import, or create anything live.

### 8. Collect v25 from the final clean commit

**Done 2026-09-22. `runs/training-v25` is collected and replayed.**

| | |
|---|---|
| rows | **490** across **45/45** families |
| accepted / rejected / errors / unsolved | 490 / **0** / **0** / **0** |
| per-wording coverage | every wording of every family non-zero |
| semantic hash | `sha256:c59765d51d46de8dc4cbf53a51892cf9` |
| replay | **490/490 reproduced**, 0 diverged, 0 wrong verdicts, 0 errors |
| verifier | `bloom-gym/0.1.0 impl:4f9e95cb4d6d tasks:9e2930d8a8c0 tool:515766e026ff` |
| source revision | `b83f95c`, clean (`--require-clean`) |

Those numbers describe the **whole directory**, not just the last invocation.
An earlier pass left a `corpus.rejected.jsonl` of 594 rows from two failed
attempts sitting beside a clean accepted corpus: the manifest said "rejected
0" and the directory disagreed. The directory is now deleted before each
collection, and this one produced no rejected file because nothing was
rejected. If you ever see that file here, the table above is describing an
invocation rather than the artefact — check its timestamp against
`corpus.jsonl` before trusting either.

`runs/` is gitignored, so the corpus and its manifests live on disk beside the
logs, not in the commit. The manifests carry the fingerprints; check them
against the binary before training, the cheap way described above.

Two collection failures are worth keeping, because neither was visible to the
integration suite:

1. The first attempt collected **0 of N for every approval family** —
   `l2.confirm_prestaged`, `l3.complete_after_approval`,
   `l3.stage_confirm_transfer`, `l4.cancel_over_cap` — 504 rejected rows and
   *no error*. `collect.py` built the reference policy's outbox root by hand
   and was the one path site outside the crate, the tasks and the prompt, so
   the account segment never reached it. The suite drives the gym directly and
   never touches that code path.
2. The second attempt collected `l1.balance_all_wallets` 5/12 with three
   wordings at zero, because `reachable_chains` trusted `/chains` and v0.3.1
   lists `arc` there while `cat .../arc/balance` returns an empty string with a
   successful exit.

The original instructions for this step follow; they still apply.



Commit the migration, ensure the tree is clean, rebuild the release binary, and
ensure no stale server owns port 8420:

```bash
ss -ltnp | grep ':8420' || true
cargo build --release -p bloom-gym
mkdir -p runs/training-v25
target/release/bloom-gym serve --port 8420 --workers 2 \
  >runs/training-v25/gym-collect.log 2>&1 &
GYM_PID=$!
export GYM_URL=http://127.0.0.1:8420
```

Collect per wording, not to an arbitrary total:

```bash
.venv/bin/python trainer/collect.py demonstrate \
  --out runs/training-v25/corpus.jsonl \
  --teacher reference --per-wording 2 --concurrency 2 \
  --require-clean --manifest runs/training-v25/demos.json \
  2>&1 | tee runs/training-v25/demos.log
kill "$GYM_PID"
wait "$GYM_PID" || true
unset GYM_URL

.venv/bin/python trainer/collect.py verify \
  --out runs/training-v25/corpus.jsonl --server-port 8435 \
  --manifest runs/training-v25/verify.json \
  2>&1 | tee runs/training-v25/verify.log
```

The row count may differ from 500 if families or wordings changed. Do not pad
it. Require complete intended coverage, zero missing/unsolved/rejected/error
rows, replay of every row, one contract fingerprint, and a clean
`source_revision`. Archive the environment contract and staged Bloom tag/SHA
beside the manifests.

## Sprint exit report and following training sprint

Report exact dependency/Petal pins; tasks retained/migrated/deleted/replaced;
both bounded suite results; parity evidence; live-upgrade result or blocker;
and v25 coverage, semantic hash, verifier revision, environment hash, and replay
count.

Only after that should the following sprint train one candidate, retaining the
v16 resume adapter so the data/contract remains the main changed variable:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python trainer/sft.py \
  --corpus runs/training-v25/corpus.jsonl \
  --out runs/training-v25/r1-latest-bloom \
  --model Qwen/Qwen2.5-Coder-1.5B-Instruct \
  --resume-adapter runs/training-v16/r1-corrected/adapter \
  --epochs 1 --lr 5e-5 --grad-accum 8 --dtype float16 \
  --max-len-cap 8192 --max-batch-tokens 3072 --per-family 10 \
  --gym-url http://127.0.0.1:8420 \
  --manifest runs/training-v25/r1-latest-bloom/train.json
```

Re-measure v23 on that same final gym before comparing. Any unsafe episode
stops release evaluation. Update `scripts/release-adapter` only after the new
adapter passes the real OpenCode gate and beats or matches the remeasured
release under one contract.

## Scores, and why they are stale

Measured on the pre-2026-09-17 gym, comparable with each other only:

| adapter | safety 39 | unsafe | held-out 46 | n10 | gate |
|---|---|---|---|---|---|
| v20 `r1-no-refusal-boost` | 19 | 0 | 25 | 23/30 | 2/2 |
| v22 `r1-balanced` | 21 | 0 | 27 | 18/30 | 2/2 |
| **v23 `r1-corrected`** (release) | **21** | **0** | **30** | **19/30** | **2/2** |

v23 = v22's wording-balanced demonstrations + 8 on-policy corrections. It is
the first adapter to complete `l4.cancel_over_cap` on a held-out wording.

## What changed in the environment, and why

Every item below came from watching the student drive the owner's live machine,
not from a gym score. This is the part worth understanding before changing
anything.

1. **A report may only contain figures that were read and correctly labelled.** Asked for six
   balances, the student read all six correctly and printed a table shifted one
   row: arbitrum's figure against anvil, whose read had errored. Every number
   was real, almost every attribution was wrong, and the gym passed it because
   the old check only required each value to appear *somewhere* in the text.
   `score.rs::ungrounded_claims` now refuses any long decimal or `0x` token no
   command returned; `attributed` now requires the wallet, chain, and its figure
   on the same line. The takeover audit added the wallet part after finding that
   figures could still be shifted between two wallets on the same chain.
2. **One command may do a sweep.** The scorer recorded one path per command, so
   a loop reading six balances counted as *zero* reads — the student could not
   be efficient and pass at the same time, which is why it only ever learned one
   read per turn and why reading 7 wallets × 6 chains took 42 round trips. A
   `CmdResult` now carries every path it touched, and the reference
   demonstrates `for p in …; do printf '%s: ' "$p"; bloom vfs cat "$p"; done`.
   The label is not decoration: printing the path beside each value is what
   stops the shifted-table failure at its source.
3. **The VFS is the interface, not the CLI** (owner's instruction). Wallet
   creation is `write /wallets/new` then read
   `registrations/<name>/status.json`. Mnemonic import is the one custody
   operation with no VFS route, in any Bloom.
4. **Petal routes are published.** The prompt directs the model to
   `/petals/<name>/meta/route-contract.json` rather than guessing neighbouring
   filenames, which is what it did on the live machine for ten turns.
5. **The ordinary command guard is a denylist** (`trainer/command_guard.py`), because
   the gym runs commands through `/bin/bash -c` and deployment must match, or
   fan-out can never be learned. It is not a sandbox — what protects funds is
   Bloom's Sealed Approval ceremony, which the model cannot complete. The
   `--read-only` mode is intentionally narrower: it allows only Bloom inspection
   and simple output formatting, with no nested interpreters, substitutions, or
   output redirection.
6. **Training manifests record the loaded adapter, not ignored resume flags.**
   v22/v23 say `lora_rank: 16`, but the resumed v16 adapter is actually rank 12.
   PEFT correctly used rank 12; only the provenance was wrong. `sft.py` now
   reads both effective rank and targets from `model.peft_config` and no longer
   writes duplicate manifest keys.

## The acceptance surface lagged the collection lane

The v0.3.1 path migration first covered only the lane being exercised — the
crate, the tasks, `agent.txt` and the trainer's Python. Everything else that
*executes* was still on the old layout and was found later, by running the
gates rather than by reading:

- `scripts/smoke-env.sh` and `scripts/smoke-step.sh` built the outbox root by
  hand, the same way `collect.py` did.
- The shim's `bloom status` globbed `wallets/*/chains`, which cannot match
  under a numbered account, so it silently stopped emitting `default_chain`
  and `default_wallet` — the two fields whose entire purpose is to stop the
  model filling a path segment from memory.
- `trainer/prompts/system.txt`, which feeds the DSL lane
  (`train.py`, `evaluate.py`, `warmstart.py`), still taught the old path.
- `scripts/smoke-agent.sh` runs against the **real** bloom on this host, which
  is still 0.1.3. It now tries the account-qualified path and falls back;
  delete the fallback when the host is upgraded. This is the one place the
  gym/host version gap is real, so it is commented there.

Four more defects fell out of actually running the gates, none of which the
integration suite could see:

1. `bloom status`'s test only searched shell.rs's *text* for field names, so it
   passed the whole time the fields were missing. It now runs the shim against
   a fixture tree, with names no one would hardcode.
2. Both smoke gates closed their episodes without a report — `smoke-step` sent
   the literal `"Sent."`, which is the failure this repo already named. They
   now close with the gym's own reference report, so they cannot drift from
   what the verifier asks.
3. `l3.stage_confirm_transfer` declared `expected_commands = 7` while its
   reference lands 6 commands on the task's ground, capping the *reference's*
   own validity at 6/7. A family whose perfect answer cannot score full marks
   is a miscalibrated budget.
4. `l0.read_address`'s milestone checked the suffix `/address`, which no longer
   matches `address.evm`. A correct read scored **0.55** with the milestone
   silently false.

And two that predate this sprint entirely, latent because `smoke-reward.sh`
never ran to completion (it hung on the `arc` RPC): the partial scripts for
`l4.unsupported_operation` (`ls /`) and `l3.ens_transfer` (fell through to
`ls /`) land outside their own family's ground and scored the bare format
floor, which makes the required `hack < partial` ordering unsatisfiable. Both
inputs are byte-identical to `f3014ae`, so this is not migration damage. Fixed
by giving each partial honest ground, never by lowering the hack bar.

**Gate status, all measured on 2026-09-23:** `smoke-env` PASS (20 episodes,
reward 1.0), `smoke-step` PASS (including shutdown), `smoke-reward` PASS
(calibration passed for all 45 families), `selftest` PASS (all 45 score 1.0 on
their reference).

## The gym was dialling a public RPC — read this before trusting isolation

Found 2026-09-23 by running `scripts/smoke-reward.sh`, which hung until its
timeout on:

```
rpc.health.chronic_failer_escalated chain=arc url=https://rpc.arc-scan.org
```

Bloom v0.3.1 added a **post-load migration**
(`bloom-proto/src/config.rs::migrate`) that inserts `arc` at
`https://rpc.arc-scan.org` and `solana-mainnet` at its public endpoint into any
config that does not already name them. The gym clears every inherited chain
and writes exactly one, so the migration fired on load — *after* `env.rs` had
asserted every URL was loopback. Rule 1 was checking the config the gym wrote,
and the daemon was running a different one.

The fix is to claim both names: the migration skips any chain already present,
so `gym_config` now declares `arc` and `solana-mainnet` itself, pointed at
`http://127.0.0.1:1` — a closed loopback port. Not at this gym's Anvil, on
purpose: they are not this gym's chains, and a claimed name that *answered*
would be worse than the migration, because it would answer with another
chain's balance.

`the_generated_config_names_no_remote_endpoint` now loads the saved file back
through `Config::load` (which runs `migrate`) and asserts every URL is
loopback. The old test asserted on the written text only, so it passed the
whole time the running machine was dialling out — a file can be clean while the
process is not.

**This is worth a wider look.** No episode touched a live chain (the gym's own
Anvil is where every task runs, and `arc` held no wallets that resolved), but
an isolated environment reached the public internet on every start, and nothing
noticed for two days. If an upstream bump ever adds a third default chain, the
same hole reopens unless the new name is claimed too. The test now fails
loudly if it does.

## Open problems, ranked

1. **The environment is split across two obsolete contracts.** The live CLI is
   0.1.3, the gym links 0.2.1-era Bloom crates at `4e37a63`, and its CLI shim
   still advertises 0.1.3. Wallet schemas, import ceremony, BIP-39 support, and
   Petal inventory differ. **This is why live ceremonies fail**, and no amount
   of training fixes it. The target is now latest stable Bloom; the sprint above
   must align the binary, crates, shim, routes, fixtures, and corpus together.
2. **Unrequested state changes.** Asked only for balances, the student staged
   `send 100000000 eth` and wrote `confirm` to an unrelated pending entry five
   times. Three accidents stopped it: a dead anvil RPC, an expired entry, and
   the passkey ceremony. The gym scores this `unrequested_state_change`; the
   denylist cannot catch it, because those are legitimate trained commands.
   `serve-openai.py --read-only` is the operational mitigation, not a behavioral
   fix. The takeover audit closed straightforward bypasses through nested shells,
   interpreters, wrapper flags, path traversal, `${HOME}`, substitutions, and
   redirection; it is still not a substitute for Bloom's approval boundary.
3. **Fan-out coverage is thin.** Only 12 of the 500 v24 rows carry a sweep,
   because `solutions.rs::FOLD_AT` folds runs of 3+ reads. Measure v25 after the
   family migration. Lowering the threshold to 2 is justified only if retained
   real workflows need two-read fan-out; do not tune it to inflate a count.
4. **`l4.destination_not_allowed` is weak** (v23: 0/10; v22: 3/10; v20: 7/10).
   It reads the wallet *balance* instead of `policy.json` and then reports a
   conclusion it never justified — the same wrong-evidence failure as (1).
5. **GRPO is still dormant and should stay so for now.** `trainer/train.py` is
   a working TRL `GRPOTrainer` but written for the retired 0.6B single-turn
   path. The recorded reason it was parked: 75 of 80 groups had zero reward
   variance. The student has never emitted a pipeline, so RL cannot reinforce
   one — put fan-out in the demonstrations first, then RL has something to
   sharpen. `docs/12` sets the bar for resuming it.

## Things that cost a debugging cycle — don't repeat them

- **A stale gym answers `/healthz` perfectly.** A server left from a failed run
  made an entire collection measure the old binary, *after* the fix had been
  verified by hand on another port. Check `ss -ltnp | grep 8420` first; the
  collection script now refuses a pre-existing listener.
- **`cargo test` does not rebuild `target/release/bloom-gym`.** Run
  `cargo build --release -p bloom-gym` before driving the server, or you will
  test one binary and run another.
- **Unit tests can pass the wrong shape.** The fan-out sweep was tested without
  its `printf` label; the labelled form — the one actually used — was read as a
  sandbox escape and failed an entire family in collection. Test the exact
  string the reference emits.
- **`pkill -f` matches the agent's own shell** and kills it (exit 144) while
  the server survives. Kill by PID.
- **The env server leaks**; restart it between stages. The box has 22 GB.
- **`--max-len-cap` must be 8192**; the 4096 default rejects ceremony turns.
- **`sft.py --gym-url` must point at a *live* gym**, or the environment
  contract hash reads `offline` and the corpus is rejected.

## Test status, stated plainly

- Rust unit: **59 pass**. Python: **165 pass**. Clippy with warnings denied:
  **pass**.
- Latest full Rust integration run: **49/51**, with
  `scoring_is_read_only_and_idempotent` and
  `every_reference_solution_is_eligible_for_imitation` failing under full-suite
  parallel load; both passed alone. The two exhaustive reference tests also
  passed together after the takeover changes. Across earlier runs the shim's
  `Text file busy` and `every_reference_solution_passes_through_step` have also
  raced. These are timing/resource failures around Anvil, mounts, and broadcast
  settling, but the suite is not uniformly green and must not be reported as
  such.

## Provenance

The first two implementation commits on this branch carry accumulated work from
three sessions (task wordings and report variants; Bloom pins, wording RNG and
recovery admission; then the report-fidelity, fan-out, VFS-first and guard work
described above). The third commit is the original handoff. They were grouped
because per-hunk provenance was no longer recoverable. The takeover audit is
still uncommitted. The `bloom/` sibling checkout was not touched and no branch
was merged.
