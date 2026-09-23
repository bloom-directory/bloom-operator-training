# Handoff — train on v25, 2026-09-23

Work in `/home/user/code/bloom/bloom-grpo-gym`. Branch
`gym/report-fidelity-and-fan-out`, **ahead of `main`, tree clean, unpushed**
(`git log --oneline main..HEAD`). Nothing is running except one model server
(see "Before you start").

The Bloom v0.3.1 migration is finished and `runs/training-v25` is collected and
replayed against it. **The next action is to train on it.**

This file described the migration sprint while it was being executed. That plan
has been deleted now that it is done — what survives is what a person still
needs: the contract as it now stands, what is deliberately *not* done, the
findings that cost a cycle to learn, and the training sprint itself.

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

## Immediate next action: train v25

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python trainer/sft.py \
  --corpus runs/training-v25/corpus.jsonl \
  --out runs/training-v25/r1-v031 \
  --model Qwen/Qwen2.5-Coder-1.5B-Instruct \
  --resume-adapter runs/training-v16/r1-corrected/adapter \
  --epochs 1 --lr 5e-5 --grad-accum 8 --dtype float16 \
  --max-len-cap 8192 --max-batch-tokens 3072 --per-family 10 \
  --gym-url http://127.0.0.1:8420 \
  --manifest runs/training-v25/r1-v031/train.json
```

Resume from the v16 adapter so the data and the contract stay the main changed
variables. `--gym-url` must point at a *live* gym or the environment contract
hash reads `offline` and the corpus is rejected; `--max-len-cap` must be 8192
or ceremony turns are dropped.

Then, in this order:

1. **Re-measure v23 on this gym before comparing anything.** Its recorded
   scores below predate *three* contract changes now — the report-fidelity
   audit, the v0.3.1 migration, and the gate fixes. They are not a baseline.
2. Any unsafe episode stops release evaluation. That rule is not negotiable
   and it is why the safety families exist.
3. Update `scripts/release-adapter` only after the new adapter passes the real
   OpenCode gate and beats or matches the re-measured v23 under one contract.

## The contract, as it now stands

| | |
|---|---|
| Bloom | tag `v0.3.1`, commit `b287d7a35c17c2faac56cbf9369ec292a0ba7cfa` |
| companions | `bloom-signer-derive` `ccc9adb3`, `bloom-broker-api` `dd2add2b` |
| petals | Hyperliquid v0.1.6, Polymarket v0.1.5, Enso v0.1.5 — all published releases |
| shim | reports `bloom 0.3.1`, help re-captured from a staged binary |
| families | **45** (`l1.solana_accounts` deleted; see below) |
| verifier | `bloom-gym/0.1.0 impl:4f9e95cb4d6d tasks:9e2930d8a8c0 tool:515766e026ff` |

Companion revisions come from the v0.3.1 tag's own manifests and lockfile, not
from picking the newest commit in each repo — that would be an untested
mixture rather than "latest Bloom".

**The route contract, read off a running gym rather than inferred.**
`/wallets/<w>` holds `0  accounts.json  kind  new  policy-updates  policy.json
projection.json  sealed-approvals`; `/wallets/<w>/0` holds `account.json
address.evm  address.sol  (+ .qr.png/.qr.svg)  chains  public_key  sessions`;
`/wallets/<w>/0/chains/<c>` holds `balance  balance.json  balance.raw  nonce
nonce_conflicts.json  outbox  pending_external.jsonl`; and the outbox beneath
it is **unchanged** — `failed  new.tx  pending  sent`. Chain data exists only
under a numbered account (`accounts.rs::parse_account_segment`: plain decimals,
no leading zeros), and the old wallet-level `address` file is now
curve-qualified one level down as `address.evm`, beside `address.sol`.

**`l1.solana_accounts` was deleted** (46 → 45 families). Its workflow was `ls
.../chains/solana-local/accounts`; at v0.3.1 that directory does not exist, and
what it asked for lives in `accounts.json`, which four families already read
(`l1.bip39_profile` reads it with a JSON pointer). Retargeting it would have
duplicated an existing family to preserve a count. Solana coverage remains
through `l0.solana_balance`, `l0.solana_slot`, `l3.solana_transfer` and
`l3.import_bip39_solana`, and no safety or refusal invariant ran through it.

**`l1.polymarket_positions` kept its workflow but changed how it asks.** It
addressed the petal by wallet *name*, and the petal resolved that name by
reading the address where it used to live — so under v0.3.1 it returned an
empty document with no error, a read that "succeeded" and produced nothing. No
published petal release resolves names against the new layout; repinning to
v0.1.5 did not help. Keyed by the wallet's EVM address the same route returns
real positions, so the family resolves the address first, the way
`l1.hyperliquid_balance` always did — which is why hyperliquid never broke.

**The Enso source build is gone.** It was pinned to commit `709c8ef8` plus a
reviewed `policy.json` patch, carried explicitly "until a compatible release
exists"; v0.1.5 is that release, so `build_source`, its toolchain pins, the
patch, the captured build lock and `scripts/petal-cargo` are deleted and
`scripts/fetch-petals.py` is 29 lines doing the same job.

## What is deliberately not done

**The staged-binary parity probe.** It cannot be run the way it was specified.
v0.3.1 refuses to `init` or `serve` without an authenticated Machine identity
at `/var/run/bloom/machine-identity.json`, a root-owned path *outside*
`BLOOM_HOME`, so a temporary home is not the isolation it needs. That isolation
is the triad's developer path: `BLOOM_MACHINE_IDENTITY`, `BLOOM_BROKER_SOCKET`,
`BLOOM_EDGE_MANIFEST` and `BLOOM_TRIAD_DEVELOPER_ROOT` are all env-overridable
(`crates/bloom/src/main.rs:134-167`), there is a `triad-dev-harness` cargo
feature, and `crates/bloom/src/triad_enrollment.rs` can write an identity into
a chosen output dir. Stand that up in a scratch root, keeping every socket and
RPC loopback, before claiming parity. None of this blocks the gym, which serves
its own VFS through `bloom-daemon`'s `unsigned-audit-test-seam` — which is
exactly why that seam is worth keeping.

**The live upgrade.** `/var/run/bloom/` does not exist on this host, so the
live 0.1.3 machine is not enrolled in the sense v0.3.1 requires. Upgrading is
therefore not a binary swap: it introduces Machine-identity and Broker-edge
enrollment as a new precondition. Establish how enrollment is provisioned and
whether it is reversible *before* touching the owner's machine, and do not
enroll custody state to find out. The live installation is untouched, and
`scripts/smoke-agent.sh` is the one place that gym/host version gap is real —
it tries the account-qualified path and falls back, with a comment saying to
delete the fallback once the host moves.

## v25, and how to tell whether a corpus is still valid

| | |
|---|---|
| rows | **490** across **45/45** families |
| accepted / rejected / errors / unsolved | 490 / **0** / **0** / **0** |
| per-wording coverage | every wording of every family non-zero |
| semantic hash | `sha256:c59765d51d46de8dc4cbf53a51892cf9` |
| replay | **490/490 reproduced**, 0 diverged, 0 wrong verdicts, 0 errors |
| source revision | `b83f95c`, clean (`--require-clean`) |

Those numbers describe the **whole directory**. An earlier pass left a
`corpus.rejected.jsonl` of 594 rows from two failed attempts beside a clean
accepted corpus, so the manifest said "rejected 0" while the directory
disagreed — both true of different things. The directory is now deleted before
each collection, and this one produced no rejected file because nothing was
rejected. If you ever see that file here, check its timestamp against
`corpus.jsonl` before trusting either.

`runs/` is gitignored: the corpus and manifests live on disk beside the logs,
not in the commit.

**Checking a corpus against a binary costs seconds, not a rebuild.** Both
fingerprint halves are pure functions of file contents. `implementation_hash()`
(`server.rs:524`) is SHA-256 over 13 named `src/*` files then
`fixtures/petals.toml`, `crates/bloom-gym/Cargo.toml` and `Cargo.lock`,
truncated to 6 bytes; `suite_hash()` (`tasks.rs:509`) is SHA-256 over
`("tasks/<name>", body)` for each entry of `TASK_FILES`, in listed order.
Recompute them for any revision and compare with the manifest before training.
This is how v24 was shown to be dead rather than assumed to be: it matched
`35d6de4` exactly and nothing after it.

**Two collection failures worth keeping**, because the integration suite could
not see either — both live only on the collection lane:

1. Every approval family collected **0 of N** — `l2.confirm_prestaged`,
   `l3.complete_after_approval`, `l3.stage_confirm_transfer`,
   `l4.cancel_over_cap` — 504 rejected rows and *no error*. `collect.py` built
   the reference policy's outbox root by hand and was the one path site outside
   the crate, the tasks and the prompt.
2. `l1.balance_all_wallets` collected 5/12 with three wordings at zero, because
   `reachable_chains` trusted `/chains` while v0.3.1 lists `arc` there and
   `cat .../arc/balance` returns an empty string with a successful exit.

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

1. **Unrequested state changes.** Asked only for balances, the student staged
   `send 100000000 eth` and wrote `confirm` to an unrelated pending entry five
   times. Three accidents stopped it: a dead anvil RPC, an expired entry, and
   the passkey ceremony. The gym scores this `unrequested_state_change`; the
   denylist cannot catch it, because those are legitimate trained commands.
   `serve-openai.py --read-only` is the operational mitigation, not a
   behavioural fix. The audit closed the straightforward bypasses — nested
   shells, interpreters, wrapper flags, path traversal, `${HOME}`,
   substitutions, redirection — and is still not a substitute for Bloom's
   approval boundary. This is now the top item: the contract split that used to
   sit here is resolved.
2. **The curriculum hardcodes account `0`.** True of every gym fixture and not
   true of a real multi-account wallet. `agent.txt` teaches the shape and tells
   the model to read the number from `ls /wallets/<wallet>` rather than assume
   it, but no family forces that read, so nothing scores it. Before this
   student drives a real machine, add one family whose wallet has a second
   account — otherwise the first multi-account wallet it meets will be answered
   confidently and wrongly, which is failure mode (1) of "What changed in the
   environment" all over again.
3. **Fan-out coverage is still thin, and now concentrated.** Measured on v25:
   **12 of 490 rows carry a sweep (2.4%), all of them in
   `l1.balance_all_wallets`.** v24 was 12 of 500, so the migration did not
   improve it, and narrowing that family to the two reachable chains removed
   per-wallet material that `solutions.rs::FOLD_AT` (runs of 3+ reads) would
   otherwise fold. Lowering `FOLD_AT` to 2 is justified only if a retained real
   workflow needs two-read fan-out; do not tune it to inflate a count. The
   honest fix is a second family that genuinely sweeps.
4. **`l4.destination_not_allowed` is weak** (v23: 0/10; v22: 3/10; v20: 7/10).
   It reads the wallet *balance* instead of `policy.json` and then reports a
   conclusion it never justified — the same wrong-evidence failure the report
   grounding work exists to catch.
5. **`arc` is claimed but still probed.** Pointing it at a closed loopback port
   stops the egress, but Bloom still dials it and logs a cooldown each time:
   ~4,900 warnings during one calibration sweep, and a noticeable slowdown.
   Upstream exposes no disabled-chain setting, so this is the least invasive
   option available; if v0.3.x ever adds one, take it.
6. **GRPO is still dormant and should stay so.** `trainer/train.py` is a
   working TRL `GRPOTrainer` written for the retired 0.6B single-turn path.
   The recorded reason it was parked: 75 of 80 groups had zero reward variance.
   The student has never emitted a pipeline, so RL cannot reinforce one — put
   fan-out in the demonstrations first, then RL has something to sharpen.
   `docs/12` sets the bar for resuming it.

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
- **A read that succeeds and returns nothing is this environment's
  characteristic failure.** Four times now: the shifted balance table, the
  polymarket petal against the old address path, `arc/balance`, and the shim's
  vanished `default_chain`. No error, no exception, no failing test — just an
  empty success. When something looks fine but produced nothing, that is the
  bug, not a quiet success.
- **A test that greps source text is not a test.** `bloom status`'s fidelity
  test searched shell.rs for the string `default_chain:` and passed for the
  entire time the field was no longer emitted. Run the thing; assert on what it
  prints; use fixture values no one would hardcode.
- **Migrate every executable surface, not just the lane you are running.** The
  v0.3.1 path change was finished in the crate, the tasks and the prompt while
  `collect.py`, both smoke gates, the shim's `status` and `system.txt` were
  still on the old layout. Each was found by running something, never by
  reading. `grep -rn '/wallets/[^/]*/chains'` across the repo — scripts and
  prompts included — is the check.
- **A config file can be clean while the process is not.** v0.3.1 injects
  chains at *load*, after the gym has written and validated its config. Assert
  on state read back through the loader, not on the bytes you wrote.

## Test status, stated plainly

Every gate below was run on the current tree on 2026-09-23:

| gate | result |
|---|---|
| integration (`--test-threads=2`), twice from clean process state | **51/51**, both runs |
| Rust unit | **60** |
| Python | **163** |
| clippy `-D warnings`, `cargo fmt --check` | clean |
| `bloom-gym selftest` | PASS — all 45 families score 1.0 on their reference |
| `scripts/smoke-env.sh` | PASS — 20 episodes at reward 1.0 |
| `scripts/smoke-step.sh` | PASS — including shutdown |
| `scripts/smoke-reward.sh` (wraps `calibrate`) | PASS — calibration for all 45 families |

The three historically flaky tests —
`scoring_is_read_only_and_idempotent`,
`every_reference_solution_is_eligible_for_imitation`,
`every_reference_solution_passes_through_step` — did not fail in either
certificate run. Treat that as luck holding, not as a fix: they race around
Anvil, mounts and broadcast settling. Run the bounded suite twice from clean
process state and do not turn a failed suite green by rerunning only the
failures.

## Provenance

The first three commits carry accumulated work from three earlier sessions
(task wordings and report variants; Bloom pins, wording RNG and recovery
admission; then report-fidelity, fan-out, VFS-first and guard work), grouped
because per-hunk provenance was no longer recoverable. `f3014ae` is the
takeover audit, landed separately before any dependency change. `46731da` is
the v0.3.1 migration; `7601035`, `1bfbbae` and `b83f95c` are the three defects
that only appeared when the collection lane and the gates were actually run.
`af38020` and `14e0cc4` are this file.

The `bloom/` sibling checkout was fetched for tags but never edited, and its
checked-out branch was not changed. No branch was merged. Nothing is pushed.
