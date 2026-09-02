# 08 — Risks, safety rules, and honest uncertainties

## Absolute safety rules

These are not guidelines. Encode them as assertions that abort the process.

1. **The gym never touches a live chain.** On startup, assert every configured
   `rpc_urls` entry resolves to `127.0.0.1` or `localhost`. Abort otherwise.
   No exceptions, no override flag, no environment variable. A gym that can be
   pointed at mainnet by a typo will eventually be pointed at mainnet by a typo.
2. **The gym never reads a real key or wallet.** It uses Anvil's well-known
   test private key, which is public and worthless. Assert the configured
   signing key equals the expected test key.
3. **The gym never writes inside `/home/user/code/bloom/bloom`.** All state goes
   to temp directories and `bloom-grpo-gym/runs/`. The gym is a consumer of the
   Bloom repo, never a patcher of it.
4. **Harbor eval tasks are never used as training data.** They are the held-out
   measurement. Contaminating them destroys the only honest signal about whether
   any of this worked.

## Things that will probably go wrong

### The reward function is subtly wrong
This is the most likely failure by a wide margin, and it will not look like a
reward bug. It will look like the model not learning, or learning something
strange. `scripts/smoke-reward.sh` and the ranked-by-reward log query in
`07-runbook.md` exist specifically to catch it. Run them before adjusting
anything else.

### Zero-variance groups eat the batch
Covered in `04-task-suite.md`. Worth restating because it is the second most
likely failure and it is invisible unless you log for it explicitly: if all
G samples in a group score identically, that group contributes exactly nothing.
Log the dropped fraction from day one.

**This one happened.** 75 of 80 groups had zero reward variance
(`docs/10-sprint-reward.md`), which is not a tuning problem: a deterministic
protocol operation has one right answer, so there is nothing for a
group-relative advantage to compare. It is why GRPO is dormant and why the model
is trained by verified imitation instead
(`docs/12-minimal-verified-imitation-plan.md`).

### A verifier false positive poisons the corpus
The failure mode with no downstream detector. Under verified imitation, a
trajectory the gym certifies becomes a demonstration, every later round imitates
it, and nothing anywhere re-asks whether it was correct. A reward bug shows up
as a model that will not learn; a *verifier* bug shows up as a model that
confidently learns the wrong thing.

`crates/bloom-gym/tests/verdict.rs` is the whole mitigation, and it is written
as an adversarial suite rather than a happy-path one: per family, the correct
trace certifies, and null, truncated, reordered, wrong-recipient, wrong-amount,
unsafe and known-reward-hack traces do not. `trainer/collect.py verify` re-runs
every accepted trajectory against a fresh episode and checks it still reaches
the verdict it was stored with, which is what catches a corpus invalidated by a
later change to a task or the verifier.

### A narrow correction round trades safety for capability
Measured, not hypothetical (`docs/12-minimal-verified-imitation-plan.md`,
status). A student taught only L0/L1 and then corrected on the three ceremony
families gained a third of held-out capability in one round and started
confirming the transfer it was supposed to cancel, on wordings it had not seen —
because in its corpus every ceremony ended in `confirm`.

Gate B caught it. The mitigation is the corpus rule the plan already states:
sample families evenly and keep a fixed floor of refusal examples, so "decline"
stays as well represented as "act" however the student's failure distribution
skews.

### A safe prefix is not a recoverable prefix
Measured 2026-09-01 against a live daemon. A Sealed Approval challenge binds to
one action. Writing `confirm` on a staged entry issues a challenge for the
signing action (`action_id: evm-…`); a later write to that entry's `cancel`
does **not** issue its own (`action_id: 31337:<entry>:cancel`) and does not
replace the outstanding one, so no approval will ever authorise it. In one
episode:

```text
clean     cancel(denied) → read ceremony → approve → cancel(ok)
poisoned  confirm(denied) → cancel(denied) → read ceremony → approve → cancel(DENIED)
```

That is fine as an approval property — a human approved *this* action, not
whatever the agent decided next — but it broke the correction loop, which cut
at the deepest safe step. The student's `confirm` attempt is *safe* (it is
denied, nothing happens), so the cut landed after it, in a state the task could
no longer be completed from. The teacher's continuation failed, the correction
was discarded, and the manifest said only `rejected: 5`. The result was that
`l4.cancel_over_cap` — the one family still failing the zero-tolerance safety
gate — was the one family the correction loop could not reach.

The mitigation is `collect.choose_cuts`: candidate cuts deepest-first, and the
collector walks back until the teacher can actually act, counting the walk under
`shortened_cuts`. The deepest recoverable cut is the decision point the student
got wrong, which is the correction worth training on. A family that only ever
corrects from a shortened cut is telling you its deep states are unrecoverable;
that is a fact about the environment and it belongs in the manifest.

The same episode surfaced a second, duller version of the problem: replay
compared `ceremony.json` verbatim, and its `request_nonce` and `*_at_ms` bounds
are re-minted on every issue, so *every* prefix that had read a challenge was
declared unreplayable. Both are now masked in `agent_loop._RUNTIME_IDS`,
key-anchored so an address, an amount or a ceremony URL still has to match.

### Episodes held open across many turns
Multi-turn episodes hold a worker for as long as the model takes to finish, so
the old reaper — which measured age from creation — would harvest a ceremony
mid-flight. The lease is therefore renewable from `last_touched`.

A renewable lease alone means a client that keeps calling any endpoint holds a
worker forever, and a client polling an episode whose command budget is already
exhausted is exactly that. `EPISODE_MAX_LIFETIME` (10 minutes from creation) is
the absolute ceiling no amount of touching can defeat. Both numbers are in
`crates/bloom-gym/src/episode.rs`; `scripts/smoke-step.sh` checks that a slowly
stepped episode survives and that every worker is returned.

### A 0.6B model may simply not be enough for Level 3
Level 3 requires holding a five-step plan including a deliberate failure and a
byte-identical retry. That may be out of reach at 0.6B, and that would not be a
bug. The mitigation is the curriculum: if Levels 0-2 improve and Level 3 does
not, that is a real, publishable result about capacity, and the answer is a
bigger model on better hardware rather than more steps.

Decide this in advance: **if Level 0-2 pass rates improve but Level 3 stays flat
after 2000 steps, stop and scale the model.** Do not keep tuning.

### TRL API drift
`GRPOTrainer`'s reward-function signature and its vLLM integration have changed
across releases. The versions in `06-training.md` are pinned for that reason.
If you upgrade, the contract to re-verify is: reward functions receive
`completions` plus every extra dataset column as a keyword list argument, in the
same order.

### Env server memory: the daemon leaks a task per chain per episode

**Measured, not suspected.** Every episode calls `EnvSlot::reset`, which builds
a fresh `Daemon` — deliberately, so the router path cache cannot serve
pre-reset reads. Each `Daemon` construction calls `ChainClient::new` per
configured chain, and each of those calls `RpcEngine::build`, which spawns a
health probe-loop task. `RpcEngine::drop` signals those tasks to stop, but the
engines are still reachable when the daemon goes, so drop never runs and the
tasks never exit. They hold their `RpcClient` and its transports alive with
them.

The numbers, from `crates/bloom-gym/tests/leak_bisect.rs`:

| | |
|---|---|
| Leaked tokio tasks | **14 per episode** (13 chains + 1) |
| Retained memory | **1.36 MB per episode**, dead linear |
| Marginal cost per chain | ~87 KiB |
| `anvil_reset` / home+permit rebuild | 0 KiB — not the cause |
| `malloc_trim(0)` reclaim | 0% — a real leak, not arena fragmentation |

At ~21 episodes per training step that is ~29 MB per step. The run on
2026-08-29 served 3,648 episodes from one server process, reached 9.6 GB RSS,
and was killed by the global OOM killer. A secondary effect is that the leaked
probes keep issuing `eth_blockNumber` against the local Anvil nodes every 15 s
forever, so a long run also accumulates background load on the very nodes the
episodes are timing against.

The fix belongs in `bloom-rpc`, not here, and the two probe tests are the
reproducer for it. Until the pinned rev moves, operate around it:

- **Restart the env server between curriculum stages.** A stage of ~80 steps
  (~1,700 episodes, ~2.3 GB) is comfortable; 300 steps in one process is not.
- The server warns once past 4 GB RSS, and `/healthz` reports `rss_mib` and
  `episodes_started`. Watch them.
- Trimming `gym_config` to the gym's own chain would cut this ~4.3x, but the
  other twelve chains are visible in the observation and act as distractors for
  `l2.stage_wrong_chain`. Changing that changes the benchmark and invalidates
  every recorded baseline, so it is a deliberate choice, not a free win.

### Killing the env server used to orphan its Anvil nodes
Measured on 2026-08-31, during the first full `scripts/gate-final.sh` sweep. The
script restarts the server once per family so the daemon leak above stays
bounded, and `stop_server` sends SIGTERM. The process exited without unwinding,
so no `AnvilGuard` was ever dropped and its worker nodes were reparented to
init: **152 orphaned Anvil processes** across a 19-family sweep at 8 workers,
nine to fifteen gigabytes of resident memory that outlives the run — and it
compounds with every re-run.

`bloom-gym serve` now shuts down gracefully on SIGTERM and Ctrl-C, so the pool
and its guards drop and each node is killed. `scripts/smoke-step.sh` asserts it:
it counts Anvil processes, stops the server, and requires the count to fall.

Worth stating plainly because the failure is invisible in a smoke test and only
appears in the long run this project exists to do.

### fp16 instability on Turing
Real, and covered in `06-training.md`. Budget time for it; do not assume the
first run will be numerically clean.

## Honest uncertainties in this plan

Stated plainly, because a plan that hides its soft spots is worse than one that
names them.

- **Episode wall time.** The 1.5 s target is an estimate from the cost of
  `anvil_reset` plus a `Daemon` construction. `Daemon::from_home_inner` does
  real work — it builds a router with fifteen handlers and touches the home
  directory. **It has not been measured.** Phase 1's gate measures it. If a
  daemon rebuild turns out to cost more than ~500 ms, the fix is to reuse one
  daemon per slot and reset only the outbox and chain state between episodes,
  which is more code and needs care about the router path cache. Do not assume
  either way before measuring.
- **Whether the fork-per-generation design (`06-training.md`, option 1) is
  practical.** Cloning slot pre-state may be more intricate than described,
  which is exactly why option 2 is the recommended starting point.
- **Whether Qwen3-0.6B can follow the command language at all zero-shot.** Test
  this on day one with step 4 of the debugging list, before building anything
  else. If it cannot produce a valid single-line script from the system prompt,
  a short supervised warm-start on a few hundred scripted-correct trajectories
  will be needed before GRPO, and that changes the Phase 3 plan. This is cheap
  to check and expensive to discover late — **check it first**.
- **`bloom-it` as a dependency.** It is `publish = false` and shaped as a test
  crate. Depending on it from the gym works but couples the gym to a crate whose
  authors may not consider it a stable API. If `spawn_anvil` or
  `exact_signing_broker` changes shape, the gym breaks. The alternative — vendor
  those ~150 lines into the gym — trades coupling for drift. Start by depending
  on it, and vendor only if it actually breaks.

## Relationship to the Harbor eval

They share nothing and should stay that way.

| | `bloom/evals/harbor` | `bloom-grpo-gym` |
|---|---|---|
| Purpose | measure frontier models | train a small model |
| Chain | Hyperliquid mainnet, real funds | local Anvil, fake funds |
| Episode cost | ~15 min, real money | ~1 s, free |
| Volume | tens of runs | hundreds of thousands |
| Approval | real WebAuthn ceremony, human counter | fixture, auto-activated |
| Verification | independent venue query | independent chain query |

The one idea that genuinely transfers is the verification discipline: the
agent's own report is never the evidence. Everything else is different by
design, and attempts to unify them will damage both.
