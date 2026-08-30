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
