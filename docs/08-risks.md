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
