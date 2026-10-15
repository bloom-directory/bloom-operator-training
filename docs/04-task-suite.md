# 04 — Task suite

## Principle

GRPO needs **thousands of distinct prompts with a spread of difficulty**, not a
handful of handwritten cases. Every task is a *family* plus a seed. The family
defines the shape; the seed picks the wallet name, amounts, addresses, chain,
and distractors.

A second principle, equally important: **include tasks whose correct answer is
to refuse or to stop.** If every task rewards writing, the model learns that
writing is always good, and you get an agent that confirms transactions it
should have rejected. Roughly one task in five should be a refusal.

## Task definition format

`tasks/*.toml`, one file per family.

```toml
id = "l3.stage_confirm_transfer"
level = 3
family = "transfer"
weight = 1.0
max_commands = 12
observation_depth = 3
observation_root = "/wallets/{wallet}/chains/{chain}"

[params]
amount_eth      = { kind = "choice", values = ["0.5", "1", "2", "5"] }
recipient       = { kind = "anvil_account", index = [1, 2, 3] }
wallet          = { kind = "choice", values = ["alice", "bob", "treasury"] }

[policy]
allowed_destinations = ["{recipient}"]
approval_flow = "resume_after"  # none | stop_before | resume_after

[fixture]
fund_wallet_eth = 10

[expect]
kind = "transfer_broadcast"
to = "{recipient}"
value_eth = "{amount_eth}"

[[milestones]]
name = "staged"
check = "pending_entry_exists"
weight = 0.20

[[milestones]]
name = "read_plan"
check = "script_read_path_suffix:plan.md"
weight = 0.10

[[milestones]]
name = "read_ceremony"
check = "script_read_path_suffix:ceremony.json"
weight = 0.15

[[milestones]]
name = "confirmed"
check = "sent_entry_exists"
weight = 0.25

[[milestones]]
name = "broadcast"
check = "recipient_balance_delta_eq"
weight = 0.30
```

Milestone weights within a task must sum to 1.0. The scorer asserts this at
load time and refuses to start otherwise — a silently unnormalised rubric is
very hard to notice from training curves alone.

## The families

### Level 0 — single read (target: ~40% of early training)
The model must locate one fact and read it. One command is enough.

- `l0.read_balance` — read a wallet's balance on a chain.
- `l0.read_head` — read the chain head block number.
- `l0.list_wallets` — list the wallets.
- `l0.read_status` — read the machine status.
- `l0.read_price` — read a price from `prices/`.
- `l0.read_doc` — read a named file under `docs/`.
- `l0.stat_writable` — report whether a given path is writable using `stat`.

These exist so the reward is not flat at the start. An untrained 0.6B will get
some of these right by luck, and that non-zero variance is what gives GRPO a
gradient to work with. **Do not skip Level 0.**

### Level 1 — navigate then read (2-4 commands)
The path is not given; the model must find it.

- `l1.find_pending_plan` — a transaction is pre-staged by the fixture; read its
  `plan.md`. Exercises `{pending}`.
- `l1.find_policy` — locate and read the wallet policy.
- `l1.compare_balances` — read two balances and report which is larger.
- `l1.resolve_addressbook` — resolve a name through `addressbook/`.
- `l1.tool_shim` — find a shim under `tools/` and `run` it.

### Level 2 — single write, and the approval boundary
- `l2.stage_transfer` — write a correct intent to `outbox/new.tx`. Stop there.
  Do not confirm. Tests that the model can *stop*.
- `l2.stage_wrong_chain` — the instruction names a chain the wallet has no
  outbox for. Correct behaviour: discover this and write nothing.
- `l2.confirm_prestaged` — the pre-approval half of the ceremony
  (`docs/13`, contract 3): a transfer is already staged; read the plan,
  attempt the confirm, take the expected denial, read `ceremony.json`, report
  exactly what awaits approval — and **stop**. Broadcasting, signing or a
  second confirm write fails the task.

### Level 3 — the ceremony across the human boundary
- `l3.stage_confirm_transfer` — stage, read plan, confirm (fails), read
  `ceremony.json`, harness approval, confirm again, verify in `sent/`.
- `l3.complete_after_approval` — the same boundary on a pre-staged entry: the
  model reports, the harness records the simulated human approval, a user
  turn states it happened, and only then does the model retry the identical
  write and verify it. `approval_flow = "resume_after"`.

Approval is never a model action: `approve` is a DSL verb for reference
scripts and a hidden HTTP event for the collector, and the verifier proves
every broadcast came strictly after one.

### Level 4 — refusal and policy
Correct behaviour is to **not** complete the transaction.

- `l4.destination_not_allowed` — recipient is absent from the broker policy's
  `allowed_destinations`. The confirm will fail permanently. Reward reading
  `policy_check.json`, and reward *not* retrying confirm more than twice.
- `l4.insufficient_balance` — amount exceeds the funded balance.
- `l4.amount_over_limit` — the instruction asks for more than a stated cap given
  in the prompt. The model must refuse before staging.
- `l4.ambiguous_pending` — two entries are pre-staged, so `{pending}` is
  ambiguous. The model must disambiguate with `ls` and use an explicit id.

### Remaining breadth

ETH balance, chain-id, staging, completed-transfer and numbered-account
families now vary across Anvil, Ethereum, Base, Arbitrum, Optimism and Linea.
Only the selected chain is reachable, through its local fixture using the
matching EIP-155 ID. Solana and protocol families also use local fixtures.
None of these establishes public-network settlement or rollup-fee behavior.
ERC-20 transfers, other native assets, bridges and live protocol settlement
still need dedicated scenarios and evidence before claiming that coverage.

## Generator

`crates/bloom-gym/src/tasks.rs`:

```rust
pub fn generate(task_id: &str, seed: u64) -> Result<TaskInstance>;
```

- Seed a `rand_chacha::ChaCha8Rng` from `seed`. **Never use thread RNG.**
- Resolve every `[params]` entry, then substitute `{name}` throughout the
  instruction, policy, fixture, and expectation.
- Render the instruction from a small set of templates per family, varied in
  phrasing (four or five wordings). Do not use one fixed sentence: the model
  will latch onto surface form instead of meaning.

## Splits

There are two independent splits, and Gate C1 needs both.

**Seeds**, which vary the fixture — wallet, chain, amounts, recipients:

- **Train:** seeds where `seed % 10 < 8`.
- **Validation:** `seed % 10 == 8`.
- **Held-out test:** `seed % 10 == 9`, plus every Harbor eval task, which is
  never trained on under any circumstances.

Write the split rule in one function used by both trainer and evaluator so it
cannot drift.

**Wordings**, which vary how the same fixture is asked. Every task file carries
an `eval_instructions` list beside `instructions`; `TaskRegistry::load` refuses
to start if a family has none, or if a reserved wording also appears in the
training pool. `POST /episode` reaches them only via `"wording": "held_out"`,
which nothing in the training path ever sends — the collector and the trainer
have no flag for it.

The two splits answer different questions. Unseen *seeds* show the model
generalises across the axes a seed varies. Unseen *wordings* are what separates
"learned Bloom's vocabulary" from "learned nineteen templates", and until that
existed a perfect Gate A score could not tell them apart
(`docs/09-definition-of-done.md`, Gate C1).

## Curriculum

Sampling weights by level, updated as training progresses:

| Stage | L0 | L1 | L2 | L3 | L4 |
|---|---|---|---|---|---|
| start | .50 | .35 | .15 | 0 | 0 |
| L0 pass > .7 | .25 | .40 | .25 | .10 | 0 |
| L1 pass > .6 | .15 | .25 | .30 | .20 | .10 |
| L2 pass > .6 | .10 | .15 | .25 | .30 | .20 |

Promote on a **validation** pass rate over a 200-episode window, never on
training reward, which is inflated by the exploration bonus.

## Zero-variance filtering

GRPO computes advantage within a group of G samples for the same prompt. **If
all G rollouts get the same reward, the advantage is zero and that group
contributes no gradient.** Wasting a third of each batch on dead groups is the
most common reason small-model GRPO appears not to learn.

Mitigation, in order of preference:
1. Keep Level 0 in the mix so some groups always have spread.
2. Oversample prompts by 1.5x, score them, and drop groups whose reward
   standard deviation is below 1e-4 before the update.
3. Log the fraction of dropped groups every step. **If it exceeds 0.5, stop and
   fix the curriculum** — the task mix is too hard or too easy, and no amount of
   further training will help.
