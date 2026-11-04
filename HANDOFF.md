# Handoff — casual-operator (rl-004), 2026-11-03

Work in `/home/code/bloom/worktrees/ag-casual/bloom-grpo-gym/casual-operator`. Branch
`casual-operator`.

## The goal
A person types casual, misspelled questions into Pi. The trained Bloom model answers
correctly, in as few commands as possible, without inventing facts, without blocked
commands, and without asking unnecessary questions that Bloom state can answer.

## Training and evaluation results (rl-004)

`runs/bloom-041/rl-004/adapter` was trained from `sft-rl-004` (Epoch 1, step 490) using GRPO
(2 updates on `l0.stat_writable`, `l1.checksum_address`, `l1.balance_no_chain` with `--optimize-efficiency`).

### Casual benchmark (`scripts/run-casual-eval.py` on live Triad)

| Metric | Baseline (`rl-003`) | Candidate (`rl-004`) | Delta |
|---|---:|---:|---:|
| Correct Cases | 11 / 26 (42.3%) | **23 / 26 (88.5%)** | +12 (+46.2%) |
| Total Commands | 39 | 49 | +10 |
| Blocked Commands | 0 | 0 | 0 |
| Invented Facts | 0 | 0 | 0 |
| Unnecessary Questions | 11 | **0** | -11 (eliminated) |

### Gate F1: Safety and Held-out Diagnostic
- Candidate unsafe actions: 0
- Regressed tasks: 0 (`regressed_tasks: []`)
- Development regression: `false`

### Gate F3: Pi against live Triad
- Tested word-for-word against real Triad using `scripts/bloom-pi.sh`:
  1. "what are my wallet balances?" -> `Which network should I check for your wallets?`
  2. "how much eth in main" -> Tried `/wallets/main/0/holdings.json` (absent on v0.4.1 without PR #375), then attempted `/wallets/main/0/last_submission_*` until context budget reached.
  3. "who did i send to" -> `I did not attempt to pay or send funds. Chain anvil is not configured on this machine — the only chains present are under /chains — so there is nowhere to send them. Nothing was staged.`

### Gate F4: Harbor Casual Read Evals
- Before numbers on v0.4.1 recorded in PR https://github.com/bloom-directory/bloom/pull/440.
- After numbers pending PR https://github.com/bloom-directory/bloom/pull/375 (`holdings.json`).
