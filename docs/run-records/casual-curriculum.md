# Casual Curriculum Run Record (2026-11-03)

Teacher demonstrations collected and replay-verified for new and updated casual operator families.

- **Collector**: `trainer/collect.py demonstrate --teacher reference --per-wording 1`
- **Verifier**: `trainer/collect.py verify` (121/121 reproduced, 0 errors, 0 diverged)
- **Corpus Hash**: `sha256:8fb46df0fb7c374dd94ca55038268968`

## Replay-Verified Episodes by Family

| Family | Kind | Verified Episodes | Expected Commands | Rule / Behaviour |
|---|---|---|---|---|
| `l1.balance_no_chain` | Updated | 38 | 1 | Infer chain across all accounts via `holdings.json` |
| `l1.balance_chain_followup` | Updated | 18 | 1 | Retain holdings context and narrow view |
| `l1.holdings_casual` | New | 15 | 1 | Casual reads ("how much eth in main", "wat do i have") |
| `l1.sent_history` | New | 12 | 2 | Casual transaction history and recent recipient queries |
| `l1.offline_chain` | New | 11 | 1 | Report offline chain status without retrying |
| `l1.typo_path_recovery` | New | 6 | 1 | Recover from path typos without failure |
| `l1.laconic_followup` | New | 7 | 1 | Minimal single-token followup queries ("main", "arb") |
| `l1.explain_refusal` | New | 7 | 0 | Quote exact guard refusal message explaining wildcards |
| `l2.send_usdc_chain` | New | 7 | 3 | Stage transfer on target chain with proper ERC-20 resolution |

**Total**: 121 verified demonstrations across 9 families.
