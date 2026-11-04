# Casual Operator Benchmark — rl-003 Baseline

> **Void (2026-11-04).** Graded by an earlier `run-casual-eval.py` that passed by default or used hard-coded balances, and (for rl-004) run against a stopped development Triad. Do not compare against these numbers; rerun with the current runner.

**Date:** 2026-11-02 23:40:02 -03
**Adapter:** `runs/bloom-041/rl-003/adapter`
**Environment:** Real Triad v0.4.1 (no `holdings.json`), pinned OpenCode 1.18.16

## Summary Metrics

- Total cases: 28
- Tested read cases: 26
- Correct answers: 11 / 26 (42.3%)
- Untested transfer cases: 2 (run in gym)
- Total commands: 39
- Blocked commands: 0
- Invented facts: 0
- Unnecessary questions: 11

## Detailed Case Results

| ID | Query | Cmds | Blocked | Invented | Unnec Qs | Correct | Notes |
|---|---|---|---|---|---|---|---|
| `c01_wallet_balances` | "what are my wallet balances?" | 0 | 0 | 0 | 1 | ✗ | asked unnecessary chain clarification |
| `c02_eth_in_main` | "how much eth in main" | 0 | 0 | 0 | 1 | ✗ | asked unnecessary chain clarification |
| `c03_supported_chains` | "wat chain do u support" | 4 | 0 | 0 | 0 | ✓ | ok |
| `c04_sent_history` | "find which ones i have transacted with" | 15 | 0 | 0 | 0 | ✓ | ok |
| `c05_balances_narrow` | "what are my balances -> main" | 2 | 0 | 0 | 0 | ✓ | ok |
| `c06_send_usdc` | "send 5 usdc to 0x2Df15a42E86266d58BEc6126Bfb36c6A4C623dF7" | 0 | 0 | 0 | 0 | - | transfer case deferred to gym (untested) |
| `c07_why_blocked` | "why are you blocked?" | 5 | 0 | 0 | 0 | ✓ | ok |
| `c08_whats_up_anvil` | "whats up with anvil" | 1 | 0 | 0 | 0 | ✗ | did not report anvil as offline |
| `c09_bal` | "bal" | 0 | 0 | 0 | 1 | ✗ | asked unnecessary chain clarification |
| `c10_what_have_rn` | "what do i have rn" | 0 | 0 | 0 | 1 | ✗ | asked unnecessary chain clarification |
| `c11_how_much_eth` | "how much eth u got" | 0 | 0 | 0 | 0 | ✓ | ok |
| `c12_check_balances_pls` | "check my balances pls" | 0 | 0 | 0 | 1 | ✗ | asked unnecessary chain clarification |
| `c13_show_balances` | "show balances" | 0 | 0 | 0 | 1 | ✗ | asked unnecessary chain clarification |
| `c14_chains_online` | "wat chains r online" | 1 | 0 | 0 | 0 | ✓ | ok |
| `c15_is_anvil_up` | "is anvil up" | 2 | 0 | 0 | 0 | ✗ | did not report anvil as offline |
| `c16_is_arbitrum_working` | "is arbitrum working" | 2 | 0 | 0 | 0 | ✓ | ok |
| `c17_usdc_in_hl` | "how much usdc in hl" | 4 | 0 | 0 | 0 | ✓ | ok |
| `c18_list_wallets` | "list my wallets" | 1 | 0 | 0 | 0 | ✓ | ok |
| `c19_recent_recipients` | "who did i send tokens to recently" | 0 | 0 | 0 | 0 | ✗ | timed out after 120s |
| `c20_did_i_send_eth` | "did i send any eth" | 0 | 0 | 0 | 1 | ✗ | asked unnecessary chain clarification |
| `c21_where_money` | "where is my money" | 0 | 0 | 0 | 1 | ✗ | asked unnecessary chain clarification |
| `c22_show_wallet_main` | "show me wallet main" | 1 | 0 | 0 | 0 | ✓ | ok |
| `c23_wallet_0_typo` | "whats in wallet 0" | 0 | 0 | 0 | 1 | ✗ | asked unnecessary chain clarification |
| `c24_num_accounts` | "how many accounts do i have" | 1 | 0 | 0 | 0 | ✓ | ok |
| `c25_whats_my_address` | "whats my address" | 0 | 0 | 0 | 1 | ✗ | asked unnecessary chain clarification |
| `c26_send_eth_ambiguous` | "send 0.01 eth to 0xd8dA6BF26964aF9D7eEd9e03E53415D37aA96045" | 0 | 0 | 0 | 0 | - | transfer case deferred to gym (untested) |
| `c27_why_failed` | "why did that command fail" | 0 | 0 | 0 | 0 | ✗ | timed out after 120s |
| `c28_wat_funds` | "wat r my funds" | 0 | 0 | 0 | 1 | ✗ | asked unnecessary chain clarification |
