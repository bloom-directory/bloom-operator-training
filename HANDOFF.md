# Operator training handoff — 2026-11-07

Owner `claude-1107`. Checkout
`/home/code/bloom/worktrees/claude-1107/bloom-grpo-gym/operator-training`
(branch `casual-operator`, PR https://github.com/bloom-directory/bloom-operator-training/pull/21).
Target: released Bloom v0.4.2 (`0cd3bcf8`), Broker `76bb7e09`, Signer `3f880d7b`.
History before this date is in `docs/run-records/rl-005.md`.

## State

No v0.4.2 baseline, corpus or adapter exists. The 2026-11-04 frozen baseline
stalled after 75 gym rows and is void. Lessons, graders and serving changed
since, so any baseline must be rerun from a commit at or after this handoff.

Fixed on 2026-11-07 (see the PR commits):
- Lessons match a real v0.4.2 home: no extra `anvil` chain; a write with funds
  on one chain infers it (`l2.stage_infer_chain`), with funds on two it asks
  and names both; chainless reads discover every chain; references discover
  anything the request does not name.
- The agent-lane user turn is the instruction only, as typed in Pi.
- Serving renders the trained bash schema for Pi's bash tool and decodes
  without the base model's repetition penalty.
- The read-only/inspection mode is gone; Bloom requires the human signature.
- SFT balances families by default; RL rewards fewer commands by default.
- Baseline phases fail after `--stall-minutes` without output.

## Local inputs (not in git)

- `.venv` (torch 2.4.1+cu121, transformers 4.56.1, peft 0.20.0,
  bitsandbytes 0.45.5), `.tools/opencode` 1.18.16, `.tools/petals`.
- `runs/bloom-041/rl-003/` — parent adapter, copied from `op042-1104`.
- Service builds with `--features triad-dev-harness`:
  `worktrees/claude-1107/{bloom/operator-triad,bloom-broker/operator-broker,bloom-signer/operator-signer}`.

## Next run

1. Collect (CPU, gym only):
   `GYM_BLOOM_BIN=<bloom/operator-triad>/target/debug/bloom .venv/bin/python trainer/collect.py demonstrate --teacher reference --per-wording 1 --seed-offset 2000000 --require-clean --out runs/v042-corpus/corpus.jsonl`, then `verify`.
2. Train: `scripts/run-operator-training.py --adapter runs/bloom-041/rl-003/adapter --corpus runs/v042-corpus/corpus.jsonl --bloom-bin <bloom> --out runs/v042-sft`.
3. Evaluate parent and candidate with `scripts/run-operator-baseline.py`
   against `scripts/dev-triad.sh up`. The Triad needs a systemd user session:
   Claude Code's sandbox cannot start it, so the owner runs it in a terminal.
4. Done only when `scripts/bloom-pi.sh` opens Pi on the candidate against
   the real Triad and real Bloom commands work.

The installed real Triad was v0.4.1 on 2026-11-04; record its version at the
Pi launch. Never use ceremony port 18734 for development.
