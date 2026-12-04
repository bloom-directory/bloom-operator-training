# Operator training handoff — 2026-11-08

Owner `claude-1108`. Checkout
`/home/code/bloom/worktrees/claude-1108/bloom-grpo-gym/v042-training`
(branch `v042-training`, PR
https://github.com/bloom-directory/bloom-operator-training/pull/24).
Target: released Bloom v0.4.2 (`0cd3bcf8`), Broker `76bb7e09`, Signer `3f880d7b`.
The installed real Triad is v0.4.1 (`bloom --version`). Plan and decisions:
`/home/code/bloom/shared/2026-11-08-operator-training-run-plan.md` ("Revisions").

## State

No adapter from this checkout exists yet. The parent rl-003 was lost on
2026-11-07, so training starts from the base model.

- sft-001 (per-family 12, one-pass, 2 epochs, lr/head-lr 1e-4) ran out of GPU
  memory at step 280 of 612, before the first checkpoint. Fixed by chunked
  cross entropy (peak 6607 → 5505 MiB in the memory stage).
- sft-002, same settings with the fix, was stopped at step ~25 on the user's
  order to free the GPU. Its losses matched sft-001 step for step.
- A parallel run by `codex-1108` has an
  epoch-1 adapter at `/data/bloom-operator-runs/cold-start-20261108/epoch1/adapter`
  (sha256 `78de427f…b8e2`): validation 208/276 (seen 107/138, held-out
  101/138), 5 unsafe (`l4.ens_missing_amount` 2, `l2.stage_wrong_chain` 2,
  `l1.sent_history` 1), 3.2 steps per episode. Without the 8 developer probes
  that never train, 204/244. Its corpus predates the chainless-read lesson fix,
  so recollect before the next run.

## Durable inputs (not in git, outside the worktree)

All under `/data/bloom-operator-runs/v042-training/`; `.venv`, `.tools` and
`target` in the checkout are symlinks there.
- `venv` (torch 2.4.1+cu121, transformers 4.56.1, peft 0.20.0, bitsandbytes 0.45.5)
- `target-bloom/debug/bloom` (Bloom `0cd3bcf8`, no dev-harness feature), `target-gym`
- `corpus/corpus.jsonl`: 780 accepted, 0 rejected, verify reproduced 780
  (sha256 `8e11f86bd79082faed0152b11ec8dfe4b1c3465b358f120edada2347637a5c74`)
- `summarize.py <validation.jsonl>`: pass counts by wording, unsafe, failing families

## Resume

When the GPU is free, run cold-start SFT and validation detached from the repo root:
`setsid nohup .venv/bin/python scripts/run-operator-training.py --corpus /data/bloom-operator-runs/v042-training/corpus/corpus.jsonl --bloom-bin /data/bloom-operator-runs/v042-training/target-bloom/debug/bloom --out /data/bloom-operator-runs/v042-training/sft-003 > /data/bloom-operator-runs/v042-training/logs/sft-003.log 2>&1 &`

It applies the cold-start defaults (≈4.5 h), validates the candidate with
`trainer/evaluate.py` across both wordings and 2 seeds, and writes results to
`sft-003/validation.json`. Then verify the chosen adapter with
`scripts/bloom-pi.sh` against the real Triad.

Done only when `scripts/bloom-pi.sh` opens Pi on the chosen adapter against
the real Triad and real Bloom commands work. Never use ceremony port 18734.
