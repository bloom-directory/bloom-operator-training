# Operator training handoff — 2026-11-04

Owner: `op042-1104`. Checkout:
`/home/code/bloom/worktrees/op042-1104/bloom-grpo-gym/operator-v042`.
Writer claim: https://github.com/bloom-directory/bloom-operator-training/pull/21.

The user changed the target to released Bloom v0.4.2. Exact pins, current
verification and remaining gates are in [rl-005](docs/run-records/rl-005.md).
The v0.5.0 merge/tag prerequisite no longer applies. No merge is authorized.

Prior rl-004 benchmark figures are void: the old run used a stopped Triad and
faulty graders. No new baseline, corpus or adapter has been produced yet.
Do not report a completed run until Pi launches the adapter against the real
Triad and the requested release gates pass. The installed Triad is v0.4.1.

Development-only ceremony approval was requested and remains pending. The
proposal requires approval for any ceremony, release pointer change or merge.
All current outputs and Petal archives belong to this checkout. The rl-003
baseline is a local copy, not a writable symlink into another owner's work.
