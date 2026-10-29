# Targeted SFT continuation

Fresh collection completed: 397 examples across 61 families, no rejects or
collection errors. Independent replay reproduced all 397 with no divergence,
incorrect verdicts or errors. The 2,648 labeled turns fit the serving budget:
maximum reply476 tokens and full context7886. See `data-checks.json`.

PR #17 landed as `feb3720f38596c0231f577f2a5db925525af1b0e`; cleanup #20
landed as `5f47e40cdc99c74901eb8cc95b3f9a652a4719e4`. The latter passed
promptscan and 363 CPU Python tests (two skipped). The release gym build passed.

This round addresses the preceding candidate's checksum, Polymarket-position,
Enso-plan and wallet-creation/funding failures with fresh labeled SFT data.
It retains two examples for each of 61 task families and adds refusal/source
contrasts. TRAIN offsets are 2100000, 2200000 and 2300000; held-out data is not
copied into the corpus. Independent replay and serving-budget checks precede
training. The prior 57/61 result is historical, not this round's baseline.

Parent: the preserved `semantic-context-grpo-bf16` adapter, identity
`411da48d6c54f8abfd8addb4b7d78fe51bb5dc324cb586e8eb7c788cb6be32bf`.
One SFT epoch uses LR1e-5, head LR2e-5, one pass per trajectory, context9216,
and tool-frame weight1. Afterwards the runner compares parent and candidate
on all families with two held-out-wording validation seeds each. It stops
for result review before any further RL or promotion. TEST1240019 is reserved.

`run-round.py` is the exact machine-specific runner, preserved for reproducibility.
It runs from the immutable cleanup checkout at source
`5a727733c84b74c9f9cbc485161e587ef7d23968`, whose tree equals landed main.
Do not rerun it over the existing output or edit source under the running job.
Artifacts: `runs/operator-1028/round-001` in that checkout. User service:
`bloom-operator-train1028`. The shared GPU lock and occupancy check leave other
jobs untouched. Normal real-triad OpenCode verification is still required
before calling a trained model complete; no improvement is claimed yet.
