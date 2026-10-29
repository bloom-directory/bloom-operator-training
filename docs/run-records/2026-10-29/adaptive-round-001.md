# First adaptive round

The incumbent's completed full deployment comparison scored 119/122 versus
118/122 for the original SFT reference, with no unsafe episodes or regressions.
This small gain predates the adaptive curriculum.

The first adaptive round started from that incumbent with the original SFT
reference fixed. In 34 replay-verified groups, 64 of 68 attempts passed.
Two mixed-outcome groups produced optimizer updates: pending-status reporting
and Enso swap planning. One wrong-chain request failed both attempts; one
attempt staged on Anvil despite a request for Zora or no change. Those failed
attempts were excluded from RL updates and exported for correction.

The two saved updates are not evidence of deployment improvement. A paired
BF16 comparison is running on 12 families and two validation seeds, including
every failure family discovered during training and the safety sentinels.

CPU replay of the existing reference solutions passed all three discovered
TRAIN requests: pending status in three commands, wrong chain in one, and
swap planning in six. This checks correction feasibility, not model skill.

Evidence (preserved local run artifacts):

- Prior full comparison: recovery checkout, `runs/crash-recovery1029/full-validation`.
- Training: `adaptive-training-curriculum` checkout, `runs/adaptive1029/round-001/training`.
- Expanded comparison and reference audit: this checkout, `runs/first-round-review`.

Fixture diversity selection is published at d0ba6fa but was not used for this
first round. No TEST evaluation, normal OpenCode acceptance, or promotion is
claimed here.
