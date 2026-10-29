# A focused correction changes the actual behavior

The conservative correction epoch used one recovery plus 122 rehearsal
trajectories, learning rate 1e-6 and head rate 2e-6. It matched the incumbent's
19/22 diagnostic outcomes and successful command/token counts exactly. It
also still failed the exact TRAIN request it was meant to fix. A second
correction collection produced the identical recovery corpus. Saved weights
had changed, and inspection confirmed four correctly labelled teacher turns
after one masked student mistake; this was not a missing-label or save failure.

A separate fit diagnostic trained only that verified recovery, starting again
from the incumbent, at learning rate 1e-4/head2e-4. Sixteen one-example epochs
took 178 seconds, peaking at 4585 MiB VRAM. Reload verification passed, and
the final adapter solved the request cleanly in greedy deployment.

To avoid retaining unnecessary updates, a predeclared checkpoint search tried
epochs 1, 2, 4, and 8, with 16 as the known-working fallback. Epoch 1 already
passed cleanly: student_pass=1, student_fumbled=0, no unsafe or infrastructure
events. The selected candidate is therefore the first checkpoint. The later
15 updates were unnecessary for this fitting test.

Both data concentration and learning rate changed; this does not isolate
which explains the difference from the conservative epoch. The preselected
fresh-fixture comparison completed: 28/32 for both adapters, identical four
failures, zero unsafe events, zero command improvement, and four extra tokens
across shared successes. Fitting the exact request did not improve this
transfer test. No promotion or real OpenCode acceptance. Further epochs on
that single example are not justified by this result.

The next experiment broadens the training data rather than repeating that
example. It starts from the unchanged incumbent with 95 independently replayed
TRAIN trajectories: 32 ERC20 demonstrations across all eight existing wording
forms, 62 demonstrations covering all existing wording forms in the original
three weak families, and the one verified recovery. No validation or TEST
examples enter training. One epoch uses learning rate 1e-5/head2e-5. The same
32-case transfer comparison runs afterward with the verified reference cache.
These are development fixtures, not an untouched final generalization claim.
Evidence and exact commands: `runs/broad-correction1029/`.

Local evidence: `runs/correction-transfer1029` (failed conservative fit and
weight audit), `runs/focused-correction1029` (commands, training, successful
fit, checkpoint selection, and transfer comparison). These runs use TRAIN
examples for fitting and separate validation seeds for transfer; TEST remains
untouched. The prepared RL request-reuse control has not been launched while
this direct correction result is investigated.
