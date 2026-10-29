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
which explains the difference from the conservative epoch. Nor does fitting
one request demonstrate generalization. The preselected fresh-fixture paired
comparison in `correction-transfer-probe.md` is running, followed by broad
retention checks if warranted. No promotion or real OpenCode acceptance yet.

Local evidence: `runs/correction-transfer1029` (failed conservative fit and
weight audit), `runs/focused-correction1029` (commands, training, successful
fit, checkpoint selection, and transfer comparison). These runs use TRAIN
examples for fitting and separate validation seeds for transfer; TEST remains
untouched. The prepared RL request-reuse control has not been launched while
this direct correction result is investigated.
