# Saved training work

The user stopped the training takeover and requested committing and landing
the work on main. These files preserve the local launcher and takeover notes
as they existed at that checkpoint. The launcher contains machine-specific
paths; it is an archival copy, not a portable installation entry point.
The original launcher remains in the workspace's shared/grpo-run-2026-10-07/.

After the handoff was written, the memory probe was corrected to exercise
both the longest context and largest completion with accumulated gradients
and initialized optimizer state. All 172 Python tests pass. No successful
GPU memory probe, full training run, or validated operator model exists yet.
The handoff's source hash refers to the checkpoint before this final fix.

Large corpus and model artifacts remain local under runs/ipc-operator/ and
the shared backup directory described in HANDOFF.md; they are not in Git.
