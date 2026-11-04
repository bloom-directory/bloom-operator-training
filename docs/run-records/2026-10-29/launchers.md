# Launchers used on 2026-10-29

These one-off launchers hard-coded a 2026-10-29 worktree and the Bloom 0.4.0
binary, so they cannot run elsewhere and are not v0.4.1 evidence. The full
scripts are in git at `f36bd4ebf665156271d5b9232a703b4cd4035502`.

- `operator-epsilon-control-006.py`: Replay the exact first on-policy batch, changing only Adam epsilon.
- `operator-repair-round-2026-10-29.py`: One conservative repair round from the unregressed parent; compare all tasks.
- `operator-short-rl-004-2026-10-29.py`: One RL update, then compare the saved weights in the deployment runtime.
- `operator-small-rl-2026-10-29.py`: One RL update, then compare the saved weights in the deployment runtime.
- `operator-small-rl-next-2026-10-29.py`: One RL update, then compare the saved weights in the deployment runtime.
- `operator-varied-probe-2026-10-29.py`: Find and replay fresh TRAIN corrections under the unchanged deployment contract.
