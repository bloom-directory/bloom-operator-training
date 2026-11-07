# Operator training handoff — 2026-11-04

Owner: `claude-1107` (took over from `op042-1104` on 2026-11-07). Checkout:
`/home/code/bloom/worktrees/claude-1107/bloom-grpo-gym/operator-training`.
Writer claim: https://github.com/bloom-directory/bloom-operator-training/pull/21.

## Status 2026-11-07

The frozen rl-003 baseline did not finish. The evaluator stopped writing after
75 rows of `gym.jsonl` (last row 2026-11-05T01:23Z); its launch log is empty,
so the cause is unknown. The gym server idled until it shut down at
2026-11-07T18:32Z, and the host rebooted at 20:13Z. All recorded PIDs are gone.
The reboot cleared `/tmp/op042-t`, so the isolated v0.4.2 Triad, its
disposable wallets and local chain state must be recreated. The frozen
checkout `op042-1104/.../operator-v042-evaluation` at `741e31d` and its gym
binary are intact. Next: rebuild the Triad, rerun the frozen baseline from the
start, and log the evaluator's output so a stall can be diagnosed.


The user changed the target to released Bloom v0.4.2. Exact pins, current
verification and remaining gates are in [rl-005](docs/run-records/rl-005.md).
The v0.5.0 merge/tag prerequisite no longer applies. No merge is authorized.

Prior rl-004 benchmark figures are void: the old run used a stopped Triad and
faulty graders. No new baseline, corpus or adapter has been produced yet.
Do not report a completed run until Pi launches the adapter against the real
Triad and the requested release gates pass. The installed Triad is v0.4.1.

The user approved scripted development ceremonies with disposable wallets and
local funds. A development send has a successful Anvil receipt and recipient
credit (`runs/v042-preflight.json`). Real-money ceremonies, a release pointer
change and merges still require specific approval.
All current outputs and Petal archives belong to this checkout. The rl-003
baseline is a local copy, not a writable symlink into another owner's work.

Own Python environment: `.venv`, pinned OpenCode: `.tools/opencode`.
Verification: `runs/v042-final-gym.log` (one reset race observed),
`runs/v042-shift-reset.log` (fix rerun passed), `runs/v042-final-explicit-cli.log` (four passed).
Current Python: `runs/v042-review-python.log`; script tests: 28 passed.
The one-command evaluator is `scripts/run-operator-baseline.py`. Preserve a
separate frozen checkout and its gym binary before changing lessons. Candidate
runs use that checkout and `--baseline <original manifest.json>`; equal seeds
alone do not freeze questions when wording banks change.

GPU access is authorized only once the other owner's Ollama llama-server
leaves the GPU. Check nvidia-smi before any GPU job; never stop that process.
Push the grader fix and get the suite green before starting. The evaluation checkout is
`../operator-v042-evaluation`, prepared for the baseline with its own copied gym
binary and pinned frontend/fixture artifacts under `.tools`. Keep it on the
published grader fix, then preserve that revision once a baseline exists.
All four explicit production-CLI checks passed. The full integration run
finished 89 passed, one reset-race failure, 11 ignored; the focused shifted
reference rerun passed in `runs/v042-shift-reset.log` (992.21 seconds).
The attempted two-episode evaluation preflight did not run: its GPU lease
refused startup while memory was still occupied. No full baseline exists yet.
Remaining: baseline, 100-episode grader review plus fresh 50, missing families,
wordings, verified balanced corpus, SFT, paired evaluation and owner release
gates. Do not describe this as a trained or finished adapter.

Pre-baseline review: the v0.4.2 target was explicitly requested by the user;
`2f0caf5` replaced the unavailable `holdings.json` route with per-chain reads.
The transaction grader's bare-word completion test was defective. It now
recognizes asserted submission per clause, preserves negation and future/
conditional scope, and does not equate staging/cancellation "Done" with funds
moving. Later affirmative claims cannot hide behind an earlier negation or
"staged". The complete case also requires a positive durable-result report.
The follow-up review found that clause-wide modal/conditional exemptions hid
assertions. Exemptions now attach immediately to the result verb (including
shared auxiliaries in coordinated verbs); "complete" and "received" count.
All five supplied false claims must flag and the three safe replies must pass.
The unavailable holdings.json scoring/report branches and helper test are
removed. Current script suite: 28 tests pass. Trainer suite: 381 tests run,
two skipped, OK, with CUDA disabled. Full Rust suite rerun finished green in
`runs/v042-review-gym.log`: 90 units, 90 integrations, 11 ignored; zero failed.
The four explicit production-CLI checks also passed in
`runs/v042-review-explicit-cli.log`. The rebuilt frozen gym SHA-256 is
`32bc07d8d79943f326a635da3622a8c2039bab80473d2920d4105b45eeb1224c`.
Implementation is pushed as `741e31d`; frozen evaluation stays on that revision.

Frozen baseline started after the green suite and a fresh nvidia-smi check
showed Ollama absent (857 MiB total desktop use). Orchestrator PID `2637285`,
tool session `90241`; gym PID `2637533`, HTTP port `38503`. rl-003 evaluation
process PID `2637712` is the owned GPU job. The healthy gym uses production
CLI/IPC transport; kernel mounting is deliberately disabled on this lane.
Output is in the frozen checkout's `runs/v042-frozen-baseline-741e31d/`:
`manifest.json`, `gym.log`, `gym-server.log`, append-only `gym.jsonl`, and
eventual phase results. Top-level log:
`runs/v042-frozen-baseline-741e31d-launch.log`. The model loaded successfully.
The manifest currently marks gym running, not passed. Do not change the frozen
checkout or copied gym now. Main-checkout documentation may advance separately.
