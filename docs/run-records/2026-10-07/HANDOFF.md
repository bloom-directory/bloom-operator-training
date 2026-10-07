# Takeover: finish the Bloom operator model

This is the current handoff, replacing the chronological and partly stale
RESUME.md. The user explicitly requested a new agent take over on 2026-10-07.
The previous writer is stopping work; do not run competing writers.

## Goal and user expectations

The original objective is to finish GRPO/model training and deliver a model
that operates Bloom effectively across Petals, troubleshooting, wallet import
and creation, approvals, and the whole workflow. A larger model is authorized
if necessary. The user is frustrated by repeated stoppages and being made to
run commands. Take responsibility for completing the work. Do not equate a
working harness, passing reference scripts, or a small SFT pilot with success.

No full trained model or end-to-end capability certification exists yet.
The current approach is verified SFT bootstrap plus correction/evaluation;
there is no evidence that GRPO has contributed to this current model.
Historical single-turn results do not certify the current tool-using model.

## Exact workspace and ownership

- Read `/home/user/code/bloom/AGENTS.md` first; canonical `repos/*` anchors must
  not be edited as source checkouts. No recursive forced deletion without
  approval. No credential reads without exact-path permission; respect all
  non-escalatable denials. Do not mutate the user's live wallets or use funds.
- Assigned mutable checkout:
  `/home/user/code/bloom/worktrees/grpo-1006/bloom-grpo-gym/complete-bloom-operator`
- Branch: `complete-bloom-operator`; remote:
  `git@github.com:bloom-directory/bloom-grpo-gym.git`.
- HEAD: `4bf874e26bba48f071710a5bdf135915971d1d1f`. Clean worktree at handoff;
  nine commits above origin/main. Latest push succeeded, including earlier
  mount fix `1c72992`; earlier GitHub internal-server errors are no longer
  evidence that this checkpoint is unpublished. No PR was created.
- Use `login:false` shells. Git SSH in this session needs
  `GIT_SSH_COMMAND='ssh -F /dev/null'`.
- Python environment (dependencies only, not source-development location):
  `/home/user/code/bloom/repos/bloom-grpo-gym/.venv/bin/python`.
- Pinned real CLI:
  `/home/user/code/bloom/worktrees/grpo-1006/bloom/gym-pinned-cli/target/debug/bloom`
  built from Bloom 0.3.1 commit `b287d7a35c17c2faac56cbf9369ec292a0ba7cfa`.
- Native gym binary: checkout `target/release/bloom-gym`, rebuilt with the
  explicit IPC/no-kernel-mount fix. Set `GYM_BLOOM_BIN` to the CLI above.
- User assigned a takeover, not parallel work. The receiving agent may use
  this designated checkout after reading the workspace ownership rules.

## What is actually implemented and verified

1. Real production CLI and IPC operate isolated gym episodes over the same
   real VFS that the state verifier scores. No kernel mount is required.
   Endpoint overrides are rejected, and episodes are isolated. Wallet command
   service is backed by the offline Broker fixture, not the user's live home.
2. Corrected EVM cancellation: an unbroadcast entry is discarded by writing
   `cancel` to its `confirm` file. The separate `cancel` route is an on-chain
   self-send replacement. Reference task now requires no owner approval for
   local discard. Tests prove no signing and still detect forbidden confirm.
3. Approval watcher no longer treats a failed challenge read as having read
   the challenge. Evaluation now retains complete messages for diagnosis.
4. Replay tolerates only allocated scratch roots and explicitly synthetic
   stat timestamps; meaningful paths, permissions and durable timestamps remain
   strict. Missing/failed evaluation results stop correction cycles.
5. The host launcher owns a gym subprocess on a free port, sets the pinned
   CLI, validates the corpus, and cleans up only its own processes. The old
   launcher depended on session localhost:28422 and failed for the user.
6. Latest source adds NF4 frozen-base loading, double quantization, bf16
   compute, PEFT k-bit preparation, trainable LoRA, adapter format metadata,
   and matching evaluation/serving loaders. This is SOFTWARE-VERIFIED ONLY;
   it has not yet completed the real GPU memory probe.

Checks: 171 Python tests pass (`runs/ipc-operator/nf4-tests-final.log`);
60 Rust library tests and 3 explicit real-CLI integration tests passed at the
relevant checkpoints. Mount fix also passed real CLI tests, fmt and clippy.
Launcher `--check` started an owned server, matched all 458 corpus rows to its
contract, completed a real CLI cancellation, then cleaned up the server.
That check does NOT test CUDA or training.

## Corpus and model artifacts

All paths here are relative to the mutable checkout unless otherwise stated.

- `runs/ipc-operator/full-v2.jsonl`: 458 accepted reference demonstrations over
  41 selected task families, zero collection rejects/errors. Native workflows,
  Hyperliquid and Polymarket included. Reference teacher is bootstrap evidence,
  not evidence of generalization or learned discovery.
- `full-replay-v2.json`: all 458 reproduce. This is combined evidence:
  `full-replay-v2-first.json` passed 436; its 22 divergences were synthetic
  stat timestamps. All 22 passed `stat-replay-v2.json` after scoped
  normalization. `combine-replay-v2.py` asserts exact coverage and hashes;
  no failed trajectories were dropped.
- Corpus hash: `sha256:f93c95eaa2496603e1a5c56a4bf7f66f`.
- Environment hash: `sha256:80876a543717`.
- Verifier: `bloom-gym/0.1.0 impl:9c71e0fc0b02 tasks:ccc4d77fef98 tool:515766e026ff`.
- Training plan selects two trajectories per family: 324 trainable turns,
  max context 7,223 tokens; three epochs; cap 8,192; microbatch one.
- `experiment.json` describes the 41 training families and excluded Enso tasks.
  Enso is NOT a clean entirely unseen-protocol holdout: system prompt contains
  Enso-specific route guidance. Do not claim that gate passed.
- `pilot-3b/adapter` and `pilot-3b/train.json`: tiny CPU SFT checkpoint,
  Qwen/Qwen2.5-Coder-3B-Instruct, five turns/two trajectories, one epoch,
  fp32, 1,516.4 seconds, mean loss 2.5571. Not a useful finished model.
- `pilot-3b/validation.json` was still ABSENT at handoff. A historical tool
  job 2541 was launched, but the log ends after loading. Do not call it live
  or successful without fresh evidence; execution sessions have not proved
  durable across turns.
- Base 3B validation was 0/16, zero tool calls. Diagnostic generation showed
  Markdown-fenced JSON (`which bloom`), which the parser treated as final
  prose. This is a call-format failure, not proof of no Bloom knowledge.
- Old `corpus.jsonl`, bootstrap, partial v2 files and old manifests remain for
  evidence. Do not mix them blindly. Do not relabel old contract hashes.

Compressed corpus, key manifests, checks and scripts are backed up in
`/home/user/code/bloom/shared/grpo-run-2026-10-07/`.
Runs are Git-ignored; source is pushed, large training artifacts are local.

## GPU and the last two user-run failures

The HOST GPU WORKS: the user's terminal identified RTX3070. Physical VRAM
reported by Torch is 7.66 GiB. Do not tell the user the GPU is unavailable on
the machine. The restriction was this agent execution environment.

Previous session sandbox lacked NVIDIA device nodes. Exact read/write grants
for /dev/nvidia0, /dev/nvidiactl, /dev/nvidia-uvm, /dev/nvidia-uvm-tools were
granted but broke every new command launch with bwrap errors involving
`/dev/nvidia0/.git` and `/dev/nvidia-uvm-tools/.codex`. A new user turn cleared
the turn-scoped grant. Docker's ordinary --gpus all also failed: no GPU vendor
in CDI. No privileged escape was attempted. Inspect current supported tool
capabilities/permission mechanisms afresh rather than blindly repeating these
attempts or assuming only the user can do the work. Never bypass restrictions.

First host attempt: connection refused at :28422. Fixed by an owned server.
Second host attempt: server and corpus passed; unquantized bf16 3B OOMed in
the first forward. Torch had 6.40 GiB allocated, 185.62 MiB free, and requested
another 212 MiB. This was real capacity exhaustion, not fragmentation.
Log: `runs/ipc-operator/full-3b-cuda/train.log`. No adapter saved there.

Current host entry point (already authorized by the user):
`bash /home/user/code/bloom/shared/grpo-run-2026-10-07/train-local-gpu.sh`
It delegates to sibling `run-local-gpu.py`. These scripts are in shared/, not
tracked in the repo. Read them before changing or invoking them.

Current output directory: `runs/ipc-operator/full-3b-nf4`.
At handoff it contained only lock/server-check files. These were ABSENT:
`memory-check/train.json`, `train.json`, `validation.json`, adapter.
No successful GPU training or NF4 fit measurement exists yet.

Dependencies installed: torch 2.4.1+cu121, transformers 4.56.1, peft 0.20.0,
accelerate 1.14.0, bitsandbytes 0.45.5. The CUDA12.1 bitsandbytes library is
present. In the restricted sandbox its import warns GPU support unavailable;
that observation is not a host CUDA test.

## Next work, in dependency order

1. Establish an authorized GPU execution path with the current tools. The user
   wants the agent to do this, not another unsupported claim followed by a
   command for them to run. Explain only an unavoidable concrete capability
   boundary. Do not spend days repeating CPU training pilots.
2. Inspect the NF4 patch critically and run the GPU memory probe. Launcher
   exercises longest context AND largest completion, forward/backward and
   optimizer allocation, without saving an adapter. It aborts on OOM or
   nonfinite gradients/loss. Confirm measured peak memory and timings.
3. Run full training if probe passes. It checkpoints after each completed
   epoch; preserve existing checkpoints. Quantization marker travels with the
   adapter and is required by evaluation/serving to use the same base format.
4. Evaluate actual capability on validation, both wordings. Launcher does an
   initial one-seed/family sweep, then serves candidate on localhost:28430.
   A successful process exit is not a capability pass. Diagnose failures from
   saved messages, collect corrections, retrain and reevaluate as needed.
5. Complete isolated real OpenCode tests and meaningful final held-out gates.
   `scripts/gate-petal-holdout.sh` is still a stub. Nonzero-account coverage,
   unfamiliar Petal handling, troubleshooting/recovery and full user workflows
   remain unproven. Fixture service-boundary behavior is not live-chain proof.
6. Publish recoverable source checkpoints and durable evidence, with clear
   distinctions between implemented, verified, trained, published and deployed.

Do not use live funds or live wallet mutations as a training test. The user's
installed Bloom is reachable via its real CLI/VFS; failure to kernel-mount a
gym was never proof that Bloom itself was unavailable.
