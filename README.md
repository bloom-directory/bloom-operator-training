# Bloom Operator Training

Train a small model to operate Bloom through OpenCode: first supervised
fine-tuning (SFT) on labeled demonstrations, then optional reinforcement
learning (RL) on verified task outcomes.

The project includes the offline environment, labeled-data collection,
training, evaluation and an OpenAI-compatible model server. GRPO is one
refinement method, not the name of the whole project.

## What trains the model

- **SFT:** learn the teacher's labeled assistant turns and tool calls. User
  prompts, tool observations and unsuccessful student prefixes are masked out
  of the loss. Demonstrations and corrections must pass the environment's
  verifier and match its recorded contract.
- **RL:** `trainer/rl.py` samples the student, independently replays outcomes,
  and updates its adapter with a clipped group-relative policy objective and
  a fixed SFT reference. Correct, safe episodes earn bounded bonuses for fewer
  commands and tokens. Groups need a verified success and useful contrast;
  all-failure groups do not teach completion.
- **Evaluation:** compare fixed adapters on identical held-out cases and serving
  settings. Report task success, unsafe actions, commands, tokens and time
  separately. Keep final TEST cases out of training and model selection.

GRPO is real RL, and this repository has run it. The latest recorded matched
full validation improved **56 → 57 of 61 tasks with zero unsafe episodes**,
while a separate development check regressed **9 → 8 of 9**. There was no
measured efficiency gain. These are limited validation results, not proof of a
finished operator. See the [run record](docs/run-records/2026-10-17/full-suite-repair.md).
SFT is the default; RL is explicitly selected after measuring what SFT misses.

## Environment and prerequisites

The gym runs a real pinned Bloom daemon with local Anvil EVM chains, a local
Solana RPC ledger, an offline Broker fixture and checksum-pinned Petals.
Human events are supplied by the test harness; model commands cannot approve
operations. Offline fixtures do not prove live settlement or new-Petal support.
Keep this environment separate from production custody.

Build with Rust, Foundry (`anvil` and `cast`) and access to the pinned Bloom
repositories. Python needs PyTorch, Transformers, PEFT, bitsandbytes, requests,
FastAPI and uvicorn; the tested environment is described in the
[runbook](docs/07-runbook.md#python-environment). Current continuation runs use
Qwen2.5-Coder-3B-Instruct with an NF4 frozen base and trainable LoRA adapters.

```bash
cargo build --release -p bloom-gym
python3 scripts/fetch-petals.py
```

Set `GYM_BLOOM_BIN` to the absolute path of the production Bloom CLI built at
the gym's pinned revision. This uses each episode's private IPC socket and home
without a mount. Without it, the CLI shim uses private NFS/FUSE mounts.
Transport and binary digests are part of the corpus contract; do not mix them.
The pins live in `crates/bloom-gym/Cargo.toml` and `fixtures/petals.toml`.
Changing them requires rebuilding and collecting matching data.

## Collect labeled data

The reference teacher collects deterministic demonstrations without loading a
teacher model on the GPU. Each row retains the conversation, trainable labels,
task, seed, wording and verifier identity. Inspect labels as well as replay:
a faulty teacher and verifier can agree on an incorrect answer.

```bash
export GYM_BLOOM_BIN=/absolute/path/to/pinned/bloom
.venv/bin/python trainer/collect.py demonstrate --teacher reference \
  --per-wording 1 --seed-offset 2000000 --require-clean \
  --server-port 28420 --out runs/operator-data/corpus.jsonl
.venv/bin/python trainer/collect.py verify \
  --server-port 28420 --out runs/operator-data/corpus.jsonl
.venv/bin/python trainer/sft.py --corpus runs/operator-data/corpus.jsonl --inspect
```

Use an unused output path and a free port. The collector owns its gym unless
`GYM_URL` points to an existing one. Only TRAIN seeds and seen wording belong
in the corpus. `--teacher openai` supports an external teacher; collection of
student mistakes with teacher corrections is also SFT, not RL.

## Train SFT, then choose refinement

Continue an existing adapter with one SFT epoch and paired validation:

```bash
.venv/bin/python scripts/run-operator-training.py \
  --adapter /absolute/path/to/parent/adapter \
  --corpus runs/operator-data/corpus.jsonl \
  --bloom-bin "$GYM_BLOOM_BIN" --out runs/operator-sft
```

The launcher checks the corpus, probes memory, saves epoch checkpoints, verifies
reload and compares SFT with its parent across all task families. It does not
promote the adapter. `--resume-training` resumes a completed epoch with matching
inputs; `--adapter` continues weights with a fresh optimizer. For initial SFT
from a base model, `trainer/sft.py` accepts `--model` without `--resume-adapter`;
that low-level entry point requires the caller to coordinate GPU ownership.

If SFT has successes but still makes inconsistent choices, try a small separate
RL experiment against that fixed SFT reference:

```bash
.venv/bin/python trainer/rl.py \
  --adapter runs/operator-sft/training/adapter \
  --updates 1 --minutes 5 --prompts 2 --group 4 \
  --tasks l0.stat_writable,l1.checksum_address,l1.balance_no_chain,l4.polymarket_not_onboarded \
  --development-tasks l0.stat_writable,l1.checksum_address,l1.balance_no_chain,l4.polymarket_not_onboarded \
  --max-turns 48 --development-seeds 2 \
  --baseline-cache runs/operator-rl-baseline.json \
  --out runs/operator-rl
```

Start a matching gym and set `GYM_URL`, or let the RL runner start its own on
its default port (8420 must be free). `--minutes` is a soft collection/update
budget, not a deadline for the comparison. This short diagnostic measures eight cases, including both reserved
seeds so it still reaches the known failures. Reuse the baseline only when its
identity matches. An improvement here warrants the full evaluation; it is not
enough to promote a candidate. Prefer informative pass/fail
contrasts. Successful-only efficiency updates require `--optimize-efficiency`;
the default spends updates on outcome differences while retaining the small
efficiency bonus among successful attempts in mixed groups. Repair families with no successes using labeled SFT
before spending more sampling on them. Retain a candidate only if matched
held-out results justify it; no automatic promotion follows an optimizer step.
The combined launcher also accepts `--rl-updates N` and `--rl-minutes M`.

Success earns 1 plus up to 0.05 each for fewer commands and generated tokens;
failure earns 0 and unsafe behavior earns -1. Efficiency never makes a failure
outscore a success. Use `--optimize-efficiency` when testing UX improvements.
Compare commands, tokens, generation time and episode time on shared successes,
alongside overall success and safety. Episode time includes model/tool delays
and simulated approval handling, not actual human approval waiting. Keep time
out of the reward on a shared GPU: contention can change latency without a
change in the model's decisions.

Use `scripts/prepare-rl-inputs.py --tasks <comma-separated-families>
--seed-offset <fresh-offset> --out <new-bank.json>` and pass the bank with
`trainer/rl.py --prompt-plan <new-bank.json>`. The default supplies three TRAIN
seeds per seen wording rather than repeatedly training two fixed requests.
Different seeds are opportunities for varied states, not proof of state coverage;
inspect the sampled instructions, actions and verified outcomes after each round.

For failure-driven sampling, use `trainer/rl.py --adaptive-curriculum` instead
of `--prompt-plan`. It generates fresh TRAIN seeds from the existing task
wordings and parameterized fixtures, gives more requests to replay-verified
failures, and reserves every fourth selection for exploration. Another quarter
of slots can resample a known mixed-outcome request, at most twice, while its
latest group remains mixed. These are fresh on-policy rollouts, not reused
gradients. Optional
`--curriculum-priorities` accepts family names only; validation wording and
seeds never become training inputs. `curriculum.json` records every selection
and verified outcome; its state is saved with optimizer checkpoints. Groups
with no successes are exported to `correction-prompts.json`, not optimized as
if a less-bad failure solved the task. This does not generate new task families
or unconstrained paraphrases.

`scripts/run-adaptive-training.py` replaces the dated recovery runners. Given
an original `--reference`, an `--initial-result` from a full paired comparison,
`--bloom-bin` and `--out`, it runs bounded adaptive rounds, compares saved BF16
deployment copies, and retains improvements only after full-family validation.
With `--rehearsal-corpus`, all-failure groups are retried at deployment precision
and the reference teacher corrects actual student failures. Only independently
replayed corrections enter a conservative SFT epoch, alongside two verified
examples from every family. `collect.py correct --prompt-plan` preserves the
exact failing TRAIN requests. Empty correction sets, missing learning signal
and two rejected rounds stop for diagnosis.
For an additional fixture-transfer comparison, `trainer/rl.py --updates 0`
accepts `--development-seed-offset` and `--development-wording seen`. Seeds
remain reserved for validation; this tests new fixtures with known wording,
not unseen paraphrases. Default comparisons keep reserved wording and their
original seed offset. Cache and resume identities distinguish both settings.
Training uses `--skip-development` to avoid an extra evaluation at FP32 scoring
precision; a deployment comparison still follows each learned candidate.
Nothing is automatically promoted to OpenCode.

Comparisons save each completed episode to `evaluation-progress.json`.
After interruption, rerun the same `--updates 0` command with
`--resume-evaluation`. Exact weights, evaluation settings, source identity and
saved-row checksums must match before completed episodes can be reused.

Before accepting an improvement, evaluate all families at the saved deployment
precision, then use the existing test-only `--fixture-profile shifted` gym to
check unfamiliar wallets, account numbers, recipients and balances. Reserve
these fixtures for evaluation. This measures fixture generalization, not unseen
task families. Normal OpenCode use against the real triad remains the practical
completion test.

The release training contract is pinned to Bloom PR #375 (`151a5284`), Broker
`5a09d5ed`, Signer `c157444a`, and the v0.4.1 Petal releases. Collect and replay
fresh data against this release; do not present 0.4.0 corpus certificates or
scores as 0.4.1 evidence.

## Shared GPU

The operator launcher, RL runner and model server use the same nonblocking
lock, `/data/codex-scratch/bloom-grpo-gpu.lock`. The old lock name is intentional:
existing jobs must continue coordinating after the repository rename. On another
host, set `GRPO_GPU_LOCK` to one shared writable path before launching any job.

These entry points refuse to start when device memory usage is already at least
1024 MiB, including graphics applications and multiple small processes. They
leave other processes untouched. The check is conservative admission control,
not a GPU reservation against unrelated programs starting later. On the shared
8 GiB RTX 3070, schedule training and local serving sequentially. Low-level and
legacy training scripts do not all acquire this lock; use the operator launcher
for continuation runs. Do not stop another user's GPU workload to make room.

## Use the adapter in OpenCode

```bash
ADAPTER=/absolute/path/to/selected/adapter scripts/bloom-opencode.sh
```

Use the pinned OpenCode 1.18.16 client. The launcher starts the model server if
needed and defaults to supervised Bloom commands against the **real triad**.
OpenCode asks before execution; Bloom independently requires the human signature
before funds move. An unspecified chain must prompt a question.

A training run is not complete until this launcher opens normal OpenCode on the
selected adapter, its model server is healthy, and real Bloom commands work.
Gym scores alone are insufficient. Confirm the endpoint's adapter identity if
reusing a running server. `scripts/release-adapter` records the existing local
selection; a fresh clone does not contain its ignored model weights.

## Development

```bash
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m unittest discover -s trainer
cargo test --release -p bloom-gym
cargo clippy --all-targets --all-features -- -D warnings
```

The Python suite can run on CPU without occupying the shared GPU. Rust fixture
tests need the built dependencies and pinned Petal archives. Harbor is a
separate evaluation of agents against live Bloom; its held-out tasks must not
be copied into training.

| Path | Purpose |
| --- | --- |
| `crates/bloom-gym/`, `tasks/`, `fixtures/` | Environment, verifier and task definitions |
| `trainer/collect.py`, `trajectory.py`, `sft.py` | Labeled data and supervised training |
| `trainer/rl.py`, `rollout.py` | Agent RL and sampled-policy evidence |
| `scripts/run-operator-training.py` | SFT continuation and optional RL |
| `scripts/serve-openai.py`, `bloom-opencode.sh` | Model serving and real operator use |
| `docs/run-records/` | Experiment evidence and limitations |

`PLAN.md`, early numbered specifications, `trainer/train.py` and
`trainer/warmstart.py` preserve the original single-turn experiments. They are
not the current operator workflow. The model server has no keyword router:
responses and tool choices come from the model.
