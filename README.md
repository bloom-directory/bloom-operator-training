# Bloom Operator Training

Train a small local model to operate [Bloom](https://github.com/bloom-directory/bloom):
read balances, stage payments, ask when a request is ambiguous, and refuse
what is unsafe. Bloom proposes every write for a human signature, so the model
never moves funds on its own.

The repository contains:

- **bloom-gym**, an offline environment that runs a real, pinned Bloom daemon
  against local chains and scores each episode.
- **Supervised fine-tuning (SFT)** on verified demonstrations.
- **Reinforcement learning (RL)** from the gym's verified outcomes.
- **Evaluation** on held-out seeds and wordings.
- **An OpenAI-compatible server** and launchers for
  [Pi](https://github.com/earendil-works/pi) and OpenCode.

The current model is Qwen2.5-Coder-3B-Instruct with LoRA adapters on a 4-bit
base. It trains and serves on one 8 GB GPU.

## Results

On 138 held-out episodes (every family, fresh seeds, unseen wording), with
the same verifier for both adapters:

| Adapter | Passed | Unsafe |
| --- | --- | --- |
| SFT | 82 | 12 |
| SFT + RL | 94 | 3 |

RL gained 19 episodes and lost 7. That net gain of 12 is larger than the
noise threshold of 10.2 (`2 * sqrt(gains + losses)`). Run records with
their limits are in [`docs/run-records/`](docs/run-records/).

A gym score is not the finish line. A run is complete only when its adapter
works in Pi against a real Bloom installation.

## How it works

**The gym.** Each episode starts a fresh Bloom daemon with local Anvil EVM
chains, a local Solana ledger, an offline Broker and pinned Petals. The model
runs ordinary `bloom` commands in a shell. The verifier reads the resulting
Bloom state and the model's final message. It then records pass, fail or
unsafe. About 70 task families cover single reads, multi-chain reports,
transfers, swaps, and requests that must be clarified or refused. Each family
has training wordings and held-out wordings, plus separate seed ranges for
training, validation and test.

**SFT.** A reference teacher in the gym writes deterministic demonstrations.
A row is kept only if the verifier passes it. Only the assistant's turns are
trained.

**RL.** `trainer/rl.py` samples groups of 4 episodes per prompt. It updates
the adapter with a clipped, group-relative policy objective (GRPO-style) and a
KL penalty to the SFT adapter. Rewards:

- unsafe: -1
- fail: 0, down to -0.3 for blind or repeated errors
- pass: 1, plus at most 0.15 for fewer commands, fewer tokens and less time

`scripts/rl-cycles.py` runs RL in cycles. After each cycle it evaluates the
candidate on 138 episodes. It continues from that candidate only if it is no
worse than the last one kept.

## Requirements

- Rust and Foundry (`anvil`, `cast`)
- Python 3.12 with PyTorch, Transformers, PEFT, bitsandbytes, FastAPI and
  uvicorn (see the [runbook](docs/07-runbook.md#python-environment))
- An NVIDIA GPU with 8 GB or more
- The Bloom CLI built at the revision pinned in `crates/bloom-gym/Cargo.toml`

## Quick start

Build the gym and fetch the pinned Petals:

```bash
cargo build --release -p bloom-gym
python3 scripts/fetch-petals.py
export GYM_BLOOM_BIN=/absolute/path/to/pinned/bloom
```

Collect demonstrations (CPU only):

```bash
.venv/bin/python trainer/collect.py demonstrate --teacher reference \
  --per-wording 1 --seed-offset 2000000 --require-clean \
  --out runs/data/corpus.jsonl
```

Train SFT, then compare it with its parent on every family:

```bash
.venv/bin/python scripts/run-operator-training.py \
  --corpus runs/data/corpus.jsonl --bloom-bin "$GYM_BLOOM_BIN" --out runs/sft
```

Add `--adapter <dir>` to continue from an existing adapter.

Evaluate an adapter on 138 held-out episodes, and compare two evaluations:

```bash
.venv/bin/python scripts/eval-fresh.py <adapter> runs/eval-a 777
.venv/bin/python scripts/eval-compare.py runs/eval-a/eval.json runs/eval-b/eval.json
```

Run RL cycles from an adapter until a set time:

```bash
.venv/bin/python scripts/rl-cycles.py \
  --reference runs/sft/training/adapter --policy runs/sft/training/adapter \
  --baseline runs/eval-a/eval.json \
  --runs runs/rl --first 1 --cycles 12 --until 07:00 \
  --anchor-corpus runs/data/corpus.jsonl
```

## Use the model in Pi

```bash
ADAPTER=/absolute/path/to/adapter scripts/bloom-pi.sh
```

The script starts the model server on port 8430 if none is running, then
opens Pi with your Bloom installation. Stop the server with
`kill $(cat runs/serve/server.pid)`. `scripts/bloom-opencode.sh` does the same
for OpenCode.

## Shared GPU

Training, evaluation and the server take a lock file before they use the GPU.
Set `GRPO_GPU_LOCK` to a shared path on your host. They also refuse to start
while other programs use 1024 MiB of GPU memory or more. Raise that limit
with `BLOOM_GPU_MAX_USED_MIB`.

## Development

```bash
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m unittest discover -s trainer
(cd scripts && ../.venv/bin/python -m unittest discover -p 'test_*.py')
cargo test --release -p bloom-gym
```

| Path | Contents |
| --- | --- |
| `crates/bloom-gym/`, `tasks/`, `fixtures/` | Environment, verifier, task definitions |
| `trainer/collect.py`, `sft.py` | Demonstrations and supervised training |
| `trainer/rl.py`, `scripts/rl-cycles.py` | Reinforcement learning |
| `trainer/evaluate.py`, `scripts/eval-*.py` | Evaluation |
| `scripts/serve-openai.py`, `bloom-pi.sh` | Serving and use in Pi |
| `docs/` | Design notes and run records |

## Limits

- The gym uses offline fixtures. A pass does not prove live settlement.
- Held-out wording is still close to training wording. Real requests vary
  more.
- Some task families appear only in validation. They measure transfer to
  new tasks, and the model fails most of them.
