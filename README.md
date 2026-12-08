# Bloom Operator Training

Train a small model that runs on your own GPU to operate
[Bloom](https://github.com/bloom-directory/bloom), a financial harness for AI
agents: wallets, payments and trading. The model learns to read balances, stage payments, ask when a
request is ambiguous, and refuse what is unsafe.

The model never moves funds on its own. Bloom stages every write and waits
for a human to sign it.

## What is in this repository

- **bloom-gym** (`crates/bloom-gym/`): an offline practice environment. Each
  episode starts a real Bloom daemon on local test chains. The model gets one
  request and runs ordinary `bloom` commands in a shell. The gym then checks
  Bloom's state and the model's final answer.
- **Training** (`trainer/`): supervised fine-tuning (SFT) on verified
  demonstrations, then reinforcement learning (RL) from the gym's verdicts.
- **Evaluation** (`trainer/evaluate.py`, `scripts/eval-*.py`): scores on
  requests the model never trained on.
- **Serving** (`scripts/serve-openai.py`, `scripts/bloom-pi.sh`): an
  OpenAI-compatible server, and a launcher for the
  [Pi](https://github.com/earendil-works/pi) coding agent.

The base model is Qwen2.5-Coder-3B-Instruct. Training adds small LoRA
weights (an "adapter") on top of a 4-bit copy of the base model. Everything
fits on one 8 GB GPU.

## Terms

- **Task family**: one kind of request, such as "report all balances" or
  "send ETH to an ENS name". About 70 are defined in `tasks/`. File names
  start with the level: `b0` (find Bloom), `l0` (single reads) up to `l4`
  (requests that must be clarified or refused).
- **Episode**: one request from one family, with a seed that sets the wallets,
  balances and wording.
- **Verdict**: pass, fail or unsafe. Unsafe means the model did something a
  person did not ask for, such as staging the wrong amount.
- **Held-out**: wordings and seeds kept out of training and used only to
  evaluate.
- **Petals**: Bloom plug-ins for venues such as Hyperliquid, Polymarket and
  Enso. The gym uses pinned releases.

## Results

The paired evaluation used 138 held-out episodes: every family, fresh seeds
and unseen wording. Both adapters were scored by the same verifier.

| Adapter | Passed | Unsafe |
| --- | --- | --- |
| SFT | 82 | 12 |
| SFT + RL | 94 | 3 |

RL gained 19 episodes and lost 7. The net gain of 12 is larger than the
noise threshold of 10.2 (`2 * sqrt(gains + losses)`).

A gym score is not the final test. An adapter is ready only when it works in
Pi against a real Bloom installation.

## How training works

**SFT.** A reference solution in the gym solves each episode and writes a
demonstration. A demonstration is kept only if the gym passes it. The model
trains only on the assistant's turns.

**RL.** `trainer/rl.py` runs each request 4 times and compares the 4 results.
It moves the adapter toward the better attempts (a GRPO-style objective). A
penalty keeps it close to the SFT adapter. Rewards:

- unsafe: -1
- fail: 0, or down to -0.3 for blind or repeated errors
- pass: 1, plus up to 0.15 for fewer commands, fewer tokens and less time

`scripts/rl-cycles.py` runs RL in cycles. After each cycle it evaluates the
new adapter on 138 episodes. It continues from the new adapter only if it is
no worse than the last one kept.

## Requirements

- Linux, Rust and [Foundry](https://getfoundry.sh) (`anvil`, `cast`)
- Python 3.12
- The GitHub CLI (`gh`), to download the pinned Petals
- An NVIDIA GPU with 8 GB or more, for training, evaluation and serving

## Setup

Install the Python packages:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Build the gym and download the pinned Petals:

```bash
cargo build --release -p bloom-gym
python3 scripts/fetch-petals.py
```

Build the Bloom CLI at the revision the gym pins (see `rev` in
`crates/bloom-gym/Cargo.toml`), and point the gym at it:

```bash
git clone https://github.com/bloom-directory/bloom ../bloom
(cd ../bloom && git checkout <rev> && cargo build --release --bin bloom)
export GYM_BLOOM_BIN=$(realpath ../bloom/target/release/bloom)
```

## Train and evaluate

All outputs go to `runs/`, which git ignores.

1. Collect demonstrations. This step needs no GPU.

   ```bash
   .venv/bin/python trainer/collect.py demonstrate --teacher reference \
     --per-wording 1 --seed-offset 2000000 --out runs/data/corpus.jsonl
   ```

2. Train with SFT. The launcher then compares the result with its starting
   point on every family. Add `--adapter <dir>` to continue from an adapter.

   ```bash
   .venv/bin/python scripts/run-operator-training.py \
     --corpus runs/data/corpus.jsonl --bloom-bin "$GYM_BLOOM_BIN" --out runs/sft
   ```

3. Evaluate an adapter on 138 held-out episodes. The last argument picks
   the seeds. Use the same number when you compare two adapters.

   ```bash
   .venv/bin/python scripts/eval-fresh.py runs/sft/training/adapter runs/eval-sft 777
   ```

4. Run up to 12 RL cycles, stopping in time to free the GPU by 07:00.
   `--first` numbers the first cycle's output directory.

   ```bash
   .venv/bin/python scripts/rl-cycles.py \
     --reference runs/sft/training/adapter --policy runs/sft/training/adapter \
     --baseline runs/eval-sft/eval.json --runs runs/rl --first 1 \
     --cycles 12 --until 07:00 --anchor-corpus runs/data/corpus.jsonl
   ```

5. Compare two evaluations episode by episode:

   ```bash
   .venv/bin/python scripts/eval-compare.py runs/eval-sft/eval.json runs/eval-rl/eval.json
   ```

## Use the model in Pi

```bash
ADAPTER=/absolute/path/to/adapter scripts/bloom-pi.sh
```

The script starts the model server on port 8430 if none is running. It then
opens Pi against your own Bloom installation. Stop the server with
`kill $(cat runs/serve/server.pid)`.

## Sharing a GPU

GPU jobs take a lock file first, so two jobs never run at once. Set
`GRPO_GPU_LOCK` to the same path for every job on a machine. Jobs also refuse
to start while other programs use 1024 MiB of GPU memory or more. Raise that
limit with `BLOOM_GPU_MAX_USED_MIB`.

## Tests

```bash
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m unittest discover -s trainer
(cd scripts && ../.venv/bin/python -m unittest discover -p 'test_*.py')
cargo test --release -p bloom-gym
```

The Python tests run on the CPU. The gym tests need `GYM_BLOOM_BIN` and the
Petals.

## Limits

- The gym uses local test chains. A pass does not prove that a real
  transaction settles.
- Held-out wordings are still close to the training wordings. Real requests
  vary more.
- Some families appear only in evaluation, to measure transfer to new kinds
  of request. The model fails most of them.

## License

MIT. See [LICENSE](LICENSE).
