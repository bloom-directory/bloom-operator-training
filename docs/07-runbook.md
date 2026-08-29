# 07 — Runbook

## Prerequisites

Install Foundry (`anvil`, `cast`) using the official installer from
`https://getfoundry.sh`, then run `foundryup`. `bloom-it` looks for the binaries
in `~/.foundry/bin` first, then on `$PATH`.

```bash
anvil --version && cast --version

# Rust toolchain matching the Bloom workspace
cd /home/user/code/bloom/bloom && cat rust-toolchain.toml 2>/dev/null

# GPU sanity
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv
# expect: NVIDIA GeForce RTX 2060 with Max-Q Design, 6144 MiB, 7.5
```

## Build

```bash
cd /home/user/code/bloom/bloom-grpo-gym
cargo build --release -p bloom-gym
```

## Day-to-day

Terminal 1 — the environment:
```bash
./target/release/bloom-gym serve --port 8420 --workers 8 --log-dir runs/envlog
```

Terminal 2 — the trainer:
```bash
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export GYM_URL=http://127.0.0.1:8420
python trainer/train.py --levels 0,1 --steps 500 --out runs/l01
```

Terminal 3 — watch:
```bash
watch -n2 nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv
tail -f runs/envlog/episodes.jsonl | jq -c '{task_id, reward, milestones}'
```

## Gates

```bash
scripts/smoke-env.sh       # Phase 1
scripts/smoke-reward.sh    # Phase 2
scripts/smoke-train.sh     # Phase 3
scripts/baseline.sh        # record the untrained baseline (before Phase 4)
scripts/eval.sh runs/l01   # held-out evaluation
```

## Debugging, in order

When training does not work, follow this order. It is ranked by how often each
is the actual cause.

**1. Read the episode log before touching a hyperparameter.**
```bash
jq -s 'sort_by(-.reward) | .[0:20] | .[] | {reward, script}' runs/envlog/episodes.jsonl
```
Look at the highest-reward scripts. If any of them obviously should not have
scored well, you have a reward bug. Fix that and nothing else.

**2. Check reward standard deviation per group.** If it is near zero, GRPO has
no gradient by construction. Add easier tasks or turn on zero-variance
filtering. This is not a learning-rate problem and no optimizer setting will
rescue it.

**3. Check the completion length distribution.** Collapse to a short constant
means a degenerate script is scoring well. Back to step 1.

**4. Check that the model can express the answer at all.** Run the base model
on 20 Level 0 tasks with temperature 0 and read the raw output. If it cannot
emit a syntactically valid one-line script, the problem is the system prompt or
the chat template, not RL. Fix the prompt.

**5. Only now consider hyperparameters.**

## Common failures

| Symptom | Cause | Fix |
|---|---|---|
| CUDA OOM at step 1 | KV cache | lower `num_generations` to 4, then `max_completion_length` to 192 |
| CUDA OOM after ~50 steps | fragmentation | `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` |
| Loss is NaN | fp16 | see `06-training.md` fp16 stability |
| `bf16 is not supported` | wrong dtype for Turing | `fp16=True, bf16=False` |
| FlashAttention import error | sm_75 | `attn_implementation="sdpa"` |
| Reward always exactly 0.0 | env unreachable or exec 500s | `curl localhost:8420/healthz`, read the env log |
| Reward always exactly 1.0 | task too easy or rubric inverted | run `scripts/smoke-reward.sh` |
| Episodes leak, pool exhausts | trainer not calling DELETE | the 120 s reaper should cover it; check it is running |
| Anvil ports collide | `pick_free_port` race | retry the bind up to 5 times |
| Env slow (>3 s/episode) | respawning anvil rather than resetting | use `anvil_reset`, not a new process |

## Housekeeping

- Episode home directories go under `$TMPDIR`; make sure they are deleted. A
  leaked temp dir per episode fills an NVMe faster than expected.
- `runs/envlog/episodes.jsonl` grows quickly. Rotate per run.
- Keep every LoRA checkpoint that passes a gate. They are a few megabytes each,
  and being able to bisect a regression is worth far more than the disk.
