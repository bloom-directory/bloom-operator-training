# 06 — Training (Python, 6 GB VRAM)

## Hard constraints, restated

RTX 2060 Max-Q, **6144 MiB**, compute capability **7.5**.

- **fp16 only.** Turing has no bf16. Passing `bf16=True` will either error or
  silently fall back; either way it is wrong.
- **No FlashAttention-2** (requires sm_80+). Use `attn_implementation="sdpa"`.
- **No vLLM.** A colocated vLLM server plus the trainer does not fit in 6 GB.
  Use TRL's default HuggingFace generation path. It is slower, and that is the
  correct trade at this size.
- **KV cache is the binding constraint.** Qwen3-0.6B costs ~112 KB/token
  (28 layers x 8 KV heads x 128 head_dim x 2 tensors x 2 bytes). The token
  budget below is not a suggestion.

## Environment setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cu121 torch==2.4.1
pip install transformers==4.51.3 trl==0.23.0 peft==0.13.2 accelerate==1.0.1 \
            datasets==3.0.1 requests
```

**Pin these versions.** TRL's `GRPOTrainer` API has moved repeatedly; an
unpinned install is the most likely cause of a plan that stops matching reality.
If you must upgrade, re-verify the reward-function signature contract below
first with `scripts/smoke-train.sh`.

## Budget

| Setting | Value | Why |
|---|---|---|
| `max_prompt_length` | 768 | system + instruction + observation |
| `max_completion_length` | 256 | the script |
| `num_generations` (G) | 8 | group size for GRPO |
| `per_device_train_batch_size` | 8 | must equal G |
| `gradient_accumulation_steps` | 4 | 4 prompts per optimizer step |
| `gradient_checkpointing` | True | trades compute for memory; needed |
| `learning_rate` | 1e-5 | LoRA; lower than usual SFT rates |
| `lr_scheduler_type` | cosine | with `warmup_steps=10` |
| `beta` (KL coefficient) | 0.02 | small; raise to 0.05 if output degenerates |
| `max_grad_norm` | 0.1 | fp16 stability |
| `temperature` | 1.0 | needed for within-group diversity |

Expected peak VRAM: weights ~1.2 GB + activations with checkpointing ~0.8 GB +
KV for 8 x 1024 ~0.9 GB + fragmentation ≈ **3.5–4.5 GB**. Headroom is
deliberate; fragmentation on 6 GB cards is real.

Set before launching:
```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

## LoRA

```python
from peft import LoraConfig
peft_config = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
    target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
)
```

LoRA is not only a memory optimisation. With PEFT, TRL computes the reference
logprobs by **disabling the adapter** rather than loading a second copy of the
model. On 6 GB that difference is the whole game.

## Trainer skeleton

`trainer/train.py`:

```python
import os, requests
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from trl import GRPOConfig, GRPOTrainer
from peft import LoraConfig

GYM = os.environ.get("GYM_URL", "http://127.0.0.1:8420")
SYSTEM = open("trainer/prompts/system.txt").read()

def build_dataset(n, split):
    rows = []
    for task_id, seed in sample_tasks(n, split):
        ep = requests.post(f"{GYM}/episode",
                           json={"task_id": task_id, "seed": seed}).json()
        rows.append({
            "prompt": [
                {"role": "system", "content": SYSTEM},
                {"role": "user",
                 "content": f"{ep['instruction']}\n\n{ep['observation']}"},
            ],
            "episode_id": ep["episode_id"],
        })
    return Dataset.from_list(rows)
```

### The reward function contract

TRL calls reward functions as `f(completions, **kwargs)`, where every extra
dataset column arrives as a list in `kwargs`. Verify this holds for your pinned
TRL version in `scripts/smoke-train.sh` before trusting it.

```python
def bloom_reward(completions, episode_id, **kwargs):
    out = []
    for completion, ep_id in zip(completions, episode_id):
        script = completion[0]["content"] if isinstance(completion, list) else completion
        try:
            requests.post(f"{GYM}/episode/{ep_id}/exec",
                          json={"script": script}, timeout=30)
            r = requests.post(f"{GYM}/episode/{ep_id}/score", timeout=30).json()
            out.append(float(r["reward"]))
        except Exception:
            out.append(0.0)          # never crash the run on an env failure
    return out
```

**A critical detail:** the same `episode_id` is used by all G generations in a
group, but each generation mutates that episode's machine state. **You must give
each generation its own episode.** Two correct options:

1. *(preferred)* Make `/episode/{id}/exec` **fork**: the server clones the slot's
   pre-state, runs the script against the clone, and scores the clone. The
   parent episode stays pristine and can be forked G times. This keeps one
   dataset row per prompt, which is what GRPO expects.
2. Have the reward function call `POST /episode` with `{task_id, seed}` carried
   in the dataset row, creating a fresh episode per generation. Simpler to
   build, but costs a full reset per generation.

Start with option 2 for Phase 3 because it is hard to get wrong, and move to
option 1 if the environment becomes the bottleneck. Carry both `task_id` and
`seed` as dataset columns either way.

### Config

```python
config = GRPOConfig(
    output_dir="runs/l01",
    learning_rate=1e-5, lr_scheduler_type="cosine", warmup_steps=10,
    per_device_train_batch_size=8, gradient_accumulation_steps=4,
    num_generations=8, max_prompt_length=768, max_completion_length=256,
    temperature=1.0, beta=0.02, max_grad_norm=0.1,
    fp16=True, bf16=False,                 # Turing: fp16 only
    gradient_checkpointing=True, use_vllm=False,
    logging_steps=1, save_steps=50, num_train_epochs=1,
    report_to="none",
)

model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3-0.6B", torch_dtype="float16", attn_implementation="sdpa")
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
```

Disable Qwen3 thinking mode in the chat template:
```python
tok.chat_template = tok.chat_template.replace(
    "{%- set enable_thinking = true %}", "{%- set enable_thinking = false %}")
```
Verify by asserting that a rendered sample prompt contains no `<think>` token.
If the template string does not match, apply
`tokenizer.apply_chat_template(..., enable_thinking=False)` instead and confirm
TRL forwards it; if it does not, pre-render prompts to plain text and pass
`prompt` as a string rather than a message list.

## fp16 stability

fp16 GRPO can produce NaN losses where bf16 would not. If loss goes NaN:

1. Confirm `max_grad_norm=0.1` is actually applied.
2. Lower the learning rate to 5e-6.
3. Raise `beta` to 0.05 to keep the policy near the reference.
4. As a last resort, load the base model in fp32. At 0.6B with LoRA that is
   ~2.4 GB of weights and still fits; only the LoRA parameters carry optimizer
   state.

Do **not** reach for 8-bit quantisation. It interacts badly with the logprob
computation GRPO depends on.

## What to watch

Log every step and actually read them:

- `reward` mean and **standard deviation**. Std collapsing toward zero means
  every rollout in the groups scores alike — no gradient. That is the number to
  watch, more than the mean.
- fraction of groups dropped for zero variance (from `04-task-suite.md`). Above
  0.5, stop.
- `kl` — if it climbs steadily, the policy is drifting; raise `beta`.
- mean completion length. Collapse toward a very short constant output is the
  classic degenerate solution; check whether some trivial script is scoring
  well, and if so the bug is in the rubric.
- per-level pass rate on validation, for curriculum promotion.

## Baseline first

**Before any training**, run the untrained model over the 200-episode held-out
set and record the mean reward. Phase 4's gate is +0.15 absolute over that
number. Without a recorded baseline the gate is unmeasurable, and a run that
merely looks like it is improving proves nothing.
