# Corrected operator training

The first 3B NF4 run completed, but only 4 of 82 validation episodes passed.
Its adapter confused opening and closing tool-call tags. A six-prompt GPU
comparison found valid framing on 1/6 prompts with either the original loader
or FP32-prepared loading. Precision preparation alone did not fix the behavior.

This next experiment remains supervised imitation, not GRPO. Establishing
valid autoregressive tool use comes before reward optimization.

## Changes

- Keep the frozen base's tied weights, but use an independent output-head LoRA
  adapter. PEFT 0.20's tied adapters expose distinct Parameters sharing storage;
  AdamW updates that storage twice with separate moments. Reject such storage
  aliases before optimizer creation, including when resuming an old adapter.
- Save training precision alongside the adapter. Evaluation and serving use
  the same loader: NF4, FP32-prepared nonquantized base, FP32 adapter weights,
  BF16 autocast. Save/reload must match logits within absolute tolerance 1e-5
  on both a short example and the longest selected context.
- Seed family sampling instead of selecting corpus-order prefixes. The planned
  next run uses six trajectories per family, seed 42, three epochs, accumulation
  eight, microbatch one, 8192 context cap, and CPU activation offloading.
- Normalize the final partial accumulation group by its actual example count.
- Weight both tool delimiters by 16 and train the independent head at 1e-3,
  against 1e-4 for the other adapters. The first tiny run had exact reload
  parity but immediately generated EOS: opening-tag probabilities remained
  around 0.016–0.018% despite mean loss falling to 0.449. These settings address
  that observed failure and must pass the same autoregressive gate.
- New adapters use strict complete tagged bash calls in evaluation and serving.
  Malformed outputs are not repaired into calls. Legacy artifacts retain their
  existing loading and repair behavior; they do not inherit a parity claim.

## Preflight

From this checkout, using the installed training Python and Anvil on PATH:

```sh
python scripts/prepare-operator-run.py --bloom-bin /absolute/path/to/pinned/bloom
```

The default prepares and checks; it does not start full training. `--check`
checks the corpus contract, selected examples and real CLI cancellation without
loading a model. GPU preflight fits two read-only trajectories for twelve epochs,
checks reload parity and exact strict calls, runs both episodes (including one
with at least two calls), then probes full-context memory with the same selected
examples, batching and accumulation as the proposed full run. Any failed gate
stops the launcher and leaves its evidence and adapter for diagnosis.

Use a fresh `--out` to preserve prior experiments. `--train` requests the full
run after preflight and then a strict 164-episode validation sweep.
After a successful standalone preflight, `--verify-ready` checks that its code,
packages, base revision, binaries, corpus, reports and GPU still match;
`--start-prepared` performs those checks and starts the full run without
repeating overfit training. Adapters carry the actual base revision and saved
tokenizer, so inference reconstructs those rather than a newer cache entry.
An overfit
pass demonstrates learnability and pipeline behavior, not generalization.

## Remaining data and capability work

The 458-row bootstrap corpus is reference-script demonstrations with seen
wording. It does not teach student-error recovery, nonzero wallet accounts, or
the discovery reads required by the system prompt. Seeded selection improves
coverage of existing examples; it does not fill those gaps. Generate and replay
additional demonstrations under the real contract, then collect certified
corrections from the corrected candidate. Keep held-out wording and validation
seeds out of training. Report raw frame rates, task success, infrastructure
errors and unsafe actions separately. The full production gate and an external
per-request write-authority boundary remain separate requirements.

Do not merge these independent-head adapters into the tied base or export them
to another format without a new parity test. This experiment loads unmerged
safetensors adapters against the original frozen base.

## Verified preflight, 2026-10-08

The framing configuration at `a00d0df4f2d48553e980a6ed6c598b830aa22ee3`
passed on the RTX 3070 with Torch 2.4.1+cu121, Transformers 4.56.1, PEFT 0.20.0,
and bitsandbytes 0.45.5. Frozen base revision:
`488639f1ff808d1d3d0ba301aef8c11461451ec5`.

- All 190 Python tests passed, including refusal of stale preflight sources,
  changed reports, insufficient free VRAM and existing full adapters.
- Tiny overfit: all 60 updates completed in 526.6 seconds, peak allocated VRAM
  4,264 MiB. All three generated calls were exact strictly tagged bash calls.
  Both read-only episodes passed; discovery performed two calls before answering.
- Save/reload logits were identical at all four checked contexts: 3,431,
  3,454, 4,778 and 4,800 tokens. No repairs or constrained decoding were used.
- The full-configuration stress probe completed two epochs and four optimizer
  updates in 299.7 seconds, peak allocated VRAM 4,853 MiB. It used the selected
  972 teacher turns and exercised 7,269-token contexts with initialized Adam state.
- `--verify-ready` passed against the preserved ready state. All six committed
  Cargo/release dependency groups passed the workspace pin checker.

These gates authorize the next experiment; they do not establish broader task
success or production suitability. The full run has not started. It will use
246 seeded trajectories across all 41 families, with a fresh adapter, and end
with strict validation on 164 episodes across both wording pools. Losses with
delimiter weighting describe that objective, not ordinary token perplexity.
