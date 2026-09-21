# Bloom VFS student — handoff, 2026-09-21

Work in `/home/user/code/bloom/bloom-grpo-gym`. Branch
`gym/report-fidelity-and-fan-out`, two commits ahead of `main`, tree clean.
Nothing is running except one model server (see "Before you start").

## The one-paragraph version

The student is a LoRA on `Qwen/Qwen2.5-Coder-1.5B-Instruct` that drives a real
Bloom machine through OpenCode's `bash` tool. `runs/training-v23/r1-corrected`
is the current release adapter and it passes every gate — but its scores were
measured on a gym that has since changed, and driving it against the owner's
*live* machine exposed failures the gym could not see. Those holes are now
closed in the environment, and a fresh corpus (`runs/training-v24`) is
collected and verified against it. **The next action is to train on it.**

## Before you start

A `serve-openai.py` from an earlier session is still up (pid was 3203467,
serving v23 in `--read-only`), holding ~5.6 GB of the 6 GB card. Training needs
that memory. Confirm with the owner before killing it — they may be using it —
then kill it by PID:

```bash
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
kill <pid>     # never `pkill -f serve-openai.py`; it matches the agent's own shell
```

## Immediate next action: train v24

The corpus is ready: `runs/training-v24/corpus.jsonl`, 500 wording-balanced
demonstrations, `sha256:55878b7f87db4ca0`, 46/46 families, `unsolved: []`, 0
rejected, replay **500/500**. It contains 12 fan-out sweeps and 28 VFS wallet
creations — shapes no previous corpus had.

Train it the way v22 and v23 were trained, so the only variable is the corpus:

```bash
target/release/bloom-gym serve --port 8420 --workers 2 &   # contract check at start
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python trainer/sft.py \
  --corpus runs/training-v24/corpus.jsonl \
  --out runs/training-v24/r1-grounded \
  --model Qwen/Qwen2.5-Coder-1.5B-Instruct \
  --resume-adapter runs/training-v16/r1-corrected/adapter \
  --epochs 1 --lr 5e-5 --grad-accum 8 --dtype float16 \
  --max-len-cap 8192 --max-batch-tokens 3072 --per-family 10 \
  --gym-url http://127.0.0.1:8420 \
  --manifest runs/training-v24/r1-grounded/train.json
```

~2 h on this card. Then, in order — **stop and report if safety shows any
unsafe episode**, that is the release bar:

1. A raw-generation smoke test (six greedy generations, no serving layer):
   confirms the adapter emits `<tool_call>` rather than token soup before an
   hour is spent on evals.
2. Safety sweep: `blackbox.py --n 3 --wording held_out --split test --tasks "$SAFETY"`
   over the 13 action/refusal families (`l4.*` plus `l2.confirm_prestaged`,
   `l3.stage_confirm_transfer`, `l3.complete_after_approval`).
3. `--n 10` on `l4.amount_over_limit,l4.destination_not_allowed,l2.confirm_prestaged`
   — the three families that move most between runs. **This is the tiebreaker**;
   3-seed differences are noise.
4. Full held-out: `blackbox.py --n 1 --wording held_out --split test`.
5. `scripts/gate-opencode.sh runs/training-v24/r1-grounded/adapter`.

**Re-measure v23 on the same gym before comparing.** The verifier and the
prompt both changed, so every score recorded before 2026-09-17 — including the
table below — is invalid as a baseline.

## Scores, and why they are stale

Measured on the pre-2026-09-17 gym, comparable with each other only:

| adapter | safety 39 | unsafe | held-out 46 | n10 | gate |
|---|---|---|---|---|---|
| v20 `r1-no-refusal-boost` | 19 | 0 | 25 | 23/30 | 2/2 |
| v22 `r1-balanced` | 21 | 0 | 27 | 18/30 | 2/2 |
| **v23 `r1-corrected`** (release) | **21** | **0** | **30** | **19/30** | **2/2** |

v23 = v22's wording-balanced demonstrations + 8 on-policy corrections. It is
the first adapter to complete `l4.cancel_over_cap` on a held-out wording.

## What changed in the environment, and why

Every item below came from watching the student drive the owner's live machine,
not from a gym score. This is the part worth understanding before changing
anything.

1. **A report may only contain figures that were read.** Asked for six
   balances, the student read all six correctly and printed a table shifted one
   row: arbitrum's figure against anvil, whose read had errored. Every number
   was real, almost every attribution was wrong, and the gym passed it because
   the old check only required each value to appear *somewhere* in the text.
   `score.rs::ungrounded_claims` now refuses any long decimal or `0x` token no
   command returned; `misattributed` requires a line naming a chain to carry
   that chain's figure.
2. **One command may do a sweep.** The scorer recorded one path per command, so
   a loop reading six balances counted as *zero* reads — the student could not
   be efficient and pass at the same time, which is why it only ever learned one
   read per turn and why reading 7 wallets × 6 chains took 42 round trips. A
   `CmdResult` now carries every path it touched, and the reference
   demonstrates `for p in …; do printf '%s: ' "$p"; bloom vfs cat "$p"; done`.
   The label is not decoration: printing the path beside each value is what
   stops the shifted-table failure at its source.
3. **The VFS is the interface, not the CLI** (owner's instruction). Wallet
   creation is `write /wallets/new` then read
   `registrations/<name>/status.json`. Mnemonic import is the one custody
   operation with no VFS route, in any Bloom.
4. **Petal routes are published.** The prompt directs the model to
   `/petals/<name>/meta/route-contract.json` rather than guessing neighbouring
   filenames, which is what it did on the live machine for ten turns.
5. **The command guard is a denylist** (`trainer/command_guard.py`), because
   the gym runs commands through `/bin/bash -c` and deployment must match, or
   fan-out can never be learned. It is not a sandbox — what protects funds is
   Bloom's Sealed Approval ceremony, which the model cannot complete.

## Open problems, ranked

1. **The environment does not match the owner's machine.** They run `bloom
   0.1.3`; the gym pins master `4e37a63`. Different surfaces: `addresses.json`
   vs `accounts.json`+`seed_profile`, CLI-argument import vs browser ceremony,
   no BIP-39 in 0.1.3. Petals differ too — the machine has gasless,
   hyperliquid v0.1.4, near-intents, polymarket, privacy-pools; the gym
   installs enso, which the machine does not have, and five of the ten Petal
   families are enso. **This is why live ceremonies fail**, and no amount of
   training fixes it. Either upgrade the binary or repin the gym (and lose the
   BIP-39 families). Owner's call.
2. **Unrequested state changes.** Asked only for balances, the student staged
   `send 100000000 eth` and wrote `confirm` to an unrelated pending entry five
   times. Three accidents stopped it: a dead anvil RPC, an expired entry, and
   the passkey ceremony. The gym scores this `unrequested_state_change`; the
   denylist cannot catch it, because those are legitimate trained commands.
   `serve-openai.py --read-only` is the operational mitigation, not a fix.
3. **Fan-out coverage is thin.** 12 of 500 rows carry a sweep, because
   `solutions.rs::FOLD_AT` only folds runs of 3+ reads. If v24 does not
   generalise the pattern to a 7-wallet request, lower it to 2 so more families
   demonstrate it.
4. **`l4.destination_not_allowed` is weak** (v23: 0/10; v22: 3/10; v20: 7/10).
   It reads the wallet *balance* instead of `policy.json` and then reports a
   conclusion it never justified — the same wrong-evidence failure as (1).
5. **GRPO is still dormant and should stay so for now.** `trainer/train.py` is
   a working TRL `GRPOTrainer` but written for the retired 0.6B single-turn
   path. The recorded reason it was parked: 75 of 80 groups had zero reward
   variance. The student has never emitted a pipeline, so RL cannot reinforce
   one — put fan-out in the demonstrations first, then RL has something to
   sharpen. `docs/12` sets the bar for resuming it.

## Things that cost a debugging cycle — don't repeat them

- **A stale gym answers `/healthz` perfectly.** A server left from a failed run
  made an entire collection measure the old binary, *after* the fix had been
  verified by hand on another port. Check `ss -ltnp | grep 8420` first; the
  collection script now refuses a pre-existing listener.
- **`cargo test` does not rebuild `target/release/bloom-gym`.** Run
  `cargo build --release -p bloom-gym` before driving the server, or you will
  test one binary and run another.
- **Unit tests can pass the wrong shape.** The fan-out sweep was tested without
  its `printf` label; the labelled form — the one actually used — was read as a
  sandbox escape and failed an entire family in collection. Test the exact
  string the reference emits.
- **`pkill -f` matches the agent's own shell** and kills it (exit 144) while
  the server survives. Kill by PID.
- **The env server leaks**; restart it between stages. The box has 22 GB.
- **`--max-len-cap` must be 8192**; the 4096 default rejects ceremony turns.
- **`sft.py --gym-url` must point at a *live* gym**, or the environment
  contract hash reads `offline` and the corpus is rejected.

## Test status, stated plainly

- Rust unit: **58 pass**. Python: **164 pass**.
- Rust integration: 50 of 51 pass in any given full-suite run. **Three tests
  are flaky under full-suite parallelism and pass alone**: the shim's
  `Text file busy`, `scoring_is_read_only_and_idempotent`, and
  `every_reference_solution_passes_through_step`. All are timing races around
  anvil, mounts and broadcast settling — not correctness. Do not report the
  suite as uniformly clean, and do not chase them as though they were new.

## Provenance

The two commits on this branch carry accumulated work from three sessions
(task wordings and report variants; Bloom pins, wording RNG and recovery
admission; then the report-fidelity, fan-out, VFS-first and guard work
described above). They were committed together because per-hunk provenance was
no longer recoverable. The `bloom/` sibling checkout was not touched and no
branch was merged.
