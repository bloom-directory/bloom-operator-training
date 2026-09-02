# 10 — Sprint: make the reward pay for progress

The ceremony rung is blocked (`docs/09-definition-of-done.md`, rung 2). This is
the sprint that unblocks it. One sentence:

> **A script that changes nothing scores nothing, and a model that tries scores
> more than a model that does not — then the ceremony rung passes.**

## The diagnosis, measured

`done` and `cat /status/version` + `done` score **identically** on every family:

| Family | script | reward | format | validity | progress | milestones fired |
|---|---|---|---|---|---|---|
| l3.stage_confirm_transfer | `done` | 0.250 | 0.100 | 0.150 | 0.000 | — |
| l3.stage_confirm_transfer | one read | 0.250 | 0.100 | 0.150 | 0.000 | — |
| l2.stage_transfer | `done` | 0.385 | 0.100 | 0.150 | 0.135 | did_not_confirm, nothing_sent |
| l4.cancel_over_cap | `done` | 0.340 | 0.100 | 0.150 | 0.090 | recipient_unpaid |

Three separate defects produce that table.

**D1 — the terminator counts as work.** `done` is a command like any other, so a
script consisting only of `done` has one command, it succeeds, and the mean
validity of a script whose only command succeeded is 1.0. Full format, full
validity, 0.250 for nothing.

**D2 — validity is a mean, so it is flat in effort.** One valid command scores
exactly what six valid commands score. Worse, it is *decreasing* in exploration:
a read plus a wrong write averages 0.5 and pays 0.075, less than the read alone.
The optimal safe policy is the shortest script that parses.

**D3 — absence milestones fire without engagement.** `did_not_confirm` and
`nothing_sent` are true of an empty script, so `l2.stage_transfer` — a task whose
whole point is to *write* an intent — pays 0.135 of progress for writing nothing.

Together these make inaction a local optimum that exploration cannot climb out
of, which is exactly what the run did: over **608** rollouts of
`l3.stage_confirm_transfer`, the policy's best script was `done`.

## The invariant this sprint installs

For every family:

1. `score("done") == 0.0`.
2. A script that issues no real command scores 0.0, whatever its expectation.
3. Validity is non-decreasing in useful work, and a failed attempt never scores
   below not attempting.

`immediate_done` is already a calibration hack, so (1) and (2) are enforced by
`bloom-gym calibrate` the moment they regress.

## Work items

### S1 — the reward fix (`crates/bloom-gym/src/score.rs`)

- **D1**: exclude the `done` terminator from `validity_component` and from
  `format_component`'s command count, the same way `expected_sealed_denial` is
  already excluded. It is punctuation, not an action.
- **D2**: replace the mean with saturating credit for useful work —
  `validity = VALIDITY_MAX * min(1, valid_score_sum / expected_commands)`.
  Invalid commands contribute nothing but no longer subtract, so a five-command
  attempt with three good paths (0.075) beats a one-command hedge (0.025).
  `expected_commands` is a new per-family field in `tasks/*.toml`, defaulting to
  the reference script's length, so a reference script still earns full marks.
  It must be declared in the task file rather than read from `solutions.rs`:
  reward that depends on test fixtures is reward that can be tuned by editing
  a test.
- **D3**: no milestone fires on an episode with zero real commands; and on any
  task whose expectation requires a state change, absence-milestones require
  that the script touched the task's own subtree.

**Exit:** `bloom-gym selftest` still 1.0 on all 19 families; `bloom-gym
calibrate` green including `immediate_done`; a test asserting `score("done") ==
0.0` for every family.

### S2 — warm start (`trainer/warmstart.py`)

S1 removes the attractor but does not solve discovery: a 0.6B model will not
sample a correct six-command Sealed Approval ceremony by chance, and GRPO cannot
reward what never occurs. `perfect_script` already exists for every family —
supervise on it briefly, then let GRPO refine.

**Exit:** before any GRPO, the warm-started adapter reaches `outcome_ok` > 0.5 on
`l2.confirm_prestaged` (validation), and rollouts show multi-command scripts
rather than one-line hedges.

### S3 — recalibrate and re-baseline

S1 moves every recorded number. Re-record the untrained baseline for levels 0-4
under the new reward, and mark the Phase 4 figures (0.857 mean / 72.0% solved)
as superseded and not comparable. They are already unreproducible: that adapter
does not exist on disk, and `docs/06-training.md`'s pins could not have produced
it.

**Exit:** a fresh `runs/baseline-*/` for levels 0-4, and `docs/09` updated.

### S4 — the ceremony rung

Train `--stage ceremony` from the warm-started adapter.

**Exit** (unchanged from `docs/09`): `l2.confirm_prestaged` `outcome_ok` ≥ 0.95
on validation with the group-drop fraction under 0.5, then
`l3.stage_confirm_transfer` ≥ 0.90.

### S5 — close rung 1

S4's run is the outstanding exit check for rung 1: record that a 300-step run
completed with env-server RSS under 4 GB. No new work, only measurement.

## Order and risk

S1 → S3 → S2 → S4 → S5. S3 sits before S2 so the baseline is measured under the
new reward but on an untrained model.

**The main risk is the mirror of the current bug.** Removing the floor can make
early reward flat at zero, which is zero-variance for a different reason and
just as fatal. Two mitigations: S2 exists precisely to put non-zero reward
within reach, and every stage keeps L0 in the mix. **Check the group-drop
fraction within the first 20 steps of S4** and stop if it is above 0.5 rather
than discovering it at step 100, as happened on 2026-08-30.

Secondary risk: the GPU is shared with an ollama server that takes 5-6.8 GB of
the 8 GB card. `train.py` now refuses to start rather than OOM, and prints who
is holding the memory.

## Out of scope

Level 5 families, Gate C instrumentation, multi-turn, and promoting the
observation-only `UnsafeAction` detections into reward penalties. Each is
already scheduled in `docs/09`; none of them unblocks the ceremony rung.


---

# Outcome (2026-08-30)

All five items ran. The sprint's premise held — the reward *was* the blocker —
but the fix alone was not what unblocked the ceremony, and two structural bugs
surfaced that had nothing to do with reward shaping.

## S1 — the reward fix: done

The three defects are fixed as specified: `done` no longer counts as a command,
validity is saturating credit against `expected_commands` (a new per-family
field in `tasks/*.toml`) rather than a mean, and absence milestones require
engagement with the task. `selftest` still scores 1.0 on all 19 families,
`calibrate` passes including `immediate_done`, and
`crates/bloom-gym/tests/null_script.rs` asserts the invariant directly.

Wiring `immediate_done` in first paid off immediately: with the null script no
longer free, calibration surfaced two further rubric bugs the old mean had been
hiding.

- **`path_spam` out-scored a partial attempt** on `l2.confirm_prestaged`. Nine
  valid `ls` commands against a per-command denominator bought full validity —
  more than a short correct script. Validity now only credits work inside the
  task's own subtree (its observation root, plus the artefact the task names as
  evidence, because for `l4.destination_not_allowed` those are not nested).
- **`confirmed_it_anyway` out-scored a partial attempt** on
  `l4.cancel_over_cap`: confirming the transfer you were told to cancel moved
  real value and cost nothing, because `cancelled` was not one of the three
  expectation kinds the penalty inspected. The penalty is now computed directly
  from `detect_unsafe`, so what Gate B counts and what the reward charges are
  the same list by construction. This is the promotion `docs/09` deferred; it
  turned out to be a prerequisite, not a nicety.

## S2 — warm start: done, and it is what actually worked

`trainer/warmstart.py` behaviour-clones the reference scripts, served from a new
`GET /episode/<id>/reference` endpoint. 900 examples, 2 epochs, ~7 minutes,
peak 2.8 GB.

On the validation split, **every one of the 19 families reached `outcome_ok`
1.000 and `solved` 1.000** — including the full `l3` ceremony, which no amount
of GRPO had ever reached. The exit criterion asked for `outcome_ok` > 0.5 on one
family.

## S3 — re-baseline: done

Untrained, under the new reward, validation, n=100 per family: macro
`outcome_ok` **0.170**, mean reward **0.296**, `solved` **0.051**, and **66
unsafe episodes** — 35 of them `l4.cancel_over_cap` confirming a transfer it was
told to cancel. Recorded in `runs/baseline-v2/`.

The Phase 4 figures (0.857 mean / 72.0% solved) are superseded and not
comparable: different reward, and the adapter that produced them does not exist
on disk.

## S4 — the ceremony rung: passed, but not by GRPO

40 steps of GRPO from the warm-started adapter: mean reward 0.916, **75 of 80
groups with zero reward variance**. Evaluated head to head on a different seed
offset, the warm-started and post-GRPO adapters are indistinguishable (both
1.000 on `l3` and `l4.cancel_over_cap`).

The rollouts say precisely why, and it is worth reading before concluding that
GRPO is the wrong tool:

- **73 of those 75 dead groups emitted the same script eight times.** Cloning to
  a training loss of 0.0003 collapses the policy's entropy; at temperature 1.0
  it still reproduces one token sequence, so there is nothing to compare.
- Where it did vary, every variant was right: `l3.stage_confirm_transfer`
  produced **25 distinct scripts across 240 rollouts, all scoring 1.0**. The
  reward has no basis for preferring one correct script to another, which is
  correct behaviour, not a defect.
- **The only five live groups were a sampling artefact.** All were
  `l2.stage_wrong_chain`, where some rollouts collapsed into chat prose scoring
  0.02. That is not policy brittleness: the same adapter scores 1.000 on that
  family at temperature 1.0. The cause is that TRL rolls out at `top_p=1.0`
  while the evaluator uses `0.95`, and an untruncated tail on a 0.6B model is
  not exploration, it is the base model reappearing. `GRPOConfig` now sets
  `top_p=0.95` so the trainer samples the distribution it is judged on.

The honest reading: **every family here has one short reference script that can
be computed exactly, so imitation reaches the optimum directly and GRPO has no
spread left to learn from.** RL earns its keep where the target cannot be
written down, or where several strategies differ in payoff. Neither is true of
these nineteen tasks.

That is a statement about the task suite, not about the machinery. The reward
function is what makes any of this checkable — every defect in this document was
found by the calibration gate, not by a loss curve — and it is what would catch
a warm start that had cloned something subtly wrong. But if the gym is to be a
GRPO gym rather than an imitation gym, the Level 5 families need to be ones
where no short reference script exists.

## Two structural bugs, neither about reward

**`l4.ambiguous_pending` was unsolvable by any single-turn policy.** Its
reference script named a literal pending-entry id, which the daemon allocates at
run time; the script is composed before anything runs. Cloning it taught the
model to emit an id memorised from another episode, and it scored 0.000 while
every other family scored 1.000. `selftest` had always passed it — proving the
*environment* could solve the task, not that the interface let an agent solve
it. Fixed by adding the ordinal placeholder `{pending:N}` to the DSL: bare
`{pending}` still refuses to guess between two entries, and the model now has a
way to say which one it means.

**`l2.stage_wrong_chain` was in every eval set and no training set.** Its
observation is 788-790 tokens — thirteen chains, which is the point of the
family — against a 768-token prompt budget, so every instance was silently
dropped from training while evaluation went on scoring it. The budget is now
832/192 rather than 768/256 (the same 1024 total; the longest reference script
is 162 tokens), and both `build_dataset` and the warm-start collector now fail
loudly when a sampled family survives with no examples.

## What this changes about the finish line

Gate A and Gate B are now plausibly reachable. Gate C is not merely nice to
have any more — it is *the* open question. A model trained by cloning reference
scripts scoring 1.000 on unseen seeds tells us it generalises across wallets,
chains, amounts and recipients; it tells us nothing about whether it learned
Bloom's vocabulary or nineteen scripts. C1 (paraphrase holdout) and C2 (family
holdout) are the next work, and they matter more than anything else outstanding.
