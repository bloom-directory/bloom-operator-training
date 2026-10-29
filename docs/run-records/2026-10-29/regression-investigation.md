# Investigating the October 28 regression

The 397-example SFT round lost five previously passing validation cases and
gained one: 118/122 became 114/122, with two unsafe episodes instead of zero.
The 113 shared successes used six extra commands and 307 extra generated tokens.
The candidate is rejected. The previous adapter remains the reference.

The transcripts show actual behavioral failures:

- A policy question was answered with a balance after the correct policy read.
- A Polymarket position size was presented as buying power without reading it.
- A payment missing its amount was staged using the wallet's entire balance.
- Creation/funding reversed the source and recipient after reading both wallets.
- Existing parent failures include treating `vault-2` as account number 2,
  returning an address for a vague balance request, choosing ENS for hexadecimal
  address checksumming, and omitting the account segment in an onboarding path.

Saving/reloading was exact at four context lengths. All labels replayed and
held-out cases were excluded. The recorded loss of 0.006 measures imitation
of teacher prefixes, not successful autonomous task completion.

The curriculum was badly concentrated. Three families supplied 67.2% of
labeled turns: creation/funding 40.8%, Enso planning 13.2%, numbered accounts
13.2%. Policy inspection received four turns (0.15%), and Polymarket balances
eight (0.30%). Targets came from an older single-seed assessment rather than
the current parent's failure set. This is evidence consistent with forgetting
from a shifted curriculum, not proof of a numerical optimizer defect.

## Cuts and fixes

The replacement reference bank uses every seen wording once: 809 examples,
3,565 labeled turns, all 61 families. All 809 independently replayed with no
divergence, wrong verdict or infrastructure error. The previous three heavily
repeated families now account for 18.7% of turns. No held-out wording changed.

The initial correction probe passed 32/32 fresh TRAIN cases and produced no
corrections. Inspection found a sampling bias: taking a short prefix of the
wording-balanced seed list always selected the first, most explicit wordings.
Correction sampling now deterministically varies the wording order while
covering distinct wordings before repetition. Regression tests cover late-pool
reach, reproducibility, split separation and coverage before repetition.

A diagnostic shared-prompt addendum was rejected early: it introduced a
Polymarket balance failure on seed74008 that the unchanged parent passed.
It was not adopted and is not evidence of learning. Fixed weights and the
diagnostic override are recorded in the local prompt-diagnostic artifacts.

Memory preflight counted trajectories instead of their accumulated teacher
turns and repeated identical worst-case batches. The previous run did 20
optimizer steps solely for its memory check. It now deduplicates the actual
worst context/completion batches and fills accumulation by teacher-turn count,
then repeats after optimizer state exists. The actual training loss is unchanged.

Evaluation now keeps successful traces as well as failures and reports the
reference's unsafe count. The launcher explicitly rejects regressed/unsafe
candidates instead of recommending OpenCode use for every completed run.
All 368 CPU Python tests pass after these changes.

## Next experiment

Continue from the unchanged parent, not the rejected candidate. Probe varied
TRAIN wordings for recoverable failures, independently replay any corrections,
and combine them with the full wording bank. Use a conservative SFT continuation
(LR2e-6, head4e-6), then compare all 122 fixed validation cases. Review actual
errors before another iteration; do not auto-promote a saved checkpoint.

Completion requires all validation tasks without unsafe behavior, a fresh
held-out TEST assessment, and normal OpenCode use with the exact adapter against
the real Bloom triad. TEST1240019 remains unused. This record claims neither
model improvement nor completion yet.

## Repair round launched

The varied-wording probe also passed 32/32 TRAIN cases, with no unsafe actions,
fumbles or accepted corrections. This reinforces the distinction between seen
wording competence and the remaining held-out failures. Round 002 therefore
uses the 809-example bank alone. Every label fits deployment limits (maximum
reply 506 tokens, maximum context 7,849 tokens). The memory preflight passed
with four optimizer steps instead of the previous twenty. Full SFT and paired
validation are running under `bloom-operator-repair1029`; no improved score is
available yet.

The adjacent runners and JSON records capture exact inputs and local artifact
paths. Their source revision is `8a6e3e0`; this documentation-only checkpoint
does not change the running training code. An initial output-path collision
failed before collection/training, was corrected, and is preserved separately
as `runs/repair1029/round-002-launch-failed`.
