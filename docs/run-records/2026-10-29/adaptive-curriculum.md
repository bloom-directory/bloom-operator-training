# Adaptive curriculum experiment

This records the original fresh-request experiment. The subsequent bounded
retry refinement is recorded in [hard-request-reuse.md](hard-request-reuse.md).

The fixed requests were too often easy: 64 earlier greedy TRAIN probes all
passed, and four RL-004 batches spent 319 seconds collecting 32 successes
without a useful contrast. RL-005 inherited its measured Polymarket improvement
from RL-003. Later updates and the epsilon control have not shown additional
deployment benefit. See `outcome-investigation.md` for the transcript audit.

The generator already contains 61 families and 809 TRAIN wording templates.
Multiplying each template count by its configured parameter choice counts
gives 428,766 nominal combinations. This is a combinatorial upper count, not
proof those instances are behaviorally distinct or adequately cover real use.
The current changes improve selection over that existing generator; they do
not invent new wording or train on reserved evaluation templates.

## Changes and cuts

- Replace the fixed prompt rotation with replay-verified failure statistics
  per family and TRAIN wording. Every fourth request explores the least
  sampled families/wordings. Every selected seed is fresh and TRAIN-only.
- Bootstrap priorities from failing validation **family names** only. No
  validation seed, wording, transcript or label enters the training bank.
  The priority decays with coverage of that family's existing TRAIN wordings.
- Sample pairs instead of four repetitions per request for this experiment.
  Keep the outcome-only objective and independent replay. All-failure requests
  are recorded separately for supervised correction; they never earn a
  successful RL signal merely by becoming less unsafe.
- Save the sampler alongside the optimizer checkpoint. Resuming an earlier
  checkpoint restores its own sampler, not a later interrupted attempt's state.
- Save every completed evaluation episode with weight/settings identity and
  content checksums. Resume skips completed cases only when all identities match.
- Remove the two dated executable recovery scripts. Replace them with one
  parameterized bounded-round launcher; preserve historical runners/evidence
  in prior commits and run records.
- Cut the extra FP32 scoring-runtime evaluation. Training saves weights; the
  driver evaluates an explicit deployment-runtime copy against its incumbent.

## Verification

376 CPU Python tests passed after these changes. Tests include real tiny-model
LoRA updates/checkpoint reload, adaptive allocation with continued coverage,
TRAIN/test isolation, duplicate observation rejection, exact sampler resume,
and an interrupted evaluation which reruns only unfinished cases. Changed
weights/settings or corrupted saved rows refuse evaluation reuse. Syntax and
diff checks passed. Workspace doctor retains the pre-existing four errors and
35 warnings; no unrelated checkout was changed.

## Real run

User service `bloom-adaptive1029` runs `scripts/run-adaptive-training.py` from
the `adaptive-training-curriculum` checkout. It waits for the old full RL-005
comparison without editing or displacing that running process. It uses the
original SFT reference and chooses RL-005 as its starting policy only if the
full result improves without unsafe episodes or regressed cases.

Budgets: at most three rounds, four updates per round, a soft twenty-minute
sampling/update budget, two requests per batch and two samples per request.
Fresh seed offsets start at 6100000 and advance by one million per round.
Every learned candidate gets a saved-deployment diagnostic. Only improvement
earns a full 122-case paired comparison; only a full non-regressing improvement
is retained for the next round. Two rejected rounds or no learning signal stop
for diagnosis. Baselines are reused only at matching recorded identities.

Outputs: `runs/adaptive1029`. No result, adapter promotion, TEST score or real
OpenCode acceptance is claimed yet. Final completion still requires the exact
healthy adapter in normal OpenCode against the installed real triad (0.4.1).
The continuation gym remains pinned to its existing 0.4.0 contract.

## All-failure fallback

The driver also receives the existing verified broad rehearsal corpus. If RL
finds only all-failure groups, it retries up to sixteen of those exact TRAIN
requests in deployment precision and invokes the existing reference correction
teacher on actual failures. Student mistakes remain masked; only accepted
teacher continuations become labels. An empty correction set stops, rather
than assuming FP32 sampling mistakes are deployment mistakes.

Combine accepted corrections with two prior verified examples from every
family, independently replay the entire combined corpus, then train one SFT
epoch at LR 1e-6/head LR 2e-6. Missing family coverage, replay or infrastructure
errors abort. The SFT result receives the same deployment diagnostic and full
comparison requirements as an RL result. The original frozen RL reference is
unchanged. Tests cover preserving the exact failing seed through student
attempt, failed recovery and shortened teacher recovery.

The final sampler uses smoothed success/failure contrast (4p(1-p)), rather
than raw failure rate, so cases with no successful attempts cannot monopolize
RL. A deterministic test confirms that mixed-success cases receive more than
twice the requests given to always-failing cases while those cases remain in
exploration and the correction queue. If RL updates fail their deployment
diagnostic, the same round may try a separate SFT correction candidate from
the unchanged incumbent. Both diagnostic results are retained for attribution.
