# Fixture diversity after the first adaptive round

The first adaptive run found mixed outcomes for payment-status reconciliation
and Enso planning, plus an all-failure wrong-chain group. These are useful
discoveries, but its first four stat requests used treasury, anvil-dev, ops
and hot-wallet: none exercised a numbered wallet name. New seeds alone do not
guarantee coverage of the combinations behind the remaining failures.

Add `--fixture-candidates` to the adaptive sampler. For a selected TRAIN
wording, instantiate and release up to eight candidate fixtures without model
commands. Prefer less-covered wallet/chain values, generic wallet-name shapes
(letter/digit runs and separators), and normalized request fingerprints.
Record all candidate metadata and the selection alongside the sampler state.
No task instruction, model prompt, verifier or reward is changed. No held-out
or TEST fixtures can be previewed. This is coverage-guided selection over the
existing generator, not new free-form task generation.

CPU-only matched audit, holding the wording selection fixed over 12 requests:
eight-candidate selection covered 12 wallets versus 8 with the first seed.
It selected 3 numbered names versus 6 in the control; do not interpret it as
a measured increase in difficult cases. Both variants covered four name shapes.
The 108 fixture previews took 10.66 seconds total and made no model calls.
Holding the first four actual training stat wordings fixed, the counterfactual
selection changes hot-wallet to eth-long-1; the other three names are unchanged.
That is one numbered-name exposure instead of zero, not a demonstrated model gain.
Raw evidence is in `runs/fixture-coverage-audit`.

Also fix diagnostic selection: include every family with replay-verified
mixed/all-failure outcomes in the current round, in addition to the original
priorities and safety sentinels. The previous driver could optimize a newly
discovered family without evaluating it in the diagnostic. Full validation
remains required for retaining an improvement.

380 CPU tests pass. New tests cover candidate diversity, exact resume,
preview cleanup on errors, refusing evaluation/test previews, and inclusion
of newly discovered failure families. The existing real tiny-model tests
still pass. No GPU outcome for fixture diversity is claimed yet.

The active training checkout was not edited. Its launcher alone was paused
while the training child finishes, so the saved adapter can receive an
expanded diagnostic before launching more rounds. All prior weights survive.
