# Check correction transfer separately from fitting one example

The discovered ERC20 failure used the TRAIN wording "network {chain}" on
Linea. Its BF16 greedy failure was independently reproduced, and a reference
recovery was accepted. The standard diagnostic has two reserved paraphrases
for this family, both already solved by the incumbent. An unchanged score
there does not establish whether the correction learned anything.

A separate, preselected validation set uses 32 fresh fixture seeds, all eight
existing TRAIN wording forms, and all six configured ERC20 chains. Selection
examined fixture metadata only, without model outputs or scores: the first
fixed seed range with two distinct Linea/network requests including USDC was
selector 8326, corresponding to validation seed offset 8326000. An earlier
metadata-only design chose 8320 but was superseded because both target fixtures
had identical TEST request text. Neither design consulted model outcomes.
The precise cases and selection record are preserved in the earlier checkout
under `runs/diverse-fixtures1029/linea-validation-design-v2`.

Run a paired comparison with `--development-tasks l0.erc20_balance
--development-seeds 32 --development-seed-offset 8326000
--development-wording seen`. These are validation seeds, never training or
TEST seeds. The result measures fixture transfer with familiar wording; it
must not be reported as unseen-phrasing generalization. Compare both adapters
on exactly the same cases and retain outcome, command, token and time evidence.
Keep the broad diagnostic as the regression check.

Implementation tests cover validation-only seeds and cache invalidation when
either wording or seed range changes. No model result for this probe exists
yet; it is not a promotion criterion invented after seeing its outcomes.
