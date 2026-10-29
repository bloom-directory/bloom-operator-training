# Reuse discovered learning opportunities

The first adaptive round found two mixed-outcome requests in 34 groups; its
deployment candidate did not improve (21/24 for both, successful-pair command
delta 0 and token delta +5). The fixture-diverse round found two mixed requests
in 42 groups, with 80/84 attempts successful. Searching repeatedly for easy
requests dominated the budget. Fixture diversity discovered different failures
but did not establish a higher learning-signal yield.

The sampler now reserves one quarter of selection slots for a previously
verified mixed-outcome TRAIN request. It generates new on-policy rollouts for
the same request; it never reuses old gradients or sampling probabilities.
Each request gets at most two retries. Its latest complete outcome must still
contain both success and failure. Consistently successful requests stop being
retried; all-failure requests enter the existing correction queue.

One quarter of slots still explores under-sampled families, and remaining slots
use fresh requests. Batches retain distinct families. Request history, retry
counts, and identity survive checkpoint restoration. Evaluation wording and
seeds remain excluded. Old curriculum identities cannot silently resume under
the changed sampling policy.

CPU verification ran 382 tests successfully, with two skipped. This is not a
model improvement claim. The preceding fixture-diverse candidate regressed:
18/22 versus 19/22, zero unsafe episodes, paired command delta 0, token delta
+5. It omitted account `/0` in a Polymarket onboarding path, then repeated
invalid reads. All three original weaknesses remained failures. It is rejected.

The separate `adaptive-fixture-coverage` job is now testing supervised recovery
from the unchanged incumbent. Its Linea failure reproduced in BF16 greedy
deployment, and one correction was accepted without collection/replay errors.
The combined correction/rehearsal corpus independently replayed successfully.
Do not modify that running checkout to activate bounded request reuse.

The correction launcher also carries the existing diagnostic baseline cache
into its paired evaluation. Reuse still requires the evaluator's exact
identity/checksum match; changed parents, cases, runtime or code force reruns.
This avoids measuring the unchanged incumbent twice during one round.
