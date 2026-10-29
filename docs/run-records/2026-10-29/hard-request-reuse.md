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

This is an implementation and CPU-test result, not a model improvement claim.
The earlier fixture-diverse candidate remains under deployment comparison in
the separate `adaptive-fixture-coverage` checkout. Do not modify that running
checkout to activate this change.
