# What the recovered experiments establish

The BF16 Polymarket success at validation seed 74018 already appears in
RL-003. All eight overlapping held-out cases have the same verdict and
command count in RL-003 and RL-005. Thus RL-005's 13/16 versus the original
parent's 12/16 is not evidence that its two additional updates helped.
The full RL-005 comparison remains useful for detecting regressions outside
the small diagnostic. It is currently pending.

Across the nine saved RL-002 through RL-005 batches, 80 rollouts formed 18
request groups. Only three groups supplied outcome contrasts and one supplied
a command-count contrast. Four RL-004 batches consumed 319 seconds collecting
32 successful rollouts without any useful contrast. Independently, the earlier
`on-policy` and `on-policy-varied` greedy probes passed all 64 TRAIN episodes,
producing no correction examples. This supports reducing repeated easy
sampling; it does not prove every TRAIN wording is solved.

The remaining diagnostic failures concern stat evidence, checksum discovery
and asking for the chain without narrowing the requested wallet scope.
The ENS follow-up training batch supplied a real success/failure/unsafe
contrast. No held-out wording is copied into the next training bank.

The epsilon control reproduced the original loss and gradient norm on the
same verified first RL-005 batch. Its changed weights produced no gain on
14 held-out episodes. Cut further epsilon sweeps for now. This is evidence
against that particular trial, not proof epsilon can never matter.

## Next bounded iteration

`scripts/iterate-outcomes-1029.py` waits for full validation. It selects RL-005
only if it improves the original parent without any regression or unsafe case;
otherwise it starts from the unchanged parent. The fixed RL reference remains
the original SFT adapter.

The fresh bank has 62 TRAIN requests, one per existing seen wording across
stat, checksum and missing-chain balance tasks, offset 5100000.
Selection interleaves families. Use four samples per request, at most two
updates and a soft 20-minute sampling/update budget. Successful-only efficiency
updates are disabled. No useful contrast ends the trial without claiming an
update. The existing trainer independently replays every sampled group.

Any saved result is copied into BF16 deployment precision and compared with
its selected starting policy on 16 reserved diagnostic cases. Only a measured
non-regressing improvement earns another full 122-case paired comparison.
No automatic promotion or final TEST use follows. Run healthy exact-adapter
OpenCode against the real triad before calling an operator complete.

Checked the selection rule against four actual prior summaries: it rejects
the regressed SFT and FP32 RL-005 results, rejects the tied epsilon control,
and accepts the improved BF16 diagnostic for further evaluation. The bank
contains unique task/seed pairs and TRAIN/seen entries only. Syntax checks pass.

The installed real triad reports Bloom 0.4.1; these continuation experiments
retain their pinned 0.4.0 training contract. Current gym scores are not evidence
of 0.4.1 operation. The real chain listing was inspected without reading
credentials or changing custody state. The other agent's GPU job is gone.

## Transcript and fixture inspection

The stat failure infers account 2 from wallet name `vault-2`, then keeps using
that nonexistent account despite explicit lookup errors. The checksum failure
uses ENS and Enso paths instead of the address tool. The missing-chain failure
answers with the wallet address instead of clarifying the balance request.
These are observed model mistakes, not just verdict-label differences.

Instantiated the proposed 68-request bank in an isolated CPU gym. Its existing
stat wordings naturally include `vault-2` and `eth-long-1` without specifying
an account path; no new hint or held-out wording is necessary. Removed the
six ENS training requests after this audit: ENS already passes the deployment
diagnostic, and its latest update has not demonstrated additional benefit.
Retain ENS in the regression diagnostic. Final bank: 62 requests. The initial
waiting-only queue was stopped and preserved before changing this runner;
no training had begun and the full evaluation was left running.
