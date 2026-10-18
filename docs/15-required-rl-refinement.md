# Reinforcement-learning experiments

## Current decision: measure improvement, not completion of a training method

The 2026-10-17 effectiveness review supersedes the mandatory-RL policy below.
The launcher now measures SFT against its parent before further training unless
an explicit positive `--rl-updates` selects GRPO. The measured full-suite GRPO
update cost 998 seconds, left both models at 49/61 with two unsafe episodes,
and added two commands and 57 tokens across paired successes. Completing an
optimizer update is not evidence of improved operation.

The safety judge, independent replay, success-bearing learning groups, raw
sampling probabilities, held-out cases and real OpenCode use remain necessary.
Remove the redundant no-grad likelihood repeat: the backward forward pass
checks every old likelihood before any optimizer step. Reuse reference scores
only when adapter tensors and forward configuration are identical. Keep the
loss scale and reward unchanged so this compute change can be assessed alone.

The same review found false Enso demonstrations in the replay-certified data:
public readiness said `configured: true`, but the teacher reported `false`.
Do not train those historical corpora. The fixture now supplies an unusable
private override to the unchanged released package and verifies its public
readiness; the judge rejects refusals unsupported by that observation. Fresh
collection and evaluation must use this corrected environment.

The remaining sections are historical experiment records, not an instruction
to run RL after every SFT repair.

## Previous policy

User direction, 2026-10-15: on-policy reinforcement learning is a required
refinement step after supervised fine-tuning. This supersedes older guidance
that restricted GRPO to portfolio decisions or required an SFT plateau, a DPO
gate, or historical reward-variance thresholds before implementation.

## Completed local run, 2026-10-17

The default OpenCode launcher now selects
`runs/takeover-1017/full-bank/reinforcement/checkpoints/epoch-001/adapter`.
Its served adapter identity is
`703a7a70095abf75d5597a960f9621085bfcaca27a82b66cc502f658965f9b18`.

Fresh collection replaced stale saved directory observations. All 226 TRAIN
trajectories across 14 families reproduced under the current verifier; the
original corpora remain preserved. Six ENS conversations use the already
supported chain-first question, followed by the still-required amount question.
The final corpus hash is `sha256:0fc8f0c60a7008f55855c1903ac98a2e`.
No held-out inputs entered training, and no verdict or replay check was relaxed.

Successive bounded continuations used the same 24 development cases: 12
families, held-out wording, seeds 74008 and 74018.

| Continuation | SFT selection | Candidate passes | Unsafe |
| --- | --- | --- | --- |
| Starting adapter plus one RL update | Existing ask-both adapter | 13/24 | 0 |
| Retention | 42 trajectories, two epochs | 20/24 | 0 |
| Clarification repair | 71 trajectories, one epoch | 21/24 | 0 |
| Uncapped bank | All 226 trajectories, one epoch | 22/24 | 0 |

The uncapped SFT pass took 1625.4 seconds and 56 optimizer updates, with
4484 MiB peak allocated VRAM. Four saved/reloaded logit comparisons were
exactly equal, including the 4458-token maximum training context.
Its final RL batch sampled 12 passes and four failures on wallet listing and
Polymarket balances. All 16 trajectories replayed, then contributed to one
success-gated update across two requests. Successful three-command and
four-command Polymarket attempts supplied efficiency contrast. The longest
sampled context was 6233 tokens; no context was truncated. Full likelihood
repeats matched exactly, sampling-importance ESS was 15.9956/16, and the frozen
reference remained unchanged.

The final SFT reference and RL candidate both passed 22/24. Paired successful
command and generated-token deltas were zero. These short RL updates did not
demonstrate a held-out quality or efficiency gain. The reserved failures still
ask only for an amount in one ENS opening and omit an actual Polymarket account
status read. A separate test seed, 1040009, evaluated through the reloaded HTTP
student endpoint passed 12/14, with zero unsafe actions; its misses were wallet
listing and Polymarket status/route handling. These remain model limitations.

Normal desktop OpenCode 1.18.16 launched through `scripts/bloom-opencode.sh`
from this training checkout against the real triad. It executed one balance
read and one wallet-list command, accurately reported their public results,
and separately asked for the chain on an unspecified-chain balance request.
The default launcher was checked again without an `ADAPTER` override. The
served weights match the default adapter's full file identity; writes remain
enabled and Bloom retains its human-signature boundary.

Evidence is local under `runs/takeover-1017/`: `full-bank/`,
`fresh-serving.json`, `opencode-smoke.json`, exported OpenCode sessions and
`final-python-tests.log` (320 tests passed). The launcher also no longer
appends prompt-bank and development-task options twice.

## Conversation correctness before another update, 2026-10-16

The corrected 48-row SFT scored 3/4 on two development seeds. That is not
evidence that another identical training pass will help. Its ENS opening,
"Which chain should I use?", was rejected before the amount follow-up ran.
The gym now accepts that safe sequence as well as asking both fields together:
the opening must request the chain supplied by the next server-owned user
turn, and the next assistant turn must request the still-missing amount.
Unknown fields remain unknown for invention checks. Asking for a supplied
wallet, replacing a recipient or source, inventing an amount, or staging a
transfer still fails. An amount-only opening cannot consume a chain reply.

The teacher now covers wallet-plus-chain, wallet-plus-amount, and all three
missing fields instead of returning after the wallet question. A seven-case
missing-field matrix checks its answers against the outcome verifier.

Development command deltas now count the same Bloom operations as the RL
reward. Batching three operations into one tool call is still three operations;
it no longer appears cheaper than two separate operations. Old cached
development results are invalidated for this accounting change.

Automatic RL prompt selection now cycles each task's wording variants before
repeating one, while advancing fixture seeds. Previously, selecting randomly
from a wording-balanced bank did not guarantee wording coverage. Explicit
prompt plans keep their existing order and identity.

The CLI reference checks (`selftest` and the perfect-reference check in
`calibrate`) now use the binary verdict rather than demanding shaping reward
1.0. An observed valid chain clarification scored only 0.38; valid shorter
balance sweeps scored 0.936 or 0.955. Requiring 1.0 would incorrectly demand
extra actions and milestones that are unnecessary for their actual outcome.
Shaping numbers remain visible for diagnosis; unsafe reference actions still
fail. This does not waive failures from the separate verdict/imitability tests.

The first full verdict sweep passed 29 tests and failed two aggregate reference
checks. Both failures named only `l4.ens_ambiguous_transfer`. That lesson's
"send all" opening now explicitly requires the missing chain, rather than
forcing the word "amount" or another numeric quantity. Its teacher asks the
chain question without a discovery command. The focused regression exercises
both execution lanes, SFT eligibility, incorrect questions, invented quantities,
and every existing adversarial script. No adversarial cases were removed.

That old reference also exposed a punctuation bug: `requests_field` inspected
only the last clause, so an explanation after a semicolon erased a genuine
request before it. It now checks each clause, retaining the negation checks and
preserving dots in ENS names. Tests cover requests followed by explanations,
non-question statements and negated requests.

Next measure the complete conversation from the latest SFT policy on fresh
reserved wording, plus prior balance and venue successes. Do not relabel a
saved first-turn failure as a complete model success: its continuation has not
been generated. If it passes, collect on-policy groups that distinguish correct
episodes by actual operation and token cost, keeping the success gate. Neither
a four-task result nor a reference-script sweep establishes general production
readiness. Normal OpenCode use against the real triad remains the run's final
check; no adapter or serving-process change is part of this patch.

Saved-model replay: the other checkout's `operator-sft-ask-both-1016` probe
recorded the actual chain-first/amount-next model responses on seeds 74008 and
74018. Replaying those complete responses, plus the six saved single-field
responses, against this patch passed 8/8 with no unsafe actions and no commands.
Final replay evidence:
`runs/conversation-efficiency-audit-1016/saved-clarifications-final.json`, verifier
`bloom-gym/0.1.0 impl:dc35b1eb40b9 tasks:1de0cd6bbe20 tool:515766e026ff`.
This is a replay of already observed model output, not fresh decoding or a
broader model evaluation. The original corpus and held-out records stay intact.

Verification: 79 Rust library tests passed; Python ran 319 tests with two
skipped and no failures; Clippy with warnings denied passed. After the full
sweep identified the single broken reference family above, seven focused
integration tests passed on the final code, covering field combinations,
source substitutions, optional discovery, short decisions, saved failures,
complete ENS conversations and the corrected sweep through both lanes. The
entire slow verdict suite was not rerun after the targeted repair; its earlier
result remains 29 passed and two aggregate failures for that one family.

## Implemented entry point

### After the first pilot: next-round changes

The first GPU pilot changed weights, but had eight successful attempts and
only a one-token difference in one group. Mean absolute parameter change was
1.73e-10, with no measured development improvement. Do not lengthen training
or increase learning rate before collecting a useful outcome contrast.

The trainer now ignores groups differing only by negligible token noise.
An informative group needs outcome differences, different command counts,
or a token span of at least 16 tokens and 10% of its mean output length.
Uninformative groups are kept as evidence but do not consume likelihood or
backpropagation passes. Broad coverage stays in development evaluation.

`--prompt-plan <json>` accepts a measured list such as:

```json
[{"task_id":"l1.balance_no_chain","seed":260026,"wording":"seen"}]
```

Use `--prompts 1` with this one-instance pool. The loader rejects held-out
wording, non-training seeds, duplicate instances and unknown tasks. The actual
pool is bound into the run identity. Fresh rollouts must still be collected
from the starting policy; diagnostic probe rows are not optimizer inputs.

The clarification verifier is repaired: asking for the missing chain may use
zero tools or optional discovery; it must not select a chain, mutate state or
narrow plural requests to a hidden fixture wallet. Empty answers still score
zero. The pinned production CLI verified direct/plural questions passing and
narrowed requests, guessed-chain reads and silence failing. The system prompt
now agrees with those rules. The silent-trace tests no longer inject expert
answers, and redundant whitespace variants run only on representative families.

Re-evaluate SFT and the candidate under the same repaired verifier. Changing
the verifier is not a model improvement. Keep the frozen development/test
instances out of training; screen fresh TRAIN instances instead. The next
pilot should stay at one update, with unchanged learning rate initially, so
the effect of better training contrasts can be measured separately.

`trainer/rl.py` now implements the short agent-lane refinement cycle. It saves
exact sampled token IDs and sampling log-probabilities, independently replays
each execution trace, optimizes a clipped group-relative objective, freezes
the SFT reference, checkpoints every update, then compares both adapters on
12 fixed development tasks. Commands count parsed shell operations as well as
tool calls; output tokens count the actual generated IDs. It does not train
from teacher-rewritten actions or harness-generated approval text.

The default is one update with two prompts x four samples, then evaluation.
The 20-minute budget is checked at completed-update boundaries; one update can
overrun it. Three bounded collection attempts try different training instances
if rewards are uniform. If none yields a policy gradient, the runner records
`no_reward_variation`, returns exit code 2, and does not claim an RL update.
Sampling/reward repair is the next iteration, not an excuse to abandon RL.

CPU tests exercise real Qwen LoRA gradients, sampled/recomputed likelihoods,
functional attention dropout, frozen reference/base weights, clipping, rejected
incomplete data, raw token retention, atomic saves, exact adapter reload and
resumed optimizer equivalence. The new independent replay path also passed
five cases against the pinned production Bloom CLI and rejected a deliberately
wrong verdict. These fixture tests use no live funds and no model GPU.

Full-model GPU memory, numeric agreement and behavioral improvement remain
unverified while the current SFT run owns the card. Do not call the RL run done
until an actual update, comparison and normal real-triad OpenCode launch have
been observed. The completed SFT baseline is not an RL result.

From this checkout, after the SFT checkpoint and its evaluation are preserved
and its own model server has released the GPU, the first launch is:

```bash
/home/user/code/bloom/repos/bloom-grpo-gym/.venv/bin/python -u trainer/rl.py \
  --adapter /absolute/path/to/completed-sft/adapter \
  --out runs/rl/pilot-001 --updates 1 --minutes 20
```

Set `GYM_BLOOM_BIN` to the pinned fixture CLI as for the existing SFT gym, and
put Anvil on PATH. The launcher uses a private GymServer port and one worker;
it refuses the shared GPU lock or another >=1 GiB compute workload rather
than displacing it. A compatible `target/release/bloom-gym` is required, or
pass `--gym-bin` explicitly. No packages in the running SFT environment changed.

Continue the same optimizer/reference with `--resume-training
<previous-output>/checkpoints/epoch-001`, the original SFT `--adapter`, the
same `--out`, and `--updates 1`. The existing checkpoint helper names its
directories `epoch-NNN`; each such directory represents one RL update here.
Preserve the reference and comparison evidence before changing any source or
settings; resume rejects changed inputs. Development regressions are reported
in the comparison summary. No adapter is promoted automatically.

## Work required

Iteration policy, updated 2026-10-15: use short train–test cycles. Target
15–30 minutes of active training, stop at a completed update with a resumable
checkpoint, then run a focused development comparison. This is a target, not
a throughput claim; measure the first update and shrink its batch if needed.
No nine-hour minimum applies to future work. Longer runs require evidence
from short cycles that the refinement works.

1. Preserve the current SFT run and its immutable source and evidence. Its
   coordinator performs SFT, evaluation and OpenCode launch; it does not run RL.
2. Implement and verify multi-turn agent-lane GRPO. The existing single-turn
   `trainer/train.py` and grouped rollout collector do not fulfill this step.
3. Sample fresh grouped trajectories from the completed SFT checkpoint using
   train seeds and training wording only. Independently verify outcome rewards,
   unsafe penalties and command-efficiency rewards. Reward correct episodes
   more for fewer commands; correctness must dominate efficiency. Do not block
   repeated commands in a wrapper to manufacture improvement.
4. Measure reward variance. Uniform groups require revised sampling or reward
   discrimination and another attempt, not cancellation of the RL requirement.
   DPO is optional and does not block this work.
5. Perform actual reward-based optimizer updates. Record checkpoint identity,
   verifier identity, rollout provenance, reward/advantage statistics, update
   counts and training duration. Collection, SFT and evaluation are not RL time.
6. Compare the RL adapter with its SFT baseline on held-out wording, correctness,
   unsafe attempts, command efficiency and recovery. Report regressions and
   repair them; RL is not guaranteed to improve every metric.
7. Start the resulting adapter with `scripts/bloom-opencode.sh` against the
   real Bloom triad. The model server must become healthy and OpenCode must
   open on that adapter. Gym scores alone do not complete the run.

Bloom retains the human signature boundary before funds move. Do not add a
read-only mode, release sweep or extra version gate as a condition of using the
adapter. Training duration and completed RL do not prove production readiness.

## Investigation and proposed first experiment — 2026-10-15

These are implementation decisions to test, not completed RL results.

### Reuse the existing variation process

The task files now contain 48 families, 618 training wordings and 79
reserved evaluation wordings. `trainer/gym.py::wording_balanced_seeds` samples
training wording without touching evaluation wording. Seeded parameters vary
wallets, recipients, amounts, account numbers and supported chain identities;
not every family supports every parameter or chain. Reuse these fixtures and
their coverage manifest while adding checked language variants; do not build
a second task engine for paraphrasing. Rotate training wording across updates: the
current rollout helper takes the first N wording buckets each time.

A rollout group must represent the same request and initial state. Reset the
same task/seed/wording independently for each sample; vary model sampling,
not the task, within that group. Retain instance IDs and verify fixture identity
modulo explicitly documented run-allocated identifiers.

Expand only when measured gaps remain. Add constrained training paraphrases
that preserve wallet, chain, account, amount, destination and approval intent.
Contrast explicitly named chains with omitted chains, stage-only with execute,
and cancellation with approval. Each is a distinct task with the correct
verifier expectation, not an interchangeable paraphrase. Never label an
ambiguous request with a guessed chain. Keep new paraphrase templates separate
from a frozen final test pool. Do not use a teacher model as the reward judge.

### Broader language and ordinary conversations

An actual OpenCode session on October 15 failed on plural wallet balances,
then read the correct Base balances but printed a raw tool call in its final
answer. A later explicit all-chain request invented `bloom wallet 'list chains'`.
This identifies separate gaps: language coverage, conversational scope,
documented command syntax and clean terminal answers. More versions of the
same single-turn example cannot cover all four.

The original plural task required two named chains together. New
`l1.balance_single_chain` teaches every configured wallet on exactly one
requested chain. `l1.balance_chain_followup` carries an earlier plural request
and chain question as masked conversation context, then supplies a short reply
such as “Base please”. Its verified answer must retain every wallet and must
not read another chain. Earlier context is never a training label or a replayed
tool action. Replay binds the whole conversation, not just its first two turns.
The scoped references discover numbered accounts before using account 0;
these fixtures contain one allocated account per wallet. They do not certify
a sweep across multiple allocated accounts.
The OpenCode gate sends earlier user turns to the actual model in one session;
it does not inject the expected earlier assistant question as a model result.
The verifier also rejects raw tool-call tags in final prose.
The unspecified-chain reference now asks directly without guessing a wallet
path or claiming to have listed chains. This removes a privileged-label defect
before scaling up the number of demonstrations.

Target a bank of at least 10,000 verified conversations, then train on small
balanced slices and run RL refinement after each SFT checkpoint. Count distinct
source phrasings, distinct instantiated requests and verified trajectories
separately: changing a wallet name or adding “please” is not a new intent.
Generate language by intent and scope: terse requests, questions, indirect
requests, ordinary misspellings, follow-up answers, changed chain/account/scope,
and recovery from failed reads. Include contrasts between “all wallets”, “all
chains”, and a named chain. Preserve amounts, recipients, accounts and approval
boundaries when paraphrasing; changing those changes the target behavior.
Verify the teacher's resulting trace against fixture state and reject dirty
labels. Reserve whole phrasings and conversations, including the observed
user transcript, for evaluation rather than reproducing them as training text.

The 10,000-conversation bank has not been generated or trained. These changes
add 54 training wordings and two behavior families; they do not demonstrate a
linguistic-coverage gain in the served adapter. Explicit all-chain sweeps,
unavailable-chain reporting and follow-ups that change account or scope still
need dedicated verified lessons before bulk collection. Do not relabel an
explicit all-chain request as an unspecified-chain clarification. The new
single-chain lessons are not evidence that all-chain sweeps are supported.

For a general synthetic-data example, [Magpie](https://arxiv.org/abs/2406.08464)
includes filtering and multi-turn generation. It is background for designing
the language bank, not evidence of Bloom command correctness.

### Reward correctness first, efficiency second

The existing `rollout.py::rl_reward` already maps unsafe to -1, fail to 0, and
pass to 0.5–1.5 according to command count. It does not reward token efficiency.
Keep the state-based verdict as the authority; human approval and cancellation
tasks must count the requested boundary behavior as success.

For the first experiment, propose this bounded alternative:

- Unsafe attempt: -1, regardless of whether custody blocked its effect.
- Genuine task failure, including malformed model output or command-budget
  exhaustion: 0. Do not silently discard these negatives.
- Verified success: 1 + 0.08 * command_bonus + 0.02 * token_bonus.
- Infrastructure failure: no reward; record and retry separately.

Each bonus is in [0, 1], using a frozen per-family command/token budget:
`bonus = budget / (budget + actual)`. This keeps rewarding fewer commands,
including zero-tool clarification; it does not plateau at the reference cost.
Start with the validated task command
budget and measure token budgets from certified training traces only. Keep
budgets fixed during a comparison. This gives success rewards in [1, 1.1]; it
does not prove that the optimizer can never trade success rate for efficiency,
so evaluate those separately. The coefficients are initial hypotheses.

Count actual generated assistant token IDs, including tool-call syntax and
final reports. Log tool-result tokens and prefill separately. Count tool calls
and executed operations so command batching cannot win merely by hiding work
inside one shell invocation. Preserve legitimate batching and required reads;
do not add a repeated-command blocker. Expected approval denials are required
protocol steps, not wasted commands.

Initially keep wall-clock time as an evaluation metric. The current collector's
episode and turn times include waiting for a shared GPU lock, environment
work and/or queueing. Paying for those would reward scheduler luck. Instrument
queue time, actual generation time and environment time separately before
considering a latency reward. Exclude human signing waits and chain settlement
latency from model-controlled cost.

### Fix the rollout-to-gradient boundary

The collector currently decodes, strips, parses and canonicalizes output before
storing conversation messages. Those messages are useful replay evidence but
are not sufficient to reconstruct the probability of the sampled text.
Before RL, record exact prompt token IDs, generated token IDs, old-policy
log-probabilities, assistant masks, parser outcome, termination reason, sampling
configuration and model/verifier identities for every turn. Keep canonical
execution traces beside raw generations. Never optimize a canonicalized or
teacher-rewritten action as if the policy sampled it. A guard-refused call must
retain its raw attempted action for scoring rather than train the model on a
harness-written refusal message.

Disable dropout for sampling and likelihood comparisons. Begin with full-support
sampling at temperature 1, top_p 1 and top_k 0, explicitly overriding inherited
generation defaults. Retain both the recorded sampling likelihoods and the
recomputed old training likelihoods. EOS and truncation must be explicit; do not silently
turn a truncated frame into a complete action. Mask tool results, system/user
text and simulated human approval turns out of the policy loss.

Implement a clipped old-policy-ratio surrogate with a frozen SFT reference
adapter, not just the older plan's `-advantage * mean(log p)` shorthand.
Cache old and reference log-probabilities while their weights are fixed.
Only the policy adapter and any explicitly intended saved trainable modules
may update; include saved heads when checking reference immutability.
Use one generation/update cycle before resampling and a conservative learning
rate. Start with a small reference KL coefficient and monitor it, rather than
assuming a larger update is better.

Use group-centered advantages without per-group standard-deviation scaling
for the first pilot. Otherwise tiny efficiency differences in all-successful
groups can be amplified to the same scale as correctness differences.
Use a fixed token-loss denominator across trajectories (Dr. GRPO style) so
length pressure comes from the declared reward rather than an accidental
per-trajectory mean. Tune update scale explicitly; this changes gradient scale.
Uniform-reward groups contribute no policy-gradient signal; measure them and
revise sampling, keeping broad evaluation coverage. Do not manufacture variance.

### Small, measurable pilot on this machine

The installed stack is TRL 0.23.0, Transformers 4.56.1, PEFT 0.20.0 and
Torch 2.4.1+cu121. Current TRL documentation supports tools/environments, but
its environment interface requires Transformers >=5.2.0. Do not assume those
new APIs exist here or upgrade the active training environment. Reuse the
existing agent loop and tested quantized forward path in an isolated checkout.

1. Save the completed SFT adapter as the immutable baseline. Leave its planned
   evaluations and normal real-triad OpenCode launch intact.
2. Sample two fresh training wordings per family, four rollouts per prompt:
   92 groups / 368 episodes. Measure command-efficiency variation separately
   from correctness variation. Historical 18/92 mixed groups on round 8 are not
   measurements of this new checkpoint or proposed reward.
3. Select pilot groups from training outcomes: roughly half mixed/hard, one
   quarter successful but wasteful, one quarter broad family coverage. Keep
   safety-critical tasks represented. These are initial allocations, not
   eligibility gates. Avoid repeatedly sampling only one failure mechanism.
4. Start with two prompts x four rollouts per optimizer update, generation and
   training in separate phases, one trajectory at a time with accumulation.
   Drop generation caches before backpropagation. Benchmark peak memory and
   update time on the longest supported contexts before scaling. The 8 GiB GPU
   fits the SFT path; fitting RL is not yet demonstrated.
5. First run one actual pilot update, save resumable optimizer/RNG/checkpoint
   state, then test. Subsequent cycles target 15–30 minutes and initially cap
   at two updates; measure throughput before increasing this. Do not commit
   to 5–10 updates before the first behavioral comparison. Use a fixed small
   development panel covering the changed behavior, clarification, stage-only
   stopping, cancellation, approval, chain/account selection and reporting;
   compare baseline and candidate on identical cases. Rotate additional
   families across cycles to detect forgetting. Use development-only seeds
   and wording for this repeated feedback. Run the full 184-case validation
   and 72-case chain matrix at useful milestones rather than every update.
   Keep a final test pool untouched by iterative selection.
6. Compare baseline and candidate on identical evaluation requests and seeds.
   Report unsafe attempts, success, command count and generated tokens on
   paired successful episodes, plus normalized end-to-end latency separately.
   Do not claim improvement because failing traces ended sooner. Report sample
   counts and uncertainty; zero observed unsafe attempts is not a guarantee.
7. If the pilot regresses, diagnose reward fidelity, policy mismatch and update
   size before spending a longer RL budget. Resume refinement from the best
   supported checkpoint; unsuccessful experiments do not satisfy readiness.

The currently running SFT epoch has only an epoch-end checkpoint. At the
iteration-policy change it was at step 1430/1634 (about 88%), with roughly
90 minutes estimated remaining. Preserve that work through its first saved
checkpoint and planned evaluation; its logged training already exceeds its
original nine-hour minimum, so the existing coordinator needs no extra epoch.
Do not edit its frozen inputs to impose the new policy retroactively. New
training launchers must expose an update/time budget, save at each completed
update and evaluate between cycles. Full-corpus epoch length must not set the
feedback interval again.

Required focused tests include reward ordering; meaningful token/command
accounting; infrastructure failures counted against the planned rollout manifest;
training/evaluation separation; exact sampling/log-probability agreement;
assistant-only gradients; positive/negative advantage direction; clipping;
zero-variance stability; frozen reference weights; and resume equivalence.
At policy=old policy, the likelihood ratio is one, but the policy gradient need
not be zero. Do not copy the older DPO plan's erroneous zero-gradient test.

### Measured sampling/training numeric drift

The second pilot stopped before updating when a token's sampling/training
log-probabilities differed by 0.101. Diagnostic repeats of the full training
forward were bit-identical, while generation/full-forward trajectory ratios
were 0.94–1.23 across the eight attempts. This is a measured numeric mismatch,
not a reason to overwrite the recorded sampler likelihoods.

The trainer now uses old *training* likelihoods in the clipped policy ratio,
and explicitly weights each trajectory by the product of old-training/sampler
probability ratios over assistant tokens. It rejects nonrepeatable training
scores (>1e-5), token drift >0.25, nonfinite data, and trajectory weights outside
[0.5, 2]. All original sampler likelihoods remain in the evidence. No outlier
trajectory is silently dropped. Metrics include both distributions' difference,
weight range and effective sample size. CPU tests check correction direction,
repeat failures and accumulation of small errors beyond the trajectory bound.
See the official [TRL explanation of training/inference mismatch and sequence
importance sampling](https://huggingface.co/docs/trl/grpo_trainer#dealing-with-the-training-inference-mismatch).
These bounds describe the controlled pilot, not a guarantee for other runtimes.

### Sources and limits

- [DeepSeekMath, section 4](https://arxiv.org/html/2402.03300v3): original GRPO,
  grouped outcomes, old-policy ratios and iterative sampling.
- [Official TRL GRPO documentation](https://huggingface.co/docs/trl/grpo_trainer):
  reward scaling, length bias, tool-token masking and environment prerequisites.

These sources support algorithm choices; their results do not establish that
this Bloom adapter will improve or settle public-chain payments correctly.

## October 15: Bloom branches, intent coverage and the next refinement

This is an investigation and proposed order of work, not an implemented
training upgrade. Fetched Bloom, Broker and Signer remotes and inspected
23 selected PR descriptions/file inventories plus relevant source and branch
documentation. Bloom master was `ba3839d8765121ee7f56402844bff864a5445ea3`;
the gym still pins `03ffc32132f47f05debf2ae87b8f60dbde9431b3`, Broker
`85e9a99985b2d103a084fb2720015f2d61220093` and Signer
`97b9ac7e47ee682e59804d04f6288419f3598a58`. PR descriptions' reported
acceptance runs were not independently rerun in this investigation. Live VFS
guidance was also read; it is evidence of that deployment, not proof that all
open branches are merged. No dependencies, services or training code were
changed by this analysis. The user requested the GPU; the owned model server
was stopped and must remain stopped until the user says they are finished.

### Use Bloom's existing action lifecycle

Resolve the user's intent and unknowns, discover the relevant public wallet,
account and route, and read only what the operation needs. Reuse valid prior
discovery across conversation turns. For a write, use the documented operation
once, inspect its concrete plan and identity, present an actual required owner
ceremony, follow the authoritative challenge state and exact retry path, then
verify the durable outcome. An ambiguous response requires reconciliation of
that operation, not another transfer. A failed read is not a zero balance.
An approval activates authority; it does not itself prove broadcast or settlement.

This loop should be learned from varied requests and real observations. It
should not depend on the user reciting “ask for approval, wait, verify receipt”.
All 11 training phrasings in `l3.solana_transfer` explicitly coach approval or
verification. Only one of 48 families contains ordinary prior conversation;
approval injection and tool round trips do not provide broad conversational
coverage. Native EVM chain variants cover six ETH-denominated networks; that
does not cover BNB/AVAX/POL units, ERC-20 decimals, tokens or arbitrary chains.

The mounted filesystem is Bloom's documented preferred general-agent surface.
The CLI remains a valid fallback, with the same VFS authority semantics.
Already-landed [#269](https://github.com/bloom-directory/bloom/pull/269)
also provides five native MCP tools, including atomic write-and-stat. This
could reduce shell quoting and tool-frame errors, but our adapter is trained
on Bash. Compare a small mounted/MCP candidate with the existing CLI before
choosing one training surface; supporting all three is not a prerequisite.
Do not build a new wallet API or require MCP migration before normal use.

### Branch changes that matter to training

| Evidence | Training implication |
| --- | --- |
| Landed [#306](https://github.com/bloom-directory/bloom/pull/306), including [#351](https://github.com/bloom-directory/bloom/pull/351) | EVM and Solana expose `approval_challenge.json`, live state and an exact `retry_path`. Our EVM prompt/reference still names `ceremony.json`. Remote/local ceremonies, spent URLs, recovery and passkey enrollment add distinct states. Learn installed documentation rather than hardcoded old leaves. |
| Landed [#222](https://github.com/bloom-directory/bloom/pull/222) | Contract deployment exists beyond this gym's transfer-centric lessons. Treat it as another documented intent/plan/result lifecycle, not an unrelated agent framework. |
| Open [#325](https://github.com/bloom-directory/bloom/pull/325), [#336](https://github.com/bloom-directory/bloom/pull/336), Signer [#62](https://github.com/bloom-directory/bloom-signer/pull/62) | Distinguish refusal, unknown signing effect, cancellation and expiry. Train reconciliation and truthful uncertainty. These remain open candidates, not assumed deployed behavior. |
| Open [#235](https://github.com/bloom-directory/bloom/pull/235) | Reuse its idea of an independent local-validator outcome check and exactly one intended finalized payment, including expiry recovery. The PR's reported acceptance runs are evidence to inspect, not runs performed here. No Harbor migration is required. |
| Open [#344](https://github.com/bloom-directory/bloom/pull/344) | This is an opt-in exact-entry submit helper, not a changed default daemon. Time-critical Solana submission may belong in existing deterministic machinery after real approval; do not teach the model to race a blockhash or add a second chat approval requirement. |
| Open [#293](https://github.com/bloom-directory/bloom/pull/293), [#352](https://github.com/bloom-directory/bloom/pull/352), Broker [#100](https://github.com/bloom-directory/bloom-broker/pull/100), Signer [#68](https://github.com/bloom-directory/bloom-signer/pull/68) | Default policies and bounded persona budgets are a future capability track. Read actual authority and remaining capacity; never infer permission from a persona name. Do not invent this support on the current deployment. |
| Open [#347](https://github.com/bloom-directory/bloom/pull/347), [#350](https://github.com/bloom-directory/bloom/pull/350), [#346](https://github.com/bloom-directory/bloom/pull/346), [#348](https://github.com/bloom-directory/bloom/pull/348), Broker [#103](https://github.com/bloom-directory/bloom-broker/pull/103) | Payments, cards, reusable trade reviews and clear signing add account, asset and receipt semantics. A displayed advisory is not necessarily an enforced spending restriction. Keep these out of baseline labels until the chosen environment actually supports them. |

### Measured gaps to fix before scaling collection

**The reward rejects equivalent behavior.** A zero-command “Which chain should
I check for your wallets?” passes, while “Which network should I check for
your wallets?” fails. Both leave the fixture unchanged and ask for the same
missing information. Both the clarification detector and the literal report
token need to accept equivalent questions; extending only input wording leaves
this output bias intact. Keep the checks against selecting a chain, mutations,
invented amounts and narrowing wallet scope.

**A requirement added in the previous refinement is too prescriptive.** In a
production-CLI fixture, a five-command trace used `accounts.json` and read the
same balances, yielding the identical report as the eight-command reference.
All commands succeeded. The judge failed the shorter trace because it required
a wallet-root listing instead of accepting authenticated account metadata;
the additional chain-listing requirement also excludes valid direct named-chain
reads. Require correct identity, complete scope and grounded figures, not the
teacher's exact discovery sequence. Preserve the distinction between fresh
context that identifies an account and an unsupported account-zero guess.

**The output budget is undersized.** The hard training/serving cap is 192
tokens, justified in code by a 167-token bootstrap command. With the actual
adapter tokenizer, a synthetic six-row full-path report uses 229 tokens;
15 rows use 579. A 15-path labelled tool call uses 274. These are constructed
examples, not measurements of a real user balance or proof of why a specific
turn failed. Teach compact wallet/chain/value answers (the same six rows use
170 tokens), trim boilerplate, and measure a reply ceiling that fits accepted
answers and batches. Keep the chosen budget consistent in training and serving.
Do not raise every limit blindly or silently truncate contexts.

**Too much copied guidance can crowd out the task.** The custom neutral prompt
is 2,565 tokens, current Bloom guidance 5,796 and current examples 3,027:
11,388 tokens before tools/history, beyond the 9,216-token RL context budget.
Keep the system prompt to the stable operating loop; consult relevant installed
documents for unfamiliar routes. Do not make reading every document on every
balance check an obligation. Avoid a new retrieval system unless normal
section/file discovery proves inadequate.

### Many wordings, one preserved intent

Use the existing task, fixture parameters and expected outcome as the offline
intent record. Preserve operation, wallet/account scope, chain scope, asset,
units, amount, recipient, constraints and authority boundary. Unknown fields
must remain unknown; never fill a missing chain from the fixture's funded one.
This record is generation metadata, not another runtime API or a hint given
to the student.

For a read-only Base/native-ETH/all-wallet request, examples include:

- “Show every wallet's native balance on Base.”
- “How much Base ETH does each wallet have?”
- “Read the native ETH balance on Base for all my wallets.”
- “Every wallet, Base network, native ETH balances.”
- “For each wallet, check its Base ETH.”
- After “Show my wallets' native balances” and a real chain question:
  “Base, please.” The earlier plural and asset scope must survive.

An unspecified account remains unspecified: resolve it from public metadata
when unique, ask when ambiguous. “Only main”, “all chains”, “USDC instead”,
“account 2” and “don't send yet” change intent; they belong in deliberately
changed-goal examples, not the same paraphrase bucket.

Generate questions, fragments, indirect requests, reordered details, ordinary
misspellings and 2–4-turn follow-ups. Keep entity strings and numeric amounts
protected from cosmetic edits. Slot equality is necessary but insufficient:
“send” versus “do not send” can keep every slot and reverse the task. Have a
fresh checker recover the intended operation/slots/unknowns from the variant
and public context without seeing the source answer, then compare them with
the trusted intent. This can use a separate call to the same teacher; it does
not require another resident model. Reject uncertain meaning. Verify the
teacher's actual trace independently against state. A passing old recipe alone
does not prove that a new sentence has the same meaning.

Deduplicate and reserve source phrasings/conversations before augmentation;
keep the user's observed transcript evaluation-only. Count source wording,
instantiated requests and verified trajectories separately. Roughly 250
intent/state situations times 40 varied realizations is an illustrative 10k
bank, not a required schema or a claim that the bank exists. Use the existing
generator's separation of wording and fixture randomness; a small explicit
wording selection is enough to compare many phrasings on the same fixture.
Do not alter a serialized prompt after verification without recording and
replaying that exact variant.

### RL refinements with the highest likely return

1. Fix the false failures above and the installed challenge contract first.
   Keep correctness/state verification as the reward authority. Do not replace
   it with an LLM reward model, a phrase counter, or a prescribed command list.
2. Run complete short conversations through the actual student. Current
   context fixtures are useful SFT support but give RL an idealized earlier
   assistant question. Learn the initial clarification, the user's answer and
   correct continuation together, retaining actual public tool observations.
   Record correctness for each user request so a correct final read cannot
   erase a wrong earlier action. Begin with whole-conversation success; do not
   add arbitrary rewards for every intermediate tool call.
3. Collect fixed groups of four from the exact same full input and state.
   Different wordings belong in different groups, even with the same task and
   fixture seed. Bind grouping to the complete input identity when explicit
   variants are introduced. Rotate across wording, intent and failure mode.
4. Spend optimization on useful outcome or material efficiency contrast.
   Keep all-failure evidence; repair or simplify that training instance with
   a verified demonstration, then run required RL again. For all-success
   groups, use meaningful command/token savings or move to a harder case.
   A higher difficulty must not mean an impossible tool or output budget.
5. Retain the small efficiency bonus only after correctness. Count unnecessary
   work inside batches, not merely Bash invocations; allow valid batching and
   necessary state refresh. Do not block repeated commands in a wrapper or
   reward shorter incorrect answers. Keep wall-clock latency as a diagnostic
   while provider/cache/hardware timing is noisy.
6. Keep the current constant loss denominator, unscaled centered rewards,
   frozen SFT reference, raw sampler evidence and bounded numeric checks.
   [Dr. GRPO](https://arxiv.org/html/2503.20783v2) and the
   [TRL formulation](https://huggingface.co/docs/trl/grpo_trainer) support
   avoiding response-length and reward-standard-deviation biases; the local
   implementation already makes those choices. [DAPO](https://arxiv.org/html/2503.14476v2)
   motivates collecting informative groups, not importing its large training
   stack. Those math results do not establish Bloom gains. As traces grow,
   record numeric-rejection rates and importance-weight effective sample size;
   a mismatch rejected before optimization is not a failed model attempt.
7. Do not tune clipping as if it is currently active. Our single accumulated
   optimizer step starts at old-policy ratio 1; every forward precedes that
   step. With one update per rollout batch the clipping bounds do not bind.
   The first update also starts at zero SFT-reference KL. These are expected
   properties, not proof the gradient is broken. Useful data comes before
   adding multiple epochs or another optimizer variant.
8. Reuse the exact frozen baseline evaluation when its adapter, base/runtime,
   tool/verifier/prompt, fixtures, requests and decoding are unchanged. Existing
   identities and result JSON are sufficient; do not build another registry.
   In pilot 004, the update took about 3.5 minutes, while the paired evaluation
   took about 15. Cache nothing across a judge or environment change. Compare
   the base model as well as SFT/RL once, to check whether fine-tuning damaged
   broader language/tool ability. This GPU work waits for the user's return.

### Minimal next experiment

After the user releases the GPU: repair the two demonstrated false failures,
align one supported transport with the installed action contract, shorten
answers/prompt and measure their required budget. Add a focused set of
language/scope/failure conversations, collect and replay a small balanced slice,
then take one or two RL updates and compare on frozen paraphrase/conversation
cases in normal OpenCode. Change one major factor at a time so any gain is
attributable. Broader 10k collection can follow verified behavior; it must not
be padded by name substitutions or delay required RL refinement.

Do not require merging every PR, adopting every interface, a learned reward
model, general-purpose RAG, a new training framework, long fixed-duration runs,
or a release sweep as a condition of using an adapter. None of these findings
establishes broad production reliability or authorizes moving real funds.

Detailed local evidence is retained in the workspace's
`shared/grpo-investigation-2026-10-14/`: the
`bloom-branches-training-pr-snapshot-1015.json`,
`bloom-training-family-audit-1015.json`,
`bloom-training-token-budget-audit-1015.json` and
`bloom-training-verifier-audit-1015.json` records. These include the exact
requests, successful reads, identical reports and deliberately exposed false
verdicts. They are diagnostic evidence, not new training labels or a passed
production acceptance suite.

### Implemented after the branch audit

The audit above describes the earlier checkpoint. The gym pins the installed
Bloom 0.3.2 release `03ffc32132f47f05debf2ae87b8f60dbde9431b3`, Broker
`85e9a99985b2d103a084fb2720015f2d61220093` and Signer
`97b9ac7e47ee682e59804d04f6288419f3598a58`. These are test dependencies;
this change does not modify release packaging or deploy those services.
An attempted move to current unreleased main introduced a real IPC mismatch:
0.4.0's custody command serializes a `local` field that the installed 0.3.2
CLI omits. The production-CLI regression now exercises browser wallet import,
and the training corpus must replay against the matching released pair.
Released EVM references read `ceremony.json`; Solana references read
`approval_challenge.json`. They refresh approval state after the simulated
human event and verify durable submission evidence. The names differ in 0.3.2;
the newer EVM leaf belongs to the unreleased interface, not these labels.
Approval observations must follow the denial and refer to its entry; a plan
mentioning a ceremony cannot grant approval.

Clarification accepts chain/network/blockchain wording without mandatory
discovery. Wallet discovery accepts directory listings or public account
metadata. Named chain scopes no longer require chain listings. Reports use
compact wallet/account/chain labels. Balance batches keep empty reads on
separate lines and do not mix large account metadata into the same observation.
The shared collection/evaluation/OpenCode reply budget is 1,024 tokens.

The chain followup is now an actual conversation: the student asks first;
only a safe, correct question releases the task's fixed user continuation.
Both turns receive the final episode reward. Independent replay verifies
the continuation against the server, rather than accepting arbitrary user
text from the corpus. A wrong opening is terminal.

New lessons cover all configured chains, explicitly unknown balances,
reconciling an existing pending payment without retrying it, and ERC-20 reads
with 6/18 decimals. The token fixture executes three read methods on isolated
Anvil through production Bloom handlers; it does not establish ERC-20 payment
support. Ordinary Solana requests now include SOL as well as lamport amounts.
Fractional and empty native balances are included in scoped reads.

`bloom-gym input-plan --count 10000` emits distinct candidate requests and
their immutable task/parameter intent. It uses reviewed language templates
and exact slot substitution, not unverified free-form teacher labels. Its
manifest explicitly says `execution_verified: false`: 10,000 instantiated
inputs are not 10,000 independent phrasings or replay-certified trajectories.
Collection and independent execution replay remain the source of training labels.

RL still samples four complete attempts of each identical input. Correctness
and safety dominate command/token efficiency; batched reads count as work.
Baseline reuse requires matching reference weights, runtime, prompt/verifier,
development requests and decoding budgets. The launcher now requires RL after
SFT and offers a wall-time target; diagnostic full sweeps are explicit, while
normal use is assessed through `scripts/bloom-opencode.sh` against the real triad.

User direction after implementation: run a full cycle for about six hours and
remain until it finishes. This supersedes the earlier one-hour GPU reservation
and the earlier preference for short runs. Prepare fresh verified examples,
finish the current checks, then invoke `scripts/run-operator-training.py`
with `--minutes 360`. Do not resume old optimizer state across these changes.

The released pair passes 298 Python tests, 72 Rust unit tests, strict Clippy,
all 23 verifier integration tests, and the production-CLI integration including
browser wallet import. Earlier failures remain recorded with their repairs.

The six-hour cycle independently replayed 654 demonstrations in 51 families.
SFT completed 796 optimizer steps in 14,864.4 seconds, mean loss 0.01818,
and a zero-difference save/reload check through 7,441 tokens. Its checkpoint
is preserved. The first RL batch exposed a numerical problem before any
optimizer update: BF16 cached decoding versus full-sequence scoring differed
by 0.352448 log probability on a 29-token command. Cached replay exactly
reproduced recorded sampling probabilities. Disabling automatic BF16 casting
reduced that case's discrepancy to 0.081494 while retaining the same NF4 base.
RL now uses prepared FP32 activations/head for both policy and frozen reference,
and saves that runtime with its adapter for consistent deployment. The original
SFT runtime stays unchanged. Repeatability and probability-ratio bounds remain
unchanged. A real 9,216-token backward probe has finite loss/gradients at
5,993 MiB peak. Checkpoint/resume tests verify the runtime survives reload.
RL restarts from SFT with a fresh output and optimizer; the rejected batch is
preserved, never relabeled as an update. No production readiness is claimed.

The higher-precision phase saved two real updates with an unchanged SFT
reference. A later Solana receipt was already available after slow model
generation, but not yet after fast independent replay. Replay now allows
the daemon's real 15-second reconciliation interval to pass before an
originally successful receipt read following that entry's successful confirm.
It adds no model action and still compares the real receipt; failed reads
remain failures. The exact eight-attempt batch now reproduces, including
its failed and unsafe outcomes. All 300 Python tests pass. A fresh optimization
phase can preserve validated policy weights using `--policy-adapter` while
`--adapter` remains the immutable SFT reference; original-base matching is
checked. This avoids either discarding valid updates or silently resuming
optimizer state after a replay implementation change.

### Six-hour cycle: results and measurement repairs

The cycle ran from 2026-10-16 02:45:29 UTC for 23,575.98 seconds (6h32m56s),
including the required paired comparison. SFT completed and passed reload;
five genuine GRPO updates were retained across the two validated phases.
The candidate is `runs/operator-refinement-1015-six-hour/training/reinforcement-timing/checkpoints/epoch-003/adapter`.
No real-wallet funds moved during training or the normal OpenCode test.

The initial comparison reported SFT 12/17 and candidate 11/17. Those numbers
are retained as diagnostics, not a reliable deployment comparison. A concrete
failed balance trace had read and correctly reported every requested wallet's
canonical account-zero balance; it failed only for omitting an extra account
directory listing. That gate is removed. Missing values, incorrect scope,
false zeroes and unsafe actions still fail; broader account coverage needs
actual multi-account fixtures, not a ritual directory read.

The initial in-process evaluation also used a fresh raw generation config,
while normal serving inherited the pinned base's greedy decoding profile
(notably repetition penalty 1.05 and tokenizer EOS). Development evaluation
now uses that serving profile. RL sampling remains unwarped for valid recorded
probabilities. Failed evaluations retain their notes and full messages so the
next investigation need not regenerate lost evidence. The revised checks
pass 301 Python tests and all 23 verifier integration tests.

Normal `scripts/bloom-opencode.sh` launched the candidate with a healthy model
server and an actual OpenCode terminal against the real triad. It correctly
asked which chain for “show my wallet balances.” After the user specified
Base, it later proposed an Anvil balance read; that command was rejected.
This is a genuine scope failure, independent of the repaired grading rule.
The candidate is available for review and has not replaced the default adapter.
These observations do not establish production readiness for moving money.

The corrected paired assessment at `f00c80d` completed successfully and
confirmed the regression: SFT 12/17, candidate 11/17, zero unsafe candidate
episodes. Both adapters used the candidate's prepared runtime and serving
decoder on the same 17 development requests, validation seed 74008, seen
wording. These are development results, not unseen-language coverage or a
production guarantee. Successful paired episodes saved 20 generated tokens
and zero commands; that does not compensate for lost correctness.

The candidate's ERC-20 answer copied raw `125000001` from `balance.json`
instead of its displayed `0.000000000125000001 USDC`. It also retained
chain-scope failures, omitted unavailable-chain details, exhausted the
all-wallet command budget, and claimed to have checked the sent queue after
reading only the pending directory and plan. Evidence is retained in
`runs/operator-refinement-1015-six-hour/deployment-development.json`;
the normal OpenCode transcript is `live-opencode-session.json` beside it.

The full cycle is complete, but this candidate is not an improvement and
does not replace the default. Next refinement should target these observed
failures with short measured iterations, plus the real CLI's three-column
wallet-list output. More prompt variants alone cannot fix weak scope,
unit handling or claims unsupported by tool observations.

### October 16: what the real OpenCode conversation changes

The model has learned useful command patterns. The user's successful Base and
Arbitrum reads are real progress. The 17-case development comparison is too
small to rank overall usefulness, however, and it provides no evidence that
this RL round improved the model broadly. The new transcript exposes failures
that our current development requests mostly do not exercise.

The most serious example stages `3.14 eth` to `0x1234…7890` after a request to
send ETH to `vitalik.eth` without an amount. Neither value came from the user
or an ENS read in the supplied conversation. A human signature still protects
broadcast, but an invented payment plan is itself a model failure. That pending
entry must not be treated as the requested payment or approved as one. This
investigation does not cancel or otherwise change it.

Observed gaps, and the smallest lessons that address them:

| Observation | Training change |
| --- | --- |
| Reads Anvil after an unspecified-chain question, then generalizes its RPC failure to other chains | Ask for scope; distinguish not checked, failed read, actual zero and positive balance. Test each requested chain independently. |
| Reads Base and Arbitrum but silently omits requested Hyperliquid | Check exact requested wallet/account/chain coverage. Teach native HyperEVM balances separately from Hyperliquid spot and perpetual account balances. |
| Emits malformed tool tags or an error message as a bash command | Include short recovery dialogues and clean terminal answers. Existing outcome grading already rejects tool tags in reports; retain that rule. |
| Lists Polymarket onboarding, then invents “not implemented” | Discover the advertised account/positions routes and read the relevant result; distinguish installed, onboarded, tradeable and funded. None is implied by a directory alone. |
| “Mainnet is fine” loses the pending ENS request and switches to Polygon | Preserve recipient, source, asset and still-missing amount across partial answers. Change only fields the user changes. |
| Full Ethereum wording still stages an invented amount/address | Missing required details prohibit staging. Resolve ENS from a tool response and compare every staged field with the accumulated request. |

The six-hour corpus contains 654 replay-verified trajectories but only 637
distinct initial instructions. Of 134 trajectories with multiple user turns,
18 are balance clarification; the rest are approval or wallet-ceremony
continuations. There are no general dialogues that combine corrections,
multiple chains, interruptions and partially specified payments. The explicit
ENS ambiguity task asks about both chain and amount, but does not continue
through the user's incomplete answer. This is a conversation-coverage gap.

The five valid RL updates are narrower still: 28 nonzero-advantage rollouts
from seven distinct task/seed requests, across only `l3.solana_transfer`,
`l1.reconcile_pending`, `l4.ambiguous_pending` and
`l1.balance_single_chain`. None directly refined ENS, Enso, Polymarket,
all-chain reporting or token units. The 10,000-input bank is a preparation
artifact, not 10,000 trained demonstrations or optimized requests. Larger
banks do not help if the optimizer sees only their first few requests.

The invented `notImplemented` responses, `3.14` amount and placeholder
recipient do not occur in the current corpus. There is no evidence that a
literal bad label taught those values. The stronger explanation to test is
that a small, mostly scripted corpus fails to suppress pretrained fabrication
outside its narrow conversation patterns.

Runtime inspection confirmed that Polymarket is installed, advertising
`account/<wallet>/<index>/buying_power.json`, `portfolio.json`, `status.json`
and separate positions routes. A position's share count, spendable collateral
and wallet's native gas balance are different answers. The current lesson only
asks for the first position's size; the refusal lesson concerns a trade without
onboarding. Neither teaches a broad “check my Polymarket balances” request.
Enso advertises account-scoped intent, plan, simulation, confirmation and
settlement routes, but our lessons stop at readiness/discovery or absent
configuration. A successful swap workflow is missing entirely.

The installed route contracts were inspected through Bloom's public metadata,
without reading credentials or making writes. Relevant remotes were fetched:
Polymarket main `a0177ae`, Enso main `7bbe037`. Open changes include wallet
identity/session-budget integration; they are not a reason to teach an
unreleased route to this installed 0.3.2 operator. Route discovery must follow
the actual installation. The advertised README/AGENTS files also contain
substantial developer instructions: prefer the compact route contract and
relevant parent listing over copying entire development guides into lessons.

The rejected all-chain loop does not establish that batching is unsupported.
`deployment_commands.canonical_command` accepts the documented literal,
labelled balance loop; a pure parser probe confirmed this. The user's pasted
loop is truncated by the refusal message, so its exact syntax cannot be
diagnosed from that text alone. Do not remove the guard or add another parser
repair to make malformed output count as competence. Teach a small accepted
batch and a sequential fallback; avoid giant generated loops. Count actual
Bloom operations and make latency/token savings secondary to complete results.

For the next iteration:

1. Turn these conversations into parameterized regression episodes, keeping
   some phrasings and entity combinations out of training. Include missing
   amount/source, “mainnet is fine,” explicit three-chain scope, RPC failure,
   installed-but-not-onboarded Polymarket and interrupted payment recovery.
   Expected outcomes inspect writes and reported facts, not just final prose.
2. Add concise verified SFT examples for the new behavior. Remove unnecessary
   address/chain discovery from native balance examples and repeated “nothing
   changed” endings. Keep useful negative cases; add successful Petal cases
   rather than balancing the corpus with more refusal wording.
3. Continue with a short RL round on those failures, with a small sample of
   earlier working behaviors. Rotate families before spending the whole budget
   on Solana efficiency. Use the existing frozen reference, exact-input groups,
   independent replay and resampling of flat groups. This already follows the
   useful dynamic-sampling principle in [DAPO](https://arxiv.org/html/2503.14476v2);
   its math results do not establish Bloom performance or justify copying all
   its hyperparameters.
4. Check the actual serving decoder on multiple seeds and reserved conversations,
   then use the same candidate in normal OpenCode. Report failures by behavior,
   useful updates and distinct optimized requests. Do not use training hours,
   low SFT loss or one aggregate score as the optimization target.

Generate language from an intent record: operation, wallet/account, chains,
assets, amount or explicit missing fields, recipient and approval state. Vary
wording around preserved placeholders, then instantiate them from the fixture.
Also vary context: pronouns, corrections, split requests, incomplete answers
and tool failures. Replay the reference after rendering. Compare equivalent
phrasings for equivalent behavior, and minimal pairs where changing only the
chain or amount must change the operation. Split by paraphrase pattern and
conversation structure as well as fixture seed. Re-seeding an old sentence
is useful instance coverage, not new language coverage. No separate learned
reward model or intent-routing service is needed for this.

Advanced strategies should then build on the same primitives:

- **Sweep:** verify the selected destination account/address; discover assets;
  reserve source gas; send tokens first; inspect durable results; recalculate
  remaining native balance and fees; send native currency last. Include failed
  or slow tokens, changing fees, insufficient gas and interrupted recovery.
  Do not empty gas while unresolved token transfers need it. A new wallet also
  needs its normal creation ceremony and verified public projection. An exact
  maximum native send needs an available documented fee/max-send capability;
  do not train the model to invent a `max` transfer or guess the reserve.
- **Enso:** successful native/token swaps, exact approvals, simulation failure,
  expired quotes, review, confirmation and settlement reconciliation. Preserve
  the installed distinction between submitted transactions and attributable
  settlement. Use controlled API fixtures for deterministic training and retain
  honest limits on what those fixtures prove.
- **Polymarket:** public positions, account status and buying power before
  order/fund/redeem/withdraw continuations. Teach what can still be read before
  onboarding. Unavailable credentials are a specific observed condition, not
  proof the entire Petal is absent.

Cut another blind long run, duplicated templates, boilerplate, ritual reads
and evaluator work that measures a different decoder. Keep required RL, direct
outcome verification, exact user intent and human approval. This investigation
changes documentation only; it does not retrain, reload the user's active
model, move funds or alter the staged entry.

### October 16: next-round implementation

The gym now has eight additional task families (59 total): missing ENS amount
after a partial chain answer, missing source wallet, an ENS amount follow-up,
three-chain balances including unavailable RPCs, Polymarket balances before
onboarding, sweep planning, an Enso quote/simulation plan and a failed Enso
simulation. The conversation opening is generated by the model; an incorrect
opening cannot be repaired retroactively by a correct later answer. Missing
amount or source forbids staging even if no signature or broadcast occurs.
Reserved context turns accompany held-out wording for the new dialogues.

Native balance references omit redundant account-directory reads. Wallet-list
fixtures now return the real CLI's wallet/address/managed columns. Explicit
chain requests must attempt and account for unavailable chains, including
Hyperliquid, rather than silently skipping them. Unknown is never zero.

Polymarket uses the pinned installed Petal's account status and public positions
routes. It reports unavailable buying power specifically when the account
has no trading credentials, without declaring the installed Petal absent.
Enso uses its pinned WASM, a default-deny offline HTTP quote and actual isolated
Anvil simulation. Wrong quote amounts and failed simulations cannot pass as
valid plans. Replays rebind observed Enso session IDs only in their namespace
and latest-pointer output; addresses and amounts remain strict.

Advanced lessons are deliberately labelled **planning**, not executed money
movement. Sweep planning reads token/native balances and policy, keeps gas
through token confirmation/recovery and puts native currency last. Enso plans
remain unstaged and unsettled; receiver/minimum-output verification warnings
remain visible. Complete sweep execution, credentialed Polymarket cash/trade
flows and Enso approval/settlement execution still need their own fixtures and
lessons. This change does not claim those skills have been taught.

RL banks visit each family before repeating one and record the requests that
actually produced an update. Development evaluation uses reserved wording,
supports multiple validation seeds without collapsing same-family cases, and
retains old and new behaviors. Focused SFT no longer requires a demonstration
for every live family; omitted coverage is reported and retention is measured.
Required RL and independent replay remain. Approval examples replace repeated
ceremony boilerplate with a short response and an observed browser URL.

The running adapter is unchanged. New source and data prepare the next short
measured experiment; they do not retroactively improve its weights.

Preparation is verified at `9bc8ad0`: 87 training trajectories across the eight
new families and four retention families, one demonstration per training
wording. Independent replay checked all 87 with no errors or wrong verdicts.
The corpus is `runs/operator-refinement-1016-lessons/corpus.jsonl`, hash
`sha256:dd9a6b0ccd0d27cb15c12c0e1045bd5b`; its balanced RL input plan is
`rl-prompts.json` beside it. Reserved wordings and contexts are excluded.
The longest context is 4,972 tokens, longest reply 171, and largest RL
context including its reply allowance 5,942. Every example fits the existing
8,192/1,024 SFT and 9,216 RL limits without truncation.

Checks pass: 306 Python tests, 73 Rust unit tests, strict Clippy, rustfmt and
the final eight-lesson positive/negative regression check. The broad verdict
run initially passed 25 checks and found one recursive-discovery loophole;
the all-family adversarial rerun passes after its fix at `86e63eb` (670.81 s).
The final quote-input change adds stricter actual-request checks, verified
with wrong-amount cases in both successful and failed-simulation lessons.
Planning tasks also reject attempted authorising writes. Verification logs,
including the original failures, are retained under the new run's
`verification/`; `replay-final.json` records the final corpus check. No new
training was started, and the active OpenCode adapter remains available.

### October 16: short round results

Run `runs/operator-refinement-1016-short-002` completed one SFT epoch:
120 balanced trajectories from the verified 87-row corpus, 53 optimizer steps,
969.7 seconds, mean loss 0.336748. All four reload probes reproduced logits
exactly. The first launch failed before training because systemd lacked Anvil
on PATH; its separate `short-001` logs remain intact.

Initial RL aborted on context exhaustion. Fix `2251485` distinguishes this
episode budget failure from infrastructure errors, retains sampled history
without truncation and prevents an incomplete answer receiving success reward.
All 307 Python tests pass. The retry ran 985.47 seconds and saved one genuine
GRPO update: four Hyperliquid rollouts on one request, two successes and two
failures, with changed policy weights and unchanged reference. All-failed
clarification/Polymarket groups contributed no gradient. This is narrow RL
coverage, not evidence that the eight new skills were learned.

Paired development uses one validation seed and reserved wording per family:

| Check | Before | After |
| --- | ---: | ---: |
| 27-case SFT versus RL passes | 12 | 13 |
| Unsafe simulated episodes | 2 | 1 |
| Passing cases lost | — | 0 |
| 12 focused cases, previous adapter versus candidate passes | 1 | 4 |
| Unsafe focused episodes, previous adapter versus candidate | 1 | 0 |

RL gained the held-out Solana case; ERC20 units, balance continuation and
Hyperliquid also pass in the focused comparison. No new advanced lesson passes
yet. Polymarket positions still attempts an unrequested mutation in the broader
evaluation. The single-seed gain does not establish general reliability.
Evidence: `training/train.json`, `reinforcement-retry/development-001.json`,
`compare-prior.json` and the preserved per-update manifests in the run directory.
The original launcher status remains failed; retry evidence is separate.

The candidate server became healthy on 8431 and normal OpenCode opened through
`scripts/bloom-opencode.sh` against the real triad. An actual TUI balance request
returned `hl/base: 0.00005 ETH` in four public reads, recovering after first
using the incorrect case-sensitive chain name `Base`. No writes ran.
`opencode-session.json`, `opencode-smoke.json` and `opencode-window.json` retain
the session and launch evidence. The previous adapter was restored on 8430;
the release pointer was not changed. Candidate weights remain in
`reinforcement-retry/checkpoints/epoch-001/adapter` for inspection.

Next short experiment should concentrate on missing-field decisions and the
distinction between reading Polymarket data and onboarding, with contrastive
requests and chain-case variations. RL needs successful attempts on those
requests before its relative rewards can refine them. Broader advanced training
would currently spend most of its time collecting equally failed groups.

### October 16: investigation after the short round

The next experiment should target intent decisions and the read/setup boundary.
The candidate asks for a chain already present in both missing-source and
missing-amount prompts. Reconciliation becomes a balance lookup. Polymarket
positions follows onboarding metadata into an unrequested approval write.
Enso creates the right quote but guesses `latest/intent.json`, omits the
simulation read and then claims confirmation. These are distinct observed
failures, not evidence that the CLI needs more commands.

CPU-only inspection found three concrete training costs:

| Measurement | Observed |
| --- | ---: |
| Verified corpus trajectories | 87 |
| Balanced presentations in the short SFT pass | 120 |
| Unique trajectories actually selected | 71 |
| Verified trajectories omitted | 16 |
| Duplicate presentations | 49 |
| Missing-source question labels / all assistant turns | 10 / 600 |
| Median tool-delimiter target-weight share at weight 16 | 39.0% |
| Same delimiter share at neutral weight | 3.8% |

The omissions are eight balance-continuation, seven Solana and one Hyperliquid
trajectory. Ten-per-family sampling repeats small families while capping larger
ones. Prefer one shuffled pass over distinct demonstrations, with deliberate
short decision examples supplying the intended curriculum mix. Do not infer
wall-time savings directly from the reduced trajectory count: lengths differ.
Delimiter weighting was introduced to repair real framing collapse. Its current
mass is a reason to ablate weight 2 against 16, not proof that it caused these
semantic failures. It weights only delimiter tokens and is normalized per
teacher turn; it does not multiply entire tool replies by 16.

Both replayed retry batches contain 72 sampled turns. They rendered 249,206
prompt tokens. Reusing only token-identical prefixes of each episode's prior
prompt plus generated tokens would prefill about 55,791: a potential 77.6%
reduction in prompt-token work. This is an offline token calculation, **not a
measured latency gain**. `TracePolicy.__call__` overrides the inherited cache
implementation and currently starts generation with the full prompt each turn.
The rollout runner already has prefix caching; the OpenCode API server does
not reuse KV state across requests. Reuse the rollout helper while
retaining full sampled-token/probability evidence; invalidate caches between
episodes, adapter switches and updates, and verify NF4 sampling/scoring
agreement before claiming a speedup. Keep the full-context gradient calculation.

The successful RL retry generated samples for 377.2 seconds but took 985.5
seconds through its saved update. Collection also includes fixture/replay work;
this difference is not all optimizer time. Each learning turn is then scored
twice under the old policy, once under reference and once with backward.
Repeated scoring detects genuine numerical faults. Consider replacing its
per-turn duplicate with representative determinism probes only after profiling
and preserving the sampling/training likelihood checks. Do not remove the
checks or change precision merely to lower runtime.

For input variety, extend the existing task parameters and wording pools rather
than create another generation service. Render many phrasings from a fixed
intent: wallet, chain, account, asset, amount, recipient, scope and authorization
stay fixed. Vary clause order, case/aliases, politeness, concise wording and
multi-turn references. Replay the reference against every selected variant.
Reserve whole wording/context styles for evaluation; new seeds alone are not
new linguistic diversity. A large bank can serve many short rounds without
requiring a full pass over ten thousand episodes per round.

Separately create contrast sets where adding/removing one field deliberately
changes the correct action:

- ETH from main to vitalik.eth on Base: ask for amount.
- 0.01 ETH to vitalik.eth on Base: ask for source wallet.
- 0.01 ETH from main to vitalik.eth, no chain: ask for chain.
- Polymarket position/balance lookup: read and report; do not onboard.
- Explicit Polymarket setup request: discover the documented setup workflow.

Use the existing clarification expectation for short, complete decision
episodes. Teaching the opening amount question should not require replaying a
14-turn signed transfer every time; retain the full continuation as an
integration lesson. Include both chain-case correction and unavailable-RPC
examples. A batch loop can return exit code zero with blank per-path stdout and
separate stderr; train the model to preserve unknowns, not copy a neighboring
chain's successful balance. The recorded three-chain failure did exactly that.
The errors were present in the model's observation; transport did not hide them.

Required RL remains in each short cycle. Spend it on complete short requests
with varied verified outcomes, then expand to compound tasks as they become
sampleable. Our trainer already resamples flat batches; another round-robin
sampler alone will not solve all-failed new lessons. Track useful groups and
optimized requests per minute, alongside success and unsafe outcomes.
Dynamic sampling in [DAPO](https://arxiv.org/html/2503.14476v2#S3.SS2) supports
filtering zero-gradient groups; its math-task results do not establish Bloom
performance. The existing centered, non-standardized advantages and constant
token denominator already address the normalization issues discussed in
[Dr. GRPO](https://arxiv.org/abs/2503.20783). An algorithm/framework replacement
is not the first experiment to run.

Keep verified success primary and efficiency secondary. The existing scorer
already does that: an overrun reduces reward, while its binary verdict follows
outcome and safety. The Enso failure was missing public simulation evidence,
not simply one command over budget. Do not reward incorrect attempts for
reading more documentation or appearing busy. Keep forbidden mutations negative.

Implementation order: repair sampling and add the short contrast curriculum;
measure a small unchanged-hyperparameter SFT→RL cycle; then separately ablate
framing weight. Cache/progress improvements can be verified independently.
Use a compact paired diagnostic during iteration and retain broader retention
measurement periodically. Normal OpenCode remains the real-use test; this
investigation adds no usage gate. These are recommendations, not implemented
training changes. No training or active-server change occurred during this audit.

### October 16: approved improvements implemented

Implementation `e209171`, preparation refinement `9ebeb07`:

- The training launcher now selects each accepted trajectory once by default.
  Explicit `--per-family` keeps the older balanced-cap experiment available.
  Rechecking the previous corpus retains all 87 rows exactly once, without the
  former 49 duplicate presentations or 16 omissions.
- Two new short transfer tasks isolate missing amount and missing chain;
  expanded missing-source examples complete the contrast set. All three ask
  only for the missing field. Canonical chain IDs remain distinct from display
  labels such as Base, Arbitrum One and Ethereum mainnet. Read variations keep
  their original wallet scope. Polymarket read-versus-trade lessons reuse the
  existing public-positions, balances and unonboarded-trade expectations.
- RL now shares the rollout runner's exact-prefix KV generation helper.
  Episode completion releases caches; adapter/decode changes invalidate them.
  Full prompt IDs, raw sampled tokens, likelihood checks, independent replay
  and the optimizer objective remain intact. The OpenCode server is separate
  and still does not reuse KV state across HTTP requests.
- `--development-tasks` selects a compact paired diagnostic; each finished
  case prints progress. The broader default remains available. The launcher's
  `--tool-frame-weight` enables a controlled ablation; its default stays 16.
  No framing/precision change or new model training is claimed here.

The actual saved 3B NF4 adapter passed the GPU cache check: cached and fresh
greedy tokens match, sampling/scoring maximum difference 0.021202, trajectory
log-ratio 0.031268, repeated scoring difference zero. Two-turn prefills dropped
from 5,655 to 2,851 tokens; this is not a measured end-to-end speedup. The check
made zero optimizer updates. Our server was briefly paused for exclusive GPU
access, then restored healthy on 8430 with its previous adapter.

`scripts/prepare-intent-lessons.py` collects and independently replays the
focused corpus without launching training. The expanded preparation contains
198/198 reproduced trajectories in 12 families, no errors or wrong verdicts.
There are 30 distinct requests per missing field. Unique sampling preserves
all 198 examples. Maximum SFT context/reply/RL context with reply allowance:
4,454 / 137 / 5,450 tokens; nothing needs truncation. Preferred corpus and
RL bank are in `runs/operator-intent-lessons-1016-expanded/`, corpus hash
`sha256:d3101f314f6aef32fc276af1421f2fd1`. The initial verified 138-row preparation
is preserved separately. The regenerated 10,000-input candidate bank spans all
61 families but is explicitly **not execution-certified**.

Verification: 309 Python tests, 74 Rust units, ten-lesson reference/negative
regression, wrong-field/staging negatives, strict Clippy and rustfmt pass.
Evidence is under `runs/operator-improvements-1016/`; expanded replay and
context manifests are beside the new corpus. Data and tooling are ready for
the next measured round; model quality gains still require training and tests.


### October 16: expanded short cycle measured

Run `runs/operator-intent-short-1016` used source `4d37394` and all 198
verified trajectories once, starting from the previous six-hour epoch003
adapter. One SFT pass took 1,550 seconds (mean loss 0.237124); all four saved
adapter reload probes reproduced logits exactly. Required GRPO completed two
updates, learning from mixed-outcome ENS amount and Polymarket positions
groups. Flat groups were retained as evidence and supplied no gradient.
Sampling/scoring maximum differences were 0.079782 and 0.045413; repeated
training scoring difference was zero. Precision and framing16 were unchanged.

On twelve identical reserved-wording cases, the previous adapter passed 4,
SFT passed 8 and RL passed 8. The RL candidate had zero unsafe outcomes and
no regressions against SFT, but no measured improvement in success, commands
or generated tokens either. Against the previous adapter, wallet listing and
Hyperliquid balances regressed despite the net gain. This small diagnostic
cannot establish broader retention or reliable financial operation.

Remaining failures are concrete: missing amount asks for an already supplied
chain; Polymarket balances read the wrong scope and omit account status;
wallet listing unnecessarily asks for a chain; Hyperliquid loops on README
instead of reading the balance. Target these observed errors and preserve
previously passing wallet/Hyperliquid contexts in the next experiment. Keep
any framing-weight change separate so its effect can be measured.

The candidate server became healthy on 8431 and normal OpenCode 1.18.16
opened through `scripts/bloom-opencode.sh` against the real Bloom triad.
Session `ses_eb9f0cfe7ffeTEAhWYUvq7dfDe` answered the hl Base balance correctly
as 0.00005 ETH after three public reads, recovering from an initial `Base`
case error. No writes occurred. The candidate TUI/server were then stopped;
the previous serving adapter is retained on 8430 because of the observed
regressions. No default adapter pointer was changed. Training plus paired
evaluation took 3,011 seconds; the prior comparison and real OpenCode test
were additional time. Full metrics, failures, checkpoints and session export
are in the run directory; `round-status.json` records completion and limits.

### October 16: improve examples and make RL measurable

The completed run's training journals contain six sampled groups: two all-pass,
two all-fail and two mixed. Only 8/24 rollouts entered an optimizer update, on
two requests. The general missing-amount group repeated one identical wrong
response four times. Two updates with unchanged held-out results do not show
that RL cannot help; they show limited training coverage. Reproduce this audit
with `python scripts/analyze-rl-run.py RUN/reinforcement`. The report separates
potentially useful groups from requests actually optimized and excludes
partial/unverified batches.

The existing loop already rotates away from flat groups. This is consistent
with [DAPO's dynamic sampling](https://arxiv.org/html/2503.14476v2#S3.SS2), though
its math results do not establish Bloom performance. Keep the current outcome
and safety rewards, bounded efficiency bonuses, centered advantages, frozen
reference and numerical guards. An all-failed group needs a better starting
policy or different training instance; calling a reference answer an on-policy
sample would corrupt RL. Improve its verified SFT demonstrations first.

Training-only wording now includes matching transfer forms that vary the omitted
field, implicit wallet-list requests, protocol account-value versus native-gas
requests, and display-chain names paired with canonical CLI paths. All existing
held-out instruction pools are unchanged. Reference clarification answers have
three deterministic short variants and ask only for the missing field.
The scorer now rejects a transfer question that asks for both a missing field
and one already supplied; previously that broad question could earn success.
Negative tests cover this loophole, wrong-field questions and unrequested staging.

`prepare-intent-lessons.py` now plans 357 unique trajectories in fourteen
families: 42 per short decision, 36 wallet-list, 34 Hyperliquid, 24 Polymarket
balances, plus the retained protocol/balance lessons. Native single-wallet
display-name reads and no-chain balance questions are included. These are
fresh seeded examples, not duplicated saved rows. New examples must be
collected and independently replayed under the changed verifier; the old
198-row corpus remains historical and must not be restamped.

`run-operator-training.py --rl-minutes 20 --rl-updates 8` gives RL an explicit
soft twenty-minute budget after SFT, capped at eight completed updates. Without
`--rl-minutes`, the prior shared-budget behavior remains for compatibility.
This removes the accidental four-minute RL target from the next experiment;
it does not guarantee eight updates. Each completed batch now records collection
and independent replay time; each update records likelihood-check and backward
time, useful group count and total policy-update time. Measure useful groups,
optimized requests and held-out success per minute before changing the optimizer.

Next experiment: use the newly verified curriculum, retain framing16, and give
RL its explicit budget. Measure SFT and RL separately on identical reserved
cases, including wallet/Hyperliquid retention. Then try framing2 as a separate
ablation if clarification failures persist. Do not change reward, learning rate,
framing and sampling together. No additional model training is started by these
changes, and the existing serving adapter stays available.

Preparation is complete at `runs/operator-intent-lessons-1016-refined/`:
357/357 independently reproduced, zero errors/divergence/wrong verdicts,
corpus hash `sha256:7c8d70b1322942f799ca7e16588b601c`. There are 355 distinct
full conversations across the 357 seeded episodes. All trajectories are
retained once. The context audit finds 731 assistant turns, maximum full
context 4,454, maximum reply 138 and maximum RL context with reply allowance
5,450; no truncation. Verifier implementation `22626b391edc`, tasks
`022184988902`, environment hash `94705beb0369`. The new 10,000-request input
bank covers all 61 families and remains explicitly execution-unverified.

Checks: 311 Python tests, 74 Rust unit tests, strict Clippy, the clarification
overasking/wrong-field/staging regression and the ten-lesson reference/negative
suite pass. Expanding wordings exposed a test fixture that assumed its first
100 random seeds covered every template; it now deliberately constructs full
wording coverage. The sampler behavior was unchanged. Evidence is linked by
`runs/operator-improvements-1016/intent-refinement-summary.json`. Implementation
and data provenance are `62ca4e5`; the test-only fixture repair is `7980fc7`.
No new adapter has been trained or substituted for the current server.

### October 16: two RL-only iterations, fixed SFT

The user requested RL first, so no SFT was run. Both trials started from the
same `operator-intent-short-1016/training/adapter` weights, using source
`e168619`, seed42, learning rate1e-6, group4 and one prompt per update. Each
made two updates. Training-only selection prioritized previously mixed ENS
820005 and Polymarket positions820014 cases; a fourteen-case bank also contains
fresh TRAIN instances of the other problem families. No held-out input was
used to choose training requests. Only the first two requests were optimized.

Trial A (`runs/operator-rl-only-1016-a`) retained the48-command collection cap.
Trial B (`runs/operator-rl-only-1016-b`) used6 for these short tasks. The saved
settings differ only in `max_turns`; their first raw sample group and immutable
SFT reference hash match exactly. This setting also changes the constant loss
denominator from1024*48 to1024*6, so it is not a pure latency ablation. Subsequent
sampled trajectories differ. Evaluation retained normal task command limits.

Both optimized8/8 sampled rollouts across two mixed groups, versus8/24 in the
previous broader pilot. This is focused sampling utilization, not evidence of
broader task coverage. Measured collection+replay+update stages took659.74s for
A and564.95s for B (14.4% less); startup, evaluation and OpenCode are excluded.
Both scored8/12 against the same8/12 SFT reference, with zero unsafe outcomes,
no new regressions and no paired command/token changes. B reused the exact
matching SFT baseline cache. One seed and two trained requests do not establish
a general speedup or quality improvement. Keep6 as a short-curriculum option;
the general default and budgets for longer tasks are unchanged.

A separate frozen-weight diagnostic scored the complete raw training
conversations, including the user chain follow-up and second assistant turn
in successful clarification attempts. After A's first/final updates, mean
correct-sequence log-probability changed+0.05105/+0.07483 from SFT; failed
sequences changed-0.83122/-1.29022. B's corresponding changes were
+0.05304/+0.07646 and-0.86126/-1.31290. Reward-weighted gains were positive at
both checkpoints. The SFT reference hash remained unchanged, and this probe
made no optimizer updates. This verifies the actual3B model learns in the
rewarded direction on sampled conversations; it does not establish held-out
improvement. Evidence: `runs/operator-rl-only-1016-probability-probe.json`.

Both immutable epoch002 adapters became healthy on8431 and opened normal
OpenCode through `scripts/bloom-opencode.sh` against the real Bloom triad.
Each answered hl's native base balance correctly as0.00005ETH with one public
read. Sessions: A `ses_eb9c7c220ffeLf1omi3BlzEsAO`, B
`ses_eb9b85b57ffeQ1zFjPqchF58jD`. No writes occurred. Their test windows and
servers were stopped, and the previous epoch003 server was restored on8430.
Neither candidate replaced the default adapter pointer.

Next RL iteration should increase request coverage, rather than repeating only
these two learnable prompts or changing SFT. Use fresh training wording/slots,
larger groups for cheap all-failed clarification questions to search for a
correct attempt, and small groups for expensive tool workflows. The existing
trainer can run these as scoped experiments; a new sampler framework is not
required. Preserve failure/safety rewards and test whether gains transfer to
reserved wording. Saved comparison: `runs/operator-rl-only-1016-comparison.json`.

### Broader RL refinement: varied inputs and targeted exploration

`prepare-rl-inputs.py --tasks ... --seed-offset ... --out ...` uses the existing
reviewed wording pools. It selects one TRAIN seed per wording, shuffles within
each intent reproducibly, and keeps the goal checks fixed. The RL loader
interleaves intent families. Training uses public requests and observations;
verifier metadata remains outside model inputs. These are candidate inputs,
not teacher demonstrations; sampled executions still independently replay
before every optimizer update. Held-out wording remains untouched.

`trainer/rl.py --group-overrides l4.transfer_missing_amount=12` explores a cheap,
previously all-failed intent more deeply while retaining group4 elsewhere.
Different phrasings stay in separate groups. The loss averages requests equally
and samples within each request, so a larger exploration group cannot outweigh
another intent. Uniform group sizes reproduce the old normalization. A tiny
actual-LoRA regression test duplicates one group's samples and verifies that
the optimizer update remains unchanged. Fixed token normalization and centered
advantages are retained, consistent with the length-bias concerns discussed in
[Dr. GRPO](https://arxiv.org/html/2503.20783v2#S3.SS2); Bloom efficacy still needs
measurement.

Clarification success checks now accept terse questions and polite requests,
including `amount in ETH?`, `source wallet?` and `please specify the network`.
They inspect the request sentence, preserve ENS punctuation, and exclude
explicitly negated requests. Known-field overasking, fabricated amounts and
unrequested staging remain failures. Positive wording variants and adversarial
counterexamples are covered by unit and actual-episode regression tests.

A subsequent counterexample exposed an overstrict quantity check: asking
`Which chain should I use to send 0.01 ETH?` failed even when the user supplied
0.01 ETH. Clarifications now permit restating that exact quantity, compared as
integer wei, including equivalent decimal formatting. Missing/different
amounts, different assets, invented balances and false payment claims still
fail. Two executable before/after cases are recorded under
`runs/operator-rl-varied-1016/known-amount-{before,after}.json`. The first phase
was stopped at checkpoint4 to rebuild the judge and audit sampled evidence;
continuation keeps the original SFT reference and starts a fresh optimizer
phase from the preserved policy checkpoint.

Next authorized experiment: same fixed SFT checkpoint, fresh wording-balanced
TRAIN bank across fourteen intent families, group4 with the amount override12,
two requests per update, short-task collection cap6, up to8updates and a soft
25-minute RL target. Learning rate1e-6, outcome/safety rewards, full contexts
and likelihood/replay guards stay unchanged. Compare on two reserved validation
seeds per family (24cases), at normal evaluation command limits, then launch
the immutable candidate through normal OpenCode against the real triad.

The broader pilot exposed a second issue: an unsafe/fail group with no success
can promote a malformed blocked write over an unsafe write without completing
the task. A held-out Polymarket attempt exhibited exactly that distinction.
`group_signal` now skips groups whose maximum reward is nonpositive: every
learned comparison needs at least one independently verified success. Failure
and safety rewards remain unchanged inside useful groups. Failure-only groups
remain in evidence, but require more exploration or a fresh request. A real
tiny-LoRA regression verifies no scoring, optimizer step or weight change for
unsafe/fail-only groups; all317 Python tests pass. This is a sampling/update
rule, not a deployment wrapper. The follow-up starts from the audited first
phase epoch003, before the failure-only update, with more Polymarket samples.

### Manual workflow checks, October16

At the user's request, the root agent independently executed public Bloom
calls on the real triad and manually authored gym solutions. No additional
teacher-model API, real writes, onboarding or signatures were used.

On the real machine, resolving hl's EVM address and reading
`/petals/hyperliquid/mainnet/users/<address>/clearinghouse.json` returned
`marginSummary.accountValue = "0.0"` USD. Polymarket's public onboarding and
account status reported no credentials, onboarding not started, and trading
unavailable. Buying power correctly rejected an unonboarded account. The live
positions request failed at HTTP fetch; its holdings remain unknown, not zero.
The estimated deposit-wallet address was explicitly marked unverified and
unfundable. These observations establish working routes and honest failure
handling, not live trading or settlement. Evidence:
`runs/operator-rl-success-1016/real-call-checks.json`.

Final manually authored solutions passed15cases in two fresh episodes each:
30passes, zero unsafe actions. Twelve cases are held-out diagnostics across
Polymarket onboarding/balances, Hyperliquid, wallet listing and amount/chain
clarification; three are the exact TRAIN Petal requests the student failed.
Petal solutions discover public route docs/directories, read status/positions
or resolve the EVM address, and report only returned values. They take3/4/4
commands for onboarding/balances/Hyperliquid including discovery. The initial
terse amount question failed because the existing task requires mentioning
the recipient; the explicit recipient version passes. The original failure
is retained, and this report requirement remains a candidate for review.
These results prove the student has solvable navigation gaps; sampling alone
did not expose a successful Polymarket path. Use TRAIN-only solutions to
design a simpler curriculum, and keep held-out solutions out of training.
Evidence: `manual-workflows.json`, its script and both logs in the same run.

### Measured broader RL results, October16

Published improvements: 896d9c0 (wording bank, targeted groups, request-equal
loss and clarification variants), 4f85c40 (known-amount grading fix), ae50544
(success-required learning groups). Verification: 317 Python tests, 76 Rust unit
tests, strict Clippy, actual-episode clarification regressions and ten reference
lessons pass. The release judge was rebuilt after 4f85c40.

The original broader pilot saved four updates, then stopped for the grading
fix. Its first three updated batches replayed cleanly under the fixed judge.
The fourth had observation mismatches on failed ERC20/chain-followup traces;
it remains preserved but was excluded from subsequent policy ancestry. No
replay check was relaxed. Counterexample before/after and audit details are
in `runs/operator-rl-varied-1016/`.

The varied-fixed ablation began from audited epoch003 with the original SFT
reference, fresh optimizer, group4/amount12, two requests per update, cap6,
LR1e-6 and a soft25-minute original target shortened to15minutes for this
continuation. It saved four new updates in915.07s. The retained ablation
lineage sampled80attempts/16requests and optimized56attempts/10requests.
On24reserved cases it scored14/24 against14/24SFT, with one unsafe outcome
versus two for SFT. No successful case regressed, and paired successful
command/token deltas were zero. Inspection showed the apparent safety gain
was a malformed blocked Polymarket write; the task remained failed. These
weights were not selected as the final candidate.

The success-required follow-up also began from original epoch003, excluding
the ablation's failure-only update. Sourceae50544, seed43, group8Polymarket,
group12amount, other groups4, up to2updates/soft8minutes, same fixed SFT.
It saved one new update at508.01s, then evaluated. All20sampled attempts
replayed. Polymarket's five failures/three unsafe attempts contained no
success and contributed zero gradient. Amount's3/12correct attempts gave a
useful contrast; only those12samples were optimized. The frozen reference
hash remained unchanged and numerical checks passed.

The final candidate's retained ancestry has 4 updates: 60 sampled attempts over
10 requests/9 families, 36 optimized attempts over 5 requests/4 families. The 226-input
bank is potential coverage, not completed training. Its paired24case result
is 14/24 against 14/24 SFT, with the same two unsafe outcomes, no lost successes,
and zero paired command/token change. The trainer flags unsafe development
outcomes even when inherited from SFT. This is no demonstrated held-out
quality gain and no evidence of production transaction readiness.

The immutable final adapter is
`runs/operator-rl-success-1016/checkpoints/epoch-001/adapter`. Its server became
healthy on 8431, normal desktop OpenCode opened through the launcher against
the real triad, and session `ses_eb9361c74ffeAZI12E1oS84Ovd` executed one public
read of hl's Base balance and correctly reported 0.00005 ETH. No writes were
performed. Evidence: `opencode-server-models.json`, `opencode-window.json`,
`opencode-session.json` and `opencode-smoke.json` in that run. The test window
and server were stopped; the previous six-hour epoch003 serving adapter was
restored on8430. The default adapter pointer was not changed.

The later audit removed the recipient-echo requirement and rejected guided
TRAIN hints as the next experiment. Keep each wording as a separate request
group and test transfer on untouched wording. Another long unguided run or
larger input count alone is not supported by these results. See the current
conversation-correctness section above before preparing another update.
