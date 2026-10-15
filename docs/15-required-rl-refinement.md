# Required reinforcement-learning refinement

User direction, 2026-10-15: on-policy reinforcement learning is a required
refinement step after supervised fine-tuning. This supersedes older guidance
that restricted GRPO to portfolio decisions or required an SFT plateau, a DPO
gate, or historical reward-variance thresholds before implementation.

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
not every family supports every parameter or chain. Use fresh training seeds
and a deterministic coverage manifest rather than building an LLM prompt
generator first. Rotate the training-wording selection across updates: the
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
