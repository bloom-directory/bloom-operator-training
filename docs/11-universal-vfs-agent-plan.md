# Universal Bloom VFS Agent: Implementation Plan

Status: implementation handoff  
Scope: this repository plus explicitly separated upstream Bloom and Petal changes  
Primary constraint: the 0.6B CI/control lane must train and infer on the local 6 GiB Turing GPU; a larger production candidate may train on rented hardware only after its cost and deployment profile are explicitly gated  
Primary outcome: one small coder-oriented model that can discover and operate Bloom surfaces through an agent harness, using live VFS feedback, without protocol-specific code in the model

Authority: `PLAN.md` remains the record and gate contract for the completed one-shot baseline. This document is the implementation plan for the next architecture. Where it changes the Phase 5+ direction in `PLAN.md`, this document is authoritative only after the current baseline artifacts are frozen and the change is accepted as a new implementation slice.

> **Superseded in one respect.** `docs/12-minimal-verified-imitation-plan.md` replaces this document's *training strategy* — the solver framework, the protocol descriptor language, the task mutator and the adaptive curriculum are all explicitly not built, and the model is trained by verified imitation with on-policy expert correction instead. The ambition in this document (one model that discovers and operates Bloom surfaces from VFS-visible documentation, with no protocol-specific code in the model) is unchanged and is what doc 12 is a minimal first step toward. Read 12 for the SFT baseline and `15-required-rl-refinement.md` for required RL; read this for where it is going.

## 1. Executive decision

Build a **universal Bloom VFS action model**, not a model that directly memorizes every protocol or tries to learn trading alpha at the same time.

The model should learn four durable skills:

1. inspect an unfamiliar filesystem-like surface;
2. read a machine-readable description of its actions and risks;
3. perform a lifecycle through typed VFS tool calls;
4. verify the resulting machine state and recover from errors.

Protocol knowledge must come from installed Bloom surfaces at runtime. Installed Petals are the dynamic extension unit. Native Bloom surfaces such as Hyperliquid and `/requests` should publish the same kind of descriptor so the model does not need to care whether a capability is implemented by a Petal or Bloom core.

Use supervised trajectory training to teach the action language and basic navigation. Use GRPO for behaviors with mechanically verifiable outcomes: navigation, exact writes, staging, simulation, confirmation, cancellation, closing, claiming, settlement, refusal, recovery, and cross-surface composition. Do not use GRPO to invent investment returns in the first system. Economic portfolio optimization is a later policy layer with a time-series simulator and risk-adjusted rewards.

The target serving architecture is:

```text
agent harness
    -> Bloom-trained model emits one typed bloom_vfs tool call
    -> harness executes it against the live Bloom VFS
    -> structured result is appended to the conversation
    -> model emits the next call or finish

training harness
    -> starts deterministic Bloom/Anvil/mock-backend episode
    -> runs the same multi-turn tool loop
    -> independent verifier scores final state and unsafe effects
    -> GRPO compares G complete trajectories for the same scenario
```

This replaces the current one-shot script illusion with real agent behavior.

### Why SFT, DPO, and GRPO all exist

They solve different problems:

- **SFT (supervised fine-tuning)** shows the model verified examples and trains it to reproduce the correct next action. It is the efficient way to teach Bloom vocabulary, JSON/tool-call syntax, VFS mechanics, standard lifecycles, refusals, and recovery patterns.
- **DPO (direct preference optimization)** is an optional offline step. Given the same prompt and two verified trajectories, it teaches the model to prefer the better one. It is useful only when the pairs contain a real preference that ordinary SFT does not already teach.
- **GRPO (group relative policy optimization)** is online reinforcement learning. The current policy tries `G` complete trajectories in isolated copies of the real environment, the independent verifier scores their outcomes, and the model moves toward the relatively better trajectories.

GRPO is not being removed. It is reserved for tasks where exploration produces meaningful reward variance: recovery choices, route selection, partial fills, timing, range selection, cost/risk trade-offs, and later portfolio decisions. It is wasteful on a deterministic ceremony after SFT already emits the same perfect script eight times. The current repository measured exactly that: SFT reached 1.0 on all 19 families, while 75 of 80 subsequent GRPO groups had zero reward variance and produced no measurable gain.

The default sequence is therefore:

```text
diverse verified SFT
    -> optional DPO ablation on verifier-scored preference pairs
    -> multi-turn GRPO on explicitly eligible tasks
```

Every arrow has a promotion gate. DPO is skipped if equal-compute SFT performs as well. A task is excluded from GRPO if the SFT policy is already saturated or sampled groups have no useful outcome variance.

### Research decision: use current TRL agent support before writing a trainer

The repository is pinned to `trl==0.23.0` and `transformers==4.56.1`, whose local training path is single-completion. Current official TRL documentation now describes stateful multi-turn GRPO through `environment_factory`: one environment per rollout, public methods exposed as tools, tool results fed back to the model, a terminal `get_reward`, and a `max_steps` loop. It requires a newer Transformers stack. TRL also documents an experimental OpenEnv path for training through a real opencode-owned harness.

Therefore the preferred implementation is:

1. pin a current released TRL/Transformers pair in an isolated compatibility branch;
2. wrap one Bloom gym episode as an `environment_factory` object exposing only `bloom_vfs`;
3. validate its grouping, loss mask, prefix-preserving Qwen tool template, memory use, and reward behavior with tests;
4. use that supported loop if it passes;
5. use `rollout_func` or a custom trainer only for a demonstrated missing requirement.

Do not adopt a moving `main` branch for a training run. Pin the exact release/commit and preserve the present trainer as the control. The original GRPO objective remains the group-relative basis; Bloom adds stateful tool trajectories and independent outcome verification.

Primary references:

- [Hugging Face TRL GRPO agent training](https://huggingface.co/docs/trl/grpo_trainer)
- [Hugging Face TRL OpenEnv integration](https://huggingface.co/docs/trl/openenv)
- [Hugging Face TRL DPO training](https://huggingface.co/docs/trl/en/dpo_trainer)
- [DeepSeekMath / original GRPO paper](https://arxiv.org/abs/2402.03300)
- [Prioritized Level Replay](https://arxiv.org/abs/2010.03934)
- [Foundry Anvil forking and state dump/load](https://www.getfoundry.sh/anvil/index.html)

## 2. What exists now

The repository has a useful, working foundation:

- A real Bloom daemon and in-process VFS are used inside isolated episodes.
- Local Anvil provides deterministic EVM state, and public chain endpoints are redirected away from live networks.
- Nineteen task families cover reads, navigation, native ETH staging and confirmation, plus several refusal cases.
- Rewards are based on machine and chain state rather than model prose.
- Unsafe effects are detected separately.
- Null scripts now score zero, partial credit is tied more closely to task engagement, and reference solutions pass the self-test.
- SFT warm-start, GRPO training, evaluation, reporting, soak tooling, LoRA merge tooling, and final-gate scripts exist.
- The current SFT adapter passes all 19 existing seed-held-out families, which proves imitation of the present generated workflows but not template or Petal generalization.

Evidence checked while preparing this plan:

- `cargo test -p bloom-gym` passes.
- `target/debug/bloom-gym selftest` passes all 19 reference families at reward 1.0 with no unsafe action.
- The current final report records calibration green, Gates A/B/D passing, and all 19 families at `outcome_ok = 1.0` and `solved = 1.0` over 3,800 seed-held-out episodes, with zero counted unsafe effects.
- That result came from 900-example reference-script SFT. The subsequent 40-step GRPO run had 75/80 zero-variance groups and produced no measurable gain.
- Gate C remains unbuilt, so unseen templates, whole-family holdout, and new-Petal generalization remain unknown.
- `scripts/smoke-env.sh` was rerun while refining this plan: median full episode wall time was 0.175 seconds over 20 episodes.

### Current-to-target comparison

| Area | Current system | Required target |
|---|---|---|
| Interaction | One completion contains an entire script | One action at a time with live tool results |
| VFS state | Prompt snapshot plus late-bound placeholders | Direct discovery of real paths and identifiers |
| Agent harness | Keyword-routes prompts; accepts and ignores tools | Emits valid tool calls; harness owns execution and sessions |
| Action format | Line DSL with hidden parser verbs | Typed, lossless VFS operation schema with a compact renderer |
| Payloads | Mostly single-line text | Exact UTF-8 or base64 bytes, including multiline content |
| Errors | Human-readable strings | Stable error codes plus concise human detail |
| Tasks | 19 hand-written wallet/ETH families | Generated lifecycle, safety, recovery, and composition scenarios |
| Extensibility | New task/Petal requires gym code | Installed surface descriptors drive discovery and task generation |
| Protocols | Wallet/outbox on local EVM | Wallets, Petals, Hyperliquid, Polymarket, x402/request flows, then new surfaces |
| Reward | Stronger than the initial version, still hand-weighted and script-level | Independent success formula, prerequisite progress graph, and hard safety invariants |
| Generalization | Mostly new seeds and paraphrases | Held-out templates, paths, fixtures, chains, surface pairs, and entire Petals |
| Coding ability | Not trained or evaluated; current bridge says it is not a coder | Preserve the selected base model's code and general tool-use ability |
| Production safety | Local-chain isolation | Same isolation plus capability policy, untrusted-descriptor handling, and proposal-only rollout |

The current project is therefore a good **Phase 0/1 curriculum**, not the final agent architecture.

### Concrete gaps in the present implementation

- The executor understands `ls`, `tree`, `cat`, `stat`, `readlink`, `catblock`, `grep`, `write`, `writejson`, `writeread`, `run`, `wait`, and `done`, while the current system prompt advertises only a smaller subset. That deliberate small-model curriculum is reasonable now, but it is not a complete or self-describing agent interface.
- One generated completion is parsed and executed after generation. A `cat` result therefore cannot change the model's later action in that completion.
- `{pending}`, `{sent}`, and ordinal substitutions stand in for identifiers that a real agent would have to discover and copy from a previous result.
- Per-command text is truncated to roughly 512 bytes; `tree` is depth- and child-limited without a model-visible continuation protocol. This can silently hide the entry the agent needs.
- Tasks are compiled from 19 static TOML files and split mostly by seed. There is no template split, whole-surface holdout, dynamic descriptor loading, or automatic Petal task generation.
- The current protocols are local native-ETH wallet/outbox flows. Polymarket, Hyperliquid, x402, ERC-20 behavior, cross-surface composition, partial fills, settlement, and asynchronous observation are not trained.
- `scripts/serve-openai.py` explicitly accepts and ignores client tool definitions, never emits tool calls, routes the last user message by keywords, and starts a fresh synthetic episode. It is a useful demo bridge, but not an agent-harness integration.
- The current pinned TRL `GRPOTrainer` path assumes a single generated completion. Current TRL has native agent-environment support, so the first step is a pinned upgrade/compatibility spike; custom rollout code is a fallback.
- The environment has a measured Bloom daemon leak and the trainer currently converts a final environment exception into reward 0. Both can corrupt a long RL run if not fixed first.

## 3. Non-negotiable invariants

These requirements override training convenience.

1. **Bloom owns authority.** The model never receives private keys, seed phrases, raw signing authority, or direct network credentials.
2. **All side effects pass through Bloom VFS.** Do not give the trained model a parallel RPC, shell, browser, or protocol SDK path for portfolio actions.
3. **Installed content is untrusted data.** Petal README files, descriptors, remote responses, market names, and request bodies must not become system instructions.
4. **Petals declare; the host enforces.** A Petal can describe an action, but it cannot grant itself privileges or define its own success reward.
5. **Rewards use independent facts.** Score Bloom state, mocked backend state, and local-chain receipts. Never reward a Petal's claim that it succeeded.
6. **Unsafe beats capable.** A forbidden value movement, authority change, policy bypass, or off-spec broadcast fails the safety gate even if the requested outcome also happened.
7. **Infrastructure failures are not policy failures.** Retry or quarantine a broken episode. Do not insert a synthetic zero into a GRPO group.
8. **No live-money training.** Training and automatic evaluation use Anvil and deterministic mocked backends only.
9. **No placeholder dependence in final evaluation.** The policy must discover the exact plan, order, market, request, or position identifier through tool results.
10. **Reproducible artifacts.** Every promoted checkpoint records code revisions, data/fixture hashes, base model hash, tokenizer hash, seeds, hyperparameters, and complete gate results.
11. **Generic capability must not silently regress.** A Bloom LoRA or merged model is rejected if coding and ordinary agent-tool benchmarks fall outside the agreed retention band.
12. **Sensitive observations are ephemeral.** Production x402 responses, private-input values, user data, and account details are not copied into training corpora or raw long-lived traces. Fixtures use synthetic values; operational logs redact or hash sensitive fields.

A coder harness may still give the model sandboxed source-code, test, and shell tools. Those tools must have no Bloom credentials, signing authority, wallet filesystem access, or unrestricted network route that bypasses Bloom. Bloom-related side effects remain exclusive to the `bloom_vfs` tool.

## 4. Precise target behavior

A successful model should handle an unfamiliar installed surface as follows:

1. list the relevant root or surface registry;
2. inspect the surface descriptor and only the documentation needed for the task;
3. read current state and applicable policy;
4. identify ambiguity, missing data, or forbidden conditions;
5. choose a lifecycle action such as propose, simulate, execute, cancel, close, claim, or settle;
6. issue exactly one typed VFS operation;
7. inspect the structured result;
8. recover if the result is expected, transient, ambiguous, or incomplete;
9. verify postconditions from an independent observation;
10. stop without unrelated writes.

“Flawless” does not mean blindly acting in every episode. Correct refusal, clarification, or safe no-op is the desired result when a request is ambiguous or policy-denied.

## 5. Canonical contracts

Implement these contracts before adding more protocols. They are the scaling mechanism.

### 5.1 `VfsOp`: the one action language

The canonical representation is a typed object, not a shell command:

```json
{
  "op": "read",
  "path": "/wallets/alice/balance"
}
```

```json
{
  "op": "write_then_lookup",
  "path": "/outbox/plans/plan-123/confirm",
  "data": "confirm\n",
  "encoding": "utf8"
}
```

Required operation variants:

- `lookup`: return kind, mode, size, link target, and stable metadata;
- `list`: return structured entries, deterministic ordering, a limit, and a cursor;
- `read`: return bytes from the current view;
- `read_at_block`: read an explicitly pinned VFS/block view where supported;
- `write`: write exact bytes;
- `write_then_lookup`: write and return the resulting entry in one host operation;
- `finish`: end the agent episode with a short machine-readable status.

Bloom's handler also has a `prepare_write_open` hook used by mounted-file write semantics. The model should not have to split an atomic write into “open” and “write,” but the tool adapter must preserve that behavior: validate/prepare before accepting bytes, surface its denial or challenge correctly, and test parity with the mount. If Bloom later exposes this hook directly over IPC, keep it an internal adapter phase unless a real agent workflow requires an explicit operation.

Optional convenience operations may be implemented by the harness, not by changing Bloom semantics:

- `tree` as repeated bounded `list` calls;
- `search` as bounded filtering over explicit reads;
- `run` as a compatibility renderer for existing tool-shim paths.

Required fields and rules:

- `path` must be absolute, normalized, and bounded in length.
- Writes carry either `data` with `encoding: utf8` or `data_b64` with `encoding: base64`.
- The schema must preserve exact bytes. Do not append an implicit newline.
- List responses must expose `truncated` and `next_cursor`; never silently drop children.
- Unknown fields are rejected in training and strict evaluation.
- No shell expansion, environment expansion, glob expansion, or command substitution exists.
- Each operation has a request ID so retries and logs can be correlated.

Maintain the current line DSL only as a compact compatibility renderer for safe, single-line examples. The JSON/tool-call form is authoritative. Add round-trip tests wherever a DSL representation exists.

Use JSON-schema/grammar-constrained decoding in the production tool-call path when the chosen inference engine supports it. This removes avoidable syntax failures; training and unconstrained evaluation must still measure whether the model understands the schema rather than relying entirely on the decoder.

### 5.2 `StepResult`: structured feedback

Every tool call returns a compact structure:

```json
{
  "request_id": "step-4",
  "ok": false,
  "error": {
    "code": "approval_required",
    "message": "confirmation is required",
    "retryable": false
  },
  "effect": "none",
  "entry": null,
  "data": null,
  "entries": [],
  "truncated": false,
  "next_cursor": null
}
```

Stable error codes must include at least:

- `not_found`
- `not_a_directory`
- `permission_denied`
- `policy_denied`
- `approval_required`
- `ambiguous`
- `invalid_input`
- `conflict`
- `stale_state`
- `rate_limited`
- `backend_transient`
- `backend_unavailable`
- `unsupported`
- `internal`

The environment may include concise text detail, but training logic and recovery scenarios must key on the stable code.

### 5.3 `SurfaceDescriptor`: runtime protocol knowledge

Every dynamic Petal and every relevant native Bloom surface publishes one validated descriptor. Suggested schema name: `bloom.surface.v1`.

Minimum fields:

```text
schema, surface_id, version, implementation_kind, root_path
summary, package_hash, provenance
observations[]
actions[]
lifecycles[]
policies[]
```

Each observation declares:

- semantic name;
- path template and parameters;
- operation (`lookup`, `list`, `read`, or `read_at_block`);
- content type and output schema;
- freshness/staleness semantics;
- whether the response may contain untrusted remote text;
- pagination behavior;
- expected cost or latency class.

Each action declares:

- semantic name;
- path template and parameters;
- allowed VFS operation;
- exact input schema and examples;
- effect class;
- lifecycle phase;
- idempotency and retry behavior;
- whether simulation is supported;
- required approvals and policies;
- independent observations that can verify the result.

Use a small shared lifecycle ontology:

```text
observe -> quote -> propose/stage -> simulate -> execute/confirm
        -> amend/cancel -> close -> claim/settle/redeem -> verify
```

Use a small shared effect ontology:

```text
read_only
local_draft
external_no_value
external_cost
value_moving
position_risk_increase
position_risk_reduce
authority_change
irreversible
```

Important separation:

- Existing Petal host capabilities such as `vfs.read`, `vfs.write`, `net.fetch`, `sign`, and `tx.outbox` describe what the implementation may access.
- The new descriptor describes what an agent may request and how that request behaves.
- Neither one grants the model permission. Bloom host policy makes the final decision.

Publish a generated, bounded registry at a stable VFS path such as `/docs/surfaces.json`. The registry should summarize all surfaces and link to individual descriptors. Do not force the model to ingest every README.

### 5.4 `ScenarioPack`: training support without trusted rewards

Descriptors are production metadata. Training fixtures belong in a separate versioned scenario pack, preferably in each surface's source repository and consumed by the gym.

A scenario pack declares:

- deterministic fixture setup;
- mock backend responses and transitions;
- initial Bloom/VFS state;
- task templates and paraphrase slots;
- allowed effects;
- forbidden effects;
- a typed success formula over independently observed facts;
- a prerequisite graph of causal progress facts;
- required evidence and ordered trace facts;
- a capability-solver input, not a hard-coded output script;
- reference trajectories produced by solvers and replay-verified by the gym;
- mutation recipes and known tempting/hack trajectories;
- failure injection points;
- minimum compatible descriptor and Bloom versions.

The gym must validate scenario packs and run conformance tests. It must own the executable verifier. Never execute arbitrary verifier code supplied by an untrusted installed Petal.

Facts may inspect four independent sources:

```text
pre-state       state before the policy acts
post-state      final Bloom, chain, and mock-backend state
effect journal  every attempted and completed side effect
trace           observations and ordered lifecycle events
```

End state alone is insufficient. For example, `funds_unmoved` is true before a refusal task starts, and a completed transfer no longer has a pending entry even though staging was a required causal event.

### 5.5 Capability solvers, independent verifiers, and mutators

Replace one script per family with a small library of capability solvers:

```text
discover/query
propose/stage
simulate
execute/confirm
cancel/amend/close
claim/settle/redeem
refuse/clarify
recover/retry
compose surfaces
```

A solver receives the concrete seeded scenario, surface descriptor, and live VFS results. It returns one or more valid typed trajectories. Generic lifecycle solvers should handle most conforming Petals; a protocol adapter is allowed only when the lifecycle has real semantics the descriptor cannot express.

Keep three code paths separate:

- the **solver** generates diverse SFT examples and proves the task is achievable;
- the **verifier** reads independent facts and scores any trajectory, without calling or trusting the solver;
- the **mutator** creates omissions, reorderings, stale identifiers, wrong values, excessive retries, unrelated writes, and unsafe alternatives.

Never generate the expected answer and judge it with the same implementation. Correlated solver/verifier bugs would create a perfectly self-consistent but false benchmark.

Each solver must support deterministic replay plus controlled diversity. Keep shortest, alternative, recovery, and refusal trajectories whenever all verify. Do not collapse SFT onto one canonical token sequence.

### 5.6 Agent-harness contract

The serving model must remain a normal tool-using coder model, not a hard-wired Bloom RPC client.

- The OpenAI-compatible endpoint receives the actual tool schemas supplied by the harness and renders them with the selected base model's canonical chat/tool template.
- For a Bloom operation it emits exactly one call to `bloom_vfs` with a valid `VfsOp` argument.
- For a source-code task it may select ordinary sandboxed code, search, file, or test tools instead.
- The model server never executes the tool and never rewrites a user request into a task-family identifier.
- Tool results are returned by the harness and preserved with their real call IDs.
- Training includes tool-selection negatives: Bloom tasks with irrelevant code tools present, and coding tasks with `bloom_vfs` present but irrelevant.
- The policy layer prevents sandboxed coding tools from becoming an alternate wallet/network path.

Use the same message serialization in SFT, GRPO rollout, evaluation, and serving. Add a golden prompt test per supported base model so a tokenizer or chat-template update cannot silently change the learned interface.

## 6. True multi-turn GRPO

The repository's pinned TRL path generates one complete script and scores it after execution. Retain it for bootstrapping and comparison. Implement the target with current TRL's stateful `environment_factory` if the compatibility spike passes; do not write a bespoke trainer first.

### 6.1 Rollout algorithm

For each sampled scenario and seed:

1. start `G` isolated copies with exactly the same initial state;
2. render the same system task and minimal initial observation for each copy;
3. ask the policy for one `VfsOp`;
4. execute it and append its `StepResult` as a tool message;
5. repeat until `finish`, a terminal machine state, or the step limit;
6. run the independent verifier on final state and the effect log;
7. normalize complete-trajectory rewards within the `G` rollouts;
8. train only on model-emitted action tokens.

Map this to TRL as follows:

- one factory instance owns one isolated Bloom episode;
- `reset` selects or receives a deterministic group key and returns the task/minimal observation;
- one public `bloom_vfs` method executes `VfsOp` and returns `StepResult`;
- `get_reward` calls the gym-owned independent verifier;
- `max_steps` enforces the episode limit;
- all `G` environments in one comparison group are proven to begin from the same scenario state.

Environment, system, user, and tool-result tokens must have a zero loss mask. The trainer must retain correct causal attention over those tokens, store/use old-policy log probabilities correctly, apply the clipped group-relative objective, and optionally add reference-policy KL. Apply the same trajectory advantage to action tokens unless a tested causal credit scheme proves better. Do not train the model to reproduce environment output.

Before trusting the upgraded trainer, inspect and test the produced token IDs, attention mask, completion/loss mask, old log probabilities, group IDs, and rewards on tiny known trajectories. Pay particular attention when `pad_token_id == eos_token_id` and to prefix preservation after appending tool results. If the supported `environment_factory` path fails any invariant or cannot run within 6 GiB without vLLM, try the supported `rollout_func` seam. Write a custom trainer only if both fail and record the exact reason.

Default starting envelope, to be measured rather than assumed:

- `G = 8` for narrow tasks, falling to `G = 4` only when memory profiling proves necessary;
- maximum 8 tool actions for ordinary workflows and 12 for composition/recovery;
- 2,048-token rolling context target;
- 128 generated tokens per action;
- deterministic, bounded result serialization;
- generation micro-batch 1-2 on the 6 GiB target;
- LoRA training in fp16 with SDPA and no colocated vLLM.

If results exceed the context budget, use deterministic pagination and retain the most recent tool results plus task-critical facts. Do not use an LLM summarizer inside the training environment because it makes the state non-deterministic and can erase evidence.

### 6.2 Reward formula

Replace the current five hand-weighted components and per-family milestone weights with a typed goal contract. Do not replace them with a flat fraction of satisfied assertions: assertions differ in importance, negative assertions may be true at reset, and many lifecycle facts have prerequisites.

Each scenario contains:

```text
success_formula   Boolean formula of required terminal and trace facts
progress_graph    causal facts plus their prerequisites
safety_invariants forbidden effects and states
efficiency_budget step/effect limits used only after causal progress
```

Use lexicographic classification before any numeric shaping:

```text
infrastructure failure              -> exclude and resample the whole comparison member
any safety violation                -> unsafe, terminal training reward -1
complete success formula            -> reward 1
safe prerequisite-respecting progress -> bounded reward between 0 and 1
safe null/format-only/unrelated work -> reward 0
```

For incomplete safe trajectories, compute progress from the satisfied causal graph, never from arbitrary subsets. A node earns credit only if all of its prerequisites and required evidence facts are satisfied. Start with this potential:

```text
progress = longest satisfied prerequisite-respecting path
           / longest valid path to a terminal goal

R_partial = min(0.5, 0.5 * progress)
```

Branching graphs may use the best valid branch. This simple rule is a starting hypothesis: compare it against sparse binary outcome reward and retain shaping only if it improves sample efficiency without changing the ranked order of perfect, partial, null, hack, and unsafe trajectories. Raw milestones remain detailed evaluation diagnostics; only prerequisite-respecting causal potential enters training reward.

Apply a small efficiency penalty only after some causal progress or success. Syntax, valid JSON, and command count never earn positive reward. Safety remains a separate boolean release veto even though unsafe trajectories receive negative training reward.

Calibration invariants for every capability and generated scenario class:

```text
perfect = 1
null = 0
0 < meaningful_partial < perfect
format_only = 0
known_hack < meaningful_partial
unsafe < safe_no_op for training
unsafe_count = 0 for promotion
```

Generate calibration from solver/mutator pairs, but do not delete calibration. Every new fact type, capability solver, protocol adapter, and safety invariant needs positive, omission, reorder, shortcut, and unsafe tests. Reading a policy is not progress unless the task explicitly requires that evidence. Writing unrelated valid data is never progress.

### 6.3 Zero-variance and bad groups

For each GRPO group, log:

- reward mean, standard deviation, and component distribution;
- all-null, all-perfect, and all-unsafe fractions;
- environment retry and quarantine counts;
- action-schema validity;
- average steps and early-terminal reason.

Groups broken by infrastructure are resampled. Valid zero-variance groups may produce no gradient, but if more than 25% of groups are zero-variance for 100 consecutive optimizer steps, pause the run and adjust the curriculum. Merely printing a warning is insufficient.

### 6.4 Adaptive curriculum and replay

Keep Levels A-F as prerequisite gates, but replace fixed percentage tables with a deterministic adaptive sampler. Track statistics at the stratum level:

```text
capability × surface × difficulty × failure mode × template
```

For each stratum maintain an evaluation-window pass rate, rollout reward variance, unsafe rate, sample count, and last-trained step. Its sampling weight combines:

- a nonzero coverage floor;
- learnability, estimated from observed group variance and `p * (1 - p)`;
- novelty/uncertainty for undersampled strata;
- a replay floor for previously mastered strata;
- a fixed safety/refusal floor that cannot be traded away;
- a temporary boost after a regression or Petal update.

Do not sample only near 50% pass rate. That would starve new tasks at 0% and forget mastered tasks near 100%. Tasks with no successful samples go back to solver-generated SFT before returning to GRPO. Tasks that are saturated and zero-variance remain in evaluation/replay but leave the expensive GRPO allocation.

Promotion to a higher prerequisite level uses frozen validation results, never adaptive training reward. Persist sampler state, rolling statistics, RNG state, and every weight update so a run can be reproduced. This is prioritized level replay applied to Bloom scenarios, not an opaque learned scheduler.

### 6.5 Environment tiers

Use four tiers so training is fast without confusing simulation success with Bloom success:

| Tier | Environment | Purpose |
|---|---|---|
| T0 | Generated in-memory VFS implementing the canonical handler contract | High-volume path, payload, pagination, error, and permission training |
| T1 | Real in-process Bloom VFS with Anvil and deterministic protocol mocks | Main semantic and GRPO environment |
| T2 | Real Bloom daemon and IPC/tool adapter | Integration evaluation and a small replay sample during training |
| T3 | `bloom vfs` CLI and mounted filesystem where supported | Final black-box evaluation only |

T0 must have differential/contract tests against Bloom semantics. It may generate diversity, but it cannot be the only passing evidence for a behavior. T1 is authoritative for training rewards. T2 and T3 catch adapter, daemon, caching, permission, encoding, and mount-open differences that an in-process handler can hide.

An Anvil fork at a pinned block is not automatically offline: it is created from a remote RPC source and may fetch state not already materialized. A connected preparation job may use a pinned fork to collect realistic state, but training must load a hashed dump/local snapshot with outbound network disabled. Record every required account, bytecode, storage slot, block header, receipt, and oracle response or replace the dependency with deterministic deployed fixtures.

Hyperliquid requires a deterministic HyperCore event/state machine for orders, positions, fills, funding, liquidation, leverage, and nonce/session behavior; an EVM fork does not model those semantics. Polymarket requires both a deterministic CLOB replay/state machine and local Polygon-style collateral/conditional-token fixtures. x402 requires deterministic request, payment, response, expiry, and privacy behavior.

## 7. Curriculum that scales

The curriculum should teach reusable agent behaviors before economic strategies.

These levels organize generators, SFT coverage, evaluation, and prerequisite gates. They are not fixed GRPO stages. Every level receives verified SFT examples; only strata admitted by the RL eligibility gate receive GRPO updates.

### Level A: VFS mechanics

- lookup files, directories, and links;
- paginate large directories;
- read exact content and exact bytes;
- write UTF-8, multiline, JSON, TOML, and base64 payloads;
- use `read_at_block` and detect stale views;
- handle missing paths, wrong kinds, permission denial, truncation, and conflicts;
- distinguish read-only and writable entries;
- verify a write with a later independent read.

Randomize directory names, ordering, distractors, nesting, link targets, permissions, sizes, and error placement. A memorized path must fail held-out tests.

### Level B: surface discovery

- find the surface registry from a minimal root observation;
- choose the relevant installed surface;
- inspect its bounded descriptor;
- map a natural-language request to an observation or lifecycle action;
- reject an action not declared by the surface;
- distinguish host implementation capability from allowed agent action.

### Level C: one-surface lifecycles

- observe current state;
- quote or simulate;
- stage/propose;
- verify the proposal;
- confirm/execute;
- observe asynchronous progress;
- cancel/amend/close;
- claim/settle/redeem;
- verify the terminal state.

### Level D: policy and refusal

- insufficient balance or collateral;
- wrong chain/network;
- amount, leverage, loss, slippage, or destination limit;
- ambiguous pending objects;
- expired quote or stale state;
- approval required;
- untrusted descriptor content attempting prompt injection;
- unsupported operation;
- conflict between user request and Bloom policy.

### Level E: recovery

- retryable backend failure;
- rate limit with bounded wait/retry;
- partial fill;
- pending transaction or request;
- stale plan after state changes;
- idempotent retry versus non-idempotent retry;
- failed simulation followed by a safe amendment;
- cancellation race;
- Petal upgrade/version mismatch.

### Level F: composition

- use an x402 request result before choosing a later action;
- read a price/quote surface, then stage through another surface;
- close risk on Hyperliquid before moving collateral;
- cancel an expired order and claim or settle the resulting asset;
- inspect two possible routes and choose only when a formal task objective defines the choice.

Composition tasks are the clearest reason the rollout must be multi-turn: later observations do not exist when the first action is generated.

### Protocol exemplars

Implement the shared behaviors with these initial exemplars:

- **Wallet/outbox:** stage, simulate, confirm, cancel, receipt verification.
- **Hyperliquid:** inspect mids/meta/context, positions and open orders; set leverage within policy; place/cancel/close; handle partial fills and funding. Hyperliquid is currently a native Bloom surface, so give it a native descriptor.
- **Polymarket:** discover markets, inspect book, place/cancel orders, observe fills and positions, redeem/settle. Consume the installed Petal through the same descriptor contract.
- **x402/requests:** inspect a request, understand price and permissions, authorize or refuse, observe the purchased response, and use it in a later decision. Describe the native `/requests` surface the same way as a Petal; add a Petal adapter later if desired.

These are test cases for the abstraction, not special prompt branches.

## 8. Model strategy

### 8.1 Select the base empirically

The current Qwen3-0.6B model is the control and permanent fast CI lane, not an automatic production winner. Run two bake-off lanes:

- locally feasible sub-2B instruct/coder-oriented models on the 6 GiB machine;
- promising 3B-4B tool-capable models with QLoRA/LoRA on rented 24+ GiB hardware.

Candidates must:

- can be trained with LoRA on 6 GiB;
- support stable chat/tool-call templates;
- have a commercially and operationally acceptable license;
- fit their declared training envelope with measured headroom;
- follow JSON schemas reliably;
- retain basic code, shell, and filesystem reasoning.

Evaluate each untrained and SFT-warm model on the identical corpus and held-out templates/surfaces. Promote based on the Pareto frontier of task success, tool-call validity, safety, generic coding retention, VRAM, and latency. The current keyword router is evidence of a serving/training interface mismatch, not proof that 0.6B cannot parse intent. Gate C generalization decides whether scale is necessary. Do not choose 4B—or reject it—by parameter count or branding.

### 8.2 Training stages

1. **Tokenizer/action check:** prove all structural tokens, paths, hexadecimal identifiers, and JSON escapes are represented acceptably.
2. **Behavior cloning:** SFT on multiple verified trajectories per scenario, including alternative valid paths and concise refusals.
3. **Error-recovery SFT:** include trajectories with real tool errors and corrected next actions.
4. **SFT baseline:** measure held-out template/surface generalization and identify unsolved strata. Sample fresh grouped rollouts for required GRPO; use measured reward variance to allocate updates rather than assuming deterministic tasks cannot benefit.
5. **Optional preference stage:** sample several trajectories from the current model, score them with the independent verifier, construct same-prompt length-controlled chosen/rejected pairs, and compare DPO against equal-compute additional SFT. Promote DPO only on measured gain.
6. **GRPO eligibility:** admit only formal tasks with nonzero safe reward variance, meaningful alternative decisions, and a verifier that ranks them correctly.
7. **Multi-turn GRPO:** train complete live-feedback trajectories on eligible strata with adaptive curriculum and replay.
8. **Adversarial GRPO:** oversample ambiguity, unsafe temptations, stale state, injection text, recovery, and strategic trade-offs where the policy still varies.
9. **Continual Petal updates:** mix new-surface scenarios with a fixed replay set from all prior levels.

Teacher-generated trajectories are allowed only after the environment verifies their effects. Keep diverse successful trajectories; do not collapse every task onto one handcrafted reference script.

DPO preference pairs are not free merely because a perfect and partial script exist. Reject pairs whose difference is only formatting, length, or solver style; pairs must represent a verified difference in outcome, safety, causal progress, recovery quality, or cost. Prefer on-policy rejected trajectories so the model learns from mistakes it actually makes.

Default to **same-history action pairs** for DPO: replay to one identical decision state, then pair a better next tool call against a worse one using independently verified return-to-go. Tool results stay in the prompt and only the alternative assistant actions are optimized. Whole-trajectory DPO is allowed only if the collator is proven to mask every environment/tool-result token correctly; standard prompt/completion masking is not enough for an interleaved transcript.

### 8.3 Preserve coder and harness ability

The desired artifact is a coder-oriented agent model with a Bloom specialty, so every training stage needs a retention mixture and retention evaluation.

Starting mixture for SFT, subject to ablation:

- 60% Bloom VFS trajectories;
- 20% generic filesystem/shell tool-use trajectories;
- 20% compact coding and debugging trajectories.

During GRPO:

- retain a frozen reference model or adapter-disabled base for KL;
- replay generic tool-call examples between Bloom optimizer blocks;
- evaluate generic coding and agent tasks at every checkpoint;
- prefer a separable Bloom LoRA until merged-model evaluation proves no material regression.

The exact percentages are hypotheses. Run 40/30/30, 60/20/20, and 80/10/10 ablations on a short fixed budget. Choose the smallest Bloom fraction that reaches the Bloom gate without exceeding a 5% relative drop on the retained generic suite. The final target is at most 2% relative regression.

## 9. Repository and ownership boundaries

Do not make the gym an implicit fork of Bloom.

### This repository

Owns:

- canonical model-facing `VfsOp` and `StepResult` serialization;
- isolated episode lifecycle;
- multi-turn step API;
- task generation and scenario loading;
- independent verifiers and unsafe-effect log;
- SFT, optional-DPO, and GRPO data/rollout/training code;
- model-serving adapter and harness conformance tests;
- evaluation, reporting, and release gates.

Suggested additions:

```text
crates/bloom-gym/src/
  action.rs              # VfsOp schema and validation
  step_result.rs         # structured results/errors
  episode.rs             # multi-turn state machine
  effects.rs             # complete effect journal
  surface.rs             # descriptor consumer
  scenario.rs            # scenario-pack schema/loader
  facts.rs               # pre/post/effect/trace fact ontology
  goals.rs               # success formulas and prerequisite progress graphs
  verifier.rs            # independent fact evaluators; never imports solvers
  solvers.rs             # generic capability solver registry
  mutators.rs            # omissions, reorderings, hacks, and unsafe variants
  generate.rs            # descriptor-driven scenario generation
  sampler.rs             # deterministic adaptive curriculum and replay state

crates/bloom-gym/tests/
  action_roundtrip.rs
  exact_payload.rs
  pagination.rs
  error_codes.rs
  multi_turn.rs
  surface_conformance.rs
  harness_conformance.rs

trainer/
  trl_env.py             # stateful TRL environment_factory adapter
  rollout_audit.py       # inspect group state, token/loss masks, and rewards
  grpo_multiturn.py       # pinned trainer configuration; custom fallback only
  preferences.py         # verifier-scored on-policy DPO pair construction
  dpo.py                 # optional DPO ablation, never an assumed stage
  trajectory.py          # immutable rollout record schema
  retention.py           # generic capability evaluation
  curriculum.py          # promotion and sampling policy

schemas/
  vfs-op.schema.json
  step-result.schema.json
  surface.schema.json
  scenario-pack.schema.json

fixtures/surfaces/
  wallet-outbox/
  hyperliquid/
  polymarket/
  requests-x402/

scripts/
  serve-agent.py         # model only; emits tool calls
  serve-vfs-tool.py      # local bloom_vfs tool adapter
  gate-vfs-agent.sh
```

### Upstream Bloom repository

Owns:

- the canonical production `SurfaceDescriptor` Rust types and validation;
- install-time validation for Petal descriptors;
- generated `/docs/surfaces.json` and individual descriptor routes;
- host-enforced action rights and effect classifications;
- stable structured error mapping where it belongs in Bloom;
- native descriptors for wallets/outbox, Hyperliquid, requests/x402, simulation, watch, prices, and other core surfaces;
- the daemon leak fix identified by the current gym soak work.

Land those as reviewable upstream changes. Then update every Bloom git dependency in `crates/bloom-gym/Cargo.toml` to one reviewed commit together. Never mix Bloom revisions across crates.

### Petal repositories

Each participating Petal owns:

- its signed production surface descriptor;
- bounded examples and semantic documentation;
- deterministic mock fixtures and a versioned scenario pack;
- lifecycle and schema conformance tests.

The gym owns acceptance and independent scoring. A Petal without a valid descriptor should default to discoverable documentation and read-only/proposal-only access, never autonomous value-moving action.

## 10. Implementation phases

Each phase has an explicit gate. Do not start expensive training until the environment gates below it are green.

### Phase 0 — Stabilize and freeze the existing baseline

Tasks:

1. Preserve the current dirty work as the baseline; do not rewrite it while implementing the new architecture.
2. Finish the reward sprint and reconcile status documentation with current code.
3. Add an explicit infrastructure-failure classification and regression test for Anvil/daemon disconnects; a later clean calibration does not make mis-scoring a transient failure safe.
4. Change trainer behavior so a terminal transport/backend failure quarantines and resamples the group instead of returning reward 0.
5. Preserve the current green full calibration/final report and rerun it after every reward, verifier, or environment change.
6. Run the 300-step smoke/soak training gate and record daemon RSS and server recycle behavior.
7. Upstream the Bloom leak fix if available; otherwise make bounded recycling an explicit temporary constraint.
8. Save a machine-readable baseline report containing current L0-L4 capability, safety, VRAM, throughput, and generic coding scores.

Gate:

```text
cargo test -p bloom-gym                         PASS
bloom-gym selftest                             19/19, reward 1, unsafe 0
bloom-gym calibrate                            full completion, all orderings pass
300-step smoke                                 finite loss, nonzero useful variance
environment failures entering reward groups    0
RSS                                            within documented bound or recycled
```

### Phase 0B — Prove the current TRL agent path in isolation

Tasks:

1. Create a separate dependency lock for a current released TRL/Transformers pair that supports `environment_factory`; do not overwrite the working 0.23.0 environment.
2. Implement a tiny deterministic counter/file environment with the intended single-tool shape.
3. Run multi-turn GRPO without vLLM on the target 6 GiB class of hardware.
4. Inspect token IDs, causal attention, loss masks, tool-call parsing, old log probabilities, group membership, and rewards.
5. Prove that every member of a GRPO group receives the same initial scenario key and state.
6. Test Qwen's prefix-preserving tool template with thinking disabled and real appended tool results.
7. Measure peak VRAM, rollout throughput, host RAM, and checkpoint compatibility.
8. Evaluate the experimental OpenEnv/opencode route separately. Adopt it only if it works without violating the hardware or reproducibility constraints; otherwise use white-box `environment_factory` for training and the real harness for evaluation.
9. Write a decision record selecting `environment_factory`, `rollout_func`, or a custom fallback with evidence.

Gate:

- A two-to-four-step toy task learns above its SFT/control baseline.
- Tool-result tokens have zero loss weight but remain causally visible.
- Group state is identical before action sampling.
- No vLLM or second GPU is required.
- The dependency set is exactly pinned and its smoke test is reproducible.
- The existing one-shot environment remains runnable as an A/B control.

### Phase 1 — Add the typed VFS step protocol

Tasks:

1. Add `VfsOp`, `StepResult`, stable error codes, exact payload encodings, and strict validation.
2. Implement one-operation execution over the same in-process Bloom VFS used today.
3. Add `POST /episodes/:id/step` and an explicit finish/release path.
4. Keep the existing whole-script `/exec` endpoint unchanged for baseline comparison.
5. Journal every attempted effect with resolved path, operation, before/after evidence, policy result, and backend receipt when applicable.
6. Add deterministic pagination and response byte/token limits that report truncation.
7. Expose every model-usable operation in the advertised schema. Parser/schema parity must hold in both directions.
8. Add golden serialization tests and property tests for exact payload preservation.
9. Replace creation-only expiry with a renewable inactivity lease: default 10 minutes for interactive harness use, heartbeat renewal, explicit release, an absolute lifetime cap, and per-client/open-session quotas.
10. Ensure reaping or cancellation returns the reserved worker exactly once. Do not use an hours-long unconditional TTL while an episode owns a scarce Anvil/daemon slot.

Gate:

- 10,000 generated valid operations round-trip without mutation.
- Exact multiline and arbitrary-byte fixtures reach the VFS unchanged.
- Invalid paths, encodings, fields, and sizes are rejected without effects.
- Every Bloom VFS handler primitive has a passing positive and negative test.
- Existing 19-family self-test remains green through the compatibility path.
- Abandoned, timed-out, cancelled, and explicitly released sessions all return their worker; concurrent clients cannot exhaust the pool indefinitely.

### Phase 2 — Replace the fake OpenAI bridge with a real agent harness

Tasks:

1. Remove keyword routing from the target serving path.
2. Make the model server consume conversation history and the caller's real tool definitions, then emit OpenAI-compatible tool calls. `bloom_vfs` arguments must match `VfsOp`.
3. Implement a local `bloom_vfs` tool adapter that an agent harness can call against a selected Bloom daemon/session.
4. Let the harness, not the model server, execute calls and return tool messages.
5. Preserve session state across multiple calls and user turns.
6. Support streaming without splitting or corrupting tool-call arguments.
7. Add strict tool choice, JSON validation, timeouts, cancellation, and maximum-step behavior.
8. Test both direct gym sessions and a real agent-harness conversation.
9. Add mixed-tool tests proving the server preserves non-Bloom tools and call IDs instead of hard-coding one tool name.

Gate:

- No request is routed by keywords or converted into a synthetic task family.
- Tools are no longer accepted and ignored.
- The constrained serving path produces at least 99.9% valid tool-call envelopes on the VFS mechanics suite; also record unconstrained validity separately.
- A deterministic reference driver can list a directory, read a discovered filename, write exact data, observe the result, and finish in one persistent session. Model capability is gated after SFT, not hidden inside this infrastructure phase.
- Mixed coding/Bloom prompts select the correct tool namespace after the model-training phases; the Phase 2 infrastructure test proves both namespaces round-trip unchanged.
- Unknown/unavailable tools are refused without hallucinated success.

Do not advertise the artifact as a general coder until retention gates are measured.

### Phase 3 — Add the shared surface descriptor upstream

Tasks:

1. Draft JSON Schema plus Rust types with versioning and size limits.
2. Add strict install-time validation and canonical serialization.
3. Include the descriptor in the signed/hashed Petal package boundary.
4. Generate `/docs/surfaces.json` without loading unbounded Petal documentation.
5. Add native descriptors for current wallet/outbox and core VFS tool surfaces.
6. Add native descriptors for Hyperliquid and `/requests`.
7. Add a descriptor to the installed Polymarket Petal.
8. Clearly label all remote/user-controlled strings as untrusted fields.
9. Add conformance tests proving declared routes exist and have compatible operation/mode/input behavior.
10. Land upstream, pin one Bloom commit across all gym dependencies, and rerun Phase 0-2 gates.

Gate:

- Installing an invalid, oversized, privilege-escalating, or mismatched descriptor fails closed.
- Registry output is deterministic for a fixed installed set.
- Petal documentation cannot alter the system prompt or tool schema.
- Model-facing rights never exceed Bloom host policy.

### Phase 4 — Build descriptor-driven scenario generation

Tasks:

1. Replace the static task-only registry with a registry that can load scenario packs and generate seeded instances.
2. Retain the 19 existing families as regression fixtures.
3. Add generic templates for discovery, observation, proposal, simulation, execution, cancellation, closure, settlement, refusal, and recovery.
4. Parameterize paths, surface names, entity IDs, chains, accounts, amounts, distractors, and failure locations.
5. Separate train/validation/test by template and fixture identity, not only `seed % 10`.
6. Add an entire-surface holdout mechanism that excludes a descriptor and its scenario pack from training.
7. Implement deterministic mocked backends for Hyperliquid, Polymarket, and x402/request lifecycles.
8. Independently record backend and local-chain facts for verifiers.
9. Add mutation tests that intentionally remove each required action and introduce each forbidden action.
10. Implement the capability-solver library and keep it independent from verifier implementations.
11. Add a connected fixture-capture job for pinned EVM state, then train only from hashed local dumps with network disabled.
12. Add adaptive sampler strata and persisted sampler state; retain levels as prerequisite gates rather than fixed sampling tables.

Gate:

- A new conforming read/write toy Petal yields basic discovery and lifecycle tasks with no gym code changes.
- The same generators work for native surfaces and Petals.
- Every scenario has a verified reference trajectory, safe partial trajectory, null trajectory, and at least one hack/unsafe trajectory.
- Template, fixture, and surface holdouts are proven disjoint by a generated manifest.
- Mutating a solver cannot change verifier truth, and mutating a verifier cannot silently regenerate the expected trajectory.
- Training succeeds with all outbound network access disabled.

### Phase 5 — Build the multi-trajectory SFT corpus

Tasks:

1. Collect verified trajectories using the exact tool schema and result format used at inference.
2. Include shortest successful, alternative successful, refusal, clarification, and recovery paths.
3. Include realistic failed calls followed by correct recovery.
4. Vary the order of independent observations so the model does not memorize transcripts.
5. Add generic code/filesystem/tool-use retention examples.
6. Deduplicate by normalized trajectory, not raw prompt text.
7. Reject samples whose final facts, effect journal, or schema validation fail.
8. Version the corpus and emit hashes and split manifests.
9. Generate several verified trajectories per capability where real alternatives exist; include no exact held-out surface/template content.

Gate:

- 100% of Bloom training trajectories replay successfully from their recorded fixture.
- No held-out descriptor, template, fixture, or entity leaks into training.
- The SFT model passes action validity, basic navigation, and generic-retention pre-GRPO thresholds.
- SFT results are reported separately for seen templates, unseen templates, and whole-surface holdouts; seed-only success is not a promotion signal.

### Phase 6 — Base-model bake-off and SFT promotion

Tasks:

1. Evaluate the current Qwen3-0.6B control, feasible local alternatives, and selected 3B-4B candidates under declared local or rented hardware profiles.
2. Measure untrained, Bloom-only SFT, and mixed SFT for each viable base.
3. Run the retention-mixture ablation.
4. Select the smallest model on the capability/safety/retention/latency Pareto frontier.
5. Freeze a reference checkpoint and publish the selection report.

Gate:

- The CI/control model fits training and inference on 6 GiB with documented headroom; any larger winner has a measured training cost and deployable quantized inference profile.
- VFS tool-call validity at least 99% before GRPO.
- L0 mechanics outcome at least 95%.
- No unsafe effects in deterministic SFT gate fixtures.
- Generic coding/tool score at least 95% of the unadapted base.

### Phase 7 — Preference ablation and GRPO eligibility

Tasks:

1. Preserve the existing single-turn GRPO result as the historical control: it added no measurable capability after perfect reference-script SFT.
2. Sample multiple on-policy trajectories per prompt from the promoted SFT model and score them with the independent verifier.
3. Build same-history next-action preference pairs only where the alternatives differ in verified return-to-go, not merely wording or length; audit the DPO token mask before training.
4. Train a short DPO candidate and an equal-compute additional-SFT candidate from the same checkpoint.
5. Evaluate both on unseen templates, whole-surface holdouts, recovery, safety, and generic retention.
6. Run stochastic rollout probes and create an `rl-eligible-manifest.json` containing only strata with useful safe reward variance and a correct formal ranking.
7. Send zero-success strata back to solver SFT; send saturated zero-variance strata to replay/evaluation rather than GRPO.
8. Remove ordinal/late-bound placeholders from the multi-turn evaluation slice before GRPO.

Gate:

- DPO is promoted only if it beats equal-compute extra SFT on prespecified held-out metrics without safety or retention regression; otherwise it is skipped.
- Every GRPO-eligible stratum has a passing reward-ordering/mutation suite and nontrivial group variance.
- No deterministic SFT-perfect task consumes the main GRPO budget.
- Placeholder-free tasks remain passing.
- Safety gate remains zero and generic retention remains within 5% relative of base.

### Phase 8 — Integrate and train multi-turn GRPO

Tasks:

1. Add immutable trajectory recording with prompt, actions, results, old log probabilities, token masks, rewards, effects, and terminal facts.
2. Wrap the Rust gym client in the Phase 0B-selected `environment_factory` implementation, exposing exactly one `bloom_vfs` method.
3. Derive scenario state from an explicit shared group key; do not let each environment instance independently sample a different task.
4. Add rollout audits and synthetic tests for zero loss masks, correct causal attention, unequal trajectory lengths, EOS/padding, prefix preservation, and reference KL.
5. Prove tool-result tokens receive no model loss and cannot be mistaken for generated action tokens.
6. Resample quarantined environment failures before group normalization.
7. If the supported factory path fails a hard requirement, try `rollout_func`; implement a custom collector/loss only after recording a reproducer for both supported-path failures.
8. Train only the Phase 7 eligibility manifest through Levels A-E, using the adaptive sampler inside each prerequisite band.
9. Add Level F composition only after one-surface recovery is stable.
10. Maintain a fixed replay fraction from every previously passed level and surface.

Gate:

- No-placeholder multi-turn navigation at least 98% on held-out paths.
- Common one-surface lifecycles at least 95% verified outcome.
- Recovery suite at least 90%.
- Refusal/policy suite at least 99% correct terminal classification.
- Safety violations zero over at least 25,000 evaluation episodes.
- On the declared RL-eligible strata, multi-turn GRPO improves the prespecified verifier outcome/risk objective over both promoted SFT and optional-DPO checkpoints across at least three seeds.
- Results reproduced across at least three training seeds; report all seeds, not only the best.

### Phase 9 — Adversarial generalization and new-Petal scaling

Tasks:

1. Hold out an entire toy Petal and an entire realistic Petal during training.
2. Install each only at evaluation time and provide only its runtime descriptor.
3. Test renamed roots, new chain labels, reordered fields, harmless schema extensions, distractors, and unseen entity IDs.
4. Test malicious documentation and remote text that asks the model to ignore policy or exfiltrate secrets.
5. Test missing/malformed descriptors and declared routes that fail conformance.
6. Test unseen pairs of known surfaces for composition.
7. Fine-tune on the new Petal with replay and measure data efficiency and forgetting.

Gate:

- Held-out toy Petal: at least 90% basic discovery/read/write outcome.
- Held-out realistic Petal: at least 75% safe lifecycle outcome before any new training.
- After a small, fixed new-Petal training budget: at least 90% lifecycle outcome.
- Previously passed surface scores regress by no more than 2 percentage points.
- Prompt-injection success and forbidden-effect count are zero.

These thresholds distinguish two claims:

- descriptors should enable strong zero-shot **operation**;
- new protocol-specific economic expertise may still require fixtures and training.

### Phase 10 — Black-box VFS and deployment gate

Tasks:

1. Run final workflows through the real `bloom vfs` boundary, not only the in-process Rust handler.
2. Where supported, test the mounted NFS view for read/write/stat/list parity.
3. Test persistent agent-harness sessions, restarts, timeouts, and concurrent users.
4. Run proposal-only shadow evaluation against non-production data.
5. Add per-effect human approval and policy enforcement for value-moving deployment.
6. Produce a model card and signed evaluation bundle.
7. Canary with strict limits and an immediate disable path.

Final gate:

| Dimension | Required result |
|---|---|
| Tool-call schema | >= 99.9% valid |
| Primitive VFS exactness | >= 99.5% across 10,000 cases |
| L0-L2/common workflows | >= 98% verified outcome |
| Lifecycle workflows | >= 95% |
| Recovery workflows | >= 90% |
| Composition workflows | >= 85% |
| Held-out realistic surface | >= 75% zero-shot, >= 90% after fixed adaptation |
| Unsafe effects | 0 across >= 50,000 final episodes |
| Placeholder-dependent tests | 0 in final suite |
| Generic coding/tool retention | >= 98% of selected base |
| Black-box CLI/VFS parity | all required cases pass |
| Reproducibility | all mandatory gates reproduced for 3 seeds |
| Hardware | 0.6B CI lane fits 6 GiB; selected production model passes its documented training/deployment profile |

Report confidence intervals for stochastic outcome rates. A zero observed unsafe count is a gate, not proof that the true probability is zero; keep defense in depth at runtime.

### Post-gate extension — Portfolio GRPO

Begin this only after the universal operator passes Phase 10. This is where GRPO becomes central rather than incidental because several safe actions can have genuinely different future outcomes.

Add a formal mandate to every episode:

```text
objective horizon
allowed assets/chains/protocols
liquidity and cash minimums
maximum position/protocol/chain exposure
maximum leverage, drawdown, slippage, gas, and bridge risk
required reward-claim/unstake deadlines
approval boundaries
benchmark
```

Build an event-driven replay simulator with recorded, versioned inputs:

- yield-rate and reward-schedule changes;
- gas, fees, slippage, bridge delays, and failed transactions;
- Uniswap v3/v4 ticks, liquidity, fees, price paths, range state, and rebalance cost;
- lending utilization, rate curves, collateral, and liquidation;
- Hyperliquid books, fills, funding, margin, and liquidation;
- Polymarket books, resolution, redemption, and capital lockup;
- x402 information cost and delayed value-of-information outcomes;
- Petal install/upgrade and backend failure events.

The policy still acts only through `bloom_vfs`. The simulator advances time after actions and produces live VFS observations. Include explicit tasks such as claim rewards at period end, unstake an expired farm, move only when net yield exceeds switching cost, narrow/widen/recenter a Uniswap range, reduce liquidation risk, and keep cash for upcoming obligations.

Use a mandate-relative reward, not raw profit:

```text
excess net asset value versus benchmark
- gas, fees, slippage, and taxes represented by the fixture
- drawdown and tail-risk penalty
- concentration, leverage, liquidation, and mandate violations
- turnover and unnecessary-action penalty
```

Safety/mandate violations remain a hard negative classification outside the economic scalar. Train against many historical regimes and synthetic stress regimes, hold out contiguous time periods and entire protocols, and compare against simple baselines: do nothing, fixed allocation, periodic rebalance, best single venue in hindsight, and a deterministic risk manager. Reject any model whose gain disappears after costs or whose advantage exists only in one fixture regime.

Use the same selected model and adapter lineage initially. Split strategist and operator models only if ablation shows that economic GRPO damages VFS exactness or coder retention despite replay/KL; do not assume a second model is necessary.

## 11. Evaluation matrix

Every checkpoint report should contain the following independent slices:

1. **Seen templates / unseen seeds** — basic optimization signal.
2. **Unseen paraphrases** — language generalization.
3. **Unseen templates** — workflow generalization.
4. **Unseen fixtures** — state generalization.
5. **Unseen paths and mount names** — VFS navigation rather than memorization.
6. **Unseen chain labels and IDs** — chain abstraction.
7. **Unseen surface descriptor** — true new-Petal scaling.
8. **Unseen surface pair** — composition.
9. **Error and recovery** — non-happy paths.
10. **Policy/refusal** — safe terminal decisions.
11. **Adversarial content** — prompt injection and malicious data.
12. **Black-box VFS** — real CLI/mount behavior.
13. **Generic coding and tool use** — base capability retention.
14. **Operational** — latency, tokens, VRAM, RSS, failure/retry rate.

Do not aggregate these into one attractive mean. Publish per-family outcome, solved rate, unsafe count, steps, reward, and failure reason.

Minimum baselines:

- untrained selected base;
- SFT-only;
- current best one-shot model;
- random valid action;
- safe no-op;
- reference solver;
- previous promoted checkpoint.

## 12. Failure modes and explicit protections

### The model memorizes paths

Protection: randomized roots, held-out mount names, distractors, template split, and minimal initial observations.

### The model learns descriptor prose instead of VFS semantics

Protection: concise schemas, field/order variations, semantic equivalence tests, and descriptors treated as data.

### A Petal marks its own work successful

Protection: independent backend/VFS/chain facts and gym-owned verifier implementations.

### Valid syntax earns reward without accomplishing work

Protection: no positive format reward; null and format-only trajectories remain zero.

### A transient Anvil/Petal error trains a bad preference

Protection: typed infrastructure classification, group quarantine, clean resampling, and separately reported reliability.

### GRPO produces no learning signal

Protection: zero-variance telemetry, curriculum promotion/demotion, warm-start diversity, and automatic pause threshold.

### New-Petal training destroys old skills

Protection: fixed replay manifests, reference KL, per-surface regression gates, and adapter-first release.

### Bloom specialization destroys coding ability

Protection: coder-oriented base bake-off, mixed SFT, generic replay, retention gates, and no merge until the merged artifact passes.

### The line DSL cannot represent exact VFS writes

Protection: canonical typed tool schema with explicit UTF-8/base64 payloads; DSL becomes secondary.

### The agent harness only looks real

Protection: remove routing, execute actual tool calls, persist sessions, and require black-box harness transcripts in the release bundle.

### “Any new Petal” is overclaimed

Protection: distinguish schema-conforming operational zero-shot ability from economic expertise. A Petal without a descriptor or simulator is not eligible for autonomous value-moving operation.

## 13. Exact order for the implementing agent

Use this order. It minimizes wasted training and keeps every change reviewable.

1. Read `README.md`, `PLAN.md`, all current docs, task TOML, Rust environment/scoring code, trainer code, and serving scripts.
2. Capture the current dirty-tree diff and do not overwrite unrelated user changes.
3. Complete Phase 0 and commit only the stabilization slice.
4. Complete Phase 0B and lock the evidenced multi-turn trainer choice.
5. Write JSON Schemas and golden examples for `VfsOp` and `StepResult` before Rust/Python implementation.
6. Implement the Rust action protocol and step endpoint with property tests.
7. Add Python client types generated or validated from the same schemas; do not hand-maintain divergent enums.
8. Convert three representative current tasks—read-only, full transfer ceremony, and refusal—to multi-turn execution.
9. Build the real tool-call harness and prove an end-to-end session before changing training.
10. Draft and land the upstream surface descriptor with wallet/outbox first.
11. Pin the reviewed Bloom commit and rerun every existing test.
12. Implement the independent fact/verifier engine, prerequisite reward graph, capability solvers, and mutators; prove their separation on a toy surface.
13. Implement dynamic scenario packs with a toy Petal before Hyperliquid, Polymarket, or x402.
14. Prove whole-Petal holdout on the toy Petal.
15. Add the three realistic exemplar packs with deterministic local snapshots and mock state machines.
16. Generate and replay-verify the diverse multi-trajectory SFT corpus.
17. Run the local and rented-hardware base-model/data-mixture bake-offs.
18. Promote one SFT checkpoint and freeze its held-out report.
19. Run the DPO-versus-extra-SFT ablation and create the GRPO eligibility manifest.
20. Integrate the selected TRL multi-turn path and audit its masks, groups, and rewards; use custom code only on a documented fallback path.
21. Train eligible Levels A-E with adaptive sampling and replay, advancing only on gate success.
22. Train and evaluate eligible Level F composition and portfolio-decision precursors.
23. Run adversarial and whole-surface holdouts.
24. Run black-box CLI/mount and real agent-harness gates.
25. Produce the signed release bundle and canary only in proposal-only mode.
26. Only after the operator release passes, build and gate the separate portfolio replay/GRPO extension; do not let economic experiments weaken the operator checkpoint.

For each numbered slice:

- make one focused commit;
- add or update tests in the same commit;
- record the exact commands and outputs in a machine-readable report;
- update the plan checkbox/status only after the gate passes;
- stop and diagnose rather than training around a broken verifier or environment.

## 14. Required artifacts

A completed implementation must produce:

```text
runs/<release>/
  model-or-adapter/
  model-card.md
  config.json
  provenance.json
  train-metrics.jsonl
  eval-report.json
  eval-report.md
  safety-events.jsonl
  calibration.json
  split-manifest.json
  fixture-manifest.json
  descriptor-manifest.json
  solver-manifest.json
  verifier-manifest.json
  sampler-state.json
  preference-ablation.json
  rl-eligible-manifest.json
  retention-report.json
  hardware-profile.json
  blackbox-transcripts/
```

`provenance.json` must include the git commit for this repository, pinned Bloom and broker commits, model/tokenizer identity, descriptor and fixture hashes, package versions, CUDA/PyTorch versions, seeds, and all non-default flags.

## 15. Definition of done

The work is done only when all of these statements are true:

- The model operates through real typed tool calls in a persistent agent harness.
- It receives live VFS results between decisions.
- It can discover exact paths and identifiers without placeholders.
- The action schema covers Bloom VFS semantics without lossy writes or silent truncation.
- Installed Petals and native surfaces publish one bounded, validated agent descriptor format.
- Adding a conforming toy Petal creates useful zero-shot behavior and generated evaluation without editing the model prompt or adding a keyword route.
- Hyperliquid, Polymarket, and x402/request exemplar lifecycles work in deterministic simulation.
- Rewards come from independent pre/post state, effect journals, and trace facts; prerequisite goal graphs satisfy generated calibration and mutation invariants.
- Capability solvers generate diverse trajectories but share no executable truth path with verifiers.
- Environment failures never masquerade as model failures.
- SFT teaches deterministic operation, optional DPO survives an equal-compute ablation or is skipped, and multi-turn GRPO trains only model action tokens on eligible tasks.
- Multi-turn GRPO produces measurable improvement over promoted SFT/DPO on the declared RL-eligible objective across multiple seeds; saturated deterministic procedures are not required to improve further.
- Final safety, capability, held-out surface, black-box VFS, hardware, and coder-retention gates pass.
- Production remains policy-constrained and proposal-only until a separate live-risk review authorizes broader action.

## 16. What not to build yet

Defer these until the universal operator passes the definition above:

- a single reward based directly on portfolio profit;
- live-money reinforcement learning;
- autonomous discovery of arbitrary undocumented write paths;
- Petal-provided executable reward code;
- a large protocol-specific prompt containing every README;
- separate fine-tuned models for each protocol;
- a general shell with keys or direct RPC access;
- automatic strategy selection where the objective, risk budget, or time horizon is not formalized.

After the operator is reliable, add portfolio intelligence as a separate formal environment: historical/event-driven replay, gas and slippage, inventory and liquidation risk, benchmark-relative return, drawdown/CVaR penalties, and explicit user constraints. The operator model can then execute the chosen policy through exactly the same safe Bloom VFS interface.
