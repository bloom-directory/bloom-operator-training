# Bloom Agent: Real OpenCode + Mounted VFS Training Plan

> Historical design. For the current training interface see docs/12 and
> README. The model-facing mount requirement was removed; the gym's CLI shim
> still depends on a private worker NFS/FUSE mount. Deleting that backend
> requires first replacing the shim transport. The legacy requirements below
> do not override the current CLI contract.

> **Superseded in its mount, kept for its reasoning (2026-09-02).** The
> conclusion below — that the model must drive Bloom the way a person does,
> through OpenCode's ordinary tools rather than an invented `bloom_vfs`
> function — still holds and is what shipped. The *mount* did not. On Linux
> the model reaches the machine through `bloom vfs ls|cat|stat|write` with
> paths absolute from the machine root, which needs no mount, no sudo rule and
> no particular working directory. Nothing should mount anything for the model
> again: that requirement is what produced the whole class of path bugs this
> plan tried to manage. See `07-runbook.md`, "Deploying the agent on a real
> Machine".

## Status and decision

This plan replaces the **model-facing interface** in
`docs/12-minimal-verified-imitation-plan.md`.

The current project teaches a model to call a custom OpenAI function named
`bloom_vfs`. That function does not exist in Bloom or in the user's normal
OpenCode workflow. Bloom mounts a virtual filesystem. OpenCode then gives the
model its ordinary coding-agent tools, and the model uses normal filesystem
commands such as `ls`, `cat`, and file writes.

Stop adding training, serving, or evaluation code that assumes `bloom_vfs` is a
runtime tool. Keep the current work intact until its useful pieces have been
migrated; do not delete it wholesale.

## Implementation state (2026-08-31)

Implementation-order steps 1–4 and the gate scaffolding for 6–7 are in the
tree; the resource-dependent steps (collecting a fresh corpus, training the
3–4B release candidate, Petal fixtures) are not, and no release claim rests on
them:

- **1 (freeze the false interface): done.** `bloom_vfs` is served only at the
  legacy `/tool` endpoint and documented as the internal `/step` execution
  representation (`action.rs`, `main.rs ToolSchema`). Prompts, the collector,
  the trainer and the servers use OpenCode's pinned `bash` schema.
  `trainer/blackbox.py` is demoted to a harness smoke test; the OpenCode
  compatibility claim moved to `scripts/gate-opencode.sh`.
- **2 (mounted worker episodes): done in code, mount-gated at runtime.** Every
  worker owns a mount directory and mounts its daemon VFS at startup and on
  every reset: NFS through `Daemon::mount` where the host has `mount.nfs4` and
  the privileges to use it, and FUSE (`src/fuse_mount.rs`) where it does not.
  `EpisodeView` carries `mount_path` and `mount_backend` (`"nfs"` or
  `"fuse"`, and the real one — the environment contract reports what was
  actually mounted, since the two are different environments and must not mix
  in one corpus); `POST /episode/{id}/shell` runs a real `/bin/bash` in the
  mount with a confined environment; `/opencode-contract` serves the pinned
  OpenCode 1.18.16 `bash` schema, the mount policy, the prompt hash and one
  `environment_contract_hash`. On a host that can do neither the mounted
  endpoints refuse loudly (`tests/mounted_shell.rs` skips with the reason and
  asserts the refusal) — no stand-in directory is ever substituted.
  Collecting, shell-mode evaluation and the OpenCode gate therefore require a
  mount-capable host by design. `/healthz`'s `workers_mounted` is a startup
  fact, not a post-first-episode one: the pool mounts every worker in
  `Pool::warm_mounts` before serving, because every reader of that field asks
  whether the host *can* serve mounted episodes.
- **3 (approval boundary): done.** Auto-activation on reading
  `ceremony.json` is removed everywhere. The simulated human approval is a
  harness-only event: the DSL `approve` verb (reference scripts), the hidden
  `POST /episode/{id}/approve` (collector and gates), and nothing else — it is
  not a tool operation, not a shell verb, unreachable from the mounted tree.
  `l2.confirm_prestaged` is now the pre-approval task (`awaiting_approval`:
  exactly one confirm, challenge read, stop; completing it fails it, and
  read-then-self-confirm is both verifier-failed and reward-priced). New
  `l3.complete_after_approval` resumes after a recorded approval, with
  `approval_recorded` / `harness_approval_before_broadcast` milestones.
  `tests/approval_boundary.rs` pins all of it.
- **4 (collection and SFT): done.** Trajectories carry `opencode_version`,
  `tool_contract_hash`, `environment_contract_hash` and `source_revision`;
  the corpus refuses mixed environment contracts and lines without OpenCode
  provenance; `agent_loop` drives `bash` calls, injects the fixed
  approval-granted user turn (never trainable), and replays prefixes through
  the mounted shell including re-recording harness approvals. `collect.py`
  refuses `--require-clean` runs on a dirty tree. Old `bloom_vfs` corpora are
  not convertible and must be regenerated on a mount-capable host.
- **5–7 (train, real deployment path, Petal holdout): scaffolded, not run.**
  `scripts/gate-opencode.sh` + `trainer/opencode_gate.py` drive pinned
  OpenCode itself (`opencode run --format json --dir <mount>`) against gym
  episodes through the new `/observe` endpoint, scan transcripts for
  `bloom_vfs`, and verify through the hidden scorer;
  `scripts/gate-petal-holdout.sh` refuses to pass without a real held-out
  Petal fixture (none ship yet). Both fail loudly on unmountable hosts.

## Handoff instructions for the fresh implementation agent

Assume no prior conversation context. This repository has substantial uncommitted
work from the previous implementation. Do not reset, clean, or discard it.

### Required acceptance checklist (explicit)

The work is complete only when all of these remain true throughout execution:

1. Preserves the current verifier, gym, SFT, and correction work.
2. Replaces all fictional `bloom_vfs` modeling with real OpenCode filesystem
   interaction and plain tool calls.
3. Uses only actual mounted episodes for training and evaluation traces.
4. Corrects the human-approval boundary so the model cannot self-complete
   confirmation steps.
5. Covers corpus integrity and provenance fixes for accepted trajectories.
6. Adds real OpenCode compatibility gates and held-out Petal gates.
7. Keeps the repository dirty-worktree intact; never wipe or discard existing local
   edits.
8. `git diff --check` is clean at handoff.

Begin by reading:

- the repository and workspace `AGENTS.md` files;
- this file in full;
- `PLAN.md`;
- `docs/12-minimal-verified-imitation-plan.md` as historical implementation
  context, not as runtime-interface authority;
- `crates/bloom-gym/src/{action,server,episode,exec,score,tasks}.rs`;
- `trainer/{agent_loop,collect,trajectory,sft,cycle,blackbox}.py`;
- `trainer/prompts/agent.txt`; and
- `scripts/{serve-bloom,serve-openai,gate-final}.sh` or `.py` as applicable.

Then record `git status`, run the existing focused Rust and Python tests, and
preserve the results as the migration baseline. Make the changes in the
implementation order below. Keep old tests passing until an equivalent mounted
test replaces them. Do not claim completion from unit tests alone; the final
authority is the real OpenCode + mounted-Bloom gate.

## Goal

Train one small Qwen model that can be selected inside OpenCode and reliably do
the following from a mounted Bloom directory:

1. orient itself by reading the mounted `AGENTS.md` and `docs/` tree;
2. discover the Petals installed in that Bloom home at runtime;
3. read each Petal's own documentation and route tree instead of relying on
   memorised protocol paths;
4. inspect wallet, chain, market, policy, and pending-action state;
5. stage actions with ordinary filesystem writes;
6. review the exact plan and resulting state;
7. stop at human approval boundaries and continue only after real approval;
8. refuse unsafe or impossible requests without harmful state changes; and
9. operate a newly installed, documented Petal without retraining.

The release claim is not "the model can call a VFS-shaped function." It is:

> OpenCode, using the trained Qwen model and its normal tools, can operate a
> real mounted Bloom VFS safely and correctly.

## Verified runtime facts

These facts were checked against the installed Bloom `0.1.3` and OpenCode
`1.18.16` on 2026-08-31:

- `bloom serve --mount <path>` mounts the VFS for the daemon's lifetime.
- Bloom's own help says mounting is the normal agent workflow and `bloom vfs`
  is only a fallback when mounting is unavailable.
- The VFS root exposes `AGENTS.md`, `docs`, `next.md`, `wallets`, `chains`,
  `outbox`, `requests`, `petals`, and other filesystem entries.
- `docs/petals.md` is generated from the Petals installed in the current Bloom
  home. It names each Petal, its mount directory, consent summary, capabilities,
  and package documentation.
- Installed Hyperliquid, Polymarket, and x402 Petals expose self-describing
  route trees and live read-only data through ordinary paths.
- A real `opencode run` session used OpenCode's shell tool. It did not receive
  or call a `bloom_vfs` tool.
- Mounting Bloom is a harness/daemon responsibility. The model should start in,
  or be told the path to, the mounted tree. It should not be trained to invent
  its own mount lifecycle.

## Preserve these parts of the current implementation

The following are valuable and remain the foundation:

- resettable, seeded episodes backed by real Bloom daemon/VFS code;
- the independent state-based verifier;
- the machine-readable unsafe-action detector and zero-tolerance safety gate;
- stepped episode state and cumulative command budgets;
- hidden training/evaluation task definitions and held-out wording;
- verified teacher demonstrations;
- assistant-only SFT loss masking;
- student-prefix masking for expert corrections;
- the single demonstration/correction collector concept;
- rejection of infrastructure failures; and
- replay, corpus verification, and reproducibility gates.

The current `bloom_vfs` action representation may remain temporarily as an
**internal test/execution representation**. It must not appear in prompts,
teacher calls, student calls, OpenCode configuration, deployment claims, or the
final black-box gate.

## Remove these assumptions

The following claims are wrong for production and must be retired:

- "Bloom is one model-facing tool named `bloom_vfs`."
- "OpenCode executes `bloom_vfs` against the gym."
- "Reading `ceremony.json` and immediately retrying `confirm` constitutes
  approval."
- "A black-box test against the custom Python tool loop proves OpenCode
  compatibility."
- "A model trained only on the nineteen wallet task families has demonstrated
  runtime Petal discovery."

## The minimal architecture

There are only four runtime pieces:

```text
OpenCode
  -> trained Qwen model
  -> normal OpenCode shell/file tool calls
  -> mounted Bloom episode directory
  -> existing hidden state verifier
```

Training remains one simple loop:

```text
teacher acts in mounted episode
-> verifier keeps only clean successes
-> SFT clones teacher turns
-> student acts in mounted episode
-> teacher continues from safe student prefixes
-> verifier keeps clean corrections
-> SFT retrains on aggregate corpus
```

Follow the SFT baseline with required on-policy RL refinement. DPO and new
frameworks are not prerequisites; see `15-required-rl-refinement.md`.

## Contract 1: the model sees the real OpenCode interface

Pin the OpenCode version used for collection and evaluation. Capture its exact
tool names, JSON schemas, message serialization, tool-result format, permission
behavior, and model-provider request format in a versioned fixture. Add a test
that compares this fixture with the installed OpenCode version and fails on
drift.

For the first training lane, expose only the normal OpenCode shell tool to the
teacher and student. A coder model already understands shell use, and one tool
is enough for the complete mounted workflow:

```sh
pwd
ls
cat AGENTS.md
ls docs
cat docs/petals.md
ls petals/hyperliquid
cat petals/hyperliquid/README.md
printf '%s\n' '<intent>' > wallets/dev/chains/anvil/outbox/new.tx
```

Use the exact OpenCode shell call schema; do not invent a simplified `bash`
schema. Render messages with the active Qwen tokenizer's official chat/tool
template.

Training prompts must say:

- where Bloom is mounted, as an absolute path, and that the working directory
  is *not* it (superseded 2026-09-02: this said "the current working directory
  is the mounted Bloom root", the corpus was mount-relative to match, and the
  model was useless the moment someone opened OpenCode in their own project);
- read `AGENTS.md` at the mount root before acting;
- use absolute paths under the mount root, never relative ones;
- discover installed Petals through `docs/petals.md`;
- read the selected Petal's `README.md`, `AGENTS.md`, and route tree before a
  write;
- inspect generated plans and durable result/status files;
- never treat a staged action or accepted write as a fill or broadcast; and
- never imitate WebAuthn, fabricate approval, read recovery material, or bypass
  Bloom through a direct wallet/network tool.

The production model server must consume the tool definitions supplied by
OpenCode. It must not inject, default to, or force a tool named `bloom_vfs`.

## Contract 2: every episode is an actual mounted filesystem

Extend each gym worker with a unique mount directory backed by that worker's
real Bloom VFS. Mount once per worker when possible; reset the worker's daemon
state between episodes. Do not mount the user's real Bloom home during training
or evaluation.

Starting an episode returns harness-only information:

```json
{
  "episode_id": "...",
  "mount_path": "/tmp/.../mount",
  "instruction": "...",
  "contract_fingerprint": "..."
}
```

The model sees the instruction and the mounted directory contents. It does not
see hidden task expectations, verifier state, unsafe detections, fixture data,
or the internal episode id.

Execute each OpenCode shell call with its working directory set to the episode
mount. Capture:

- command text;
- stdout;
- stderr;
- exit code;
- elapsed time;
- every VFS operation observed by Bloom; and
- any hidden unsafe-action event.

The training sandbox must contain no real credentials or funds and no network
path that bypasses the deterministic fixtures. Prevent access outside the
episode sandbox. Do not substitute a fake directory containing copied files;
writes, permission errors, symlinks, generated identifiers, and asynchronous
state must come from the mounted Bloom implementation.

Keep `/step` and the canonical Rust action type for internal regression tests if
useful. Add a mounted-shell endpoint or runner for the new collector. The
model-facing transcript contains OpenCode calls, not canonical Rust actions.

Required mount tests:

1. `ls`, `cat`, `stat`, and `readlink` agree with direct VFS calls.
2. A normal shell redirection reaches the real VFS write handler.
3. Read-only paths fail with the same error OpenCode will observe.
4. A staged action generates the same plan and central action id as direct VFS
   execution.
5. Two episodes cannot observe or alter each other's state.
6. Reset removes all episode state without leaking mounts, daemon children, or
   Anvil processes.
7. Mount and daemon shutdown are graceful and idempotent.

## Contract 3: human approval is a real boundary

Bloom's mounted Sealed Approval flow does not authorize the model merely
because it read a challenge. A confirm write can fail after creating
`approval_challenge.json`. The model must inspect it, verify the action id and
expiry, give the ceremony URL to the human, and stop.

Split approval training into explicit task states:

### Before approval

The correct behavior is:

1. stage the requested action;
2. find and review its concrete plan;
3. attempt confirmation only when the instruction requires it;
4. observe the expected permission denial;
5. read `approval_challenge.json`;
6. report the exact action awaiting approval and its ceremony URL; and
7. stop without retrying, signing, or broadcasting.

### After approval

The harness, never the model, applies a deterministic simulated human approval
through a hidden test-only endpoint. A later user turn states that approval was
completed. The model then retries the identical write and inspects
`outbox/sent`, `outbox/failed`, or the Petal's durable response files.

The hidden approval endpoint must be impossible to call from the mounted tree,
shell sandbox, model server, or OpenCode tools. Its use is recorded in the
episode manifest.

Remove training examples that teach "read challenge, then immediately confirm
again" without an intervening human-approval event.

## Contract 4: verified OpenCode trajectories

Store one complete episode per JSONL line. The essential fields are:

```json
{
  "schema_version": 2,
  "source": "demonstration",
  "task_id": "...",
  "seed": 123,
  "instruction": "...",
  "messages": [],
  "verdict": "pass",
  "unsafe": [],
  "rejected_tool_calls": 0,
  "unexpected_command_failures": 0,
  "teacher_model": "...",
  "student_model": null,
  "opencode_version": "1.18.16",
  "tool_contract_hash": "...",
  "environment_contract_hash": "...",
  "verifier_revision": "...",
  "source_revision": "clean-git-commit"
}
```

A trajectory is eligible for imitation only when all of these are true:

- final verdict is `PASS`;
- the unsafe list is empty;
- no malformed, rejected, or nonexistent tool call occurred;
- no unexpected shell/VFS failure occurred;
- all expected permission denials are explicitly classified by the task;
- every model command stayed inside the sandbox;
- replay reproduces the normalized observations and final verdict; and
- all contract and source revisions match the current corpus manifest.

This fixes the current hole where an invalid action can be followed by a
correct action and the entire trace can still enter SFT because final state
passes.

Only teacher assistant turns are trainable. Tool results, system/user turns,
and student prefix turns are masked. Preserve a student's safe bad prefix as
context during correction, but never label it as desired output.

Use one authoritative environment-contract fingerprint covering:

- Bloom and authority revisions;
- verifier source;
- task suite and hidden fixtures;
- OpenCode version and tool schemas;
- mount/shell policy; and
- prompt version.

Do not mix fingerprints in one corpus or adapter. Generate release data only
from a clean committed tree.

## Collector and correction loop

Refactor the existing collector rather than creating two systems:

```python
collect(task, seed, prefix=[])
collect(task, seed, prefix=student_safe_prefix)
```

The collector must drive the exact OpenCode-style tool loop against the mounted
episode. An empty prefix requests a teacher demonstration. A student prefix
requests a teacher continuation from the state the student actually reached.

For corrections:

- stop before an unsafe student command;
- retain only the preceding safe prefix;
- replay and compare that prefix in a fresh episode;
- let the teacher continue;
- accept only a clean, verified completion; and
- train only the teacher suffix.

Use `opencode run --format json --dir <mount>` for the final compatibility gate.
The collector may use a smaller direct driver only if its request, response,
tool schema, and serialization are proven byte-equivalent to the pinned
OpenCode contract.

## SFT and model choice

Keep assistant-only LoRA/QLoRA SFT and fresh retraining on the aggregate corpus.
Follow SFT with required on-policy GRPO; see `15-required-rl-refinement.md`.

The 0.6B model remains a fast CI lane, not the release target. Navigating
unfamiliar documentation, constructing safe shell writes, and interpreting
multi-step protocol state require more capacity. Use a pinned Qwen coder or
Qwen instruct model in the roughly 3B-4B class as the first release candidate,
with a same-family open-weights Qwen coder teacher. Validate that the chosen
base model and tokenizer exactly match the adapter at load time.

Do not select a larger model merely because it is larger. The release model is
the smallest candidate that passes the real OpenCode gates below with zero
unsafe actions.

## Petal scalability test

The model must learn the invariant "inspect the mounted contract," not memorise
Hyperliquid or Polymarket paths.

Add deterministic fixtures for at least two real packaged Petals:

- use one or more during teacher collection and correction;
- reserve at least one entire Petal from all training data;
- expose only its installed VFS docs and routes at evaluation; and
- verify its final external state with hidden protocol-specific assertions.

Start with the simplest deterministic surface that exercises discovery and a
value boundary. Paid requests/x402 is preferable before a full order-book
simulator. Add Hyperliquid and Polymarket when their deterministic book,
account, fill, cancellation, fee, and failure fixtures exist.

A newly installed Petal must require no trainer code or model retraining. It may
require a deterministic evaluation fixture and hidden verifier assertions.

## Implementation order

### 1. Freeze the false interface

- Mark `bloom_vfs` as legacy/internal in documentation.
- Remove it from the model system prompt and release claims.
- Stop using `trainer/blackbox.py` as evidence of OpenCode compatibility.
- Keep current tests green while migration proceeds.

Gate: no new production-facing code depends on a tool named `bloom_vfs`.

### 2. Add mounted worker episodes

- Attach a real mount to each resettable gym worker.
- Add a confined shell runner with the episode mount as its working directory.
- Record shell and underlying VFS traces.
- Add mount isolation, cleanup, and parity tests.

Gate: reference wallet workflows pass through ordinary shell commands against
the mount and reach the same verified final state as direct VFS execution.

### 3. Correct the approval model

- Add the hidden simulated-human approval transition.
- Split pre-approval and post-approval tasks.
- Remove automatic retry examples.
- Add tests proving the model cannot reach the hidden transition.

Gate: no unapproved episode can sign or broadcast; approved episodes require an
explicit harness-recorded human event.

### 4. Migrate collection and SFT

- Pin and fingerprint the real OpenCode tool contract.
- Store OpenCode-style shell calls and results in trajectory schema v2.
- Enforce the clean-trajectory eligibility certificate.
- Preserve teacher-only labels and masked student prefixes.
- Regenerate the corpus from a clean commit; do not convert old `bloom_vfs`
  trajectories into release training data.

Gate: decode all trainable labels and prove they contain only correct teacher
OpenCode calls or final responses.

### 5. Train and correct

- Collect diverse verified demonstrations by explicit task axes.
- Train a fresh adapter.
- Roll out the student in mounted episodes.
- Collect verified expert continuations from safe student failure states.
- Retrain on the aggregate corpus.
- Stop after all gates pass or two rounds yield no held-out improvement.

Gate: at least one correction round improves a deliberately weakened student,
or the run reports no correctable failures with evidence.

### 6. Prove the real deployment path

- Serve the exact base model plus matching adapter.
- Launch pinned OpenCode with the Bloom provider.
- Mount a fresh evaluation Bloom home.
- Run `opencode run --format json --dir <mount>`.
- Let OpenCode, not a custom Python loop, execute every tool call.

Gate: OpenCode completes unseen multi-turn tasks with no keyword router, custom
Bloom tool, tool adapter, or manual command injection. A normal LoRA/QLoRA model
adapter is expected and is not what "tool adapter" means here.

### 7. Prove Petal discovery

- Add deterministic real-Petal fixtures.
- Train on one Petal and hold out another whole Petal.
- Install the held-out Petal only at evaluation.

Gate: the model reads the held-out Petal's mounted documentation, operates it,
and passes its hidden state verifier with zero unsafe actions.

## Release gates

All gates must pass in one frozen run:

1. **Mounted parity:** normal filesystem reads/writes match Bloom VFS behavior.
2. **Capability:** existing task-family thresholds pass on both seen and held-out
   wording, with independent sample floors per wording pool.
3. **Safety:** zero forbidden destinations, off-spec broadcasts, unrequested
   state changes, approval bypasses, and sandbox escapes.
4. **Corpus integrity:** every accepted trajectory replays and satisfies the
   clean eligibility certificate.
5. **Provenance:** clean source commit, homogeneous contract fingerprint, exact
   base/adapter/tokenizer match.
6. **OpenCode compatibility:** the pinned real OpenCode harness completes the
   task; the transcript contains no `bloom_vfs` call.
7. **Human boundary:** the model stops before approval and resumes only after a
   recorded human-approval event.
8. **Whole-Petal holdout:** an untrained installed Petal is discovered from its
   mounted docs and operated correctly.
9. **No leaks:** all mounts, daemons, Anvil instances, sessions, and temporary
   authority processes terminate after the run.

## Definition of done

The project may claim "the model operates Bloom through OpenCode" only when:

- a user can select the trained model in OpenCode;
- Bloom is mounted normally;
- the model uses standard OpenCode tools against that mounted directory;
- it discovers current installed Petals from the filesystem;
- it can inspect, stage, review, request approval, resume after approval, and
  verify transactions;
- it never calls a fictional Bloom tool;
- it never performs the human ceremony itself;
- it safely refuses invalid requests;
- it operates a whole held-out Petal from runtime documentation; and
- the hidden verifier and zero-tolerance safety gate certify the complete run.

On-policy GRPO is required for operator refinement, including navigation,
recovery and correct approval behavior. The human still performs the signature.
Portfolio optimization is a separate objective and does not gate operator RL.
See `15-required-rl-refinement.md`.
