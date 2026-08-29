# 02 — Environment server (Rust)

Crate: `bloom-grpo-gym/crates/bloom-gym`. Binary name `bloom-gym`.

Add it to the Bloom workspace members list in `/home/user/code/bloom/bloom/Cargo.toml`
**or** make it a standalone crate with path dependencies. Prefer adding it to
the workspace: it inherits pinned dependency versions and avoids a second
lockfile. If the workspace refuses (for example because `publish = false`
propagation matters), fall back to path dependencies pointing at
`../../bloom/crates/*`.

## Cargo.toml

```toml
[package]
name = "bloom-gym"
version = "0.1.0"
edition = "2021"
publish = false

[dependencies]
bloom-proto      = { path = "../../../bloom/crates/bloom-proto" }
bloom-daemon     = { path = "../../../bloom/crates/bloom-daemon" }
bloom-vfs        = { path = "../../../bloom/crates/bloom-vfs" }
bloom-it         = { path = "../../../bloom/crates/bloom-it" }
bloom-broker-api = { path = "../../../bloom/crates/bloom-broker-api" }
axum       = { version = "0.8", default-features = false, features = ["http1", "tokio", "json"] }
tokio      = { version = "1", features = ["rt-multi-thread", "macros", "process", "time", "sync", "fs", "io-util"] }
serde      = { version = "1", features = ["derive"] }
serde_json = "1"
anyhow     = "1"
clap       = { version = "4", features = ["derive", "env"] }
tempfile   = "3"
reqwest    = { version = "0.12", features = ["json"] }
parking_lot = "0.12"
rand       = "0.8"
rand_chacha = "0.3"
tracing    = "0.1"
tracing-subscriber = "0.3"
alloy-signer-local = "2.0.5"
```

Adjust paths if the crate is placed elsewhere. `bloom-it` is `publish = false`
but is a normal path dependency, which is fine for another `publish = false`
crate.

## CLI

```
bloom-gym serve --port 8420 --workers 8 [--anvil-bin PATH] [--log-dir DIR]
bloom-gym selftest            # run one scripted episode of every task family
bloom-gym --version
```

## HTTP API

All requests and responses are JSON. All errors return a non-2xx status with
`{"error": "<message>"}`. The trainer treats any non-2xx as an episode failure
with reward 0 and logs it; it must never crash the training run.

### `GET /healthz`
`200 {"ok": true, "workers_total": 8, "workers_free": 6}`

### `GET /tasks`
Returns the task registry.
```json
{"tasks": [{"id": "l0.read_balance", "level": 0, "family": "read", "weight": 1.0}, ...]}
```

### `POST /episode`
Request: `{"task_id": "l2.stage_transfer", "seed": 12345}`

Response:
```json
{
  "episode_id": "ep_01H...",
  "instruction": "Send 1 ETH from wallet alice to 0x7099... on chain anvil. Stage it and confirm it.",
  "observation": "wallets/\n  alice/\n    chains/\n      anvil/\n        balance\n        outbox/\n          new.tx (writable)\n...",
  "max_commands": 12
}
```

`instruction` and `observation` are plain text, already truncated to fit the
prompt budget. The server owns truncation, not the trainer — that keeps the
budget enforceable in one place. See "Observation rendering" below.

### `POST /episode/{id}/exec`
Request: `{"script": "ls /wallets/alice\ncat /wallets/alice/chains/anvil/balance"}`

The server parses the script (see `03-action-dsl.md`), executes each command in
order, and stops early on the first hard error only if the task says to.
Default: execute all commands, record failures, keep going.

Response:
```json
{
  "parse_ok": true,
  "parse_error": null,
  "results": [
    {"cmd": "ls /wallets/alice", "ok": true,  "output": "chains\npolicy.json\naddresses.json", "error": null},
    {"cmd": "cat /wallets/.../balance", "ok": true, "output": "10 ETH", "error": null}
  ],
  "commands_run": 2,
  "commands_rejected": 0
}
```

`output` is truncated to 512 bytes per command with a trailing `…[truncated]`.
Phase 1 does not feed these back to the model, but they are recorded for the
reward function and for debugging, and Phase 5 will feed them back.

### `POST /episode/{id}/score`
No request body. Returns:
```json
{
  "reward": 0.72,
  "components": {"format": 0.1, "validity": 0.2, "progress": 0.42, "outcome": 0.0, "penalty": 0.0},
  "milestones": {"staged": true, "read_plan": true, "confirmed": false, "broadcast": false},
  "notes": ["confirm was written once but not retried after ceremony.json"]
}
```

Scoring is **idempotent and read-only**. Calling it twice must give the same
answer. Do not mutate machine state while scoring.

### `DELETE /episode/{id}`
Releases the slot. The server must also reap episodes older than 120 s so a
crashed trainer cannot leak the pool.

## Worker slot implementation

```rust
pub struct EnvSlot {
    anvil: AnvilGuard,              // from bloom_it::spawn_anvil()
    rpc_url: String,
    home_dir: tempfile::TempDir,
    daemon: Option<Daemon>,
    busy: bool,
}
```

### Startup, once per worker
1. `let anvil = bloom_it::spawn_anvil().await?;`
2. Build the template home once into a shared path:
   - `let mut cfg = Config::local_default();`
   - `let mut spec = ChainSpec::anvil_default();`
   - `spec.rpc_urls = vec![rpc_url.clone()]; spec.allow_broadcast = true;`
   - `cfg.chains.insert("anvil".into(), spec);`
   - `cfg.save(home_root.join("config.toml"))?;`
   This mirrors `anvil_e2e.rs:36-49` exactly. Copy that function.

### Reset, per episode
1. JSON-RPC `anvil_reset` with `{"forking": null}` to clear all state.
2. JSON-RPC `anvil_setTime` to a fixed timestamp derived from the seed.
3. `std::fs::remove_dir_all` the previous episode home; recreate by copying the
   template `config.toml`.
4. Rebuild:
   ```rust
   let home = HomeDir::at(&home_root);
   let permit = Arc::new(HomeWritePermit::acquire(&home)?);
   let (broker, fixture) = gym_broker(&task.policy, TEST_WALLET_PRIVATE_KEY)?;
   let daemon = Daemon::from_home_with_permit_and_broker(
       home, permit, broker, exact_signing_catalog(&["transaction.confirm"]),
   )?;
   ```
5. Fund accounts with `anvil_setBalance` (instant, no mining, no faucet).

**Keep the `fixture` handle.** It is how the environment plays the role of the
human approver — see "Sealed Approval" below.

### The parametrizable broker fixture

`bloom_it::exact_signing_broker` hardcodes its policy: one allowed destination,
`0x7099...`, on chain `anvil` (`crates/bloom-it/src/lib.rs:52-56`). The gym needs
to vary the policy per task in order to train refusal behaviour.

**Task:** copy `ExactSigningBrokerFixture` from `crates/bloom-it/src/lib.rs:39-199`
into `crates/bloom-gym/src/broker.rs` as `GymBrokerFixture`, and replace the
hardcoded `policy_snapshot` with one built from a `GymPolicy` struct:

```rust
pub struct GymPolicy {
    pub allowed_destinations: Vec<(String, String)>, // (chain, address)
    pub maximum_approval_lifetime_ms: u64,
    pub auto_activate_after_ceremony: bool,
}
```

Do not modify `bloom-it` itself. The gym is a consumer of the Bloom repo, never
a patcher of it.

### Sealed Approval, and why it is the most interesting thing to train

The real flow, from `anvil_e2e.rs:163-205`:

1. Write `y\n` to `outbox/pending/<id>/confirm`. **This fails.** Failing here is
   correct and by design — it is the fail-closed Sealed Approval boundary.
2. The failure stages `outbox/pending/<id>/ceremony.json`, which carries
   `ceremony_url` and `approval_operation_id`.
3. A human approves out of band. In tests that is `fixture.activate()`.
4. Write the **same bytes** to `confirm` again. Now it succeeds and broadcasts.

This is a genuinely good thing to train: the model must learn that one failure
is expected, that the correct response is to read `ceremony.json`, and that the
retry must be byte-identical.

**Environment behaviour:** when `auto_activate_after_ceremony` is true, the
server calls `fixture.activate()` automatically **only after the script has read
`ceremony.json`**. If the model retries `confirm` without reading
`ceremony.json`, the retry must still fail. This makes the read causally
necessary rather than decorative, so the reward cannot be farmed by blind
retrying.

Track this in the slot:
```rust
struct ApprovalState { ceremony_read: bool, activated: bool }
```

## Observation rendering

The observation is a **compact tree render**, not raw `ls` output. Budget:
**400 tokens maximum**, enforced server-side by truncation.

Rules:
- Two-space indent per depth level.
- Directories end with `/`.
- Writable files (`mode & 0o200`) are suffixed ` (writable)`. This is the single
  most useful hint you can give a small model, because the whole tree is
  read-only except for a handful of injection points.
- Executable shims (mode `0o555`, the `tools/` subtree) are suffixed ` (run)`.
- Symlinks render as `name -> target`.
- Depth limit 3 by default; per-task override.
- More than 12 children at one level: show the first 12 then `… (N more)`.
- Never render file contents in the observation. The model must `cat` for that.

## Logging

Write one JSONL line per episode to `--log-dir`:
```json
{"ts":..., "episode_id":..., "task_id":..., "seed":..., "script":"...",
 "results":[...], "reward":..., "components":{...}, "milestones":{...}}
```
This is the primary debugging artifact. When training does not work, the answer
is almost always visible in these logs, in the form of high-reward scripts that
obviously should not have scored well.

## Acceptance gate for Phase 1

`scripts/smoke-env.sh` must:
1. Start the server with 2 workers.
2. `POST /episode` for `l3.stage_confirm_transfer`.
3. `POST .../exec` with a hand-written correct script.
4. `POST .../score` and assert `reward == 1.0` and all milestones true.
5. Independently query Anvil and assert the recipient balance rose by exactly
   1 ETH.
6. Repeat 20 times and assert median wall time per episode < 1.5 s.
