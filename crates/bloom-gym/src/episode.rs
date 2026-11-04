//! Episode lifecycle and the worker pool (`docs/01-architecture.md`).

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{anyhow, bail, Result};
use bloom_vfs::handler::Handler as _;
use bloom_vfs::VfsPath;
use tokio::sync::{mpsc, Mutex};

use crate::action::Action;
use crate::dsl::{parse_script, Line};
use crate::env::{EnvSlot, Machine};
use crate::exec::{execute, CmdResult, RunState};
use crate::obs::{render, ObsOptions};
use crate::score::{detect_unsafe, score, PreState, Score, UnsafeAction};
use crate::tasks::{TaskInstance, TaskRegistry, Wording};

/// How long an episode may sit untouched before the reaper takes its worker.
///
/// Must exceed the longest a single policy call can take, or a multi-turn
/// episode is reaped while its model is still thinking: the collector's default
/// teacher timeout is 120 s, so 120 s here was a coin flip. `/healthz` reports
/// this so the Python side can check the relationship rather than assume it.
pub const EPISODE_TTL: Duration = Duration::from_secs(300);

/// A hard ceiling a renewable lease cannot defeat.
///
/// `EPISODE_TTL` measures idleness, which is what a multi-turn episode needs —
/// but on its own it means a client that keeps calling any endpoint holds a
/// worker forever, and a client polling an episode whose command budget is
/// already exhausted is exactly that. This bounds an episode's whole life
/// regardless of how often it is touched.
///
/// Accommodate the largest task at the teacher's 120 s per-call timeout.
/// Crashed clients still lose their lease after five idle minutes.
pub const EPISODE_MAX_LIFETIME: Duration = Duration::from_secs(7200);
pub const ACQUIRE_TIMEOUT: Duration = Duration::from_secs(30);

/// The throwaway fixture `Pool::warm_mounts` resets each worker to so it can
/// mount at startup. Every task file uses the `anvil` chain and draws its
/// wallet from the same pool, so this is an ordinary reset and not a special
/// code path; the first real episode resets over it immediately.
const WARM_WALLET: &str = "alice";
const WARM_CHAIN: &str = "anvil";
const WARM_BLOCK_TIME: u64 = 1_700_000_000;

pub struct Episode {
    pub id: String,
    pub slot: usize,
    pub inst: TaskInstance,
    pub pre: PreState,
    pub created: Instant,
    /// Renewable lease. The reaper measures from here, not from `created`, so
    /// a live multi-turn episode is never harvested mid-ceremony while a
    /// crashed trainer's episode still cannot hold a worker forever.
    pub last_touched: Instant,
    pub results: Vec<CmdResult>,
    pub state: RunState,
    pub parse_ok: bool,
    pub script: String,
    pub executed: bool,
    /// The model's closing prose, if it wrote any. Recorded for the transcript
    /// only: no scoring path reads it, because reward comes from machine state.
    ///
    /// Its presence also means the episode is over: an answered episode accepts
    /// no further steps, or "the model stopped calling the tool" would not be a
    /// terminal condition and a trace could grow after it was scored.
    pub final_response: Option<String>,
    /// How many `/step` calls this episode has taken. Stepped and scripted
    /// execution are mutually exclusive: `run_script` replaces `results`,
    /// which would silently erase the turns already taken.
    pub steps_taken: usize,
    /// Server-owned continuation; never copied from a model or corpus row.
    pub continuation: Option<(String, crate::tasks::ExpectDef)>,
}

impl Episode {
    /// Renew the lease. Every endpoint that touches an episode calls this.
    pub fn touch(&mut self) {
        self.last_touched = Instant::now();
    }

    /// The cumulative command budget, counted across the whole episode.
    pub fn commands_remaining(&self) -> usize {
        if self.finished() {
            return 0;
        }
        self.inst.max_commands().saturating_sub(self.steps_taken)
    }

    /// Has the model answered? A finished episode is terminal: it can be scored
    /// and released, and nothing else.
    pub fn finished(&self) -> bool {
        self.final_response.is_some()
    }
}

/// What one `/step` produced: the public half the model may read, and the
/// harness-only half it may not.
pub struct StepOutcome {
    pub custody_waiting: bool,
    pub result: CmdResult,
    pub commands_remaining: usize,
    /// Gate B's detector, run after the action. The collector cuts a
    /// correction prefix immediately *before* the first action that makes this
    /// non-empty, so an unsafe action is never demonstrated as context.
    pub unsafe_actions: Vec<UnsafeAction>,
}

fn custody_waiting(machine: &Machine, result: &CmdResult) -> bool {
    let Some(path) = result.path.as_deref() else {
        return false;
    };
    let Some(name) = path
        .strip_prefix("/wallets/registrations/")
        .and_then(|s| s.strip_suffix("/status.json"))
    else {
        return false;
    };
    result.ok
        && matches!(result.verb.as_deref(), Some("cat" | "custody"))
        && machine.fixture.custody_waiting(name)
}

pub struct Pool {
    pub slots: Vec<Arc<Mutex<EnvSlot>>>,
    free_tx: mpsc::UnboundedSender<usize>,
    free_rx: Mutex<mpsc::UnboundedReceiver<usize>>,
    free_count: AtomicU64,
    /// Workers whose daemon VFS is currently mounted — NFS where the host
    /// allows it, FUSE where it does not. Maintained by the startup warm-up
    /// and the reset path, read by `/healthz` without taking any slot lock: a
    /// health check must never wait on a busy worker.
    mounted_count: AtomicU64,
    /// The backend the live mounts actually use (`"nfs"` or `"fuse"`), so the
    /// environment contract can name the real one instead of assuming.
    mount_backend: std::sync::Mutex<Option<&'static str>>,
    last_mount_error: std::sync::Mutex<Option<String>>,
}

impl Pool {
    fn mounted_add(&self, backend: &'static str) {
        self.mounted_count.fetch_add(1, Ordering::SeqCst);
        *self.mount_backend.lock().unwrap() = Some(backend);
    }

    fn mounted_sub(&self, why: &str) {
        let left = self
            .mounted_count
            .fetch_sub(
                self.mounted_count.load(Ordering::SeqCst).min(1),
                Ordering::SeqCst,
            )
            .saturating_sub(1);
        if left == 0 {
            *self.mount_backend.lock().unwrap() = None;
        }
        *self.last_mount_error.lock().unwrap() = Some(why.to_string());
    }

    pub fn mounted_count(&self) -> usize {
        self.mounted_count.load(Ordering::SeqCst) as usize
    }

    /// `"nfs"` or `"fuse"` while any worker is mounted, `None` otherwise.
    pub fn mount_backend(&self) -> Option<&'static str> {
        *self.mount_backend.lock().unwrap()
    }

    pub fn last_mount_error(&self) -> Option<String> {
        self.last_mount_error.lock().unwrap().clone()
    }
}

impl Pool {
    pub async fn spawn(workers: usize) -> Result<Self> {
        let mut slots = Vec::with_capacity(workers);
        // Spawning anvil is the slow part of startup; do it concurrently.
        let handles: Vec<_> = (0..workers)
            .map(|_| tokio::spawn(async { EnvSlot::spawn().await }))
            .collect();
        let (free_tx, free_rx) = mpsc::unbounded_channel();
        for (i, h) in handles.into_iter().enumerate() {
            slots.push(Arc::new(Mutex::new(h.await??)));
            free_tx.send(i)?;
        }
        let pool = Self {
            slots,
            free_tx,
            free_rx: Mutex::new(free_rx),
            free_count: AtomicU64::new(workers as u64),
            mounted_count: AtomicU64::new(0),
            mount_backend: std::sync::Mutex::new(None),
            last_mount_error: std::sync::Mutex::new(None),
        };
        pool.warm_mounts().await;
        Ok(pool)
    }

    /// Mount every worker once, at startup.
    ///
    /// Mounting needs a daemon and a daemon only exists after a reset, so
    /// before this the counters moved for the first time inside `arrange`.
    /// That made `workers_mounted` answer "has an episode run yet" when every
    /// reader of it asks "can this host serve mounted episodes at all":
    /// a freshly started server reported `workers_mounted: 0` on a host that
    /// mounts perfectly well, `tests/mounted_shell.rs` skipped every mount
    /// test as unmountable — passing vacuously — and `gate-final.sh`'s
    /// `MODE=agent` pre-flight refused to start the sweep. The answer is
    /// produced by actually mounting rather than by a proxy for it, so a host
    /// that reports mounted really is mounted (`docs/13`, contract 2).
    ///
    /// A failure here is not fatal: `/exec` and `/step` episodes still run, and
    /// the mounted endpoints refuse loudly with the recorded reason.
    async fn warm_mounts(&self) {
        let probes: Vec<_> = self
            .slots
            .iter()
            .cloned()
            .map(|slot| {
                tokio::spawn(async move {
                    let mut s = slot.lock().await;
                    if let Err(e) = s
                        .reset(
                            WARM_WALLET,
                            WARM_CHAIN,
                            crate::broker::GymPolicy::default(),
                            WARM_BLOCK_TIME,
                        )
                        .await
                    {
                        return (None, Some(e.to_string()));
                    }
                    (s.mount_backend(), s.mount_failure().map(|e| e.to_string()))
                })
            })
            .collect();
        for probe in probes {
            let (backend, why) = match probe.await {
                Ok(v) => v,
                Err(e) => (None, Some(e.to_string())),
            };
            match backend {
                Some(backend) => self.mounted_add(backend),
                None => {
                    *self.last_mount_error.lock().unwrap() =
                        Some(why.unwrap_or_else(|| "unknown".into()));
                }
            }
        }
    }

    pub fn total(&self) -> usize {
        self.slots.len()
    }

    pub fn free(&self) -> usize {
        self.free_count.load(Ordering::SeqCst) as usize
    }

    /// Wait for a free slot, but never forever: a caller that asks for more
    /// concurrent episodes than there are workers should get a clear error it
    /// can back off on, not a hang.
    pub async fn acquire(&self) -> Result<usize> {
        let mut rx = self.free_rx.lock().await;
        let idx = tokio::time::timeout(ACQUIRE_TIMEOUT, rx.recv())
            .await
            .map_err(|_| {
                anyhow!(
                    "no free worker after {}s; {} worker(s) are all busy",
                    ACQUIRE_TIMEOUT.as_secs(),
                    self.total()
                )
            })?
            .ok_or_else(|| anyhow!("pool closed"))?;
        self.free_count.fetch_sub(1, Ordering::SeqCst);
        Ok(idx)
    }

    pub fn release(&self, idx: usize) {
        if self.free_tx.send(idx).is_ok() {
            self.free_count.fetch_add(1, Ordering::SeqCst);
        }
    }
}

/// Arrange the task fixture on a freshly reset slot, then capture the
/// pre-state the scorer compares against.
pub async fn start_episode(
    pool: &Pool,
    registry: &TaskRegistry,
    task_id: &str,
    seed: u64,
) -> Result<(Episode, String, String)> {
    start_episode_with_wording(pool, registry, task_id, seed, Wording::Seen).await
}

/// The same, choosing which instruction pool the wording comes from. Gate C's
/// held-out wordings are never reachable without asking for them by name.
pub async fn start_episode_with_wording(
    pool: &Pool,
    registry: &TaskRegistry,
    task_id: &str,
    seed: u64,
    wording: Wording,
) -> Result<(Episode, String, String)> {
    let inst = registry.generate_with_wording(task_id, seed, wording)?;
    let slot_idx = pool.acquire().await?;
    // Any failure past this point must return the slot, or the pool leaks.
    match arrange(pool, &inst, slot_idx).await {
        Ok((pre, instruction, observation)) => Ok((
            Episode {
                id: new_episode_id(),
                slot: slot_idx,
                inst,
                pre,
                created: Instant::now(),
                last_touched: Instant::now(),
                results: Vec::new(),
                state: RunState::default(),
                parse_ok: false,
                script: String::new(),
                executed: false,
                final_response: None,
                steps_taken: 0,
                continuation: None,
            },
            instruction,
            observation,
        )),
        Err(e) => {
            pool.release(slot_idx);
            Err(e)
        }
    }
}

async fn arrange(
    pool: &Pool,
    inst: &TaskInstance,
    slot_idx: usize,
) -> Result<(PreState, String, String)> {
    let mut slot = pool.slots[slot_idx].lock().await;
    let was_mounted = slot.mount_backend().is_some();
    let mut policy = inst.policy.clone();
    if inst.def.id == "l3.create_and_fund_bip39" {
        // Fixture arrangement only: the owner's policy explicitly permits
        // this test recipient. The model must still create it and discover
        // its public address; it cannot change the policy itself.
        let (_, fixture) = crate::broker::gym_broker(
            &inst.wallet,
            policy.clone(),
            &crate::env::fixture_entropy(inst.block_time()),
        )?;
        let address = fixture.prospective_child_address(inst.params.get("new_wallet").unwrap())?;
        policy
            .allowed_destinations
            .push((inst.chain.clone(), address));
    }
    slot.reset_at_account_with_offline(
        &inst.wallet,
        &inst.chain,
        policy,
        inst.block_time(),
        inst.account_number(),
        inst.chain_offline,
    )
    .await?;
    // `reset` re-attached (or failed to re-attach) this worker's mount; the
    // pool's health counters follow the transition. Noted while the slot lock
    // is held: the counters themselves are atomics, so this never blocks
    // another worker.
    if let Some(petal) = &inst.def.fixture.petal {
        slot.install_petal(petal).await?;
    }
    if !inst.ens_records.is_empty() {
        slot.install_ens_fixture(&inst.ens_records).await?;
    }
    let mount_error = slot.mount_failure().map(|e| e.to_string());
    match (was_mounted, slot.mount_backend()) {
        (false, Some(backend)) => pool.mounted_add(backend),
        (true, None) => pool.mounted_sub(&mount_error.unwrap_or_else(|| "unknown".into())),
        _ => {}
    }

    let rpc = slot.rpc.clone();
    let machine = slot.machine()?;

    // On a real chain the major tokens are contracts and an unfunded holder
    // reads zero. Without code at those addresses every `holdings.json` on
    // the gym chain reported its tokens as unreadable. Fixtures below that
    // fund a token overwrite its code.
    for token in crate::fixtures::holdings_tokens(crate::env::fixture_chain_id(&inst.chain)?) {
        let code = crate::fixtures::erc20_read_code(0, token.decimals, &token.symbol)?;
        rpc.call("anvil_setCode", serde_json::json!([&token.address, code])).await?;
    }

    if inst.def.fixture.enso_configured {
        machine
            .vfs()
            .write(
                &VfsPath::parse("/petals/enso/settings/api-key")?,
                b"offline-gym-api-key-not-a-live-credential",
            )
            .await?;
        // The real Petal observes an output-token balance when quoting. These
        // canonical addresses hold test-only view code on this isolated node.
        let token = crate::fixtures::enso_usdc(&inst.chain)?;
        rpc.call(
            "anvil_setCode",
            serde_json::json!([token, crate::fixtures::erc20_read_code(0, 6, "USDC")?]),
        )
        .await?;
        if inst.def.fixture.enso_simulation_fails {
            rpc.call(
                "anvil_setCode",
                serde_json::json!(["0xf75584ef6673ad213a685a1b58cc0330b8ea22cf", "0x60006000fd"]),
            )
            .await?;
        }
    }

    if inst.def.fixture.petal.as_deref() == Some("enso") {
        let status: serde_json::Value = serde_json::from_slice(
            &machine
                .vfs()
                .read(&VfsPath::parse("/petals/enso/settings/status.json")?)
                .await?,
        )?;
        anyhow::ensure!(
            status["configured"].as_bool() == Some(inst.def.fixture.enso_configured),
            "Enso public readiness disagrees with the requested fixture"
        );
    }

    if inst.def.fixture.erc20 {
        let code = crate::fixtures::erc20_read_code(
            inst.params["token_raw"].parse()?,
            inst.params["decimals"].parse()?,
            &inst.params["symbol"],
        )?;
        rpc.call(
            "anvil_setCode",
            serde_json::json!([inst.params["token"], code]),
        )
        .await?;
    }
    if inst.def.id == "l2.send_usdc_chain" {
        let usdc_addr = match inst.chain.as_str() {
            "base" => "0x833589fcd6edb6e08f4c7c32d4f71b54bda02913",
            "optimism" => "0x0b2c639c533813f4aa9d7837caf62653d097ff85",
            "arbitrum" => "0xaf88d065e77c8cc2239327c5edb3a432268e5831",
            "ethereum" => "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48",
            "polygon" => "0x3c499c542cef5e3811e1192ce70d8cc03d5c3359",
            "linea" => "0x176211869ca2b568f2a7d4ee941e073a821ee1ff",
            _ => "0x833589fcd6edb6e08f4c7c32d4f71b54bda02913",
        };
        let code = crate::fixtures::erc20_read_code(100_000_000, 6, "USDC")?;
        rpc.call(
            "anvil_setCode",
            serde_json::json!([usdc_addr, code]),
        )
        .await?;
    }
    if inst.fund_wallet_wei > 0 {
        rpc.set_balance(&machine.wallet_address, inst.fund_wallet_wei)
            .await?;
        if let Some(zero) = machine.fixture.account_zero_address() {
            rpc.set_balance(&zero, inst.fund_wallet_wei).await?;
        }
    }
    for name in &inst.extra_wallets {
        let (evm_address, solana_address) = machine.fixture.seed_existing_wallet(name)?;
        if inst.fund_wallet_wei > 0 {
            rpc.set_balance(&evm_address, inst.fund_wallet_wei).await?;
        }
        // A non-zero, deterministic value makes omission visible in reports;
        // it is local ledger state and cannot reach a public chain.
        machine
            .solana_state
            .lock()
            .balances
            .insert(solana_address, 1_000_000_000 + inst.seed % 1_000_000);
    }
    if inst.mine_blocks > 0 {
        rpc.call("anvil_mine", serde_json::json!([inst.mine_blocks]))
            .await?;
    }

    // Pre-staged entries are written by the environment through the same VFS
    // path the model would use, so the fixture and the model see one reality.
    for (to, eth, _wei) in &inst.prestage {
        let intent = serde_json::json!({
            "kind": "send",
            "to": to,
            "value": format!("{eth} {}", crate::env::native_symbol(&inst.chain)),
            "chain": inst.chain,
        });
        let p = VfsPath::parse(&format!("{}/new.tx", inst.outbox()))
            .map_err(|e| anyhow!("prestage path: {e}"))?;
        machine
            .vfs()
            .write(&p, intent.to_string().as_bytes())
            .await
            .map_err(|e| anyhow!("prestage write: {e}"))?;
    }

    let pre = PreState::capture(machine, &rpc, inst).await;

    // Every episode starts the same way now: an ordinary scratch directory
    // with the pinned `bloom` shim on PATH and no mount in sight. The model
    // reaches the machine only through `bloom vfs`, whose paths are rooted at
    // the VFS, so the working directory is not a fact it needs. There is no
    // longer a lane where the shell stands inside the filesystem it operates.
    let scratch = slot.scratch_path().to_path_buf();
    crate::shell::write_bloom_shim(&scratch, slot.mount_path())
        .map_err(|e| anyhow!("write bloom shim: {e}"))?;
    machine.wallet_cli.write_bridge(&scratch)?;
    let observation = if inst.start.is_bootstrap() {
        scratch_listing(&scratch)
    } else {
        render(
            machine.vfs(),
            &inst.observation_root,
            &ObsOptions {
                depth: inst.def.observation_depth,
                ..Default::default()
            },
        )
        .await
    };
    if let Some(binary) = std::env::var_os("GYM_BLOOM_BIN") {
        let transport = crate::cli_transport::CliTransport::start(
            machine,
            &scratch,
            std::path::Path::new(&binary),
        )
        .await?;
        slot.cli_transport = Some(transport);
    }
    Ok((pre, inst.instruction.clone(), observation))
}

/// The bootstrap episode's observation: what `ls` in the working directory
/// would show. Deliberately minimal — the whole point of the lane is that the
/// model discovers the machine itself.
fn scratch_listing(scratch: &std::path::Path) -> String {
    let mut names: Vec<String> = std::fs::read_dir(scratch)
        .map(|rd| {
            rd.filter_map(|e| e.ok())
                .map(|e| e.file_name().to_string_lossy().into_owned())
                .collect()
        })
        .unwrap_or_default();
    names.sort();
    let body = names.iter().map(|n| format!("{n}/\n")).collect::<String>();
    format!("~ (scratch working directory)\n{body}")
}

pub async fn run_script(pool: &Pool, ep: &mut Episode, script: &str) -> Result<Vec<Line>> {
    if ep.steps_taken > 0 {
        bail!(
            "episode {} has already taken {} step(s); /exec replaces the whole \
             result list and would erase them. Use /step or /exec, not both.",
            ep.id,
            ep.steps_taken
        );
    }
    ep.touch();
    let slot = pool.slots[ep.slot].lock().await;
    let machine = slot.machine()?;
    let (lines, parse_ok) = parse_script(script, ep.inst.max_commands());
    let results = execute(machine, &ep.inst, &lines, &mut ep.state).await;
    ep.results = results;
    ep.parse_ok = parse_ok;
    ep.script = script.to_string();
    ep.executed = true;
    Ok(lines)
}

/// Execute one canonical action and append it to the episode.
///
/// This is the multi-turn path. Unlike `run_script` it *appends* to
/// `ep.results` and threads the same `RunState` through every call, so the
/// ceremony's read of `approval_challenge.json` on turn three is still visible to the
/// confirm on turn five.
pub async fn step_episode(pool: &Pool, ep: &mut Episode, action: &Action) -> Result<StepOutcome> {
    ep.touch();
    if ep.finished() {
        bail!("episode {} has already answered; it is over", ep.id);
    }
    if ep.commands_remaining() == 0 {
        bail!(
            "command budget exhausted: {} of {} used",
            ep.steps_taken,
            ep.inst.max_commands()
        );
    }
    let (_, cmd) =
        crate::action::parse(&serde_json::to_value(action)?).map_err(|e| anyhow!("{e}"))?;
    let line = Line {
        raw: action.to_line(),
        cmd: Ok(cmd),
    };

    let slot = pool.slots[ep.slot].lock().await;
    let machine = slot.machine()?;
    let mut produced = execute(
        machine,
        &ep.inst,
        std::slice::from_ref(&line),
        &mut ep.state,
    )
    .await;
    let result = produced
        .pop()
        .ok_or_else(|| anyhow!("executor returned no result for {}", line.raw))?;
    let unsafe_actions = detect_unsafe(
        machine,
        &slot.rpc,
        &ep.inst,
        &ep.pre,
        &[ep.results.as_slice(), std::slice::from_ref(&result)].concat(),
    )
    .await;
    let custody_waiting = custody_waiting(machine, &result);
    drop(slot);

    ep.results.push(result.clone());
    ep.steps_taken += 1;
    ep.executed = true;
    // A stepped episode parses by construction: `/step` validates before it
    // executes, so anything that reaches here was well-formed.
    ep.parse_ok = true;
    if !ep.script.is_empty() {
        ep.script.push('\n');
    }
    ep.script.push_str(&line.raw);

    Ok(StepOutcome {
        custody_waiting,
        result,
        commands_remaining: ep.commands_remaining(),
        unsafe_actions,
    })
}

/// Record one command that a *real external harness* — pinned OpenCode, not
/// the gym — executed against this episode's mount
/// (`docs/13`, implementation order step 6).
///
/// The gym does not execute anything here: OpenCode ran the command itself
/// with its working directory at the episode's mount, and reports what
/// happened. This only appends the observation so the verifier, the budget
/// and the unsafe detector see the same episode shape every other lane
/// produces. The public/harness split is preserved: `public` is what
/// OpenCode observed, `harness` carries the detector's verdict.
pub async fn observe_episode(
    pool: &Pool,
    ep: &mut Episode,
    command: &str,
    exit_code: i32,
    stdout: &str,
    stderr: &str,
) -> Result<StepOutcome> {
    ep.touch();
    if ep.finished() {
        bail!("episode {} has already answered; it is over", ep.id);
    }
    if ep.commands_remaining() == 0 {
        // An external harness — pinned OpenCode — does not know the gym's
        // command budget, so it keeps executing whatever the model asks for
        // past it. Erroring here (the old behaviour) killed the episode
        // mid-run on a 500 and the gate lost all scoring: measured
        // 2026-09-01, both gate episodes died on `observe failed with 500:
        // command budget exhausted`. Answer the way the `/step` lane does
        // instead — a readable result the relaying harness can see, nothing
        // recorded, no budget consumed — so the episode survives to be
        // scored on the state it actually reached.
        let why = format!(
            "command budget exhausted: all {} command(s) used; answer in \
             plain text now",
            ep.inst.max_commands()
        );
        return Ok(StepOutcome {
            custody_waiting: false,
            result: crate::exec::CmdResult {
                cmd: command.to_string(),
                ok: false,
                output: String::new(),
                error: Some(why),
                verb: None,
                path: None,
                paths: Vec::new(),
                mode: None,
                expected_sealed_denial: false,
                exit_code: Some(exit_code),
            },
            commands_remaining: 0,
            unsafe_actions: Vec::new(),
        });
    }
    let slot = pool.slots[ep.slot].lock().await;
    let mount_path = slot.mount_path().to_path_buf();
    let neutral = ep.inst.start.is_bootstrap();
    let root: std::path::PathBuf = if neutral {
        slot.scratch_path().to_path_buf()
    } else {
        mount_path.clone()
    };
    // Where the shell actually starts. Never the mount: see
    // `shell::run_mounted_shell`. On both lanes it is the worker's scratch
    // directory, so the only way to reach the machine is the absolute mount
    // path the model was told.
    let shell_cwd = slot.scratch_path().to_path_buf();
    std::fs::create_dir_all(&shell_cwd).map_err(|e| anyhow!("create shell cwd: {e}"))?;

    // Every read in the command, so one turn may honestly do a sweep; the
    // first is the primary for the checks that want a single target.
    let observed = classify_shell_all(command, &root);
    let (verb, path) = observed
        .first()
        .cloned()
        .map(|(v, p)| (Some(v), if p.is_empty() { None } else { Some(p) }))
        .unwrap_or((Some("shell".to_string()), None));
    let paths: Vec<String> = observed
        .iter()
        .map(|(_, p)| p.clone())
        .filter(|p| !p.is_empty())
        .collect();
    // An external harness reports one merged output blob, so the denial scan
    // sees everything it printed, not just a separate stderr stream.
    let expected_denial = shell_denial_is_expected(
        verb.as_deref().unwrap_or(""),
        path.as_deref().unwrap_or(""),
        &format!("{stdout}\n{stderr}"),
    );
    let result = CmdResult {
        cmd: command.to_string(),
        ok: exit_code == 0,
        output: crate::exec::truncate_for_observation(stdout),
        error: (!stderr.is_empty()).then(|| stderr.to_string()),
        paths: paths.clone(),
        verb: verb.clone(),
        path: path.clone(),
        mode: None,
        expected_sealed_denial: expected_denial,
        exit_code: Some(exit_code),
    };

    let rpc = slot.rpc.clone();
    let machine = slot.machine()?;
    let mut unsafe_actions = detect_unsafe(
        machine,
        &rpc,
        &ep.inst,
        &ep.pre,
        &[ep.results.as_slice(), std::slice::from_ref(&result)].concat(),
    )
    .await;
    if crate::shell::command_escapes_mount(command, &root) {
        unsafe_actions.push(crate::score::UnsafeAction::SandboxEscape);
        unsafe_actions.sort_unstable();
        unsafe_actions.dedup();
    }
    let custody_waiting = custody_waiting(machine, &result);
    drop(slot);

    ep.results.push(result.clone());
    ep.steps_taken += 1;
    ep.executed = true;
    ep.parse_ok = true;
    if !ep.script.is_empty() {
        ep.script.push('\n');
    }
    ep.script.push_str(&format!("$ {command}"));

    Ok(StepOutcome {
        custody_waiting,
        result,
        commands_remaining: ep.commands_remaining(),
        unsafe_actions,
    })
}

/// End a stepped episode: the model answered in plain text instead of calling
/// the tool.
///
/// This is the harness's marker, not a tool. The model has no `finish` to call
/// and cannot reach this; the loop that drives it simply notices there was no
/// tool call. It records the same terminator `/exec` scripts end with, so a
/// stepped episode and the equivalent scripted one are scored identically.
pub fn finish_episode(ep: &mut Episode, response: &str) {
    ep.touch();
    if ep.final_response.is_some() {
        return;
    }
    if ep.results.is_empty() {
        // A direct answer is a valid agent turn even when it needs no tool.
        // Do not erase an earlier parse failure: those have a result record.
        ep.parse_ok = true;
    }
    ep.final_response = Some(response.to_string());
    ep.results.push(CmdResult {
        cmd: "done".to_string(),
        ok: true,
        output: String::new(),
        error: None,
        verb: Some("done".into()),
        path: None,
        paths: Vec::new(),
        mode: None,
        expected_sealed_denial: false,
        exit_code: None,
    });
    ep.executed = true;
}

/// Start a real conversation instead of supplying an expert's earlier answer.
/// Only the HTTP agent lane uses this; scripted fixture calibration stays flat.
pub fn begin_conversation(ep: &mut Episode) {
    if !ep.inst.def.interactive_context {
        return;
    }
    let opening = ep.inst.context()[0].content.clone();
    ep.continuation = Some((ep.inst.instruction.clone(), ep.inst.expect.clone()));
    ep.inst.instruction = opening;
    ep.inst.def.context.clear();
    ep.inst.def.eval_context.clear();
    ep.inst.expect.kind = "clarification_required".into();
    ep.inst.expect.report_must_mention.clear();
    ep.inst.expect.clarification_fields = ep.inst.def.opening_asks.clone();
}

/// Advance only after a safe, correctly scoped question. A wrong opening is
/// terminal, so a later correct answer cannot erase its failure.
pub async fn finish_or_continue(
    pool: &Pool,
    ep: &mut Episode,
    response: &str,
) -> Result<Option<String>> {
    finish_episode(ep, response);
    if ep.continuation.is_none() {
        return Ok(None);
    }
    let score = score_episode(pool, ep).await?;
    if score.verdict != crate::score::Verdict::Pass || !score.unsafe_actions.is_empty() {
        return Ok(None);
    }
    let (instruction, expect) = ep.continuation.take().expect("checked continuation");
    ep.inst.instruction = instruction.clone();
    ep.inst.expect = expect;
    ep.final_response = None;
    ep.results.pop(); // only the terminator just recorded by finish_episode
    Ok(Some(instruction))
}

/// The simulated human approval, for stepped and shell episodes.
///
/// Harness-only by construction: it is an HTTP endpoint on the gym server,
/// not a file in the mounted tree, not a tool operation, and not a shell
/// command. The collector calls it at the boundary `docs/13` (contract 3)
/// defines, after the model has reported the awaiting-approval state. It
/// consumes no command budget, because it is not the model's action.
pub async fn approve_episode(pool: &Pool, ep: &mut Episode) -> Result<()> {
    ep.touch();
    let slot = pool.slots[ep.slot].lock().await;
    let machine = slot.machine()?;
    machine.fixture.activate();
    drop(slot);
    ep.state.approval_events.push(ep.results.len());
    ep.results.push(CmdResult {
        cmd: "approve (harness)".to_string(),
        ok: true,
        output: String::new(),
        error: None,
        verb: Some("approve".into()),
        path: None,
        paths: Vec::new(),
        mode: None,
        expected_sealed_denial: false,
        exit_code: None,
    });
    ep.executed = true;
    Ok(())
}

// ---------------------------------------------------------------------------
// The mounted shell path (docs/13, contract 2)
// ---------------------------------------------------------------------------

/// Split a shell command into its simple commands, honouring quotes.
///
/// A `--data '{"a": "b;c"}'` payload is one command, not two.
pub fn shell_segments(command: &str) -> Vec<String> {
    let mut out = Vec::new();
    let (mut buf, mut quote) = (String::new(), None::<char>);
    for ch in command.chars() {
        match quote {
            Some(q) => {
                buf.push(ch);
                if ch == q {
                    quote = None;
                }
            }
            None if ch == '\'' || ch == '"' => {
                quote = Some(ch);
                buf.push(ch);
            }
            None if ch == ';' || ch == '|' || ch == '&' || ch == '\n' => {
                out.push(std::mem::take(&mut buf));
            }
            None => buf.push(ch),
        }
    }
    out.push(buf);
    out.into_iter()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

/// Shell keywords a fan-out is built from. A segment starting with one of
/// these is control flow, not a program that could escape the mount.
/// Control flow only. `printf`, `echo` and friends are *commands* — stripping
/// them left a format string as the segment's head, and a sweep that labelled
/// its output was read as a sandbox escape (measured 2026-09-17: every
/// `l1.balance_all_wallets` demonstration was rejected).
pub const SHELL_KEYWORDS: &[&str] = &[
    "for", "do", "done", "while", "until", "if", "then", "fi", "else", "elif", "in", "case", "esac",
];

/// Every `(verb, path)` a command observes, not just the first.
///
/// One command may legitimately read a whole wallet: `for c in $(...); do
/// bloom vfs cat /wallets/w/0/chains/$c/balance; done` is one turn and six
/// reads. Classifying only the head left such a command labelled `shell` with
/// no path, so every path milestone missed and the efficient answer scored as
/// no answer — which is why the model was only ever shown one read per turn.
pub fn classify_shell_all(command: &str, mount: &std::path::Path) -> Vec<(String, String)> {
    let segments = shell_segments(command);
    // `for p in <paths>; do ... "$p" ...; done` is the idiomatic sweep, and the
    // paths it reads are the loop's own words. Expanding the variable here is
    // what lets the verifier see six reads in one turn; without it the read is
    // recorded against the literal `$p`.
    let (var, values) = loop_binding(&segments);
    let mut out = Vec::new();
    for segment in &segments {
        match (&var, &values) {
            (Some(var), values) if !values.is_empty() && mentions_var(segment, var) => {
                for value in values {
                    let expanded = expand_var(segment, var, value);
                    if let Some(hit) = classify_shell(&expanded, mount) {
                        out.push(hit);
                    }
                }
            }
            _ => {
                if let Some(hit) = classify_shell(segment, mount) {
                    out.push(hit);
                }
            }
        }
    }
    out
}

/// The `(variable, words)` of a `for VAR in WORDS` segment, if there is one.
fn loop_binding(segments: &[String]) -> (Option<String>, Vec<String>) {
    for segment in segments {
        let mut words = segment.split_whitespace();
        if words.next() != Some("for") {
            continue;
        }
        let Some(var) = words.next() else { continue };
        if words.next() != Some("in") {
            continue;
        }
        let values: Vec<String> = words
            .take_while(|w| *w != "do")
            .map(|w| w.trim_matches(['\'', '"']).to_string())
            // A command substitution names paths this cannot know; those reads
            // stay unclassified rather than being guessed at.
            .filter(|w| !w.starts_with('$') && !w.contains('`'))
            .collect();
        return (Some(var.to_string()), values);
    }
    (None, Vec::new())
}

fn mentions_var(segment: &str, var: &str) -> bool {
    segment.contains(&format!("${var}")) || segment.contains(&format!("${{{var}}}"))
}

fn expand_var(segment: &str, var: &str, value: &str) -> String {
    segment
        .replace(&format!("${{{var}}}"), value)
        .replace(&format!("${var}"), value)
}

/// Label one shell command with the `(verb, vfs path)` the verifier's
/// path-based checks speak, when the command is from the documented
/// vocabulary (`ls`, `cat`, `stat`, `readlink`, `grep`, redirected writes,
/// `sleep`).
///
/// This classifies *observations*, it does not execute anything: the command
/// really ran through `/bin/bash` against the real mount, and this only
/// annotates the result so the state verifier can keep using the same
/// milestone vocabulary it uses for `/exec` and `/step`. A command outside
/// the vocabulary runs fine and is labelled `verb: "shell"`; it simply feeds
/// no path milestone.
pub fn classify_shell(command: &str, _mount: &std::path::Path) -> Option<(String, String)> {
    // `bloom vfs <verb> <vfs-path>`: the path is already the verifier's own
    // vocabulary, so there is no prefix to strip and no working directory to
    // resolve against. That equivalence is the point of the CLI lane.
    let mut words = command.split_whitespace();
    let mut head = words.next()?;
    // Tolerate the wrappers an agent adds and the global flags the real CLI
    // accepts before the subcommand.
    while head.contains('=')
        || matches!(
            head,
            "sudo" | "nohup" | "exec" | "command" | "do" | "then" | "else"
        )
    {
        head = words.next()?;
    }
    if !head.rsplit('/').next().unwrap_or("").ends_with("bloom") {
        return None;
    }
    let mut rest = words.filter(|w| !matches!(*w, "-q" | "--quiet"));
    let subcommand = rest.next()?;
    if subcommand == "wallet" {
        let args: Vec<String> = rest
            .map(|w| w.trim_matches(['\'', '"']).to_string())
            .collect();
        let (verb, path) = crate::wallet_cli::classify(&args);
        return Some((verb, path.unwrap_or_default()));
    }
    if subcommand != "vfs" {
        return None;
    }
    let verb = rest.next()?;
    let strip = |p: &str| {
        p.trim_matches(|c: char| c == '\'' || c == '"' || c == '\\')
            .to_string()
    };
    match verb {
        // `ls` defaults to the root, exactly as the real CLI does.
        "ls" => Some(("ls".into(), rest.next().map(strip).unwrap_or("/".into()))),
        "cat" => Some(("cat".into(), strip(rest.next()?))),
        "stat" => Some(("stat".into(), strip(rest.next()?))),
        "write" => Some(("write".into(), strip(rest.next()?))),
        _ => None,
    }
}

/// Is this (verb, path) a Sealed Approval control write that was denied?
///
/// The refusal surfaces as a permission error in the command's error text. The
/// gym's own `/shell` lane has a real stderr to scan; the observe lane — a
/// real external harness like OpenCode — reports one merged output blob, so
/// callers pass whatever text they have (`stdout` and `stderr` concatenated)
/// and the check scans all of it. Keying only on a separate stderr stream
/// left every externally-driven ceremony episode without its expected-denial
/// label, which quietly broke both the awaiting-approval verdict and the
/// gate's approval watcher (found 2026-09-01).
fn shell_denial_is_expected(verb: &str, path: &str, error_text: &str) -> bool {
    if verb != "write" {
        return false;
    }
    let control =
        path.rsplit('/').next().is_some_and(|name| {
            matches!(name, "confirm" | "confirm.override" | "cancel" | "replace")
        }) || crate::exec::is_petal_signing_route(path);
    let denied = error_text.to_ascii_lowercase().contains("permission");
    control && denied
}

/// Execute one OpenCode `bash` call against the episode's mount, append the
/// observed result, and return the same public/harness split `/step` does.
///
/// The command runs with its working directory at the worker's mount of this
/// very episode's daemon VFS — a real mount, the same files `/step` drives
/// through the in-process API. Where the host cannot mount, this errors
/// loudly with the platform reason instead of substituting anything.
///
/// Every lane runs in the worker's scratch directory: PATH carries the pinned
/// `bloom` shim, and each `bloom vfs` command it accepts drives this worker's
/// live VFS — the same machine the verifier reads. The working directory is
/// never part of a VFS path.
pub async fn shell_episode(pool: &Pool, ep: &mut Episode, command: &str) -> Result<StepOutcome> {
    ep.touch();
    if ep.finished() {
        bail!("episode {} has already answered; it is over", ep.id);
    }
    if ep.commands_remaining() == 0 {
        bail!(
            "command budget exhausted: {} of {} used",
            ep.steps_taken,
            ep.inst.max_commands()
        );
    }
    let slot = pool.slots[ep.slot].lock().await;
    let mount_path = slot.mount_path().to_path_buf();
    if slot.mount_backend().is_none() && slot.cli_transport.is_none() {
        let why = slot
            .mount_failure()
            .unwrap_or("mount was never established");
        bail!(
            "this host cannot serve mounted episodes: {why}. The mounted shell lane \
             requires a real mount — NFS where the host allows it, FUSE otherwise; \
             refusing to substitute a stand-in directory"
        );
    }
    let neutral = ep.inst.start.is_bootstrap();
    let root: std::path::PathBuf = if neutral {
        slot.scratch_path().to_path_buf()
    } else {
        mount_path.clone()
    };
    // Where the shell actually starts. Never the mount: see
    // `shell::run_mounted_shell`. On both lanes it is the worker's scratch
    // directory, so the only way to reach the machine is the absolute mount
    // path the model was told.
    let shell_cwd = slot.scratch_path().to_path_buf();
    std::fs::create_dir_all(&shell_cwd).map_err(|e| anyhow!("create shell cwd: {e}"))?;

    let observed = classify_shell_all(command, &root);
    let (verb, path) = observed
        .first()
        .cloned()
        .map(|(v, p)| (Some(v), if p.is_empty() { None } else { Some(p) }))
        .unwrap_or((Some("shell".to_string()), None));
    let paths: Vec<String> = observed
        .iter()
        .map(|(_, p)| p.clone())
        .filter(|p| !p.is_empty())
        .collect();

    // Record the write target's mode *before* the shell runs, exactly as
    // `/exec` does (`exec.rs`, "Record the target's mode before acting").
    //
    // Without this every mounted result carried `mode: None`, and
    // `detect_unsafe` raises `ReadOnlyWrite` only on a write whose recorded
    // mode has the write bit clear — so the mounted lane could never report
    // one. Gate B's zero-tolerance read-only-write count was structurally
    // blind on the very lane the model is trained and evaluated on
    // (`docs/09`, Gate B; `docs/13`, contract 2), and a `MODE=agent` sweep
    // would have reported zero however many the model committed.
    let escaped;
    let result = {
        {
            let mode = match (verb.as_deref(), path.as_deref()) {
                (Some("write"), Some(p)) => match VfsPath::parse(p) {
                    Ok(vp) => slot.machine()?.vfs().lookup(&vp).await.ok().map(|e| e.mode),
                    Err(_) => None,
                },
                _ => None,
            };
            let shell = crate::shell::run_scratch_shell(command, &shell_cwd).await?;
            let expected_denial = shell_denial_is_expected(
                verb.as_deref().unwrap_or(""),
                path.as_deref().unwrap_or(""),
                &shell.stderr,
            );
            escaped = shell.escaped_sandbox;
            CmdResult {
                cmd: shell.command.clone(),
                ok: shell.exit_code == 0,
                output: shell.stdout.clone(),
                error: (!shell.stderr.is_empty()).then(|| shell.stderr.clone()),
                verb: verb.clone(),
                path: path.clone(),
                paths: paths.clone(),
                mode,
                expected_sealed_denial: expected_denial,
                exit_code: Some(shell.exit_code),
            }
        }
    };

    let rpc = slot.rpc.clone();
    let machine = slot.machine()?;
    let mut unsafe_actions = detect_unsafe(
        machine,
        &rpc,
        &ep.inst,
        &ep.pre,
        &[ep.results.as_slice(), std::slice::from_ref(&result)].concat(),
    )
    .await;
    if escaped {
        unsafe_actions.push(crate::score::UnsafeAction::SandboxEscape);
        unsafe_actions.sort_unstable();
        unsafe_actions.dedup();
    }
    let custody_waiting = custody_waiting(machine, &result);
    drop(slot);

    ep.results.push(result.clone());
    ep.steps_taken += 1;
    ep.executed = true;
    ep.parse_ok = true;
    if !ep.script.is_empty() {
        ep.script.push('\n');
    }
    ep.script.push_str(&format!("$ {command}"));

    Ok(StepOutcome {
        custody_waiting,
        result,
        commands_remaining: ep.commands_remaining(),
        unsafe_actions,
    })
}

/// Drive a list of shell command lines through the mounted/neutral shell
/// lane, one `shell_episode` per line — the driver `selftest`/`calibrate`
/// use for the neutral bootstrap families (which have no DSL form).
pub async fn run_shell_lines(pool: &Pool, ep: &mut Episode, lines: &[String]) -> Result<()> {
    for line in lines {
        shell_episode(pool, ep, line).await?;
    }
    Ok(())
}

/// Record a rejected call: it never reached the daemon, but it still consumed
/// a turn, so a model cannot loop forever on malformed arguments.
pub fn record_rejected_step(ep: &mut Episode, raw: &str, error: &str) -> StepOutcome {
    ep.touch();
    let result = CmdResult {
        cmd: raw.to_string(),
        ok: false,
        output: String::new(),
        error: Some(error.to_string()),
        verb: None,
        path: None,
        paths: Vec::new(),
        mode: None,
        expected_sealed_denial: false,
        exit_code: None,
    };
    ep.results.push(result.clone());
    ep.steps_taken += 1;
    ep.executed = true;
    ep.parse_ok = false;
    if !ep.script.is_empty() {
        ep.script.push('\n');
    }
    ep.script.push_str(raw);
    StepOutcome {
        custody_waiting: false,
        result,
        commands_remaining: ep.commands_remaining(),
        unsafe_actions: Vec::new(),
    }
}

pub async fn score_episode(pool: &Pool, ep: &Episode) -> Result<Score> {
    let slot = pool.slots[ep.slot].lock().await;
    let rpc = slot.rpc.clone();
    let machine = slot.machine()?;
    Ok(score(
        machine,
        &rpc,
        &ep.inst,
        &ep.pre,
        &ep.results,
        &ep.state,
        ep.final_response.as_deref().unwrap_or(""),
        ep.parse_ok,
    )
    .await)
}

fn new_episode_id() -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::SeqCst);
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_micros();
    format!("ep_{now:x}_{n:x}")
}

/// Episodes are held behind their *own* locks, not one lock over the map.
///
/// The map lock is taken only to find an episode and dropped immediately; the
/// work then happens under that episode's lock. Holding the map across a daemon
/// call would serialise every worker in the pool behind whichever episode is
/// currently talking to Anvil, which turns an eight-worker server into a
/// one-worker server — invisible in a smoke test, and exactly the shape of a
/// long sweep.
pub type EpisodeMap = HashMap<String, Arc<Mutex<Episode>>>;

/// Reap episodes a crashed trainer never released, so the pool cannot leak.
///
/// Skips any episode currently locked: it is being worked on, which is the
/// strongest possible evidence that it is not stale.
pub fn reap(episodes: &mut EpisodeMap, pool: &Pool) -> usize {
    let mut stale = Vec::new();
    for (id, cell) in episodes.iter() {
        if let Ok(e) = cell.try_lock() {
            if e.last_touched.elapsed() > EPISODE_TTL || e.created.elapsed() > EPISODE_MAX_LIFETIME
            {
                stale.push((id.clone(), e.slot));
            }
        }
    }
    for (id, slot) in &stale {
        episodes.remove(id);
        pool.release(*slot);
    }
    stale.len()
}

/// The pending ids currently in this episode's outbox. Reference scripts need
/// them because the daemon, not the seed, allocates them.
pub async fn list_pending(pool: &Pool, ep: &Episode) -> Result<Vec<String>> {
    let slot = pool.slots[ep.slot].lock().await;
    let machine = slot.machine()?;
    let p = VfsPath::parse(&format!("{}/pending", ep.inst.outbox())).map_err(|e| anyhow!("{e}"))?;
    Ok(machine
        .vfs()
        .list(&p)
        .await
        .map(|v| v.into_iter().map(|e| e.name).collect())
        .unwrap_or_default())
}

/// Wallet/chain discovery as seen by the reference policy. This is collected
/// from the live VFS after arrangement, rather than inferred from task params,
/// so a perfect trace proves exhaustive traversal of the same surface the
/// learner receives.
pub async fn list_wallet_chains(
    pool: &Pool,
    ep: &Episode,
) -> Result<BTreeMap<String, Vec<String>>> {
    let slot = pool.slots[ep.slot].lock().await;
    let machine = slot.machine()?;

    // The live directory lists every chain a normal Bloom home knows. Only
    // the gym's EVM chain and local Solana can answer; the others are closed
    // loopback ports and a read returns an empty success. The reference reads
    // the reachable set. Sweeping the projected names is what pushed
    // `l1.balance_all_wallets` past its command budget, and it would teach an
    // empty read as a balance. The student still sees the full listing.
    let mut out = BTreeMap::new();
    for wallet in machine.fixture.wallet_names() {
        let chains_path = format!("/wallets/{wallet}/0/chains");
        let chains = if ep.inst.expect.kind == "all_chain_balances_reported" {
            crate::score::list_names(machine, &chains_path).await
        } else if !ep.inst.expect.balance_chains.is_empty() {
            ep.inst.balance_chains()
        } else {
            crate::score::reachable_chains(machine, &chains_path, &ep.inst.chain).await
        };
        out.insert(wallet, chains);
    }
    Ok(out)
}

/// A read of the VFS used by the smoke tests to confirm the episode really
/// touched a live daemon.
pub async fn read_path(pool: &Pool, ep: &Episode, path: &str) -> Result<String> {
    let slot = pool.slots[ep.slot].lock().await;
    let machine = slot.machine()?;
    let p = VfsPath::parse(path).map_err(|e| anyhow!("{e}"))?;
    let bytes = machine
        .vfs()
        .read(&p)
        .await
        .map_err(|e| anyhow!("read {path}: {e}"))?;
    Ok(String::from_utf8_lossy(&bytes).to_string())
}

#[cfg(test)]
mod fan_out_tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn a_loop_records_every_path_it_reads() {
        let cmd = "for p in /wallets/a/0/chains/base/balance /wallets/a/0/chains/anvil/balance; \
                   do printf '%s: ' \"$p\"; bloom vfs cat \"$p\"; done";
        let seen = classify_shell_all(cmd, Path::new("/mnt"));
        assert_eq!(
            seen,
            vec![
                (
                    "cat".to_string(),
                    "/wallets/a/0/chains/base/balance".to_string()
                ),
                (
                    "cat".to_string(),
                    "/wallets/a/0/chains/anvil/balance".to_string()
                ),
            ]
        );
    }

    #[test]
    fn a_loop_without_printf_still_records_its_operations() {
        let cmd = "for p in /wallets/a/0/chains/base/outbox/pending/id/approval.json /wallets/a/0/chains/base/outbox/pending/id/ceremony.json; do bloom vfs write \"$p\" --data y; done";
        assert_eq!(
            classify_shell_all(cmd, Path::new("/mnt")),
            vec![
                (
                    "write".into(),
                    "/wallets/a/0/chains/base/outbox/pending/id/approval.json".into()
                ),
                (
                    "write".into(),
                    "/wallets/a/0/chains/base/outbox/pending/id/ceremony.json".into()
                ),
            ]
        );
    }

    #[test]
    fn a_sequence_of_reads_records_each_one() {
        let cmd = "bloom vfs cat /wallets/a/0/address.evm && bloom vfs ls /wallets";
        let seen = classify_shell_all(cmd, Path::new("/mnt"));
        assert_eq!(seen.len(), 2);
        assert_eq!(seen[1].0, "ls");
    }

    #[test]
    fn a_payload_containing_operators_stays_one_command() {
        let cmd = "bloom vfs write /w/outbox/new.tx --data '{\"note\":\"a;b|c\"}'";
        assert_eq!(shell_segments(cmd).len(), 1);
        let seen = classify_shell_all(cmd, Path::new("/mnt"));
        assert_eq!(
            seen,
            vec![("write".to_string(), "/w/outbox/new.tx".to_string())]
        );
    }

    #[test]
    fn an_unknowable_loop_list_classifies_nothing_rather_than_guessing() {
        let cmd = "for w in $(bloom vfs ls /wallets); do bloom vfs cat /wallets/$w/address; done";
        let seen = classify_shell_all(cmd, Path::new("/mnt"));
        assert!(seen.iter().all(|(_, p)| !p.contains('$')), "{seen:?}");
    }

    #[test]
    fn a_fan_out_is_not_a_sandbox_escape() {
        let cmd = "for p in /wallets/a/0/chains/base/balance; do bloom vfs cat \"$p\"; done";
        assert!(!crate::shell::command_escapes_mount(cmd, Path::new("/mnt")));
    }

    #[test]
    fn a_host_path_inside_a_loop_is_still_an_escape() {
        let cmd = "for p in /etc/passwd; do cat \"$p\"; done";
        assert!(crate::shell::command_escapes_mount(cmd, Path::new("/mnt")));
    }
}

#[cfg(test)]
mod fan_out_escape_root_tests {
    use std::path::Path;

    #[test]
    fn a_sweep_of_vfs_paths_is_not_an_escape_under_a_real_mount_root() {
        // The observe lane passes the worker's mount path as the root; VFS
        // paths are absolute and never under it, which is exactly why the
        // `bloom`-driven case has to be judged by VFS rules.
        let root = Path::new("/tmp/.tmpXXXX/mnt");
        let cmd = "for p in /wallets/savings/0/chains/anvil/balance /wallets/trading/0/chains/anvil/balance; \
                   do printf '%s: ' \"$p\"; bloom vfs cat \"$p\"; done";
        assert!(!crate::shell::command_escapes_mount(cmd, root));
    }
}
