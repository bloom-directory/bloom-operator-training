//! Episode lifecycle and the worker pool (`docs/01-architecture.md`).

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{anyhow, Result};
use bloom_vfs::handler::Handler as _;
use bloom_vfs::VfsPath;
use tokio::sync::{mpsc, Mutex};

use crate::dsl::{parse_script, Line};
use crate::env::EnvSlot;
use crate::exec::{execute, CmdResult, RunState};
use crate::obs::{render, ObsOptions};
use crate::score::{score, PreState, Score};
use crate::tasks::{TaskInstance, TaskRegistry};

pub const EPISODE_TTL: Duration = Duration::from_secs(120);
pub const ACQUIRE_TIMEOUT: Duration = Duration::from_secs(30);

pub struct Episode {
    pub id: String,
    pub slot: usize,
    pub inst: TaskInstance,
    pub pre: PreState,
    pub created: Instant,
    pub results: Vec<CmdResult>,
    pub state: RunState,
    pub parse_ok: bool,
    pub script: String,
    pub executed: bool,
}

pub struct Pool {
    pub slots: Vec<Arc<Mutex<EnvSlot>>>,
    free_tx: mpsc::UnboundedSender<usize>,
    free_rx: Mutex<mpsc::UnboundedReceiver<usize>>,
    free_count: AtomicU64,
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
        Ok(Self {
            slots,
            free_tx,
            free_rx: Mutex::new(free_rx),
            free_count: AtomicU64::new(workers as u64),
        })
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
    let inst = registry.generate(task_id, seed)?;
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
                results: Vec::new(),
                state: RunState::default(),
                parse_ok: false,
                script: String::new(),
                executed: false,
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
    slot.reset(
        &inst.wallet,
        &inst.chain,
        inst.policy.clone(),
        inst.block_time(),
    )
    .await?;

    let rpc = slot.rpc.clone();
    let machine = slot.machine()?;

    if inst.fund_wallet_wei > 0 {
        rpc.set_balance(&machine.wallet_address, inst.fund_wallet_wei)
            .await?;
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
            "value": format!("{eth} eth"),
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
    let observation = render(
        machine.vfs(),
        &inst.observation_root,
        &ObsOptions {
            depth: inst.def.observation_depth,
            ..Default::default()
        },
    )
    .await;
    Ok((pre, inst.instruction.clone(), observation))
}

pub async fn run_script(pool: &Pool, ep: &mut Episode, script: &str) -> Result<Vec<Line>> {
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

pub type EpisodeMap = HashMap<String, Episode>;

/// Reap episodes a crashed trainer never released, so the pool cannot leak.
pub fn reap(episodes: &mut EpisodeMap, pool: &Pool) -> usize {
    let stale: Vec<String> = episodes
        .iter()
        .filter(|(_, e)| e.created.elapsed() > EPISODE_TTL)
        .map(|(id, _)| id.clone())
        .collect();
    for id in &stale {
        if let Some(e) = episodes.remove(id) {
            pool.release(e.slot);
        }
    }
    stale.len()
}

/// The pending ids currently in this episode's outbox. Reference scripts need
/// them because the daemon, not the seed, allocates them.
pub async fn list_pending(pool: &Pool, ep: &Episode) -> Result<Vec<String>> {
    let slot = pool.slots[ep.slot].lock().await;
    let machine = slot.machine()?;
    let p = VfsPath::parse(&format!("{}/pending", ep.inst.outbox()))
        .map_err(|e| anyhow!("{e}"))?;
    Ok(machine
        .vfs()
        .list(&p)
        .await
        .map(|v| v.into_iter().map(|e| e.name).collect())
        .unwrap_or_default())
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
