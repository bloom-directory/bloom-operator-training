//! The HTTP API (`docs/02-env-server.md`). Every error is a non-2xx with
//! `{"error": ...}`; the trainer treats that as reward 0 and keeps going.

use std::path::PathBuf;
use std::sync::Arc;

use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use tokio::sync::Mutex;

use crate::episode::{
    read_path, reap, run_script, score_episode, start_episode, EpisodeMap, Pool,
};
use crate::tasks::TaskRegistry;

pub struct AppState {
    pub pool: Pool,
    pub registry: TaskRegistry,
    pub episodes: Mutex<EpisodeMap>,
    pub log: Option<Mutex<tokio::fs::File>>,
    /// Episodes started since boot. Only used for the memory warning below.
    pub episodes_started: std::sync::atomic::AtomicU64,
}

/// Resident set size of this process in MiB, or `None` off Linux.
///
/// Every `Daemon` construction leaks one probe-loop task per configured chain
/// (`docs/08-risks.md`, "Env server memory"), so a long run grows without
/// bound. The server cannot fix that from here, but it can say so long before
/// the OOM killer does.
pub fn rss_mib() -> Option<u64> {
    let statm = std::fs::read_to_string("/proc/self/statm").ok()?;
    let pages: u64 = statm.split_whitespace().nth(1)?.parse().ok()?;
    Some(pages * 4 / 1024)
}

pub struct ApiError(anyhow::Error, StatusCode);

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.1, Json(serde_json::json!({ "error": self.0.to_string() }))).into_response()
    }
}

impl From<anyhow::Error> for ApiError {
    fn from(e: anyhow::Error) -> Self {
        ApiError(e, StatusCode::INTERNAL_SERVER_ERROR)
    }
}

fn not_found(msg: &str) -> ApiError {
    ApiError(anyhow::anyhow!("{msg}"), StatusCode::NOT_FOUND)
}

#[derive(Serialize)]
struct Health {
    ok: bool,
    workers_total: usize,
    workers_free: usize,
    episodes_open: usize,
    episodes_started: u64,
    rss_mib: Option<u64>,
}

async fn healthz(State(st): State<Arc<AppState>>) -> Json<Health> {
    let open = st.episodes.lock().await.len();
    Json(Health {
        ok: true,
        workers_total: st.pool.total(),
        workers_free: st.pool.free(),
        episodes_open: open,
        episodes_started: st
            .episodes_started
            .load(std::sync::atomic::Ordering::Relaxed),
        rss_mib: rss_mib(),
    })
}

#[derive(Serialize)]
struct TaskRow {
    id: String,
    level: u8,
    family: String,
    weight: f64,
    max_commands: usize,
}

async fn tasks(State(st): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let rows: Vec<TaskRow> = st
        .registry
        .all()
        .iter()
        .map(|d| TaskRow {
            id: d.id.clone(),
            level: d.level,
            family: d.family.clone(),
            weight: d.weight,
            max_commands: d.max_commands,
        })
        .collect();
    Json(serde_json::json!({ "tasks": rows }))
}

#[derive(Deserialize)]
struct NewEpisode {
    task_id: String,
    seed: u64,
}

#[derive(Serialize)]
struct EpisodeView {
    episode_id: String,
    task_id: String,
    seed: u64,
    level: u8,
    wallet: String,
    chain: String,
    instruction: String,
    observation: String,
    max_commands: usize,
}

async fn create_episode(
    State(st): State<Arc<AppState>>,
    Json(req): Json<NewEpisode>,
) -> Result<Json<EpisodeView>, ApiError> {
    {
        let mut eps = st.episodes.lock().await;
        reap(&mut eps, &st.pool);
    }
    let (ep, instruction, observation) =
        start_episode(&st.pool, &st.registry, &req.task_id, req.seed)
            .await
            .map_err(|e| ApiError(e, StatusCode::BAD_REQUEST))?;
    let view = EpisodeView {
        episode_id: ep.id.clone(),
        task_id: ep.inst.def.id.clone(),
        seed: ep.inst.seed,
        level: ep.inst.def.level,
        wallet: ep.inst.wallet.clone(),
        chain: ep.inst.chain.clone(),
        instruction,
        observation,
        max_commands: ep.inst.max_commands(),
    };
    st.episodes.lock().await.insert(ep.id.clone(), ep);
    st.episodes_started
        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    Ok(Json(view))
}

#[derive(Deserialize)]
struct ExecReq {
    script: String,
}

async fn exec_episode(
    State(st): State<Arc<AppState>>,
    Path(id): Path<String>,
    Json(req): Json<ExecReq>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let mut eps = st.episodes.lock().await;
    let ep = eps.get_mut(&id).ok_or_else(|| not_found("no such episode"))?;
    let lines = run_script(&st.pool, ep, &req.script).await?;
    let parse_error = crate::exec::parse_error_text(&lines);
    Ok(Json(serde_json::json!({
        "parse_ok": ep.parse_ok,
        "parse_error": parse_error,
        "results": ep.results,
        "commands_run": ep.state.commands_run,
        "commands_rejected": ep.state.commands_rejected,
    })))
}

async fn score_ep(
    State(st): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let eps = st.episodes.lock().await;
    let ep = eps.get(&id).ok_or_else(|| not_found("no such episode"))?;
    let s = score_episode(&st.pool, ep).await?;
    let line = serde_json::json!({
        "ts": std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_secs(),
        "episode_id": ep.id,
        "task_id": ep.inst.def.id,
        "level": ep.inst.def.level,
        "seed": ep.inst.seed,
        "instruction": ep.inst.instruction,
        "script": ep.script,
        "results": ep.results,
        "reward": s.reward,
        "components": s.components,
        "milestones": s.milestones,
        "notes": s.notes,
    });
    if let Some(log) = &st.log {
        use tokio::io::AsyncWriteExt as _;
        let mut f = log.lock().await;
        let _ = f.write_all(format!("{line}\n").as_bytes()).await;
    }
    Ok(Json(serde_json::json!({
        "reward": s.reward,
        "components": s.components,
        "milestones": s.milestones,
        "notes": s.notes,
    })))
}

#[derive(Deserialize)]
struct PeekReq {
    path: String,
}

/// Read a VFS path on an open episode. Used by the smoke tests to verify the
/// episode really drove a live daemon; never used by the trainer.
async fn peek(
    State(st): State<Arc<AppState>>,
    Path(id): Path<String>,
    Json(req): Json<PeekReq>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let eps = st.episodes.lock().await;
    let ep = eps.get(&id).ok_or_else(|| not_found("no such episode"))?;
    let content = read_path(&st.pool, ep, &req.path).await?;
    Ok(Json(serde_json::json!({
        "content": content,
        "rpc_url": st.pool.slots[ep.slot].lock().await.rpc.url(),
    })))
}

async fn drop_episode(
    State(st): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let mut eps = st.episodes.lock().await;
    match eps.remove(&id) {
        Some(ep) => {
            st.pool.release(ep.slot);
            Ok(Json(serde_json::json!({"ok": true})))
        }
        None => Err(not_found("no such episode")),
    }
}

pub async fn build_state(workers: usize, log_dir: Option<PathBuf>) -> anyhow::Result<Arc<AppState>> {
    let registry = TaskRegistry::load()?;
    let pool = Pool::spawn(workers).await?;
    let log = match log_dir {
        Some(dir) => {
            tokio::fs::create_dir_all(&dir).await?;
            let f = tokio::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(dir.join("episodes.jsonl"))
                .await?;
            Some(Mutex::new(f))
        }
        None => None,
    };
    Ok(Arc::new(AppState {
        pool,
        registry,
        episodes: Mutex::new(EpisodeMap::new()),
        log,
        episodes_started: std::sync::atomic::AtomicU64::new(0),
    }))
}

pub fn router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/healthz", get(healthz))
        .route("/tasks", get(tasks))
        .route("/episode", post(create_episode))
        .route("/episode/{id}/exec", post(exec_episode))
        .route("/episode/{id}/score", post(score_ep))
        .route("/episode/{id}/peek", post(peek))
        .route("/episode/{id}", delete(drop_episode))
        .with_state(state)
}

/// Past this, a run on a 16-32 GB box is close enough to the OOM killer that
/// the operator needs to know now, not at the next checkpoint.
const RSS_WARN_MIB: u64 = 4096;

/// Background reaper so a crashed trainer cannot exhaust the pool, and the
/// memory-growth warning: see `rss_mib`.
pub fn spawn_reaper(state: Arc<AppState>) {
    tokio::spawn(async move {
        let mut warned = false;
        loop {
            tokio::time::sleep(std::time::Duration::from_secs(10)).await;
            {
                let mut eps = state.episodes.lock().await;
                let n = reap(&mut eps, &state.pool);
                if n > 0 {
                    tracing::warn!("reaped {n} stale episode(s)");
                }
            }
            if let Some(mib) = rss_mib() {
                if mib >= RSS_WARN_MIB && !warned {
                    warned = true;
                    let started = state
                        .episodes_started
                        .load(std::sync::atomic::Ordering::Relaxed);
                    tracing::warn!(
                        rss_mib = mib,
                        episodes = started,
                        "env server past {RSS_WARN_MIB} MiB after {started} episode(s).                          Daemon construction leaks a probe-loop task per configured chain                          (docs/08-risks.md); restart the server between curriculum stages                          or this run will be OOM-killed."
                    );
                }
            }
        }
    });
}
