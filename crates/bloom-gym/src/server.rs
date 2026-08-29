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
}

async fn healthz(State(st): State<Arc<AppState>>) -> Json<Health> {
    let open = st.episodes.lock().await.len();
    Json(Health {
        ok: true,
        workers_total: st.pool.total(),
        workers_free: st.pool.free(),
        episodes_open: open,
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

/// Background reaper so a crashed trainer cannot exhaust the pool.
pub fn spawn_reaper(state: Arc<AppState>) {
    tokio::spawn(async move {
        loop {
            tokio::time::sleep(std::time::Duration::from_secs(10)).await;
            let mut eps = state.episodes.lock().await;
            let n = reap(&mut eps, &state.pool);
            if n > 0 {
                tracing::warn!("reaped {n} stale episode(s)");
            }
        }
    });
}
