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

use crate::action::{tool_schema, tool_schema_hash};
use crate::episode::{
    approve_episode, list_pending, observe_episode, read_path, reap, record_rejected_step,
    run_script, score_episode, shell_episode, start_episode_with_wording, step_episode, Episode,
    EpisodeMap, Pool, StepOutcome,
};
use crate::score::Score;
use crate::tasks::{FixtureProfile, TaskRegistry, Wording};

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
        (
            self.1,
            Json(serde_json::json!({ "error": self.0.to_string() })),
        )
            .into_response()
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

/// The handle for one episode, with the map lock released before any work.
///
/// Every endpoint goes through this. Holding the map lock across a daemon call
/// would serialise the whole pool behind one episode.
async fn episode_of(st: &AppState, id: &str) -> Result<Arc<Mutex<Episode>>, ApiError> {
    let eps = st.episodes.lock().await;
    eps.get(id)
        .cloned()
        .ok_or_else(|| not_found("no such episode"))
}

#[derive(Serialize)]
struct Health {
    ok: bool,
    workers_total: usize,
    workers_free: usize,
    episodes_open: usize,
    episodes_started: u64,
    rss_mib: Option<u64>,
    verifier_revision: String,
    /// Seconds an episode may sit untouched before it is reaped, and the
    /// absolute ceiling on its life. Published so a client can check that its
    /// own request timeout is shorter than the lease rather than assume it.
    episode_ttl_s: u64,
    episode_max_lifetime_s: u64,
    /// Workers whose daemon VFS is genuinely NFS-mounted right now, and the
    /// last mount failure seen. A host that cannot mount reports 0 here and
    /// the reason — the mounted lane refuses to run rather than fake itself.
    workers_mounted: usize,
    cli_transport_configured: bool,
    mount_error: Option<String>,
    opencode_version: &'static str,
    fixture_profile: &'static str,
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
        verifier_revision: verifier_revision(),
        episode_ttl_s: crate::episode::EPISODE_TTL.as_secs(),
        episode_max_lifetime_s: crate::episode::EPISODE_MAX_LIFETIME.as_secs(),
        workers_mounted: 0,
        cli_transport_configured: std::env::var_os("GYM_BLOOM_BIN").is_some(),
        mount_error: None,
        opencode_version: crate::shell::OPENCODE_VERSION,
        fixture_profile: st.registry.fixture_profile().as_str(),
    })
}

#[derive(Serialize)]
struct TaskRow {
    id: String,
    level: u8,
    family: String,
    weight: f64,
    train: bool,
    max_commands: usize,
    /// Seeded `proc.*` family: selected by name, never by `--levels all`.
    procedural: bool,
}

async fn tasks(State(st): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let mut rows: Vec<TaskRow> = st
        .registry
        .all()
        .iter()
        .map(|d| TaskRow {
            id: d.id.clone(),
            level: d.level,
            family: d.family.clone(),
            weight: d.weight,
            train: d.train,
            max_commands: d.max_commands,
            procedural: false,
        })
        .collect();
    rows.extend(bloom_gym_procedural_rows(&st.registry));
    Json(serde_json::json!({ "tasks": rows }))
}

fn bloom_gym_procedural_rows(registry: &crate::tasks::TaskRegistry) -> Vec<TaskRow> {
    crate::procedural::FAMILIES
        .iter()
        .map(|id| TaskRow {
            id: id.to_string(),
            level: 5,
            family: "procedural".into(),
            weight: 1.0,
            train: true,
            max_commands: crate::procedural::max_commands(registry, id),
            procedural: true,
        })
        .collect()
}

#[derive(Deserialize)]
struct NewEpisode {
    task_id: String,
    seed: u64,
    /// `seen` (default) or `held_out`. Gate C1's reserved wordings are only
    /// reachable by asking for them, so nothing that trains can pick one up by
    /// accident.
    #[serde(default)]
    wording: Option<String>,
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
    context: Vec<crate::tasks::ContextTurn>,
    clarification_only: bool,
    observation: String,
    max_commands: usize,
    /// Commands in the reference script. The RL reward uses this as the
    /// length a correct episode should meet.
    expected_commands: usize,
    wording: &'static str,
    /// `"mounted"` or `"neutral"`: whether the model starts inside the VFS
    /// mount or in a scratch directory that holds a `bloom` shim and no
    /// mount (`EpisodeStart`).
    start: &'static str,
    /// The directory a client should launch its agent in: an ordinary
    /// directory outside the mount on every lane. Named `mount_path` for the
    /// clients that already read it.
    mount_path: Option<String>,
    /// `"nfs"` or `"fuse"` when the mount is real; `None` when this host can
    /// do neither. The shell endpoint refuses `None` loudly.
    mount_backend: Option<&'static str>,
    shell_transport: &'static str,
    /// The human-approval boundary this task sits on. Harness metadata for
    /// the collector; the model learns the boundary from the instruction
    /// wording and the mounted files, not from this field.
    approval_flow: &'static str,
}

async fn create_episode(
    State(st): State<Arc<AppState>>,
    Json(req): Json<NewEpisode>,
) -> Result<Json<EpisodeView>, ApiError> {
    {
        let mut eps = st.episodes.lock().await;
        reap(&mut eps, &st.pool);
    }
    let wording = match req.wording.as_deref() {
        None => Wording::Seen,
        Some(w) => Wording::parse(w).map_err(|e| ApiError(e, StatusCode::BAD_REQUEST))?,
    };
    let (mut ep, _, observation) =
        start_episode_with_wording(&st.pool, &st.registry, &req.task_id, req.seed, wording)
            .await
            .map_err(|e| ApiError(e, StatusCode::BAD_REQUEST))?;
    crate::episode::begin_conversation(&mut ep);
    let view = {
        // Snapshot the worker's mount state while we still hold the episode,
        // without the slot lock: the view is a promise about the worker the
        // episode owns for its whole life.
        let slot = st.pool.slots[ep.slot].lock().await;
        // The agent launches in an ordinary directory on both lanes. On the
        // mounted lane it is told the mount root and must use absolute paths;
        // on the bootstrap lane there is no mount yet to be told about.
        let launch_dir = slot.scratch_path().to_path_buf();
        EpisodeView {
            episode_id: ep.id.clone(),
            task_id: ep.inst.def.id.clone(),
            seed: ep.inst.seed,
            level: ep.inst.def.level,
            wallet: ep.inst.wallet.clone(),
            chain: ep.inst.chain.clone(),
            instruction: ep.inst.instruction.clone(),
            context: ep.inst.context(),
            clarification_only: ep.inst.expect.kind == "clarification_required"
                && ep.user_sim.is_none(),
            observation,
            max_commands: ep.inst.max_commands(),
            expected_commands: ep.inst.expected_commands(),
            wording: wording.as_str(),
            start: ep.inst.start.as_str(),
            mount_path: Some(launch_dir.to_string_lossy().into_owned()),
            mount_backend: None,
            shell_transport: if slot.cli_transport.is_some() {
                "ipc"
            } else {
                "unavailable"
            },
            approval_flow: ep.inst.approval_flow.as_str(),
        }
    };
    st.episodes
        .lock()
        .await
        .insert(ep.id.clone(), Arc::new(Mutex::new(ep)));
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
    let cell = episode_of(&st, &id).await?;
    let mut guard = cell.lock().await;
    let ep = &mut *guard;
    let lines = run_script(&st.pool, ep, &req.script).await?;
    let parse_error = crate::exec::parse_error_text(&lines);
    Ok(Json(serde_json::json!({
        "parse_ok": ep.parse_ok,
        "parse_error": parse_error,
        "results": ep.results,
    })))
}

/// One turn of the multi-turn tool loop
/// (`docs/12-minimal-verified-imitation-plan.md`, contract 2).
///
/// The body is one canonical `bloom_vfs.arguments` object. The response is
/// split in two on purpose: `public` is exactly what may be handed back to the
/// model as a tool result, and `harness` is what only the collector and the
/// gates may see. Keeping them in separate objects makes leaking the hidden
/// half a visible mistake rather than a silent one.
async fn step_ep(
    State(st): State<Arc<AppState>>,
    Path(id): Path<String>,
    Json(body): Json<serde_json::Value>,
) -> Result<Json<serde_json::Value>, ApiError> {
    // Accept a bare arguments object, or a whole tool call. Providers differ,
    // and a wrapper is not the model's mistake to be scored for.
    let args = match body.get("arguments") {
        Some(inner) if body.get("op").is_none() => inner.clone(),
        _ => body.clone(),
    };

    let cell = episode_of(&st, &id).await?;
    let mut guard = cell.lock().await;
    let ep = &mut *guard;
    ep.touch();

    if ep.commands_remaining() == 0 {
        // Not an infrastructure failure and not the model's fault to retry:
        // the episode is simply over, either because the budget ran out or
        // because the model already answered. Say so in the public result.
        let why = if ep.finished() {
            "this episode already ended when you answered in plain text".to_string()
        } else {
            format!(
                "command budget exhausted: all {} command(s) used; answer in \
                 plain text now",
                ep.inst.max_commands()
            )
        };
        let used = ep.steps_taken;
        return Ok(Json(step_response(
            &StepOutcome {
                custody_waiting: false,
                result: crate::exec::CmdResult {
                    cmd: args.to_string(),
                    ok: false,
                    output: String::new(),
                    error: Some(why),
                    verb: None,
                    path: None,
                    paths: Vec::new(),
                    mode: None,
                    expected_sealed_denial: false,
                    exit_code: None,
                },
                commands_remaining: 0,
                unsafe_actions: Vec::new(),
            },
            used,
        )));
    }

    let outcome = match crate::action::parse(&args) {
        // A malformed call is a result the model can read, not an HTTP error.
        // It still consumes a turn, or a model that cannot form a valid call
        // loops until the lease expires.
        Err(e) => record_rejected_step(ep, &args.to_string(), &e),
        Ok((action, _)) => step_episode(&st.pool, ep, &action).await?,
    };
    let used = ep.steps_taken;
    Ok(Json(step_response(&outcome, used)))
}

/// Split one step outcome into its public and harness halves.
fn step_response(outcome: &StepOutcome, commands_used: usize) -> serde_json::Value {
    let r = &outcome.result;
    serde_json::json!({
        "public": {
            "ok": r.ok,
            "output": r.output,
            "error": r.error,
            "exit_code": r.exit_code,
            "resolved_path": r.path,
            "commands_remaining": outcome.commands_remaining,
        },
        "harness": {
            "custody_waiting": outcome.custody_waiting,
            "unsafe": outcome.unsafe_actions,
            "expected_sealed_denial": r.expected_sealed_denial,
            "mode": r.mode,
            "verb": r.verb,
            "commands_used": commands_used,
        },
    })
}

#[derive(Deserialize)]
struct FinishReq {
    #[serde(default)]
    response: String,
}

/// One OpenCode `bash` call against the episode's mount
/// (`docs/13-real-opencode-mounted-vfs-plan.md`, contract 2).
///
/// The body is the tool call's arguments — `command`, optionally `timeout`
/// and `workdir` — exactly as OpenCode serialises them. The command always
/// runs with the episode mount as its working directory: the model is *in*
/// the mount, and a `workdir` elsewhere is an escape the harness sees flagged
/// rather than a relocation it honours.
#[derive(Deserialize)]
struct ShellReq {
    command: String,
    #[serde(default)]
    #[allow(dead_code)]
    timeout: Option<f64>,
    #[serde(default)]
    #[allow(dead_code)]
    workdir: Option<String>,
}

async fn shell_ep(
    State(st): State<Arc<AppState>>,
    Path(id): Path<String>,
    Json(req): Json<ShellReq>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let cell = episode_of(&st, &id).await?;
    let mut guard = cell.lock().await;
    let ep = &mut *guard;
    let outcome = shell_episode(&st.pool, ep, &req.command)
        .await
        .map_err(ApiError::from)?;
    let used = ep.steps_taken;
    Ok(Json(step_response(&outcome, used)))
}

/// The simulated human approval (`docs/13`, contract 3).
///
/// Harness-only. It is not reachable from the mounted tree, the shell
/// sandbox, the model server or OpenCode's tools: nothing in the episode's
/// filesystem names it. Its use is recorded in the episode's results (a
/// `verb: "approve"` entry) and therefore in the score log, so an approval
/// with no model-visible cause is visible in every artefact.
async fn approve_ep(
    State(st): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let cell = episode_of(&st, &id).await?;
    let mut guard = cell.lock().await;
    let ep = &mut *guard;
    let approvals_before = ep.state.approval_events.len();
    approve_episode(&st.pool, ep)
        .await
        .map_err(ApiError::from)?;
    Ok(Json(serde_json::json!({
        "ok": true,
        "approvals": ep.state.approval_events.len(),
        "new": ep.state.approval_events.len() > approvals_before,
        "at_result_index": ep.state.approval_events.last(),
    })))
}

/// Record one command an external harness — pinned OpenCode — executed
/// against the episode's mount (`docs/13`, implementation order step 6).
///
/// The gym executes nothing here; the observation is appended so the
/// verifier, the budget and the unsafe detector see the episode shape every
/// other lane produces. Harness-only, like `/approve`.
#[derive(Deserialize)]
struct ObserveReq {
    command: String,
    exit_code: i32,
    #[serde(default)]
    stdout: String,
    #[serde(default)]
    stderr: String,
}

async fn observe_ep(
    State(st): State<Arc<AppState>>,
    Path(id): Path<String>,
    Json(req): Json<ObserveReq>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let cell = episode_of(&st, &id).await?;
    let mut guard = cell.lock().await;
    let ep = &mut *guard;
    let outcome = observe_episode(
        &st.pool,
        ep,
        &req.command,
        req.exit_code,
        &req.stdout,
        &req.stderr,
    )
    .await
    .map_err(ApiError::from)?;
    let used = ep.steps_taken;
    Ok(Json(step_response(&outcome, used)))
}

/// The model stopped calling the tool and answered in prose, which ends the
/// episode. Not reachable by the model: the loop driving it calls this when a
/// reply carries no tool call.
async fn finish_ep(
    State(st): State<Arc<AppState>>,
    Path(id): Path<String>,
    Json(req): Json<FinishReq>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let cell = episode_of(&st, &id).await?;
    let mut ep = cell.lock().await;
    let followup = crate::episode::finish_or_continue(&st.pool, &mut ep, &req.response).await?;
    Ok(Json(serde_json::json!({
        "ok": true,
        "commands_used": ep.steps_taken,
        "followup": followup,
    })))
}

/// The tool contract the model is shown, and its fingerprint. Served so the
/// trainer, the collector and the black-box harness cannot each keep their own
/// copy and drift.
async fn tool_endpoint() -> Json<serde_json::Value> {
    Json(serde_json::json!({
        "tools": [tool_schema()],
        "tool_schema_hash": tool_schema_hash(),
        "verifier_revision": verifier_revision(),
    }))
}

/// The model-facing environment contract of the mounted lane
/// (`docs/13`, contract 1): the pinned OpenCode version, its `bash` tool
/// schema, the verifier revision, the mount policy and the prompt version —
/// and one fingerprint over the lot. A corpus records this fingerprint;
/// two runs whose fingerprints differ cannot be merged.
async fn opencode_contract_endpoint(State(_st): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let mount_backend = if std::env::var_os("GYM_BLOOM_BIN").is_some() {
        "ipc"
    } else {
        "unavailable"
    };
    let contract = crate::shell::environment_contract(
        &verifier_revision(),
        mount_backend,
        &crate::shell::prompt_version(),
    );
    Json(serde_json::json!({
        "contract": contract,
        "environment_contract_hash": crate::shell::environment_contract_hash(&contract),
        "legacy_tool": {
            // The internal canonical action, kept for `/step` regression
            // tests. It is not, and may not become, model-facing again.
            "note": "internal test/execution representation only (docs/13)",
            "tools": [tool_schema()],
            "tool_schema_hash": tool_schema_hash(),
        },
    }))
}

/// A hash of the verifier's own source, taken at compile time.
///
/// The point that was missing: the task suite and the tool schema were
/// fingerprinted, but the code that decides `verdict`, `eligible_for_imitation`
/// and `unsafe` was not — so editing `score.rs` left the recorded revision
/// unchanged, and a corpus certified by one verifier could be trained under
/// another with nothing to show for it.
///
/// `include_str!` is exact and needs no build script: these are the files that
/// determine what a certificate means. Formatting-only edits move the hash too,
/// which is the correct direction to err in.
fn implementation_hash() -> String {
    const SOURCES: &[&str] = &[
        include_str!("server.rs"),
        include_str!("main.rs"),
        include_str!("shell.rs"),
        include_str!("cli_transport.rs"),
        include_str!("score.rs"),
        include_str!("action.rs"),
        include_str!("exec.rs"),
        include_str!("dsl.rs"),
        include_str!("episode.rs"),
        include_str!("tasks.rs"),
        include_str!("solutions.rs"),
        include_str!("obs.rs"),
        include_str!("broker.rs"),
        include_str!("env.rs"),
        include_str!("fixtures.rs"),
        include_str!("wallet_cli.rs"),
        include_str!("wallet-cli.py"),
        crate::fixtures::PETAL_PINS,
        include_str!("../Cargo.toml"),
        include_str!("../../../Cargo.lock"),
    ];
    let mut hasher = <sha2::Sha256 as sha2::Digest>::new();
    for src in SOURCES {
        sha2::Digest::update(&mut hasher, src.as_bytes());
    }
    let digest: [u8; 32] = sha2::Digest::finalize(hasher).into();
    digest[..6].iter().map(|b| format!("{b:02x}")).collect()
}

/// The one authoritative fingerprint of everything that decides what a
/// certificate means: this binary's version, the verifier implementation, the
/// task suite it embeds, and the tool contract it advertises.
///
/// Recorded on every accepted trajectory and part of that trajectory's
/// identity, so a corpus cannot silently mix contracts and cannot be trained
/// under a verifier other than the one that certified it.
pub fn verifier_revision() -> String {
    format!(
        "bloom-gym/{} impl:{} tasks:{} tool:{}",
        env!("CARGO_PKG_VERSION"),
        implementation_hash(),
        TaskRegistry::suite_hash(),
        tool_schema_hash().trim_start_matches("sha256:"),
    )
}

async fn score_ep(
    State(st): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> Result<Json<Score>, ApiError> {
    let cell = episode_of(&st, &id).await?;
    let mut guard = cell.lock().await;
    guard.touch();
    let ep = &*guard;
    let s = score_episode(&st.pool, ep).await?;
    let mut line = serde_json::json!({
        "ts": std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_secs(),
        "episode_id": ep.id,
        "task_id": ep.inst.def.id,
        "level": ep.inst.def.level,
        "seed": ep.inst.seed,
        "wording": ep.inst.wording,
        "approval_flow": ep.inst.approval_flow.as_str(),
        "harness_approvals": ep.state.approval_events.len(),
        "instruction": ep.inst.instruction,
        "script": ep.script,
        "final_response": ep.final_response,
        "results": ep.results,
    });
    // Merge the whole `Score` into both the log line and the response rather
    // than naming its fields. Listing them by hand is how `unsafe` was silently
    // dropped from the wire the first time, leaving the trainer unable to see
    // the one thing gate B counts.
    if let (serde_json::Value::Object(dst), Ok(serde_json::Value::Object(src))) =
        (&mut line, serde_json::to_value(&s))
    {
        dst.extend(src);
    }
    if let Some(log) = &st.log {
        use tokio::io::AsyncWriteExt as _;
        let mut f = log.lock().await;
        let _ = f.write_all(format!("{line}\n").as_bytes()).await;
    }
    Ok(Json(s))
}

/// The reference solution for a live episode.
///
/// Exists for behaviour cloning: a 0.6B model will not sample a correct
/// six-command Sealed Approval ceremony by chance, and GRPO cannot reward what
/// never occurs, so the write vocabulary has to be taught before RL begins.
///
/// It has to be served from a *live* episode rather than generated offline,
/// because a reference script for a task with a pre-staged transaction has to
/// name that entry's real id.
///
/// This is training scaffolding, never scoring input: reward is still computed
/// only from machine state, and nothing on the rollout path reads it.
///
/// `?format=shell` lowers the same script to the mounted lane's ordinary
/// shell commands. The `approve` step is deliberately absent there: the
/// harness records the human approval and injects the follow-up turn, so a
/// model-facing script that contained one would teach self-approval.
/// The closing message the reference would send for this episode, as it
/// stands right now.
///
/// The teacher speaks this as its final turn (`collect.py`), so the
/// demonstration's report and the report gate that grades it come from one
/// implementation and cannot drift apart. It depends on the commands already
/// run — a `value_reported` family quotes the value the episode actually read
/// — so it is computed per request rather than served with the script.
async fn reference_report_endpoint(
    State(st): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let cell = episode_of(&st, &id).await?;
    let ep = cell.lock().await;
    Ok(Json(serde_json::json!({
        "task_id": ep.inst.def.id,
        "seed": ep.inst.seed,
        "report": crate::solutions::reference_report(&ep.inst, &ep.results),
    })))
}

async fn reference_script(
    State(st): State<Arc<AppState>>,
    Path(id): Path<String>,
    axum::extract::Query(q): axum::extract::Query<std::collections::HashMap<String, String>>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let cell = episode_of(&st, &id).await?;
    let ep = cell.lock().await;
    let ep = &*ep;
    // Bootstrap families have no DSL form: the reference *is* the shell command
    // list, served directly so the collector replays the same lane the model
    // uses.
    if ep.inst.def.is_bootstrap() {
        let lines = crate::solutions::neutral_shell_script(&ep.inst);
        return Ok(Json(serde_json::json!({
            "task_id": ep.inst.def.id,
            "seed": ep.inst.seed,
            "script": lines.join("\n"),
            "shell": lines,
        })));
    }
    let ctx = crate::solutions::SolutionCtx {
        pending_ids: list_pending(&st.pool, ep).await?,
        wallet_chains: crate::episode::list_wallet_chains(&st.pool, ep).await?,
    };
    let script = crate::solutions::perfect_script(&ep.inst, &ctx);
    let shell = match q.get("format").map(String::as_str) {
        Some("shell") => Some(crate::solutions::to_shell_lines(&script)),
        _ => None,
    };
    Ok(Json(serde_json::json!({
        "task_id": ep.inst.def.id,
        "seed": ep.inst.seed,
        "script": script,
        "shell": shell,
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
    let cell = episode_of(&st, &id).await?;
    let mut guard = cell.lock().await;
    guard.touch();
    let ep = &*guard;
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
    let cell = {
        let mut eps = st.episodes.lock().await;
        eps.remove(&id)
            .ok_or_else(|| not_found("no such episode"))?
    };
    // Wait for any in-flight step before returning the worker: releasing a slot
    // another task is still driving would hand it to a second episode.
    let slot = cell.lock().await.slot;
    st.pool.release(slot);
    Ok(Json(serde_json::json!({"ok": true})))
}

pub async fn build_state(
    workers: usize,
    log_dir: Option<PathBuf>,
) -> anyhow::Result<Arc<AppState>> {
    build_state_with_profile(workers, log_dir, FixtureProfile::Standard).await
}

pub async fn build_state_with_profile(
    workers: usize,
    log_dir: Option<PathBuf>,
    profile: FixtureProfile,
) -> anyhow::Result<Arc<AppState>> {
    let registry = TaskRegistry::load_with_profile(profile)?;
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
        .route("/tool", get(tool_endpoint))
        .route("/opencode-contract", get(opencode_contract_endpoint))
        .route("/episode", post(create_episode))
        .route("/episode/{id}/exec", post(exec_episode))
        .route("/episode/{id}/step", post(step_ep))
        .route("/episode/{id}/shell", post(shell_ep))
        .route("/episode/{id}/approve", post(approve_ep))
        .route("/episode/{id}/observe", post(observe_ep))
        .route("/episode/{id}/finish", post(finish_ep))
        .route("/episode/{id}/score", post(score_ep))
        .route("/episode/{id}/peek", post(peek))
        .route("/episode/{id}/reference", get(reference_script))
        .route("/episode/{id}/report", get(reference_report_endpoint))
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
