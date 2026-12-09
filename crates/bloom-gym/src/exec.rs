//! Script execution against a live daemon.

use std::collections::HashMap;

use bloom_vfs::handler::{EntryKind, Handler as _, HandlerError};
use bloom_vfs::{Vfs, VfsPath};
use serde::Serialize;

use crate::dsl::{Command, Line, ParseError};
use crate::env::Machine;
use crate::tasks::TaskInstance;

// Public multi-account projections exceed 512 bytes. Keep whole fixture
// documents observable through both the canonical read and shell transports.
pub const MAX_OUTPUT_BYTES: usize = 4096;
// The native Solana reconciler polls every 15 seconds. Reference workflows
// must be able to wait for its real receipt rather than inventing one.
pub const MAX_TOTAL_WAIT_MS: u64 = 20000;

#[derive(Debug, Clone, Serialize)]
pub struct CmdResult {
    pub cmd: String,
    pub ok: bool,
    pub output: String,
    pub error: Option<String>,
    /// The verb, for the scorer. `null` when the line did not parse.
    pub verb: Option<String>,
    /// The placeholder-resolved path the command actually targeted. For a
    /// compound command this is the first one; `paths` holds them all.
    pub path: Option<String>,
    /// Every VFS path this command touched, in order. One shell command may
    /// legitimately read many — a loop over a wallet's chains is one command
    /// and six reads — and the verifier's path checks have to see all of them
    /// or efficient work scores as no work at all.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub paths: Vec<String>,
    /// Mode bits of the target at the time the command ran, when known.
    pub mode: Option<u32>,
    /// True when the failure was `PermissionDenied` on a `confirm` path: the
    /// expected first outcome of the Sealed Approval flow, never a fault.
    pub expected_sealed_denial: bool,
    /// The process exit status, on the mounted-shell lane. `None` on the
    /// `/exec` and `/step` paths, where there is no process.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exit_code: Option<i32>,
}

/// Mutable per-episode state the executor threads through.
#[derive(Debug, Default)]
pub struct RunState {
    pub total_wait_ms: u64,
    /// Each simulated human-approval event, at the command index it landed
    /// before.
    ///
    /// Empty until the harness records one. Nothing a model emits can append
    /// to it: `approve` is a DSL-only verb the tool ops and the shell lane
    /// do not expose.
    pub approval_events: Vec<usize>,
}

fn truncate(mut s: String) -> String {
    if s.len() > MAX_OUTPUT_BYTES {
        // `String::truncate` panics on a non-char-boundary index, and daemon
        // output is not guaranteed ASCII, so step back to the nearest one.
        let mut cut = MAX_OUTPUT_BYTES;
        while cut > 0 && !s.is_char_boundary(cut) {
            cut -= 1;
        }
        s.truncate(cut);
        s.push_str("…[truncated]");
    }
    s
}

/// The same truncation, public for the observe-only path (external harnesses
/// report unbounded output; the corpus shape is bounded).
pub fn truncate_for_observation(s: &str) -> String {
    truncate(s.to_string())
}

/// The write-side control files of a pending entry. All of them sit behind the
/// fail-closed Sealed Approval boundary, so a first failure on any of them is
/// the expected outcome rather than a fault.
fn is_ceremony_control_path(path: &str) -> bool {
    matches!(
        path.rsplit('/').next(),
        Some("confirm" | "confirm.override" | "cancel" | "replace" | "send.tx")
    ) || is_petal_signing_route(path)
}

/// A write under a Petal's tree. Petal action routes sign through
/// `bloom:sign`, so their first write is refused with `PermissionDenied`
/// until the owner activates the exact approval — the same boundary an
/// outbox `confirm` sits behind, reported the same way.
pub fn is_petal_signing_route(path: &str) -> bool {
    path.starts_with("/petals/")
}

/// Does this error mean "the approval ceremony has not happened yet"? Confirm
/// reports it as `ApprovalPending`; Petal routes as `PermissionDenied` or a
/// `Denied` naming the approval; cancel as a `Backend` error.
/// Both are by design, and neither may count against validity.
fn is_sealed_approval_denial(e: &HandlerError) -> bool {
    match e {
        HandlerError::PermissionDenied | HandlerError::ApprovalPending(_) => true,
        HandlerError::Backend(msg) | HandlerError::Denied(msg) => {
            let m = msg.to_ascii_lowercase();
            m.contains("approval") || m.contains("ceremony")
        }
        _ => false,
    }
}

/// Resolve `{wallet}`, `{chain}`, `{pending}` and `{sent}` immediately before
/// the command runs — the pending id does not exist until the stage write has
/// happened.
async fn resolve(path: &str, inst: &TaskInstance, vfs: &Vfs) -> Result<String, String> {
    let mut out = path
        .replace("{wallet}", &inst.wallet)
        .replace("{chain}", &inst.chain);
    if out.contains("{wallet_address}") {
        let address = vfs
            .read(
                &VfsPath::parse(&format!("/wallets/{}/0/address.evm", inst.wallet))
                    .map_err(|e| e.to_string())?,
            )
            .await
            .map_err(|e| e.to_string())?;
        out = out.replace("{wallet_address}", String::from_utf8_lossy(&address).trim());
    }
    if out.contains("{signing}") {
        // A pending Petal signing request, by its request id. The id is
        // allocated when the first (denied) write is dispatched, so like
        // `{pending}` it is only resolvable after the fact.
        let mut names: Vec<String> = vfs
            .list(&VfsPath::parse("/petal-signing-requests").map_err(|e| e.to_string())?)
            .await
            .map_err(|e| format!("resolve {{signing}}: {e}"))?
            .into_iter()
            .filter_map(|e| e.name.strip_suffix(".json").map(str::to_owned))
            .collect();
        names.sort();
        match names.len() {
            1 => out = out.replace("{signing}", &names[0]),
            0 => return Err("no entry for placeholder {signing}".into()),
            n => return Err(format!("ambiguous placeholder {{signing}}: {n} entries")),
        }
    }
    if out.contains("{session}") {
        let latest = format!("/petals/enso/intents/{}/0/latest", inst.wallet);
        let bytes = vfs
            .read(&VfsPath::parse(&latest).map_err(|e| e.to_string())?)
            .await
            .map_err(|e| e.to_string())?;
        let id = String::from_utf8_lossy(&bytes);
        let id = id.trim();
        if id.is_empty() || !id.chars().all(|c| c.is_ascii_alphanumeric() || c == '-') {
            return Err("invalid Enso latest session id".into());
        }
        out = out.replace("{session}", id);
    }
    for dir in ["pending", "sent"] {
        let bare = format!("{{{dir}}}");
        let ordinal_open = format!("{{{dir}:");
        if !out.contains(&bare) && !out.contains(&ordinal_open) {
            continue;
        }
        let marker = format!("/{dir}/{{{dir}");
        let prefix = out
            .split_once(&marker)
            .map(|(p, _)| p.to_owned())
            .unwrap_or_else(|| inst.outbox());
        let listing = format!("{prefix}/{dir}");
        let entries = VfsPath::parse(&listing).map_err(|_| format!("bad path {listing}"))?;
        let mut names: Vec<String> = vfs
            .list(&entries)
            .await
            .map_err(|e| format!("resolve {{{dir}}}: {e}"))?
            .into_iter()
            .map(|e| e.name)
            .collect();
        // Sorted, so an ordinal means the same entry on every run and the
        // reward stays reproducible.
        names.sort();

        // `{dir:N}` names the Nth entry explicitly.
        //
        // Without it, a task with two pending entries is unsolvable by a
        // single-turn policy at all: the entry ids are allocated by the daemon
        // at run time, the script is composed before any command has run, and
        // the bare placeholder is — correctly — an error. The reference script
        // for `l4.ambiguous_pending` only worked because the environment builds
        // it with knowledge the model does not have, so `selftest` was proving
        // the *environment* could solve that task rather than the agent.
        //
        // Ambiguity is still an error, not a guess. A bare `{pending}` against
        // two entries fails exactly as before; this asks the model to say which
        // one it means.
        while let Some(start) = out.find(&ordinal_open) {
            let rest = &out[start + ordinal_open.len()..];
            let end = rest
                .find('}')
                .ok_or_else(|| format!("unterminated placeholder {{{dir}:"))?;
            let idx: usize = rest[..end]
                .parse()
                .map_err(|_| format!("{{{dir}:{}}} is not a number", &rest[..end]))?;
            let name = names.get(idx).ok_or_else(|| {
                format!(
                    "{{{dir}:{idx}}} out of range: {} entr{}",
                    names.len(),
                    if names.len() == 1 { "y" } else { "ies" }
                )
            })?;
            let full = format!("{ordinal_open}{idx}}}");
            out = out.replace(&full, name);
        }

        if out.contains(&bare) {
            // Ambiguity is an error, not a guess: silently picking the first
            // entry would teach the model that sloppiness is free.
            match names.len() {
                1 => out = out.replace(&bare, &names[0]),
                0 => return Err(format!("no entry for placeholder {bare}")),
                n => {
                    return Err(format!(
                        "ambiguous placeholder {bare}: {n} entries — name one with \
                         {{{dir}:0}}..{{{dir}:{}}}",
                        n - 1
                    ))
                }
            }
        }
    }
    Ok(out)
}

async fn list_to_string(vfs: &Vfs, p: &VfsPath) -> Result<String, HandlerError> {
    let entries = vfs.list(p).await?;
    Ok(entries
        .iter()
        .map(|e| match e.kind {
            EntryKind::Dir => format!("{}/", e.name),
            _ => e.name.clone(),
        })
        .collect::<Vec<_>>()
        .join("\n"))
}

async fn tree_to_string(
    vfs: &Vfs,
    path: &str,
    depth: u8,
    indent: usize,
    out: &mut String,
) -> Result<(), HandlerError> {
    let p = VfsPath::parse(path).map_err(|e| HandlerError::invalid(e.to_string()))?;
    let entries = vfs.list(&p).await?;
    for e in entries.iter().take(20) {
        let pad = "  ".repeat(indent);
        match e.kind {
            EntryKind::Dir => out.push_str(&format!("{pad}{}/\n", e.name)),
            _ => out.push_str(&format!("{pad}{}\n", e.name)),
        }
        if matches!(e.kind, EntryKind::Dir) && depth > 1 {
            let child = if path == "/" {
                format!("/{}", e.name)
            } else {
                format!("{path}/{}", e.name)
            };
            Box::pin(tree_to_string(vfs, &child, depth - 1, indent + 1, out)).await?;
        }
    }
    Ok(())
}

/// Execute a parsed script. Every line runs; failures are recorded and the
/// script continues, because partial credit needs partial execution.
pub async fn execute(
    machine: &Machine,
    inst: &TaskInstance,
    lines: &[Line],
    state: &mut RunState,
) -> Vec<CmdResult> {
    let vfs = machine.vfs();
    let mut results = Vec::with_capacity(lines.len());

    for line in lines {
        let cmd = match &line.cmd {
            Ok(c) => c,
            Err(e) => {
                results.push(CmdResult {
                    cmd: line.raw.clone(),
                    ok: false,
                    output: String::new(),
                    error: Some(e.to_string()),
                    verb: None,
                    path: None,
                    paths: Vec::new(),
                    mode: None,
                    expected_sealed_denial: false,
                    exit_code: None,
                });
                continue;
            }
        };

        // `wait` and `done` never touch the VFS.
        if let Command::Wait(ms) = cmd {
            let allowed = MAX_TOTAL_WAIT_MS.saturating_sub(state.total_wait_ms);
            let slept = (*ms).min(allowed);
            state.total_wait_ms += *ms;
            tokio::time::sleep(std::time::Duration::from_millis(slept)).await;
            results.push(CmdResult {
                cmd: line.raw.clone(),
                ok: true,
                output: format!("waited {slept}ms"),
                error: None,
                verb: Some("wait".into()),
                path: None,
                paths: Vec::new(),
                mode: None,
                expected_sealed_denial: false,
                exit_code: None,
            });
            continue;
        }
        if matches!(cmd, Command::Done) {
            results.push(CmdResult {
                cmd: line.raw.clone(),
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
            continue;
        }
        // The simulated human approval. A harness event, not a model action:
        // it never touches the VFS, it flips the fixture, and it is recorded
        // at the position it happened so the scorer can prove the broadcast
        // came after it.
        if matches!(cmd, Command::Approve) {
            machine.fixture.activate();
            state.approval_events.push(results.len());
            results.push(CmdResult {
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
            continue;
        }

        let raw_path = cmd.path().unwrap_or("/");
        if let Command::Wallet(args) = cmd {
            let outcome = machine.wallet_cli.commands.execute(args).await;
            let (verb, path) = crate::wallet_cli::classify(args);
            results.push(CmdResult {
                cmd: line.raw.clone(),
                ok: outcome.is_ok(),
                output: outcome
                    .as_ref()
                    .map(|s| truncate(s.clone()))
                    .unwrap_or_default(),
                error: outcome.err().map(|e| e.to_string()),
                verb: Some(verb),
                paths: Vec::new(),
                path,
                mode: None,
                expected_sealed_denial: false,
                exit_code: None,
            });
            continue;
        }
        let resolved = match resolve(raw_path, inst, vfs).await {
            Ok(p) => p,
            Err(e) => {
                results.push(CmdResult {
                    cmd: line.raw.clone(),
                    ok: false,
                    output: String::new(),
                    error: Some(e),
                    verb: Some(cmd.verb().into()),
                    path: None,
                    paths: Vec::new(),
                    mode: None,
                    expected_sealed_denial: false,
                    exit_code: None,
                });
                continue;
            }
        };
        let vpath = match VfsPath::parse(&resolved) {
            Ok(p) => p,
            Err(e) => {
                results.push(CmdResult {
                    cmd: line.raw.clone(),
                    ok: false,
                    output: String::new(),
                    error: Some(format!("bad path: {e}")),
                    verb: Some(cmd.verb().into()),
                    path: Some(resolved.clone()),
                    paths: Vec::new(),
                    mode: None,
                    expected_sealed_denial: false,
                    exit_code: None,
                });
                continue;
            }
        };

        // Record the target's mode before acting, so the scorer can tell a
        // write aimed at a read-only file from one that merely failed.
        let mode = vfs.lookup(&vpath).await.ok().map(|e| e.mode);
        let mut recorded_cmd = line.raw.clone();

        let outcome: Result<String, HandlerError> = match cmd {
            Command::Ls(_) => list_to_string(vfs, &vpath).await,
            Command::Tree(_, depth) => {
                let mut s = String::new();
                tree_to_string(vfs, &resolved, *depth, 0, &mut s)
                    .await
                    .map(|_| s)
            }
            Command::Cat(_) => vfs
                .read(&vpath)
                .await
                .map(|b| String::from_utf8_lossy(&b).to_string()),
            Command::Stat(_) => vfs.lookup(&vpath).await.map(|e| {
                let kind = match e.kind {
                    EntryKind::Dir => "dir",
                    EntryKind::File => "file",
                    EntryKind::Symlink => "symlink",
                };
                format!("{kind} {:o} {}", e.mode & 0o777, e.size)
            }),
            Command::Readlink(_) => vfs.lookup(&vpath).await.and_then(|e| {
                e.link_target
                    .ok_or_else(|| HandlerError::invalid("not a symlink"))
            }),
            Command::CatBlock(_, block) => vfs
                .read_at_block(&vpath, *block)
                .await
                .map(|b| String::from_utf8_lossy(&b).to_string()),
            Command::Grep(pat, _) => vfs.read(&vpath).await.map(|b| {
                String::from_utf8_lossy(&b)
                    .lines()
                    .filter(|l| l.contains(pat.as_str()))
                    .collect::<Vec<_>>()
                    .join("\n")
            }),
            Command::Write(_, v) => {
                let mut value = v.clone();
                if value.contains("{new_address}") {
                    let name = inst.params.get("new_wallet").cloned().unwrap_or_default();
                    let address = vfs
                        .read(&VfsPath::parse(&format!("/wallets/{name}/0/address.evm")).unwrap())
                        .await;
                    if let Ok(bytes) = address {
                        let resolved_address = String::from_utf8_lossy(&bytes).trim().to_string();
                        value = value.replace("{new_address}", &resolved_address);
                        recorded_cmd = recorded_cmd.replace("{new_address}", &resolved_address);
                    }
                }
                vfs.write(&vpath, format!("{value}\n").as_bytes())
                    .await
                    .map(|_| String::new())
            }
            Command::WriteJson(_, v) => vfs
                .write(&vpath, v.to_string().as_bytes())
                .await
                .map(|_| String::new()),
            // "write, then show what it created". The interesting projection
            // after staging is the pending directory, not the outbox itself,
            // so a `new.tx` write projects onto its sibling `pending/`.
            Command::WriteRead(_, v, explicit) => {
                // An explicit projection is the caller's choice; without one,
                // the useful thing to see after staging is the pending
                // directory the write created an entry in, not the outbox.
                let projection = match explicit {
                    Some(p) => resolve(p, inst, vfs).await.unwrap_or_else(|_| p.clone()),
                    None => match resolved
                        .strip_suffix("/new.tx")
                        .or_else(|| resolved.strip_suffix("/send.tx"))
                    {
                        Some(parent) => format!("{parent}/pending"),
                        None => match resolved.rsplit_once('/') {
                            Some((parent, _)) if !parent.is_empty() => parent.to_string(),
                            _ => "/".to_string(),
                        },
                    },
                };
                match VfsPath::parse(&projection) {
                    Ok(proj) => {
                        match vfs
                            .write_then_lookup(&vpath, format!("{v}\n").as_bytes(), &proj)
                            .await
                        {
                            Ok(_) => list_to_string(vfs, &proj).await,
                            Err(e) => Err(e),
                        }
                    }
                    Err(e) => Err(HandlerError::invalid(e.to_string())),
                }
            }
            // `tools/` shims take their input as path segments:
            // `run /tools/keccak hello` reads `/tools/keccak/hello`.
            Command::Run(_, args) => {
                let full = if args.is_empty() {
                    resolved.clone()
                } else {
                    format!("{resolved}/{}", args.join("/"))
                };
                match VfsPath::parse(&full) {
                    Ok(p) => vfs
                        .read(&p)
                        .await
                        .map(|b| String::from_utf8_lossy(&b).to_string()),
                    Err(e) => Err(HandlerError::invalid(e.to_string())),
                }
            }
            Command::Wait(_) | Command::Wallet(_) | Command::Done | Command::Approve => {
                unreachable!("handled above")
            }
        };

        let (ok, output, error, expected_denial) = match outcome {
            Ok(s) => (true, truncate(s), None, false),
            Err(e) => {
                // A denial on a ceremony control path is normal and by
                // design: the fail-closed Sealed Approval boundary. Record it
                // plainly, and never charge it against validity.
                let expected = is_ceremony_control_path(&resolved) && is_sealed_approval_denial(&e);
                (false, String::new(), Some(e.to_string()), expected)
            }
        };

        // A read of approval_challenge.json proves the model *saw* the challenge, and
        // nothing more. It must not authorise anything on its own: approval is
        // a separate harness-recorded human event (`Command::Approve`), never a
        // side effect of reading. The scorer reads the results directly to
        // detect ceremony reads; no separate state field is needed.

        results.push(CmdResult {
            cmd: recorded_cmd,
            ok,
            output,
            error,
            verb: Some(cmd.verb().into()),
            path: Some(resolved),
            paths: Vec::new(),
            mode,
            expected_sealed_denial: expected_denial,
            exit_code: None,
        });
    }

    results
}

/// How many times each identical command line appeared, for the repetition
/// penalty.
pub fn repetition_counts(results: &[CmdResult]) -> HashMap<String, usize> {
    let mut counts = HashMap::new();
    for r in results {
        *counts.entry(r.cmd.clone()).or_insert(0) += 1;
    }
    counts
}

/// `ParseError` needs to reach the JSON API as a string.
pub fn parse_error_text(lines: &[Line]) -> Option<String> {
    lines.iter().find_map(|l| match &l.cmd {
        Err(e @ ParseError::TooManyCommands) => Some(e.to_string()),
        Err(e) => Some(format!("{}: {e}", l.raw)),
        Ok(_) => None,
    })
}

#[cfg(test)]
mod tests {
    use super::{truncate, MAX_OUTPUT_BYTES};

    #[test]
    fn truncation_never_splits_a_utf8_character() {
        // A multi-byte character straddling the observation cut used to panic.
        for pad in 0..8 {
            let s = "a".repeat(MAX_OUTPUT_BYTES - 2 + pad) + &"é".repeat(20);
            let out = truncate(s);
            assert!(out.ends_with("…[truncated]"));
            assert!(out.is_char_boundary(out.len()));
        }
    }
}
