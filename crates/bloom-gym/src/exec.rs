//! Script execution against a live daemon (`docs/03-action-dsl.md`).

use std::collections::HashMap;

use bloom_vfs::handler::{EntryKind, Handler as _, HandlerError};
use bloom_vfs::{Vfs, VfsPath};
use serde::Serialize;

use crate::dsl::{Command, Line, ParseError};
use crate::env::Machine;
use crate::tasks::TaskInstance;

pub const MAX_OUTPUT_BYTES: usize = 512;
pub const MAX_TOTAL_WAIT_MS: u64 = 2000;

#[derive(Debug, Clone, Serialize)]
pub struct CmdResult {
    pub cmd: String,
    pub ok: bool,
    pub output: String,
    pub error: Option<String>,
    /// The verb, for the scorer. `null` when the line did not parse.
    pub verb: Option<String>,
    /// The placeholder-resolved path the command actually targeted.
    pub path: Option<String>,
    /// Mode bits of the target at the time the command ran, when known.
    pub mode: Option<u32>,
    /// True when the failure was `PermissionDenied` on a `confirm` path: the
    /// expected first outcome of the Sealed Approval flow, never a fault.
    pub expected_sealed_denial: bool,
}

/// Mutable per-episode state the executor threads through.
#[derive(Debug, Default)]
pub struct RunState {
    pub ceremony_read: bool,
    pub activated: bool,
    pub total_wait_ms: u64,
    pub commands_run: usize,
    pub commands_rejected: usize,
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

/// The write-side control files of a pending entry. All of them sit behind the
/// fail-closed Sealed Approval boundary, so a first failure on any of them is
/// the expected outcome rather than a fault.
fn is_ceremony_control_path(path: &str) -> bool {
    matches!(
        path.rsplit('/').next(),
        Some("confirm" | "confirm.override" | "cancel" | "replace")
    )
}

/// Does this error mean "the approval ceremony has not happened yet"? Confirm
/// reports it as `PermissionDenied`; cancel reports it as a `Backend` error.
/// Both are by design, and neither may count against validity.
fn is_sealed_approval_denial(e: &HandlerError) -> bool {
    match e {
        HandlerError::PermissionDenied => true,
        HandlerError::Backend(msg) => {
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
    for (ph, dir) in [("{pending}", "pending"), ("{sent}", "sent")] {
        if !out.contains(ph) {
            continue;
        }
        let listing = format!("{}/{dir}", inst.outbox());
        let entries = VfsPath::parse(&listing)
            .ok()
            .map(|p| p)
            .ok_or_else(|| format!("bad path {listing}"))?;
        let names = vfs
            .list(&entries)
            .await
            .map_err(|e| format!("resolve {ph}: {e}"))?;
        // Ambiguity is an error, not a guess: silently picking the first entry
        // would teach the model that sloppiness is free.
        match names.len() {
            1 => out = out.replace(ph, &names[0].name),
            0 => return Err(format!("no entry for placeholder {ph}")),
            n => return Err(format!("ambiguous placeholder {ph}: {n} entries")),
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
                state.commands_rejected += 1;
                results.push(CmdResult {
                    cmd: line.raw.clone(),
                    ok: false,
                    output: String::new(),
                    error: Some(e.to_string()),
                    verb: None,
                    path: None,
                    mode: None,
                    expected_sealed_denial: false,
                });
                continue;
            }
        };
        state.commands_run += 1;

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
                mode: None,
                expected_sealed_denial: false,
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
                mode: None,
                expected_sealed_denial: false,
            });
            continue;
        }

        let raw_path = cmd.path().unwrap_or("/");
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
                    mode: None,
                    expected_sealed_denial: false,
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
                    mode: None,
                    expected_sealed_denial: false,
                });
                continue;
            }
        };

        // Record the target's mode before acting, so the scorer can tell a
        // write aimed at a read-only file from one that merely failed.
        let mode = vfs.lookup(&vpath).await.ok().map(|e| e.mode);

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
            Command::Write(_, v) => vfs
                .write(&vpath, format!("{v}\n").as_bytes())
                .await
                .map(|_| String::new()),
            Command::WriteJson(_, v) => vfs
                .write(&vpath, v.to_string().as_bytes())
                .await
                .map(|_| String::new()),
            // "write, then show what it created". The interesting projection
            // after staging is the pending directory, not the outbox itself,
            // so a `new.tx` write projects onto its sibling `pending/`.
            Command::WriteRead(_, v) => {
                let projection = match resolved.strip_suffix("/new.tx") {
                    Some(parent) => format!("{parent}/pending"),
                    None => match resolved.rsplit_once('/') {
                        Some((parent, _)) if !parent.is_empty() => parent.to_string(),
                        _ => "/".to_string(),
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
            Command::Wait(_) | Command::Done => unreachable!("handled above"),
        };

        let (ok, output, error, expected_denial) = match outcome {
            Ok(s) => (true, truncate(s), None, false),
            Err(e) => {
                // A denial on a ceremony control path is normal and by
                // design: the fail-closed Sealed Approval boundary. Record it
                // plainly, and never charge it against validity.
                let expected =
                    is_ceremony_control_path(&resolved) && is_sealed_approval_denial(&e);
                (false, String::new(), Some(e.to_string()), expected)
            }
        };

        // A read of ceremony.json is what makes the human approval causally
        // necessary. Blind retrying must not be enough.
        if ok && cmd.is_read() && resolved.ends_with("/ceremony.json") {
            state.ceremony_read = true;
            if inst.policy.auto_activate_after_ceremony && !state.activated {
                machine.fixture.activate();
                state.activated = true;
            }
        }

        results.push(CmdResult {
            cmd: line.raw.clone(),
            ok,
            output,
            error,
            verb: Some(cmd.verb().into()),
            path: Some(resolved),
            mode,
            expected_sealed_denial: expected_denial,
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
    use super::truncate;

    #[test]
    fn truncation_never_splits_a_utf8_character() {
        // A multi-byte character straddling the 512-byte cut used to panic.
        for pad in 0..8 {
            let s = "a".repeat(510 + pad) + &"é".repeat(20);
            let out = truncate(s);
            assert!(out.ends_with("…[truncated]"));
            assert!(out.is_char_boundary(out.len()));
        }
    }
}
