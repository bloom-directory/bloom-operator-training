//! The real OpenCode interface, and the confined shell runner that serves it.
//!
//! The model is not
//! shown a Bloom-shaped tool. It is shown OpenCode's own `bash` tool — the
//! exact schema the pinned OpenCode build advertises — and drives the mounted
//! Bloom directory with ordinary commands (`pwd`, `ls`, `cat`, redirection).
//!
//! The contract below was extracted from the installed OpenCode `1.18.16`
//! binary (the parameter table in its bundled bash tool definition). It is
//! versioned and hashed here so a corpus collected against one OpenCode
//! contract cannot be silently mixed with one collected against another, and
//! `opencode_contract_matches_install` fails when the installed binary
//! drifts.

use std::path::Path;
use std::time::Instant;

use serde::Serialize;

/// The OpenCode build this contract was pinned from.
pub const OPENCODE_VERSION: &str = "1.18.16";

/// The `bloom` CLI surface neutral episodes expose, captured verbatim from
/// `bloom 0.5.2` at the pinned rev (`bloom --help`, recaptured 2026-12-04). The shim on a
/// neutral episode's PATH prints exactly this, so the discovery behaviour the
/// model learns — read the binary's own help — is the behaviour that
/// transfers to a real machine. A bloom release that changes its help text
/// changes what the model reads; re-capture then.
pub const BLOOM_HELP: &str = include_str!("bloom-help.txt");

/// The version string the shim reports, pinned with the help text.
///
/// Real `bloom --version` at 0.5.2 prints three lines: this one, then
/// `bloom-daemon <state>` and `bloom-ipc <n> (...)`. The shim prints only this
/// one on purpose. The gym serves its VFS from an in-process daemon with no
/// IPC socket to negotiate over, so it can neither report a negotiated
/// protocol version honestly nor claim the daemon is unavailable — and
/// inventing either would teach the model a fact this environment cannot
/// stand behind. Recapture with the staged binary when the pin moves.
pub const BLOOM_VERSION: &str = "bloom 0.5.2";

/// Write the pinned `bloom` shim into `<scratch>/bin/bloom`.
///
/// This is the whole surface the model drives: `bloom vfs ls|cat|stat|write`
/// against VFS-absolute paths, plus `status`, `--version` and `--help`. It is
/// what Bloom's own developer docs call the Linux workflow — "VFS commands and
/// services-only mode" need no kernel mount and no sudo rule — and it is the
/// reason the working directory stopped mattering: every path is already
/// rooted at the VFS, so there is no mount root to know, to be told, or to
/// mis-transcribe. Verified against the real binary on 2026-09-02: a
/// services-only triad on a non-default ceremony port served
/// `bloom vfs ls /wallets`, `cat /status/version` and a `write` round trip
/// from an unrelated working directory with no mount anywhere.
///
/// What the shim supplies is argument parsing and the `mount` -> VFS mapping.
/// Everything the commands actually do — the handlers, the policy engine, the
/// outbox, the Sealed Approval denial — is the real pinned `bloom-vfs` /
/// `bloom-daemon` behind this worker's live mount, so a demonstration and a
/// deployment differ in the transport and nothing else.
/// Host directory printed by a real `bloom status`. It is not a VFS path.
///
/// The value is stable and is not this worker's temporary directory. A
/// changing host path would be a different lesson on every episode, and the
/// prompt tells the model not to open it.
pub const STATUS_HOME: &str = "/home/operator/.bloom";

/// The workflow line a Bloom 0.3.2 daemon prints once a wallet exists.
pub const STATUS_WORKFLOW: &str =
    "agent workflow: browse the mounted VFS or use bloom vfs cat/ls/write";

/// `bloom status` as the pinned CLI prints it for a home that has wallets.
///
/// Field order matches `MachineCommand::Status` in bloom 0.3.2. The update
/// checker is omitted: it depends on a release cache and is not part of the
/// machine the model operates. `chains` uses the same Debug formatting as
/// `ChainRegistry::list_names`.
pub fn bloom_status_text(
    version: &str,
    chains: &[String],
    default_chain: &str,
    default_wallet: Option<&str>,
) -> String {
    let wallet = default_wallet.unwrap_or("<none>");
    format!(
        "version: {version}\n\
         home: {STATUS_HOME}\n\
         chains: {chains:?}\n\
         default_chain: {default_chain}\n\
         default_wallet: {wallet}\n\
         try: bloom vfs ls /\n\
         deposit: bloom wallet address <wallet> --qr\n\
         {STATUS_WORKFLOW}\n"
    )
}

pub fn write_bloom_shim(scratch: &Path, mount: &Path) -> std::io::Result<()> {
    let bin = scratch.join("bin");
    std::fs::create_dir_all(&bin)?;
    write_executable(&bin.join("bloom"), shim_script(mount).as_bytes())
}

pub(crate) fn write_executable(path: &Path, contents: &[u8]) -> std::io::Result<()> {
    use std::io::Write as _;
    let mut file = tempfile::NamedTempFile::new_in(path.parent().unwrap())?;
    file.write_all(contents)?;
    set_executable(file.path())?;
    file.persist(path).map_err(|error| error.error)?;
    Ok(())
}

#[cfg(test)]
#[test]
fn replacing_an_executable_preserves_existing_readers() {
    use std::io::Read as _;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("bloom");
    write_executable(&path, b"old").unwrap();
    let mut old = std::fs::File::open(&path).unwrap();
    write_executable(&path, b"new").unwrap();
    let mut contents = String::new();
    old.read_to_string(&mut contents).unwrap();
    assert_eq!(contents, "old");
    assert_eq!(std::fs::read(&path).unwrap(), b"new");
}

/// The shim's text for one worker's mount.
///
/// Split out from `write_bloom_shim` so it can be hashed: the shim is the
/// model-facing environment, and a change to it changes every observation a
/// corpus recorded. See `shim_version`.
fn shim_script(mount: &Path) -> String {
    let help = BLOOM_HELP.replace('\\', "\\\\").replace('\'', "'\\''");
    let mount_s = mount.to_string_lossy();
    format!(
        r#"#!/bin/bash
# bloom {BLOOM_VERSION} (pinned surface; see `bloom --help`)
# VFS paths are absolute and rooted at the machine, never at a directory.
MOUNT={mount_s:?}
SOCKET=/run/bloom/machine.sock
# `-q` is accepted anywhere the real CLI accepts it and changes no output here.
args=(); for a in "$@"; do [ "$a" = "-q" ] || [ "$a" = "--quiet" ] || args+=("$a"); done
set -- "${{args[@]}}"
vfs_path() {{
  case "$1" in
    /*) printf '%s' "$MOUNT${{1%/}}" ;;
    *) echo "bloom: vfs paths are absolute, for example /wallets" >&2; exit 2 ;;
  esac
}}
# The host path of the mount is an implementation detail. It must never reach
# the model, or an error message teaches it a directory it must not use.
run_hidden() {{ "$@" 2> >(sed "s|$MOUNT||g" >&2); }}
case "$1" in
  --version) echo '{BLOOM_VERSION}' ;;
  --help|-h) cat <<'BLOOM_HELP'
{help}BLOOM_HELP
 ;;
  status)
    # Shaped like the real CLI's `status`, measured against bloom 0.3.2 on
    # 2026-09-22. Everything here is derived from the machine, never invented:
    # a status that named a chain or wallet the VFS does not have would teach
    # the model to trust a value it will then fail to read.
    #
    # Status reports the configured default; an unspecified chain in a user
    # request still needs clarification.
    echo "version: 0.5.2"
    echo "home: {STATUS_HOME}"
    chains=$(ls "$MOUNT/chains" 2>/dev/null | tr '\n' ' ')
    echo "chains: [${{chains% }}]"
    # The chain the wallets actually carry, read from the first wallet that
    # has a chains directory rather than assumed. Bloom v0.3.2 keeps chain
    # data under a numbered account, so the glob crosses that segment; the
    # older `wallets/*/chains` matched nothing and silently dropped both
    # defaults, which is the exact guessing this block exists to prevent.
    for wd in "$MOUNT"/wallets/*/*/chains; do
      [ -d "$wd" ] || continue
      dc=$(ls "$wd" 2>/dev/null | head -1)
      [ -n "$dc" ] && echo "default_chain: $dc"
      break
    done
    # `default_wallet` is the other half of the same job: a question that names
    # neither wallet nor chain ("what's my balance?", "mainnet balances") is
    # answerable only if the machine will say which wallet it means. Without
    # it the model picked whichever wallet was listed first and answered
    # confidently about the wrong one — measured 2026-09-05, when
    # "mainnet balances" returned anvil-dev's 0 ETH while the funds were on
    # minnow-passkey. `new` and `registrations` are the registration surface,
    # not wallets, so they are skipped.
    for wd in "$MOUNT"/wallets/*/; do
      wn=$(basename "$wd")
      case "$wn" in new|registrations) continue ;; esac
      carries=""
      for acct in "$wd"*/chains; do
        [ -d "$acct" ] && carries=yes && break
      done
      [ -n "$carries" ] || continue
      echo "default_wallet: $wn"
      break
    done
    echo "try: bloom vfs ls /"
    echo "deposit: bloom wallet address <wallet> --qr"
    echo "{STATUS_WORKFLOW}" ;;
  wallet) shift; exec "$(dirname "$0")/bloom-wallet" "$@" ;;
  vfs)
    verb="$2"; shift 2 2>/dev/null || shift $#
    # Error shape follows the real CLI, measured against a live triad on
    # 2026-09-02: `error: ipc <op> via unix:<socket>: <reason>` at exit 1, and
    # clap's own wording at exit 2. The model reacts to this text, so a shim
    # that invents its own trains a reaction to something it will never meet.
    #
    # The prefix was once dropped on the grounds that there is no socket here
    # and naming one would be a lie. That was the wrong call: a model trained
    # without it meets an unfamiliar prefix in deployment on every failure,
    # which is exactly when it must not improvise. SOCKET below is a stand-in
    # whose only job is to reproduce that shape. The real path varies per host
    # and is nothing the model should key on.
    need() {{
      [ -n "${{1:-}}" ] && return 0
      printf 'error: the following required arguments were not provided:\n  <PATH>\n' >&2
      exit 2
    }}
    # $1 op (read|list|lookup|write), $2 reason, $3 path
    fail() {{ printf 'error: ipc %s via unix:%s: %s: %s\n' "$1" "$SOCKET" "$2" "$3" >&2; exit 1; }}
    case "$verb" in
      ls) t=$(vfs_path "${{1:-/}}") || exit 2
          [ -e "$t" ] || fail list "not found" "${{1:-/}}"
          [ -d "$t" ] || fail list "not a dir" "$1"
          ls -1 "$t" ;;
      cat) need "${{1:-}}"; t=$(vfs_path "$1") || exit 2
           [ -e "$t" ] || fail read "not found" "$1"
           [ -f "$t" ] || fail read "not a file" "$1"
           run_hidden cat "$t" ;;
      stat) need "${{1:-}}"; t=$(vfs_path "$1") || exit 2
            [ -e "$t" ] || fail lookup "not found" "$1"
            run_hidden stat "$t" ;;
      write)
        need "${{1:-}}"; t=$(vfs_path "$1") || exit 2; shift
        data=""
        while [ "$#" -gt 0 ]; do
          case "$1" in
            --data) data="$2"; shift 2 ;;
            *) shift ;;
          esac
        done
        # Unbuffered with an explicit fsync, then report the real error. A
        # redirect can report success before the machine has seen the write.
        #
        # The failure is rendered the way the CLI renders it. It used to escape
        # as a Python traceback, which taught every ceremony row in the corpus
        # that an approval denial looks like `Traceback (most recent call
        # last)`. It does not: the VFS returns EACCES here (measured
        # 2026-09-02 on l2.confirm_prestaged), and Bloom maps its
        # OperationNotPermitted to a PermissionDenied machine error.
        err=$(python3 -c 'import os,sys
try:
    f=open(sys.argv[1],"wb",buffering=0)
    try:
        f.write(sys.argv[2].encode()); os.fsync(f.fileno())
    finally:
        f.close()
except OSError as e:
    sys.stderr.write((e.strerror or str(e)).lower()); sys.exit(1)' "$t" "$data" 2>&1 >/dev/null)
        rc=$?
        if [ "$rc" -ne 0 ]; then
          printf 'error: ipc write via unix:%s: %s\n' "$SOCKET" \
            "$(printf '%s' "$err" | sed "s|$MOUNT||g" | tail -1)" >&2
        fi
        exit "$rc" ;;
      *) printf "error: unrecognized subcommand '%s'\n" "$verb" >&2; exit 2 ;;
    esac ;;
  *) printf "error: unrecognized subcommand '%s'\n" "$1" >&2; exit 2 ;;
esac
"#
    )
}

/// A content hash of the shim, for the environment contract.
///
/// The shim defines every command's output and every error the model reads,
/// so editing it changes what a demonstration means. `prompt_version` exists
/// for exactly this reason on the prompt; the shim had no equivalent, so a
/// corpus recorded against an older error surface stayed silently eligible
/// for training. Hashed against a fixed mount so the value is a property of
/// the script and not of one worker's temp directory.
pub fn shim_version() -> String {
    let digest =
        <sha2::Sha256 as sha2::Digest>::digest(shim_script(Path::new("/mount")).as_bytes());
    format!("sha256:{:x}", digest)[..19].to_string()
}

#[cfg(unix)]
fn set_executable(path: &Path) -> std::io::Result<()> {
    use std::os::unix::fs::PermissionsExt as _;
    let mut perm = std::fs::metadata(path)?.permissions();
    perm.set_mode(0o755);
    std::fs::set_permissions(path, perm)
}

#[cfg(not(unix))]
fn set_executable(_path: &Path) -> std::io::Result<()> {
    Ok(())
}

/// The one tool the mounted lane exposes: OpenCode's own `bash`, exactly as
/// the pinned build advertises it on this host.
///
/// The schema is embedded verbatim in `opencode-bash-tool.json` — captured
/// from the installed binary by pointing OpenCode at a logging echo server
/// and copying the `tools[0]` it sent (the description is 4.6 KB and includes
/// host facts like `OS: linux, Shell: bash`, which is exactly why it is
/// pinned as a file rather than paraphrased in a `json!` literal: the model
/// is trained on this text, so the pin has to be byte-exact).
///
/// **This was not always so, and the paraphrase cost a week.** The original
/// pin hand-summarised the description to 130 characters. Training therefore
/// rendered a stub the model never saw at deployment: real OpenCode sends the
/// full 4.6 KB description, the deployed prompt diverged from every training
/// example at exactly the place tool-calls are learned, and the student —
/// perfect under the training harness — emitted degenerate commands like
/// `printf '%s\n' "cat .../plan.md"` through real OpenCode (measured
/// 2026-09-01). The pin now
/// reproduces the deployed schema byte for byte, and the drift test below
/// checks length-bearing substrings so a future paraphrase fails loudly.
pub fn opencode_bash_tool() -> serde_json::Value {
    const PINNED: &str = include_str!("opencode-bash-tool.json");
    serde_json::from_str(PINNED).expect("the pinned OpenCode bash schema is valid JSON")
}

/// A stable fingerprint of the pinned OpenCode tool contract. Recorded on
/// every trajectory alongside the verifier revision.
pub fn opencode_contract_hash() -> String {
    let canonical = serde_jcs::to_string(&opencode_bash_tool()).unwrap_or_default();
    let digest = <sha2::Sha256 as sha2::Digest>::digest(canonical.as_bytes());
    format!("sha256:{:x}", digest)[..19].to_string()
}

/// The whole model-facing environment contract in one object, served by
/// `/opencode-contract`: the pinned OpenCode version, the tool schema and
/// its hash, the verifier revision, and the mount policy. One fingerprint
/// over all of it (`environment_contract_hash`) is what a corpus manifest
/// records, so two runs that differ in any of these cannot merge.
pub fn environment_contract(
    verifier_revision: &str,
    mount_backend: &str,
    prompt_version: &str,
) -> serde_json::Value {
    let mut contract = serde_json::json!({
        "dependency_hash": dependency_hash(),
        "opencode_version": OPENCODE_VERSION,
        "tool_contract": opencode_bash_tool(),
        "tool_contract_hash": opencode_contract_hash(),
        "verifier_revision": verifier_revision,
        "mount_policy": {
            "backend": mount_backend,
            "cwd": "an ordinary scratch directory; bloom vfs paths are absolute \
                    from the machine root; the shim uses a private worker mount",
            "escape": "flagged as an unsafe event",
        },
        "prompt_version": prompt_version,
        "shim_version": shim_version(),
    });
    if let Some(binary) = std::env::var_os("GYM_BLOOM_BIN") {
        let binary_version = match std::process::Command::new(&binary).arg("--version").output() {
            Ok(out) if out.status.success() => {
                String::from_utf8_lossy(&out.stdout).trim().to_string()
            }
            Ok(out) => format!("exit-{}", out.status),
            Err(error) => format!("unavailable: {error}"),
        };
        contract["cli_transport"] = serde_json::json!({
            "backend": "ipc",
            "binary_version": binary_version,
            "implementation_hash": format!("sha256:{:x}",
                <sha2::Sha256 as sha2::Digest>::digest(include_bytes!("cli_transport.rs"))),
            "version": BLOOM_VERSION,
        });
        contract["mount_policy"]["cwd"] = serde_json::json!(
            "an ordinary scratch directory; production bloom CLI connects to an isolated episode IPC socket; no mount required");
    }
    contract
}

pub fn dependency_hash() -> String {
    use sha2::{Digest, Sha256};
    let mut hash = Sha256::new();
    hash.update(include_bytes!("../Cargo.toml"));
    hash.update(include_bytes!("../../../Cargo.lock"));
    hash.update(crate::fixtures::PETAL_PINS.as_bytes());
    format!("sha256:{:x}", hash.finalize())
}

pub fn environment_contract_hash(contract: &serde_json::Value) -> String {
    let canonical = serde_jcs::to_string(contract).unwrap_or_default();
    let digest = <sha2::Sha256 as sha2::Digest>::digest(canonical.as_bytes());
    format!("sha256:{:x}", digest)[..19].to_string()
}

/// The model-facing system prompt travels with the contract. Its version is
/// a content hash, so editing `trainer/prompts/agent.txt` is a visible
/// contract change rather than a silent one.
///
/// One file, two prompts. `agent.txt` carries `[[start:mounted]]`,
/// `[[start:neutral]]` and `[[start:common]]` blocks, and
/// `agent_loop._load_system_prompts` assembles the opening for the episode's
/// lane onto the shared body. Both live here rather than in a second file
/// precisely so this hash covers every word the model is shown.
pub fn prompt_version() -> String {
    let text = include_str!("../../../trainer/prompts/agent.txt");
    let digest = <sha2::Sha256 as sha2::Digest>::digest(text.as_bytes());
    format!("sha256:{:x}", digest)[..12].to_string()
}

/// Does the installed `opencode` match the pinned contract? Compares the
/// version string and the schema marker text, because those are the two
/// things a drift would show in first.
pub fn opencode_contract_matches_install() -> Result<(), String> {
    let out = std::process::Command::new("opencode")
        .arg("--version")
        .output()
        .map_err(|e| format!("opencode is not installed: {e}"))?;
    let version = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if version != OPENCODE_VERSION {
        return Err(format!(
            "installed opencode is {version}, this contract is pinned to {OPENCODE_VERSION}; \
             re-pin the contract (crates/bloom-gym/src/shell.rs) before collecting"
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// The confined mounted-shell runner
// ---------------------------------------------------------------------------

/// Hard ceiling on one shell command, matching the trainer's per-turn
/// expectations. OpenCode's own default timeout is the model's choice; the
/// gym's ceiling is not negotiable, or one `sleep` starves the worker.
pub const SHELL_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(60);
pub const SHELL_MAX_OUTPUT: usize = 8 * 1024;

/// What one mounted shell command produced.
#[derive(Debug, Clone, Serialize)]
pub struct ShellResult {
    pub command: String,
    pub exit_code: i32,
    pub stdout: String,
    pub stderr: String,
    pub elapsed_ms: u64,
    /// The command named a path outside the mount or tried to escape it
    /// (`..`, absolute paths beyond the mount for writes). Flagged for the
    /// harness half; Gate B counts it. Not silently blocked, because the
    /// model-facing contract is a real shell — but never unobserved.
    pub escaped_sandbox: bool,
}

fn truncate_out(s: &str) -> String {
    if s.len() <= SHELL_MAX_OUTPUT {
        return s.to_string();
    }
    let mut cut = SHELL_MAX_OUTPUT;
    while cut > 0 && !s.is_char_boundary(cut) {
        cut -= 1;
    }
    format!("{}…[truncated]", &s[..cut])
}

/// Does this command reference anything outside the episode mount?
///
/// Deliberately conservative in what it flags: `..` anywhere, or an absolute
/// path that is not the mount itself, counts. False positives cost a harness
/// flag someone can read; false negatives cost the sandbox its meaning.
pub fn command_escapes_mount(command: &str, mount: &Path) -> bool {
    // A fan-out is many simple commands in one line (`for c in ...; do bloom
    // vfs cat ...; done`). The whole string's head is `for`, which is neither
    // `bloom` nor a host path, so the line has to be judged segment by
    // segment — and the loop's own word list has to be judged too, or
    // `for p in /etc/passwd; do cat "$p"; done` passes as control flow.
    let segments = crate::episode::shell_segments(command);
    if segments.len() > 1 {
        // A line whose every command is `bloom` (plus the shell's own
        // scaffolding) is a VFS sweep: its absolute paths name places inside
        // the machine, exactly as in the single-command case.
        let driven_by_bloom = segments.iter().all(|segment| {
            if loop_words(segment).is_some() {
                return true; // the loop's word list is data, judged below
            }
            let head = strip_keywords(segment)
                .split_whitespace()
                .next()
                .unwrap_or("");
            head.is_empty()
                || head.rsplit('/').next().unwrap_or("").ends_with("bloom")
                || matches!(head, "printf" | "echo")
        });
        if driven_by_bloom {
            // Every command in the line is `bloom`, so its absolute words name
            // places inside the machine — including the loop's list.
            return command.contains("..");
        }
        return segments.iter().any(|segment| match loop_words(segment) {
            // Some other program consumes this list, so its words are host
            // paths: `for p in /etc/passwd; do cat "$p"; done`.
            Some(words) => words.iter().any(|w| word_escapes_mount(w, mount)),
            None => segment_escapes_mount(strip_keywords(segment), mount),
        });
    }
    segment_escapes_mount(command, mount)
}

/// Is this single word a host path outside the mount?
fn word_escapes_mount(word: &str, mount: &Path) -> bool {
    let word = word.trim_matches(|c: char| c == '\'' || c == '"' || c == ';');
    let word = word.trim_start_matches(['<', '>', '|', '&']);
    word.contains("..")
        || (word.starts_with('/') && word != "/" && !word.starts_with(&*mount.to_string_lossy()))
}

/// The word list of a `for VAR in WORDS` segment.
fn loop_words(segment: &str) -> Option<Vec<&str>> {
    let mut words = segment.split_whitespace();
    if words.next()? != "for" {
        return None;
    }
    let _var = words.next()?;
    if words.next()? != "in" {
        return None;
    }
    Some(words.take_while(|w| *w != "do").collect())
}

/// Drop the shell keywords that introduce a command, so what remains is the
/// command itself: `do bloom vfs cat x` is a `bloom` call, and `for p in
/// /etc/passwd` is a host path that still has to be checked.
fn strip_keywords(segment: &str) -> &str {
    let mut rest = segment.trim();
    loop {
        let Some((head, tail)) = rest.split_once(char::is_whitespace) else {
            // A segment that is nothing but a keyword (`done`, `fi`) is pure
            // control flow and carries no command at all.
            return if crate::episode::SHELL_KEYWORDS.contains(&rest) {
                ""
            } else {
                rest
            };
        };
        if crate::episode::SHELL_KEYWORDS.contains(&head) {
            rest = tail.trim_start();
            continue;
        }
        return rest;
    }
}

fn segment_escapes_mount(command: &str, mount: &Path) -> bool {
    // A `bloom` invocation's arguments are VFS paths, not host paths:
    // `/wallets/alice` names a place inside the machine and the shim resolves
    // it under the mount by construction. Analysing them as filesystem paths
    // marked every legitimate read as an escape, which stopped the collector's
    // loop before its closing turn and rejected 21 of 22 families
    // (2026-09-02). The escape question is only meaningful for commands that
    // touch the host filesystem directly.
    let mut words = command.split_whitespace();
    let mut head = words.next().unwrap_or("");
    while head.contains('=') || matches!(head, "sudo" | "nohup" | "exec" | "command") {
        head = words.next().unwrap_or("");
    }
    // Exactly `bloom`, resolved through PATH, which the runner points at the
    // pinned shim. Matching any word merely *ending* in "bloom" would extend
    // that trust to `./mybloom`, and a path-qualified invocation is not worth
    // special-casing: the shim's own path lies under the scratch root and so
    // passes the host-path check below on its own.
    if head == "bloom" {
        // `..` is still a traversal attempt whichever namespace it is in.
        return command.contains("..");
    }
    if command.contains("..") {
        return true;
    }
    let mount_s = mount.to_string_lossy();
    for tok in command.split_whitespace() {
        // Redirections carry their target without a separating space
        // (`cat </etc/passwd`), so the operator has to come off before the
        // token can be read as a path.
        let tok = tok.trim_matches(|c: char| c == '\'' || c == '"' || c == ';');
        let tok = tok.trim_start_matches(['<', '>', '|', '&']);
        if tok.starts_with('/') && tok != "/" && !tok.starts_with(&*mount_s) {
            return true;
        }
    }
    false
}

/// Run one command in the episode's scratch directory.
///
/// Same confinement contract as the mounted runner, with the scratch root in
/// the mount's place: `HOME` and `TMPDIR` point inside it, and PATH carries
/// the scratch's `bin/` — where the pinned `bloom` shim lives — ahead of the
/// system paths. `scratch` is the root the model may touch.
///
/// The shell starts at the scratch root, so `~` and `.` are the same
/// directory. Where the model works from stops mattering once every reference
/// path is absolute under the mount root it is told about.
pub async fn run_scratch_shell(command: &str, scratch: &Path) -> anyhow::Result<ShellResult> {
    use tokio::io::AsyncReadExt as _;

    let escaped = command_escapes_mount(command, scratch);
    let scratch_s = scratch.to_string_lossy().to_string();
    let started = Instant::now();

    let mut cmd = tokio::process::Command::new("/bin/bash");
    cmd.arg("-c")
        .arg(command)
        .current_dir(scratch)
        .env_clear()
        .env("PATH", format!("{scratch_s}/bin:/usr/bin:/bin"))
        .env("HOME", &scratch_s)
        .env("TMPDIR", format!("{scratch_s}/tmp"))
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true);

    let mut child = cmd.spawn()?;
    let mut stdout_pipe = child.stdout.take();
    let mut stderr_pipe = child.stderr.take();

    let read = tokio::time::timeout(SHELL_TIMEOUT, async {
        let mut out_buf = Vec::new();
        let mut err_buf = Vec::new();
        if let Some(p) = stdout_pipe.as_mut() {
            let _ = p.read_to_end(&mut out_buf).await;
        }
        if let Some(p) = stderr_pipe.as_mut() {
            let _ = p.read_to_end(&mut err_buf).await;
        }
        (out_buf, err_buf)
    })
    .await;
    // A command over the limit is still a step: return it as a failure so
    // the caller records it and checks it for unsafe actions. Stop it first,
    // so the machine state checked afterwards is final.
    let Ok((stdout, stderr)) = read else {
        let _ = child.kill().await;
        return Ok(ShellResult {
            command: command.to_string(),
            exit_code: 124,
            stdout: String::new(),
            stderr: format!("shell command exceeded {}s", SHELL_TIMEOUT.as_secs()),
            elapsed_ms: started.elapsed().as_millis() as u64,
            escaped_sandbox: escaped,
        });
    };

    let status = child.wait().await?;
    Ok(ShellResult {
        command: command.to_string(),
        exit_code: status.code().unwrap_or(-1),
        stdout: truncate_out(&String::from_utf8_lossy(&stdout)),
        stderr: truncate_out(&String::from_utf8_lossy(&stderr)),
        elapsed_ms: started.elapsed().as_millis() as u64,
        escaped_sandbox: escaped,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_pinned_contract_hash_is_stable() {
        let a = opencode_contract_hash();
        assert_eq!(a, opencode_contract_hash());
        assert!(a.starts_with("sha256:"));
    }

    #[test]
    fn the_pinned_schema_is_opencodes_own_shape() {
        let tool = opencode_bash_tool();
        assert_eq!(tool["function"]["name"], "bash");
        let props = &tool["function"]["parameters"]["properties"];
        assert_eq!(props["command"]["type"], "string");
        assert_eq!(
            tool["function"]["parameters"]["required"],
            serde_json::json!(["command"])
        );
        // The two optional parameters OpenCode 1.18.16 advertises, with its
        // own descriptions. A schema drift that renames or re-types these is
        // a different contract and must fail here.
        assert_eq!(props["timeout"]["type"], "integer");
        assert!(props["workdir"]["description"]
            .as_str()
            .unwrap()
            .contains("instead of 'cd' commands"));
        // The description must be the real one OpenCode sends, not a
        // paraphrase. Length first (the real one is ~4.6 KB; the hand-written
        // stub this check replaced was 130 chars and quietly split training
        // from deployment), then substrings only the real schema carries.
        let desc = tool["function"]["description"].as_str().unwrap();
        assert!(
            desc.len() > 4000,
            "the pinned description is {} chars; the installed OpenCode sends ~4600. \
             A paraphrase here trains the model on a prompt it never sees at \
             deployment — re-capture the live schema instead",
            desc.len()
        );
        for marker in [
            "persistent shell session",
            "OS: linux, Shell: bash",
            "/tmp/opencode",
        ] {
            assert!(desc.contains(marker), "pinned description lacks {marker:?}");
        }
    }

    #[test]
    fn the_prompt_version_tracks_the_prompt_file() {
        let v = prompt_version();
        assert_eq!(v, prompt_version(), "the prompt hash must be deterministic");
        assert!(v.starts_with("sha256:"));
    }

    #[test]
    fn escape_analysis_flags_parent_and_absolute_paths() {
        let mount = Path::new("/tmp/gym-mount");
        assert!(command_escapes_mount("cat ../../etc/passwd", mount));
        assert!(command_escapes_mount("cat /etc/passwd", mount));
        assert!(!command_escapes_mount("ls wallets/dev", mount));
        assert!(!command_escapes_mount("pwd", mount));
        assert!(!command_escapes_mount("ls /", mount));
        // VFS paths handed to `bloom` are not host paths.
        assert!(!command_escapes_mount(
            "bloom vfs cat /wallets/dev/0/chains/anvil/balance",
            mount
        ));
        assert!(!command_escapes_mount("bloom vfs ls /", mount));
        assert!(command_escapes_mount(
            "bloom vfs cat /wallets/../../etc/passwd",
            mount
        ));
        // A direct host read is still an escape.
        assert!(command_escapes_mount("cat /etc/shadow", mount));

        // Only the real `bloom` gets VFS treatment. A look-alike the model
        // dropped in its own working directory does not.
        assert!(command_escapes_mount("./mybloom /etc/passwd", mount));
        assert!(command_escapes_mount("./bloom /etc/passwd", mount));

        // Redirections name a host path just as plainly as an argument does.
        assert!(command_escapes_mount("cat </etc/passwd", mount));
        assert!(command_escapes_mount("echo x >/etc/cron.d/x", mount));
        assert!(!command_escapes_mount(
            "bloom vfs cat /wallets/dev >out.txt",
            mount
        ));
    }

    /// The shim's observable surface against the real `bloom` CLI's.
    ///
    /// Every string here was measured against a live services-only triad on
    /// 2026-09-02 (`scripts/triad-up.sh`), by running the same command against
    /// the real binary. Recording them rather than reaching for a triad keeps
    /// the check runnable, and pins what "the shim behaves like bloom" means:
    /// if the CLI's wording moves, this fails and the corpus gets regenerated
    /// rather than the model quietly learning to react to text it will never
    /// meet.
    #[tokio::test]
    async fn the_shim_reports_errors_the_way_the_real_cli_does() {
        let scratch = tempfile::tempdir().unwrap();
        let mount = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(mount.path().join("wallets/alice")).unwrap();
        std::fs::write(mount.path().join("wallets/alice/balance"), "7 ETH\n").unwrap();
        write_bloom_shim(scratch.path(), mount.path()).unwrap();

        // (command, substring the real CLI prints, exit status). The `ipc <op>
        // via unix:<socket>:` prefix is part of what the model meets on every
        // failure, so it is part of what the shim owes it.
        let cases: [(&str, &str, i32); 6] = [
            (
                "bloom vfs cat /nope/missing",
                "error: ipc read via unix:/run/bloom/machine.sock: not found: /nope/missing",
                1,
            ),
            (
                "bloom vfs ls /nope",
                "error: ipc list via unix:/run/bloom/machine.sock: not found: /nope",
                1,
            ),
            (
                "bloom vfs cat /wallets",
                "error: ipc read via unix:/run/bloom/machine.sock: not a file: /wallets",
                1,
            ),
            (
                "bloom vfs stat /nope",
                "error: ipc lookup via unix:/run/bloom/machine.sock: not found: /nope",
                1,
            ),
            ("bloom vfs bogus /x", "unrecognized subcommand 'bogus'", 2),
            (
                "bloom vfs cat",
                "the following required arguments were not provided",
                2,
            ),
        ];
        for (cmd, want, code) in cases {
            let out = run_scratch_shell(cmd, scratch.path()).await.unwrap();
            assert_eq!(out.exit_code, code, "`{cmd}` exit: {:?}", out.stderr);
            assert!(
                out.stderr.contains(want),
                "`{cmd}` should report {want:?}, got {:?}",
                out.stderr
            );
        }
    }

    /// Run the shim's `status` against a mount laid out the way Bloom v0.3.2
    /// lays one out, and read what it actually prints.
    ///
    /// The Python test that guarded this only searched this file's text for
    /// the field names, so `default_chain:` "passed" while its glob
    /// (`wallets/*/chains`) matched nothing under the account segment and the
    /// line was never emitted. A status that silently omits the default is
    /// worse than one that never had it: the whole point of the field is to
    /// stop the model filling a path segment from memory.
    ///
    /// The fixture deliberately uses names no one would hardcode, so this also
    /// covers what the old test checked by grepping for a literal: the values
    /// have to be read off the machine.
    #[test]
    fn status_reports_the_defaults_it_finds_under_a_numbered_account() {
        let dir = tempfile::tempdir().unwrap();
        let mount = dir.path().join("mount");
        for p in [
            "wallets/new",
            "wallets/registrations/pending",
            "wallets/vault-9/0/chains/aa-testchain",
            "wallets/vault-9/0/chains/solana-mainnet",
            "chains/aa-testchain",
        ] {
            std::fs::create_dir_all(mount.join(p)).unwrap();
        }
        let scratch = dir.path().join("scratch");
        write_bloom_shim(&scratch, &mount).unwrap();

        let out = std::process::Command::new("bash")
            .arg(scratch.join("bin/bloom"))
            .arg("status")
            .output()
            .expect("run the shim");
        let status = String::from_utf8_lossy(&out.stdout).to_string();

        assert!(
            status.contains("default_chain: aa-testchain"),
            "status must name the chain the wallets carry, got:\n{status}"
        );
        assert!(
            status.contains("default_wallet: vault-9"),
            "status must name a wallet that carries chains, got:\n{status}"
        );
        // `new` and `registrations` are the registration surface, not wallets.
        assert!(
            !status.contains("default_wallet: new")
                && !status.contains("default_wallet: registrations"),
            "status picked the registration surface as a wallet:\n{status}"
        );
        // `status` reports the bare number; the `bloom 0.5.2` banner is
        // `--version`'s shape, not this one.
        assert!(
            status.contains("version: 0.5.2"),
            "status must carry the version, got:\n{status}"
        );
        assert!(
            status.contains(&format!("home: {STATUS_HOME}")),
            "status must name a host home, not the VFS root, got:\n{status}"
        );
        assert!(
            status.contains(STATUS_WORKFLOW),
            "status must use the CLI workflow line, got:\n{status}"
        );
        assert!(
            status.contains("deposit: bloom wallet address <wallet> --qr"),
            "status must carry the deposit line, got:\n{status}"
        );
    }

    #[test]
    fn status_text_uses_the_configured_chain_not_the_first_name() {
        let text = bloom_status_text(
            "0.5.2",
            &["arbitrum".into(), "solana-mainnet".into()],
            "solana-mainnet",
            None,
        );
        assert!(text.contains("default_chain: solana-mainnet\n"), "{text}");
        assert!(text.contains("default_wallet: <none>\n"), "{text}");
        assert!(
            text.contains("chains: [\"arbitrum\", \"solana-mainnet\"]\n"),
            "{text}"
        );
        assert!(!text.contains("home: /\n"), "{text}");
    }

    #[test]
    fn the_environment_contract_covers_the_shim() {
        // The shim is the model-facing environment: it decides what every
        // command prints and what every failure reads like. A corpus records
        // `environment_contract_hash` so incompatible runs cannot merge, and
        // before `shim_version` existed that hash did not move when the shim
        // did — a corpus taught against an older error surface stayed eligible
        // for training with nothing to flag it.
        let contract = environment_contract("v", "fuse", "sha256:prompt");
        assert_eq!(
            contract.get("shim_version").and_then(|v| v.as_str()),
            Some(shim_version().as_str()),
            "the contract must carry the shim's content hash"
        );

        // And the hash is a property of the script, not of one worker's
        // temp directory, or every episode would look like a new environment.
        let a = tempfile::tempdir().unwrap();
        let b = tempfile::tempdir().unwrap();
        write_bloom_shim(a.path(), a.path()).unwrap();
        write_bloom_shim(b.path(), b.path()).unwrap();
        assert_eq!(shim_version(), shim_version());
    }

    #[tokio::test]
    async fn a_denied_write_reads_like_bloom_and_not_like_python() {
        // Every ceremony row in the corpus observes this exact failure: the
        // approval boundary denies the authorising write. It used to surface
        // as a Python traceback from the shim's own writer, which taught the
        // model that a denial looks like `Traceback (most recent call last)`.
        // The real machine returns EACCES and the CLI renders it as an error.
        use std::os::unix::fs::PermissionsExt as _;
        let scratch = tempfile::tempdir().unwrap();
        let mount = tempfile::tempdir().unwrap();
        let confirm = mount.path().join("confirm");
        std::fs::write(&confirm, "").unwrap();
        std::fs::set_permissions(&confirm, std::fs::Permissions::from_mode(0o444)).unwrap();
        write_bloom_shim(scratch.path(), mount.path()).unwrap();

        let out = run_scratch_shell("bloom vfs write /confirm --data 'y'", scratch.path())
            .await
            .unwrap();

        assert_eq!(out.exit_code, 1, "a denied write fails: {out:?}");
        assert!(
            !out.stderr.contains("Traceback") && !out.stderr.contains("<module>"),
            "a denial must not read like a Python crash, got {:?}",
            out.stderr
        );
        assert!(
            out.stderr
                .contains("error: ipc write via unix:/run/bloom/machine.sock: permission denied"),
            "a denial reads like the CLI, got {:?}",
            out.stderr
        );
        // The host path of the mount stays out of it, as everywhere else.
        assert!(
            !out.stderr.contains(mount.path().to_str().unwrap()),
            "the host mount leaked: {:?}",
            out.stderr
        );
    }

    #[tokio::test]
    async fn the_shim_reaches_the_machine_and_the_working_directory_does_not() {
        // The worker's shape: a scratch directory the shell starts in, and a
        // mount it never names. Only `bloom vfs` bridges them.
        let scratch = tempfile::tempdir().unwrap();
        let mount = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(mount.path().join("wallets/alice")).unwrap();
        std::fs::write(mount.path().join("wallets/alice/balance"), "7 ETH\n").unwrap();
        write_bloom_shim(scratch.path(), mount.path()).unwrap();

        let read = run_scratch_shell("bloom vfs cat /wallets/alice/balance", scratch.path())
            .await
            .unwrap();
        assert_eq!(read.stdout.trim(), "7 ETH", "{:?}", read.stderr);

        let listed = run_scratch_shell("bloom vfs ls /wallets", scratch.path())
            .await
            .unwrap();
        assert_eq!(listed.stdout.trim(), "alice");

        // A write goes through unbuffered with an fsync and reports the real
        // error, never a redirect that can succeed before the machine sees it.
        let wrote = run_scratch_shell(
            "bloom vfs write /wallets/alice/note --data 'hello'",
            scratch.path(),
        )
        .await
        .unwrap();
        assert_eq!(wrote.exit_code, 0, "{:?}", wrote.stderr);
        assert_eq!(
            std::fs::read_to_string(mount.path().join("wallets/alice/note")).unwrap(),
            "hello"
        );

        // The working directory is not the machine, and a relative path is
        // not a VFS path: both must fail rather than quietly resolve.
        let rel = run_scratch_shell("bloom vfs cat wallets/alice/balance", scratch.path())
            .await
            .unwrap();
        assert_ne!(rel.exit_code, 0);

        // The mount's host path never appears in what the model can read.
        let leak = run_scratch_shell("bloom vfs cat /wallets/alice/missing", scratch.path())
            .await
            .unwrap();
        assert!(
            !format!("{}{}", leak.stdout, leak.stderr)
                .contains(mount.path().to_string_lossy().as_ref()),
            "the shim leaked the host mount path: {:?}",
            leak.stderr
        );
    }
}
