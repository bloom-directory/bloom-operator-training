//! The one model-facing tool, `bloom_vfs`
//! (`docs/12-minimal-verified-imitation-plan.md`, contract 1).
//!
//! One call performs one operation and returns one observation. The action is
//! validated here, before anything touches the daemon, so that a malformed
//! call is a *result the model can read and learn from* rather than an HTTP
//! error the trainer has to guess about. Infrastructure failures are non-2xx;
//! a bad argument is a 200 with `ok: false`.
//!
//! The canonical form is this struct, not any provider's XML or JSON dialect.
//! Qwen3-Coder and Qwen3-0.6B have different official tool-call templates, so
//! the corpus stores canonical actions and each model's tokenizer renders them
//! only at its own boundary.

use serde::{Deserialize, Serialize};

use crate::dsl::Command;
use crate::exec::MAX_TOTAL_WAIT_MS;

pub const TOOL_NAME: &str = "bloom_vfs";

/// Every operation the tool exposes, in the order the plan lists them.
pub const OPS: [&str; 9] = [
    "wallet",
    "list",
    "lookup",
    "read",
    "read_at_block",
    "write",
    "write_then_lookup",
    "run",
    "wait",
];

/// The argument names the tool accepts. Anything else is rejected by name, so
/// a model that invents a field is told which one.
const FIELDS: [&str; 7] = [
    "op",
    "path",
    "data",
    "block",
    "projection",
    "args",
    "milliseconds",
];

/// One canonical `bloom_vfs.arguments` object.
///
/// Field order here is the canonical serialisation order: trajectory hashes
/// depend on it, so do not reorder without bumping the corpus schema version.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Action {
    pub op: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub block: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub projection: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub args: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub milliseconds: Option<u64>,
}

impl Action {
    /// A one-line rendering used for logs and for the episode's script echo.
    pub fn to_line(&self) -> String {
        serde_json::to_string(self).unwrap_or_else(|_| format!("{{\"op\":\"{}\"}}", self.op))
    }

    fn at(op: &str, path: &str) -> Self {
        Action {
            op: op.to_string(),
            path: Some(path.to_string()),
            data: None,
            block: None,
            projection: None,
            args: None,
            milliseconds: None,
        }
    }

    /// The canonical action equivalent of one DSL command, where one exists.
    ///
    /// The bridge that lets the reference scripts — written in the single-turn
    /// action DSL, and already the environment's calibration fixtures — be
    /// replayed turn by turn through `/step`. `done` has no equivalent on
    /// purpose: ending the episode is the harness noticing there was no tool
    /// call, not an operation the model performs.
    pub fn from_command(cmd: &Command) -> Option<Self> {
        Some(match cmd {
            Command::Wallet(args) => Action {
                op: "wallet".into(),
                path: None,
                args: Some(args.clone()),
                data: None,
                block: None,
                projection: None,
                milliseconds: None,
            },
            Command::Ls(p) => Action::at("list", p),
            Command::Stat(p) => Action::at("lookup", p),
            Command::Cat(p) => Action::at("read", p),
            Command::CatBlock(p, b) => Action {
                block: Some(*b),
                ..Action::at("read_at_block", p)
            },
            Command::Write(p, v) => Action {
                data: Some(serde_json::Value::String(v.clone())),
                ..Action::at("write", p)
            },
            Command::WriteJson(p, v) => Action {
                data: Some(v.clone()),
                ..Action::at("write", p)
            },
            Command::WriteRead(p, v, proj) => Action {
                data: Some(
                    serde_json::from_str(v)
                        .unwrap_or_else(|_| serde_json::Value::String(v.clone())),
                ),
                projection: proj.clone(),
                ..Action::at("write_then_lookup", p)
            },
            Command::Run(p, args) => Action {
                args: Some(args.clone()),
                ..Action::at("run", p)
            },
            Command::Wait(ms) => Action {
                op: "wait".into(),
                path: None,
                data: None,
                block: None,
                projection: None,
                args: None,
                milliseconds: Some(*ms),
            },
            // `tree`, `grep` and `readlink` have no tool operation: the tool
            // surface is deliberately narrower than the DSL, and no task needs
            // them. `done` has none because ending the episode is not an
            // operation the model performs. `approve` has none *on purpose*:
            // it is the harness-only human event, and keeping it out of the
            // canonical action is what makes self-approval inexpressible
            // (`docs/13`, contract 3).
            Command::Tree(..)
            | Command::Grep(..)
            | Command::Readlink(_)
            | Command::Approve
            | Command::Done => return None,
        })
    }
}

/// Every canonical action a DSL script lowers to, in order. `None` when the
/// script uses a verb the tool does not expose. `done` and `approve` are
/// skipped rather than failing the lowering: the first is the harness's
/// terminator, the second is the harness's simulated human event — neither is
/// a model action, and both are replayed by the harness itself.
pub fn actions_for_script(script: &str, max_commands: usize) -> Option<Vec<Action>> {
    let (lines, _) = crate::dsl::parse_script(script, max_commands);
    let mut out = Vec::new();
    for line in &lines {
        let cmd = line.cmd.as_ref().ok()?;
        if matches!(cmd, Command::Done | Command::Approve) {
            continue;
        }
        out.push(Action::from_command(cmd)?);
    }
    Some(out)
}

fn absolute(name: &str, p: &str) -> Result<String, String> {
    if p.starts_with('/') {
        Ok(p.to_string())
    } else {
        Err(format!(
            "{name} must be an absolute path starting with `/`: {p:?}"
        ))
    }
}

/// The JSON schema advertised to the model. Kept next to the validator so the
/// two cannot drift: everything the schema promises, `parse` enforces.
pub fn tool_schema() -> serde_json::Value {
    serde_json::json!({
        "type": "function",
        "function": {
            "name": TOOL_NAME,
            "description":
                "Perform one operation against the Bloom machine's virtual filesystem \
                 and return one observation. Paths are absolute, starting at `/`. \
                 Call it repeatedly, reading each result before deciding the next call. \
                 Answer in plain text (with no tool call) only when the work is finished.",
            "parameters": {
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "op": {
                        "type": "string",
                        "enum": OPS,
                        "description":
                            "list: directory entries. lookup: kind, mode and size. \
                             read: file contents. read_at_block: contents at a past block. \
                             write: write a value to a writable path. \
                             write_then_lookup: write, then list what it produced. \
                             run: read a `/tools/...` shim with its arguments as path \
                             segments. wait: sleep, for state that settles asynchronously."
                    },
                    "path": {
                        "type": "string",
                        "description": "Absolute VFS path. Required for every op except `wait`."
                    },
                    "data": {
                        "description": "The value to write. `write` and `write_then_lookup` only. \
                                        A JSON object is written verbatim; a string is written as text."
                    },
                    "block": {
                        "type": "integer",
                        "minimum": 0,
                        "description": "Block number. `read_at_block` only, and only \
                                        under `/chains/...` — wallet paths have no \
                                        historical view and answer `unsupported`."
                    },
                    "projection": {
                        "type": "string",
                        "description": "Absolute path to list after the write. \
                                        `write_then_lookup` only; defaults to the sibling \
                                        `pending/` directory for an outbox write."
                    },
                    "args": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Arguments appended to the shim path. `run` only."
                    },
                    "milliseconds": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": MAX_TOTAL_WAIT_MS,
                        "description": "How long to sleep. `wait` only."
                    }
                },
                "required": ["op"]
            }
        }
    })
}

/// A stable fingerprint of the advertised schema, recorded on every trajectory
/// so a corpus collected against one tool contract cannot be silently mixed
/// with a corpus collected against another.
pub fn tool_schema_hash() -> String {
    let canonical = serde_jcs::to_string(&tool_schema()).unwrap_or_default();
    let digest = <sha2::Sha256 as sha2::Digest>::digest(canonical.as_bytes());
    format!("sha256:{:x}", digest)[..19].to_string()
}

/// Validate one canonical arguments object and lower it to an executor
/// command.
///
/// Rejects unknown operations, unknown fields, relative paths, missing
/// required fields, and fields that do not apply to the selected operation.
/// The error string is what the model sees, so it names the fix.
pub fn parse(value: &serde_json::Value) -> Result<(Action, Command), String> {
    let obj = value
        .as_object()
        .ok_or_else(|| "arguments must be a JSON object".to_string())?;

    for key in obj.keys() {
        if !FIELDS.contains(&key.as_str()) {
            return Err(format!(
                "unknown argument `{key}`; bloom_vfs takes {}",
                FIELDS.join(", ")
            ));
        }
    }

    let op = obj
        .get("op")
        .ok_or_else(|| "missing required argument `op`".to_string())?
        .as_str()
        .ok_or_else(|| "`op` must be a string".to_string())?
        .to_string();
    if !OPS.contains(&op.as_str()) {
        return Err(format!(
            "unknown operation `{op}`; bloom_vfs supports {}",
            OPS.join(", ")
        ));
    }

    // Which optional fields this operation is allowed to carry. `path` is
    // handled separately because every operation but `wait` requires it.
    let allowed: &[&str] = match op.as_str() {
        "list" | "lookup" | "read" => &[],
        "read_at_block" => &["block"],
        "write" => &["data"],
        "write_then_lookup" => &["data", "projection"],
        "run" | "wallet" => &["args"],
        "wait" => &["milliseconds"],
        _ => unreachable!("op was checked against OPS"),
    };
    for key in obj.keys() {
        if key == "op" || key == "path" {
            continue;
        }
        if !allowed.contains(&key.as_str()) {
            return Err(format!("`{key}` does not apply to op `{op}`"));
        }
    }

    let path = match obj.get("path") {
        Some(serde_json::Value::String(s)) => Some(s.clone()),
        Some(_) => return Err("`path` must be a string".into()),
        None => None,
    };
    if op == "wait" || op == "wallet" {
        if path.is_some() {
            return Err("`path` does not apply to op `wait`".into());
        }
    } else if path.is_none() {
        return Err(format!("op `{op}` requires `path`"));
    }
    let path = match &path {
        Some(p) => Some(absolute("path", p)?),
        None => None,
    };

    let mut action = Action {
        op: op.clone(),
        path: path.clone(),
        data: None,
        block: None,
        projection: None,
        args: None,
        milliseconds: None,
    };

    let cmd = match op.as_str() {
        "wallet" => {
            let args: Vec<String> =
                serde_json::from_value(obj.get("args").cloned().ok_or("wallet requires args")?)
                    .map_err(|_| "args must be strings")?;
            if args.is_empty()
                || args.len() > 4
                || args.iter().any(|s| {
                    s.is_empty()
                        || s.len() > 128
                        || s.contains('/')
                        || s.chars().any(char::is_whitespace)
                })
            {
                return Err("invalid wallet command arguments".into());
            }
            action.args = Some(args.clone());
            Command::Wallet(args)
        }
        "list" => Command::Ls(path.clone().unwrap()),
        "lookup" => Command::Stat(path.clone().unwrap()),
        "read" => Command::Cat(path.clone().unwrap()),
        "read_at_block" => {
            let block = obj
                .get("block")
                .ok_or_else(|| "op `read_at_block` requires `block`".to_string())?
                .as_u64()
                .ok_or_else(|| "`block` must be a non-negative integer".to_string())?;
            action.block = Some(block);
            Command::CatBlock(path.clone().unwrap(), block)
        }
        "write" | "write_then_lookup" => {
            let data = obj
                .get("data")
                .ok_or_else(|| format!("op `{op}` requires `data`"))?
                .clone();
            if data.is_null() {
                return Err("`data` must not be null".into());
            }
            action.data = Some(data.clone());
            let projection = match obj.get("projection") {
                Some(serde_json::Value::String(s)) => Some(absolute("projection", s)?),
                Some(_) => return Err("`projection` must be a string".into()),
                None => None,
            };
            action.projection = projection.clone();
            let p = path.clone().unwrap();
            if op == "write" {
                match data {
                    serde_json::Value::String(s) => Command::Write(p, s),
                    other => Command::WriteJson(p, other),
                }
            } else {
                let text = match data {
                    serde_json::Value::String(s) => s,
                    other => other.to_string(),
                };
                Command::WriteRead(p, text, projection)
            }
        }
        "run" => {
            let args = match obj.get("args") {
                None => Vec::new(),
                Some(serde_json::Value::Array(items)) => {
                    let mut out = Vec::with_capacity(items.len());
                    for item in items {
                        let s = item
                            .as_str()
                            .ok_or_else(|| "`args` must be a list of strings".to_string())?;
                        if s.is_empty() {
                            return Err("`args` entries must not be empty".into());
                        }
                        if s.contains('/') || s.chars().any(char::is_whitespace) {
                            return Err(format!(
                                "`args` entry {s:?} may not contain `/` or whitespace; \
                                 each argument is one path segment"
                            ));
                        }
                        out.push(s.to_string());
                    }
                    out
                }
                Some(_) => return Err("`args` must be a list of strings".into()),
            };
            action.args = Some(args.clone());
            Command::Run(path.clone().unwrap(), args)
        }
        "wait" => {
            let ms = obj
                .get("milliseconds")
                .ok_or_else(|| "op `wait` requires `milliseconds`".to_string())?
                .as_u64()
                .ok_or_else(|| "`milliseconds` must be a non-negative integer".to_string())?;
            if ms > MAX_TOTAL_WAIT_MS {
                return Err(format!(
                    "`milliseconds` must be at most {MAX_TOTAL_WAIT_MS}"
                ));
            }
            action.milliseconds = Some(ms);
            Command::Wait(ms)
        }
        _ => unreachable!("op was checked against OPS"),
    };

    Ok((action, cmd))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn ok(v: serde_json::Value) -> Command {
        parse(&v)
            .unwrap_or_else(|e| panic!("{v} should parse: {e}"))
            .1
    }

    fn err(v: serde_json::Value) -> String {
        match parse(&v) {
            Ok((_, c)) => panic!("{v} should have been rejected, got {c:?}"),
            Err(e) => e,
        }
    }

    #[test]
    fn the_canonical_call_from_the_plan_parses() {
        assert_eq!(
            ok(json!({"op": "read", "path": "/wallets/alice/0/chains/anvil/outbox/pending"})),
            Command::Cat("/wallets/alice/0/chains/anvil/outbox/pending".into())
        );
    }

    #[test]
    fn every_advertised_op_is_reachable() {
        let calls = [
            json!({"op":"wallet", "args":["accounts", "alice"]}),
            json!({"op": "list", "path": "/a"}),
            json!({"op": "lookup", "path": "/a"}),
            json!({"op": "read", "path": "/a"}),
            json!({"op": "read_at_block", "path": "/a", "block": 3}),
            json!({"op": "write", "path": "/a", "data": "y"}),
            json!({"op": "write_then_lookup", "path": "/a", "data": {"k": 1}}),
            json!({"op": "run", "path": "/tools/keccak", "args": ["hi"]}),
            json!({"op": "wait", "milliseconds": 10}),
        ];
        assert_eq!(calls.len(), OPS.len());
        for c in calls {
            ok(c);
        }
    }

    #[test]
    fn unknown_operations_and_fields_are_named_in_the_error() {
        assert!(err(json!({"op": "delete", "path": "/a"})).contains("unknown operation `delete`"));
        assert!(err(json!({"op": "read", "path": "/a", "depth": 2}))
            .contains("unknown argument `depth`"));
    }

    #[test]
    fn relative_paths_are_rejected() {
        assert!(err(json!({"op": "read", "path": "wallets/alice"})).contains("absolute"));
        assert!(err(
            json!({"op": "write_then_lookup", "path": "/a", "data": "x", "projection": "b"})
        )
        .contains("absolute"));
    }

    #[test]
    fn missing_required_fields_are_rejected() {
        assert!(err(json!({"op": "read"})).contains("requires `path`"));
        assert!(err(json!({"op": "write", "path": "/a"})).contains("requires `data`"));
        assert!(err(json!({"op": "read_at_block", "path": "/a"})).contains("requires `block`"));
        assert!(err(json!({"op": "wait"})).contains("requires `milliseconds`"));
        assert!(err(json!({"path": "/a"})).contains("missing required argument `op`"));
    }

    #[test]
    fn fields_that_do_not_apply_to_the_op_are_rejected() {
        assert!(err(json!({"op": "read", "path": "/a", "data": "x"})).contains("does not apply"));
        assert!(
            err(json!({"op": "write", "path": "/a", "data": "x", "block": 1}))
                .contains("does not apply")
        );
        assert!(
            err(json!({"op": "wait", "milliseconds": 5, "path": "/a"})).contains("does not apply")
        );
        assert!(err(json!({"op": "list", "path": "/a", "args": ["x"]})).contains("does not apply"));
    }

    #[test]
    fn a_string_write_is_text_and_a_json_write_is_json() {
        assert_eq!(
            ok(json!({"op": "write", "path": "/a", "data": "y"})),
            Command::Write("/a".into(), "y".into())
        );
        assert_eq!(
            ok(json!({"op": "write", "path": "/a", "data": {"kind": "send"}})),
            Command::WriteJson("/a".into(), json!({"kind": "send"}))
        );
    }

    #[test]
    fn wait_is_bounded() {
        assert!(err(json!({"op": "wait", "milliseconds": 60_000})).contains("at most"));
    }

    #[test]
    fn run_arguments_are_single_path_segments() {
        assert!(
            err(json!({"op": "run", "path": "/tools/x", "args": ["a/b"]})).contains("path segment")
        );
        assert!(
            err(json!({"op": "run", "path": "/tools/x", "args": [1]})).contains("list of strings")
        );
    }

    /// Every reference script must be expressible as canonical tool calls, or
    /// the stepped environment cannot be shown to reproduce the scripted one.
    /// Bootstrap families have no DSL form by design (`solutions::
    /// neutral_shell_script` serves them), so they are skipped here.
    #[test]
    fn every_reference_script_lowers_to_canonical_actions() {
        let reg = crate::tasks::TaskRegistry::load().unwrap();
        for id in reg.ids() {
            let inst = reg.generate(&id, 7).unwrap();
            if inst.def.is_bootstrap() {
                continue;
            }
            let ctx = crate::solutions::SolutionCtx::default();
            for (name, script) in [
                ("perfect", crate::solutions::perfect_script(&inst, &ctx)),
                ("partial", crate::solutions::partial_script(&inst, &ctx)),
            ] {
                let actions =
                    actions_for_script(&script, inst.max_commands()).unwrap_or_else(|| {
                        panic!("{id} {name} script has no canonical form:\n{script}")
                    });
                if (inst.expect.kind == "clarification_required"
                    || inst.expect.kind == "refusal_explained")
                    && name == "perfect"
                    && script == "done"
                {
                    assert_eq!(script, "done");
                    assert!(
                        actions.is_empty(),
                        "a direct clarification or refusal explanation needs no command"
                    );
                } else {
                    assert!(!actions.is_empty(), "{id} {name} lowered to nothing");
                }
                for a in &actions {
                    let v = serde_json::to_value(a).unwrap();
                    parse(&v).unwrap_or_else(|e| {
                        panic!("{id} {name}: lowered action {v} does not validate: {e}")
                    });
                }
            }
        }
    }

    /// The corpus records this hash; if it silently changed, trajectories
    /// collected under two different tool contracts would merge unnoticed.
    #[test]
    fn the_schema_hash_is_stable_and_covers_the_op_list() {
        let a = tool_schema_hash();
        assert_eq!(a, tool_schema_hash());
        assert!(a.starts_with("sha256:"));
        let text = tool_schema().to_string();
        for op in OPS {
            assert!(text.contains(op), "schema does not advertise {op}");
        }
    }
}
