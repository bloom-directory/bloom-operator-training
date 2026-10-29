//! The action language the model emits: one command per line.
//!
//! Spec: `docs/03-action-dsl.md`. Parsing is per-line and lenient about the
//! wrappers small models add (code fences, `$ ` prompts); it is strict about
//! everything that carries meaning.

#[derive(Debug, Clone, PartialEq)]
pub enum Command {
    Ls(String),
    Tree(String, u8),
    Cat(String),
    Stat(String),
    Readlink(String),
    CatBlock(String, u64),
    Grep(String, String),
    Write(String, String),
    WriteJson(String, serde_json::Value),
    /// `path`, value, and the optional path to list afterwards.
    WriteRead(String, String, Option<String>),
    Run(String, Vec<String>),
    Wallet(Vec<String>),
    Wait(u64),
    /// The simulated human approval, an environment-side event
    /// (`docs/13-real-opencode-mounted-vfs-plan.md`, contract 3).
    ///
    /// It exists in this DSL — the language reference scripts and `/exec`
    /// fixtures speak — and nowhere in the model-facing surface: neither
    /// `action.rs` nor the mounted shell can express it, so the only way it
    /// happens is the harness deciding a human approved.
    Approve,
    Done,
}

impl Command {
    /// The path this command targets, when it has one.
    pub fn path(&self) -> Option<&str> {
        match self {
            Command::Ls(p)
            | Command::Tree(p, _)
            | Command::Cat(p)
            | Command::Stat(p)
            | Command::Readlink(p)
            | Command::CatBlock(p, _)
            | Command::Grep(_, p)
            | Command::Write(p, _)
            | Command::WriteJson(p, _)
            | Command::WriteRead(p, _, _)
            | Command::Run(p, _) => Some(p),
            Command::Wait(_) | Command::Wallet(_) | Command::Approve | Command::Done => None,
        }
    }

    pub fn is_write(&self) -> bool {
        matches!(
            self,
            Command::Write(..) | Command::WriteJson(..) | Command::WriteRead(..)
        )
    }

    pub fn is_read(&self) -> bool {
        matches!(
            self,
            Command::Cat(_) | Command::Grep(..) | Command::CatBlock(..)
        )
    }

    pub fn verb(&self) -> &'static str {
        match self {
            Command::Ls(_) => "ls",
            Command::Tree(..) => "tree",
            Command::Cat(_) => "cat",
            Command::Stat(_) => "stat",
            Command::Readlink(_) => "readlink",
            Command::CatBlock(..) => "catblock",
            Command::Grep(..) => "grep",
            Command::Write(..) => "write",
            Command::WriteJson(..) => "writejson",
            Command::WriteRead(..) => "writeread",
            Command::Run(..) => "run",
            Command::Wallet(_) => "custody",
            Command::Wait(_) => "wait",
            Command::Approve => "approve",
            Command::Done => "done",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum ParseError {
    UnknownVerb(String),
    MissingArg(String),
    RelativePath(String),
    BadJson(String),
    BadNumber(String),
    TooManyCommands,
}

impl std::fmt::Display for ParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ParseError::UnknownVerb(v) => write!(f, "unknown verb: {v}"),
            ParseError::MissingArg(v) => write!(f, "missing argument for {v}"),
            ParseError::RelativePath(p) => write!(f, "path must be absolute: {p}"),
            ParseError::BadJson(e) => write!(f, "bad json: {e}"),
            ParseError::BadNumber(n) => write!(f, "bad number: {n}"),
            ParseError::TooManyCommands => write!(f, "too many commands"),
        }
    }
}

/// One parsed line, keeping the raw text so results can echo it back.
#[derive(Debug, Clone)]
pub struct Line {
    pub raw: String,
    pub cmd: Result<Command, ParseError>,
}

fn check_abs(p: &str) -> Result<String, ParseError> {
    if p.starts_with('/') {
        Ok(p.to_string())
    } else {
        Err(ParseError::RelativePath(p.to_string()))
    }
}

/// Strip the wrappers small models habitually add. Punishing these teaches
/// formatting, not Bloom.
fn strip_wrappers(s: &str) -> String {
    let mut out = Vec::new();
    for line in s.lines() {
        let t = line.trim();
        if t.starts_with("```") {
            continue;
        }
        let t = t.strip_prefix("$ ").unwrap_or(t);
        out.push(t.to_string());
    }
    out.join("\n")
}

fn parse_line(line: &str) -> Result<Command, ParseError> {
    let mut it = line.splitn(2, char::is_whitespace);
    let verb = it.next().unwrap_or("").to_ascii_lowercase();
    let rest = it.next().unwrap_or("").trim();
    let missing = || ParseError::MissingArg(verb.clone());

    // Split `rest` into whitespace-separated words, used by the verbs whose
    // arguments are all tokens.
    let words: Vec<&str> = rest.split_whitespace().collect();

    match verb.as_str() {
        "wallet" if !words.is_empty() => Ok(Command::Wallet(
            words.iter().map(|s| s.to_string()).collect(),
        )),
        "done" => Ok(Command::Done),
        // Harness-only: the simulated human approval. Never advertised to a
        // model; see `Command::Approve`.
        "approve" => Ok(Command::Approve),
        "wait" => {
            let n = words.first().ok_or_else(missing)?;
            n.parse::<u64>()
                .map(Command::Wait)
                .map_err(|_| ParseError::BadNumber(n.to_string()))
        }
        "ls" => Ok(Command::Ls(check_abs(words.first().ok_or_else(missing)?)?)),
        "cat" => Ok(Command::Cat(check_abs(words.first().ok_or_else(missing)?)?)),
        "stat" => Ok(Command::Stat(check_abs(
            words.first().ok_or_else(missing)?,
        )?)),
        "readlink" => Ok(Command::Readlink(check_abs(
            words.first().ok_or_else(missing)?,
        )?)),
        "tree" => {
            let p = check_abs(words.first().ok_or_else(missing)?)?;
            let depth = match words.get(1) {
                None => 2u8,
                Some(d) => d
                    .parse::<u8>()
                    .map_err(|_| ParseError::BadNumber(d.to_string()))?,
            };
            Ok(Command::Tree(p, depth.min(4)))
        }
        "catblock" => {
            let p = check_abs(words.first().ok_or_else(missing)?)?;
            let b = words.get(1).ok_or_else(missing)?;
            let block = b
                .parse::<u64>()
                .map_err(|_| ParseError::BadNumber(b.to_string()))?;
            Ok(Command::CatBlock(p, block))
        }
        "grep" => {
            // `grep PATTERN PATH` — pattern is one token, path is the next.
            let pat = words.first().ok_or_else(missing)?.to_string();
            let p = check_abs(words.get(1).ok_or_else(missing)?)?;
            Ok(Command::Grep(pat, p))
        }
        "run" => {
            let p = check_abs(words.first().ok_or_else(missing)?)?;
            let args = words[1..].iter().map(|s| s.to_string()).collect();
            Ok(Command::Run(p, args))
        }
        // The value verbs take the rest of the line verbatim after the path,
        // so spaces inside a value survive.
        "write" | "writeread" | "writejson" => {
            let (path_tok, value) = match rest.split_once(char::is_whitespace) {
                Some((p, v)) => (p, v.trim()),
                None => return Err(missing()),
            };
            let p = check_abs(path_tok)?;
            if value.is_empty() {
                return Err(missing());
            }
            match verb.as_str() {
                "write" => Ok(Command::Write(p, value.to_string())),
                "writeread" => Ok(Command::WriteRead(p, value.to_string(), None)),
                _ => {
                    let v: serde_json::Value = serde_json::from_str(value)
                        .map_err(|e| ParseError::BadJson(e.to_string()))?;
                    Ok(Command::WriteJson(p, v))
                }
            }
        }
        other => Err(ParseError::UnknownVerb(other.to_string())),
    }
}

/// Parse a whole script. Returns the parsed lines and whether every line
/// parsed (`parse_ok`).
pub fn parse_script(s: &str, max_commands: usize) -> (Vec<Line>, bool) {
    let cleaned = strip_wrappers(s);
    let mut lines = Vec::new();
    let mut ok = true;
    let mut count = 0usize;
    let mut any = false;

    for raw in cleaned.lines() {
        let t = raw.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        any = true;
        if count >= max_commands {
            ok = false;
            lines.push(Line {
                raw: t.to_string(),
                cmd: Err(ParseError::TooManyCommands),
            });
            continue;
        }
        count += 1;
        let cmd = parse_line(t);
        if cmd.is_err() {
            ok = false;
        }
        lines.push(Line {
            raw: t.to_string(),
            cmd,
        });
    }
    // An empty script is not a parse success; there is nothing to reward.
    if !any {
        ok = false;
    }
    (lines, ok)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cmds(s: &str) -> Vec<Result<Command, ParseError>> {
        parse_script(s, 12).0.into_iter().map(|l| l.cmd).collect()
    }

    #[test]
    fn parses_the_canonical_level_three_script() {
        let script = r#"
writejson /w/outbox/new.tx {"kind":"send","to":"0x70","value":"1 eth"}
cat /w/outbox/pending/{pending}/plan.md
write /w/outbox/pending/{pending}/confirm y
cat /w/outbox/pending/{pending}/approval_challenge.json
write /w/outbox/pending/{pending}/confirm y
done
"#;
        let (lines, ok) = parse_script(script, 12);
        assert!(ok, "{lines:?}");
        assert_eq!(lines.len(), 6);
        assert_eq!(lines[5].cmd, Ok(Command::Done));
    }

    #[test]
    fn strips_code_fences_and_shell_prompts() {
        let (lines, ok) = parse_script("```\n$ ls /wallets\n```", 12);
        assert!(ok);
        assert_eq!(lines.len(), 1);
        assert_eq!(lines[0].cmd, Ok(Command::Ls("/wallets".into())));
    }

    #[test]
    fn relative_paths_are_a_per_line_error_only() {
        let (lines, ok) = parse_script("ls wallets\nls /wallets", 12);
        assert!(!ok);
        assert!(matches!(lines[0].cmd, Err(ParseError::RelativePath(_))));
        assert_eq!(lines[1].cmd, Ok(Command::Ls("/wallets".into())));
    }

    #[test]
    fn write_keeps_spaces_in_the_value() {
        assert_eq!(
            cmds("write /a/b hello world")[0],
            Ok(Command::Write("/a/b".into(), "hello world".into()))
        );
    }

    #[test]
    fn writejson_rejects_malformed_json_distinctly() {
        assert!(matches!(
            cmds("writejson /a/b {nope}")[0],
            Err(ParseError::BadJson(_))
        ));
    }

    #[test]
    fn tree_depth_is_capped_at_four() {
        assert_eq!(cmds("tree /x 9")[0], Ok(Command::Tree("/x".into(), 4)));
    }

    #[test]
    fn commands_past_the_cap_are_rejected_not_executed() {
        let (lines, ok) = parse_script("ls /a\nls /b\nls /c", 2);
        assert!(!ok);
        assert_eq!(lines.len(), 3);
        assert_eq!(lines[2].cmd, Err(ParseError::TooManyCommands));
    }

    #[test]
    fn empty_script_is_not_parse_ok() {
        assert!(!parse_script("   \n# just a comment\n", 12).1);
    }

    /// The system prompt and the parser must not drift: every verb named in
    /// `trainer/prompts/system.txt` has to be accepted here.
    #[test]
    fn every_verb_in_the_system_prompt_parses() {
        let prompt = include_str!("../../../trainer/prompts/system.txt");
        let samples: &[(&str, &str)] = &[
            ("ls", "ls /a"),
            ("tree", "tree /a 2"),
            ("cat", "cat /a"),
            ("stat", "stat /a"),
            ("readlink", "readlink /a"),
            ("catblock", "catblock /a 1"),
            ("grep", "grep x /a"),
            ("write", "write /a v"),
            ("writejson", "writejson /a {}"),
            ("writeread", "writeread /a v"),
            ("run", "run /a"),
            ("wait", "wait 10"),
            ("done", "done"),
        ];
        for line in prompt.lines() {
            let Some(first) = line.split_whitespace().next() else {
                continue;
            };
            // Verb lines in the prompt are `verb ARG   description`.
            if let Some((_, sample)) = samples.iter().find(|(v, _)| *v == first) {
                assert!(
                    parse_script(sample, 12).1,
                    "system prompt names `{first}` but the parser rejects `{sample}`"
                );
            }
        }
        // The reverse direction deliberately does *not* hold: the parser
        // accepts verbs the prompt no longer advertises (`grep`, `readlink`,
        // `catblock`, `writeread`, `wait`). No task needs them yet, and every
        // advertised verb costs prompt tokens and dilutes a small model's
        // action space, so they stay implemented but unlisted until a task
        // earns them back.
        let advertised = samples
            .iter()
            .filter(|(v, _)| prompt.contains(&format!("\n{v} ")))
            .count();
        assert!(
            advertised >= 6,
            "system prompt advertises only {advertised} verbs; it should still cover the core"
        );
    }
}
