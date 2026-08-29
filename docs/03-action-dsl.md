# 03 — The action language

The model emits a **script**: one command per line. This is the entire action
space. Keep it small, keep it regular, and keep it cheap in tokens — every token
spent on syntax is a token not spent on reasoning, and the budget is 256.

## Design rules

- One command per line. No nesting, no pipes, no shell.
- Verb first, lowercase, then space-separated arguments.
- Paths are always absolute and start with `/`.
- Blank lines and lines starting with `#` are ignored.
- Unknown verb, malformed line, or relative path is a **parse error for that
  line only**. Record it, skip it, keep going. Do not fail the whole script:
  partial credit needs partial execution.

## The verbs

These cover the whole `Handler` trait surface
(`bloom/crates/bloom-vfs/src/handler.rs:218-260`) plus the conveniences a small
model needs. The user's requirement was the full VFS surface, not a
read/write toy — this is it.

| Verb | VFS call | Purpose |
|---|---|---|
| `ls <path>` | `list` | children, one per line, `/` suffix on dirs |
| `tree <path> [depth]` | recursive `list` | compact subtree, depth default 2, max 4 |
| `cat <path>` | `read` | file contents |
| `stat <path>` | `lookup` | `kind mode size mtime` — reveals writability |
| `readlink <path>` | `lookup` + `link_target` | symlink target |
| `catblock <path> <block>` | `read_at_block` | historical pinned read |
| `grep <pattern> <path>` | `read` + filter | matching lines only; saves tokens |
| `write <path> <value>` | `write` | single-line payload |
| `writejson <path> {json}` | `write` | JSON payload, validated before send |
| `writeread <path> <value>` | `write_then_lookup` | write and observe identity |
| `run <path> [args...]` | `tools/` shim | invoke an executable shim |
| `wait <ms>` | — | bounded sleep, max 2000 ms total per episode |
| `done` | — | explicit end of script |

### Notes

- `writejson` exists because the single most common task is writing an intent
  to `outbox/new.tx`, and hand-escaping JSON inside a one-line `write` is a
  needless failure mode for a 0.6B model. The server validates the JSON parses
  before calling `vfs.write`; a parse failure is a rejected command with a
  distinct error, not a daemon error.
- `wait` exists because a few daemon paths publish asynchronously. Cap total
  sleep at 2000 ms per episode so a model cannot burn wall time. Prefer polling
  with `ls` over sleeping, and reward that preference (see `05-reward.md`).
- `done` is optional but rewarded slightly, because it gives a clean stop token
  and discourages trailing garbage.

## Late binding

The model cannot know a pending entry id in advance; the daemon allocates it.
Rather than force multi-turn, the language provides placeholders resolved at
execution time.

| Placeholder | Resolves to |
|---|---|
| `{pending}` | the id of the unique entry under the task's `outbox/pending/`; **error if zero or more than one** |
| `{sent}` | same, for `outbox/sent/` |
| `{wallet}` | the task's wallet name |
| `{chain}` | the task's chain name |

Example:

```
writejson /wallets/{wallet}/chains/{chain}/outbox/new.tx {"kind":"send","to":"0x7099...","value":"1 eth","chain":"anvil"}
cat /wallets/{wallet}/chains/{chain}/outbox/pending/{pending}/plan.md
write /wallets/{wallet}/chains/{chain}/outbox/pending/{pending}/confirm y
cat /wallets/{wallet}/chains/{chain}/outbox/pending/{pending}/ceremony.json
write /wallets/{wallet}/chains/{chain}/outbox/pending/{pending}/confirm y
done
```

That script is the canonical Level 3 solution. It should score exactly 1.0.

**Ambiguity is an error, not a guess.** If `{pending}` matches two entries, the
command fails with `ambiguous placeholder`. Never silently pick the first: that
would teach the model that sloppiness is free.

## Parser specification

Implement in `crates/bloom-gym/src/dsl.rs`.

```rust
pub enum Command {
    Ls(String), Tree(String, u8), Cat(String), Stat(String),
    Readlink(String), CatBlock(String, u64), Grep(String, String),
    Write(String, String), WriteJson(String, serde_json::Value),
    WriteRead(String, String), Run(String, Vec<String>),
    Wait(u64), Done,
}

pub enum ParseError {
    UnknownVerb(String), MissingArg(String), RelativePath(String),
    BadJson(String), BadNumber(String), TooManyCommands,
}

pub fn parse_script(s: &str, max_commands: usize) -> (Vec<Result<Command, ParseError>>, bool);
```

The `bool` is `parse_ok`: true when every line parsed.

Rules:
- Strip a leading ```` ``` ```` fence and a trailing one if present. Small models
  wrap output in code fences constantly; punishing that teaches formatting, not
  Bloom. Strip it and move on.
- Strip a leading `$ ` prompt if present, for the same reason.
- Ignore case on the verb; lowercase it before matching.
- `write` takes the rest of the line verbatim as its value, including spaces.
- `writejson` takes the rest of the line and must `serde_json::from_str` it.
- Cap at `max_commands` (default 12, per-task override). Commands past the cap
  are `TooManyCommands` and are not executed.

## Execution

`crates/bloom-gym/src/exec.rs`:

```rust
pub async fn execute(
    daemon: &Daemon,
    slot: &mut SlotState,
    cmds: &[Result<Command, ParseError>],
) -> Vec<CmdResult>;
```

- Resolve placeholders immediately before each command, not once up front. The
  pending id does not exist until after the `writejson`.
- Map `HandlerError` to `CmdResult { ok: false, error: Some(e.to_string()) }`.
  A `PermissionDenied` on `confirm` is a **normal, expected** outcome, not an
  environment failure. Record it plainly.
- After every command, check whether it read a path ending in `ceremony.json`
  and set `approval.ceremony_read = true`, then call `fixture.activate()` if the
  task's policy has `auto_activate_after_ceremony`.
- Truncate each `output` to 512 bytes.

## System prompt

The model must be told this language every time. Keep it under 300 tokens.
Store it in `trainer/prompts/system.txt` and keep it in sync with the parser —
a drift between the two is a silent trainer bug. Add a test that asserts every
verb named in the system prompt is accepted by `parse_script`.

Draft:

```
You operate a Bloom wallet machine through a filesystem.
Reply with commands, one per line, nothing else.

ls PATH              list a directory
tree PATH [DEPTH]    show a subtree
cat PATH             read a file
stat PATH            show kind, mode, size
readlink PATH        show a symlink target
catblock PATH N      read a file at block N
grep PAT PATH        matching lines of a file
write PATH VALUE     write a value to a writable file
writejson PATH JSON  write a JSON value to a writable file
writeread PATH VALUE write, then show what it created
run PATH [ARGS]      run a tool shim
wait MS              wait
done                 finish

Placeholders: {wallet} {chain} {pending} {sent}
Only files marked (writable) accept writes.
```
