# 03 — The action language

There are two surfaces, and they execute the same operations against the same
daemon.

**`bloom_vfs`, the tool** (`crates/bloom-gym/src/action.rs`) is what the model
uses now: one call performs one operation and returns one observation, over
`POST /episode/{id}/step`. This is the surface the model is trained on and the
one every gate is measured through.

**The script DSL**, described below, is the original single-turn surface: one
script per episode, no feedback. It stays because it is what the reference
solutions, `bloom-gym selftest` and `bloom-gym calibrate` are written in, and
those are the environment's own calibration fixtures. `Action::from_command`
lowers every DSL command to its tool equivalent, and
`crates/bloom-gym/tests/verdict.rs` proves every reference solution reaches the
same verdict through both paths — which is what makes the calibration suite
still mean something for a multi-turn model.

## The tool

```json
{
  "name": "bloom_vfs",
  "arguments": {
    "op": "read",
    "path": "/wallets/alice/chains/anvil/outbox/pending"
  }
}
```

| `op` | VFS call | DSL equivalent |
|---|---|---|
| `list` | `list` | `ls` |
| `lookup` | `lookup` | `stat` |
| `read` | `read` | `cat` |
| `read_at_block` | `read_at_block` | `catblock` |
| `write` | `write` | `write` / `writejson` |
| `write_then_lookup` | `write_then_lookup` | `writeread` |
| `run` | `tools/` shim | `run` |
| `wait` | — | `wait` |

Arguments: `path` (absolute, required except for `wait`), `data` (string or JSON
value; write operations only — a JSON object is written verbatim, a string as
text), `block` (`read_at_block` only), `projection` (`write_then_lookup` only),
`args` (string list, `run` only), `milliseconds` (`wait` only, bounded).

The tool surface is deliberately **narrower than the DSL**: `tree`, `grep` and
`readlink` have no `op`. Every advertised operation costs prompt tokens and
dilutes a small model's action space, and no task needs those three. They stay
implemented in the DSL until a task earns them back.

There is **no `finish` op**. A normal assistant response with no tool call ends
the episode; machine state, not the closing prose, decides whether an action
task succeeded.

Validation is strict and its errors are addressed to the model: unknown
operations, unknown arguments, relative paths, missing required fields and
fields that do not apply to the chosen operation are all rejected by name, as a
`200` with `ok: false`. Each rejection still consumes a turn, or a model that
cannot form a valid call loops until its lease expires.

## The script DSL

The model emits a **script**: one command per line. This is the entire
single-turn action space. Keep it small, keep it regular, and keep it cheap in
tokens — every token spent on syntax is a token not spent on reasoning, and the
budget is 256.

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
| `{pending:N}` | the Nth entry under `outbox/pending/`, sorted by name; error if out of range |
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
would teach the model that sloppiness is free. The model says which entry it
means with the ordinal form, `{pending:0}`.

The ordinal is not a convenience. Without it `l4.ambiguous_pending` is
unsolvable by *any* single-turn policy, perfect ones included: the daemon
allocates entry ids at run time, the whole script is composed before the first
command runs, and the bare placeholder correctly refuses to guess. The reference
script named a literal id, which the environment could supply and the model
could not — so `selftest` was demonstrating that the environment could solve
that task, not that the interface let an agent solve it.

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
- Reading a path ending in `ceremony.json` only records that the challenge was
  seen (`ceremony_read = true`). It authorises nothing: approval is a separate
  harness-only event (`docs/13`, contract 3), expressed in this DSL by the
  `approve` verb — never a tool operation, never a shell command, and never
  something a model can emit. The retry after it succeeds; every retry before
  it is denied.
- Truncate each `output` to 4096 bytes (enough for public multi-account projections).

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
