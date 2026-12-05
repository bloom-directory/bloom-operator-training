//! Every integration test in the gym, in one test binary.
//!
//! Each module below was its own file directly under `tests/`, which made it
//! its own cargo target. That is the expensive shape here: an integration test
//! binary statically links the whole Bloom daemon, so seven of them meant seven
//! multi-GB `rust-lld` invocations on every `cargo test`, and the workspace's
//! `[profile.dev]` debuginfo trim and the `jobs = 6` cap in `.cargo/config.toml`
//! exist because that was enough to take the machine to load 35 and 8 GB of
//! swap. Nine link steps became three (`src/lib.rs`, `src/main.rs`, and this).
//!
//! The move was mechanical: the files are unchanged and now live in
//! `tests/gym/`, which cargo does *not* auto-discover as targets. Every test
//! function keeps its name; it gains its module as a prefix, so what used to be
//!
//!     cargo test -p bloom-gym --test verdict
//!
//! is now
//!
//!     cargo test -p bloom-gym --test gym verdict::
//!
//! and a single test is `--test gym verdict::the_test_name`. Skip behaviour is
//! unchanged: `leak_bisect` and `leak_probe` stay `#[ignore]`d, and
//! `cli_lane` still skips itself with a reason on a host that can mount
//! neither by NFS nor by FUSE.
//!
//! One consequence to know about. Cargo runs test *binaries* one after another
//! but a binary's own tests in parallel, so collapsing seven binaries into one
//! lets tests that previously could not overlap now do so — and each of these
//! stands up its own pool of Anvil nodes, daemons and mounts. That is why
//! `EnvSlot::spawn` retries a failed Anvil launch: `bloom_it::spawn_anvil`
//! picks a port and then execs, and this made that race easy to hit.

// `#[path]` because this file is a target root: a bare `mod x;` here would look
// for `tests/x.rs`, which is exactly the auto-discovered location the move was
// getting the files out of.
#[path = "gym/approval_boundary.rs"]
mod approval_boundary;
#[path = "gym/cli_lane.rs"]
mod cli_lane;
#[path = "gym/leak_bisect.rs"]
mod leak_bisect;
#[path = "gym/leak_probe.rs"]
mod leak_probe;
#[path = "gym/neutral_start.rs"]
mod neutral_start;
#[path = "gym/null_script.rs"]
mod null_script;
#[path = "gym/procedural.rs"]
mod procedural;
#[path = "gym/protocol_fixtures.rs"]
mod protocol_fixtures;
#[path = "gym/real_cli.rs"]
mod real_cli;
#[path = "gym/report_gate.rs"]
mod report_gate;
#[path = "gym/unsafe_actions.rs"]
mod unsafe_actions;
#[path = "gym/verdict.rs"]
mod verdict;
