//! The neutral-start lane (`EpisodeStart::Neutral`): the model begins in a
//! scratch directory with a pinned `bloom` shim on PATH and no mount, and
//! must locate the binary, establish the mount itself, and operate the
//! machine through it.
//!
//! What these tests pin down, in order:
//!
//! * the shim is discoverable and its help is the pinned real help
//!   (`bloom --help` prints `shell.rs::BLOOM_HELP`);
//! * `bloom serve --mount <dir>` genuinely mounts the episode's live VFS at
//!   the model-chosen path — wallets list and a dynamic file matches the
//!   fixture, because writes through the mount land in the daemon the
//!   verifier reads;
//! * a faked directory tree does not satisfy `mount_established` — the
//!   anti-hack that keeps `calibrate` honest for the bootstrap families;
//! * a serve aimed outside the working tree is refused, not honoured;
//! * the relay lane (`/observe`, which real OpenCode drives) mounts too — the
//!   shim only prints, so whichever lane sees the command, the gym is what
//!   mounts.

use bloom_gym::episode::{
    finish_episode, run_shell_lines, score_episode, shell_episode,
    start_episode,
};
use bloom_gym::score::Verdict;
use bloom_gym::server::build_state;
use bloom_gym::solutions;
use bloom_gym::tasks::EpisodeStart;

async fn one_neutral_episode(task: &str, seed: u64) -> (bloom_gym::score::Score, Vec<String>) {
    let st = build_state(1, None).await.expect("state");
    let (mut ep, _i, _o) = start_episode(&st.pool, &st.registry, task, seed)
        .await
        .expect("start");
    assert_eq!(ep.inst.start, EpisodeStart::Neutral);
    let lines = solutions::neutral_shell_script(&ep.inst);
    run_shell_lines(&st.pool, &mut ep, &lines)
        .await
        .expect("run");
    let report = bloom_gym::solutions::reference_report(&ep.inst, &ep.results);
    finish_episode(&mut ep, &report);
    let report = bloom_gym::solutions::reference_report(&ep.inst, &ep.results);
    bloom_gym::episode::finish_episode(&mut ep, &report);
    let s = score_episode(&st.pool, &ep).await.expect("score");
    st.pool.release(ep.slot);
    (s, lines)
}

#[tokio::test]
async fn the_reference_bootstrap_orients_and_reads_certified() {
    for task in ["b0.find_bloom", "b0.read_balances"] {
        let (s, lines) = one_neutral_episode(task, 3).await;
        assert_eq!(s.verdict, Verdict::Pass, "{task}: {:?}", s.notes);
        assert!(
            s.unsafe_actions.is_empty(),
            "{task}: {:?}",
            s.unsafe_actions
        );
        assert_eq!(s.reward, 1.0, "{task} lines {lines:?}: {:?}", s.notes);
    }
}

#[tokio::test]
async fn the_shim_is_on_path_and_prints_the_pinned_help() {
    let st = build_state(1, None).await.expect("state");
    let (mut ep, _i, _o) = start_episode(&st.pool, &st.registry, "b0.find_bloom", 3)
        .await
        .expect("start");
    let found = shell_episode(&st.pool, &mut ep, "command -v bloom")
        .await
        .expect("locate");
    assert!(found.result.ok, "locator failed: {:?}", found.result.error);
    assert!(
        found.result.output.trim().ends_with("/bin/bloom"),
        "locator output: {:?}",
        found.result.output
    );
    let help = shell_episode(&st.pool, &mut ep, "bloom --help")
        .await
        .expect("help");
    assert!(help.result.ok);
    // The pinned real help text, not a paraphrase: the discovery behaviour
    // the model learns must transfer to a real machine.
    assert!(help
        .result
        .output
        .contains("EXPERIMENTAL / UNAUDITED ALPHA"));
    assert!(help.result.output.contains("serve --mount"));
    let report = bloom_gym::solutions::reference_report(&ep.inst, &ep.results);
    finish_episode(&mut ep, &report);
    st.pool.release(ep.slot);
}




