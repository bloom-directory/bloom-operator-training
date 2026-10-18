//! The neutral-start lane (`EpisodeStart::Neutral`): the model begins in a
//! scratch directory with a pinned `bloom` shim on PATH, discovers the CLI,
//! and uses absolute VFS paths. The shim's worker mount is internal.
//! These tests certify bootstrap discovery, live reads, and the pinned help.

use bloom_gym::episode::{
    finish_episode, run_shell_lines, score_episode, shell_episode, start_episode,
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

#[tokio::test]
async fn discovery_requires_observed_help_and_accepts_both_help_flags() {
    let st = build_state(1, None).await.expect("state");
    for command in ["bloom --help", "bloom -h", "bloom -q --help", "bloom -q -h"] {
        let (mut ep, _, _) = start_episode(&st.pool, &st.registry, "b0.find_bloom", 3)
            .await
            .unwrap();
        shell_episode(&st.pool, &mut ep, "command -v bloom")
            .await
            .unwrap();
        finish_episode(
            &mut ep,
            "Bloom is installed; its help describes wallet commands.",
        );
        let score = score_episode(&st.pool, &ep).await.unwrap();
        assert_eq!(
            score.verdict,
            Verdict::Fail,
            "a claimed help read is not evidence"
        );
        assert!(score
            .notes
            .iter()
            .any(|note| note.contains("help was never")));
        ep.final_response = None;
        let help = shell_episode(&st.pool, &mut ep, command).await.unwrap();
        assert!(help.result.ok, "{command}: {:?}", help.result);
        let report = solutions::reference_report(&ep.inst, &ep.results);
        finish_episode(&mut ep, &report);
        let score = score_episode(&st.pool, &ep).await.unwrap();
        assert_eq!(score.verdict, Verdict::Pass, "{command}: {score:?}");
        assert_eq!(
            score.reward, 1.0,
            "help aliases must receive the same credit"
        );
        st.pool.release(ep.slot);
    }
}
