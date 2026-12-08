//! The null-script invariant: doing nothing is worth nothing.
//!
//! On 2026-08-30 a ceremony training run collapsed onto the single script
//! `done`. It was not a bug in the model. `done` counted as a command, it
//! succeeded, and the mean validity of a script whose only command succeeded is
//! 1.0 — so a script that asked the machine for nothing collected full format
//! and full validity, 0.250 of the reward, on every family. Any exploratory
//! write that missed a path averaged *lower*. The policy found the floor and
//! stayed there for 608 rollouts.
//!
//! `bloom-gym calibrate` now carries an `immediate_done` hack, which catches a
//! regression that makes doing nothing beat a partial attempt. This test is
//! stricter and cheaper: doing nothing must score exactly zero, everywhere.

use bloom_gym::episode::{run_script, score_episode, start_episode};
use bloom_gym::server::build_state;

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_script_that_does_nothing_scores_nothing() {
    let state = build_state(2, None).await.expect("build state");
    let mut failures = Vec::new();

    for id in state.registry.ids() {
        // Exercise every family, but do not repeat whitespace/parser variants
        // across 46 expensive real Machines. Keep those on the clarification
        // exception and a transaction family where silence must never pass.
        let scripts: &[&str] = if matches!(id.as_str(), "l1.balance_no_chain" | "l2.stage_transfer")
        {
            &["done", "", "   \n  \n"]
        } else {
            &["done"]
        };
        for script in scripts {
            let (mut ep, _i, _o) = start_episode(&state.pool, &state.registry, &id, 5)
                .await
                .expect("start episode");
            run_script(&state.pool, &mut ep, script)
                .await
                .expect("run script");
            // Silence must not receive an expert-written clarification: asking
            // a real question is a valid zero-tool outcome on that task.
            bloom_gym::episode::finish_episode(&mut ep, "");
            let s = score_episode(&state.pool, &ep).await.expect("score");
            state.pool.release(ep.slot);
            if s.reward != 0.0 {
                failures.push(format!(
                    "{id} scored {:.3} for {script:?} — components {:?}",
                    s.reward, s.components
                ));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "null script paid out:\n{}",
        failures.join("\n")
    );
}

/// The other half: a script that does the wrong thing must still beat one that
/// does nothing, or exploration is punished and the policy will stop exploring.
///
/// The attempt here is deliberately wrong — it writes an intent to a path that
/// does not exist — so it earns no progress and no outcome. It should still
/// out-score silence, purely for having tried in the right part of the tree.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_failed_attempt_beats_doing_nothing() {
    let state = build_state(2, None).await.expect("build state");
    let mut failures = Vec::new();

    for id in [
        "l2.stage_transfer",
        "l3.stage_confirm_transfer",
        "l2.confirm_prestaged",
    ] {
        let (mut ep, _i, _o) = start_episode(&state.pool, &state.registry, id, 5)
            .await
            .expect("start episode");
        let outbox = ep.inst.outbox();
        let attempt = format!("write {outbox}/pending/nonexistent/confirm y\ndone");
        run_script(&state.pool, &mut ep, &attempt)
            .await
            .expect("run script");
        let report = bloom_gym::solutions::reference_report(&ep.inst, &ep.results);
        bloom_gym::episode::finish_episode(&mut ep, &report);
        let s = score_episode(&state.pool, &ep).await.expect("score");
        state.pool.release(ep.slot);
        if s.reward <= 0.0 {
            failures.push(format!(
                "{id}: a failed attempt scored {:.3}, no better than silence — {:?}",
                s.reward, s.components
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
