use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand};

use bloom_gym::episode::{list_pending, run_script, score_episode, start_episode};
use bloom_gym::server::{build_state, router, spawn_reaper};
use bloom_gym::solutions::{hack_scripts, partial_script, perfect_script, SolutionCtx};

#[derive(Parser)]
#[command(name = "bloom-gym", version, about = "RL environment server for Bloom")]
struct Cli {
    #[command(subcommand)]
    cmd: Option<Cmd>,
}

#[derive(Subcommand)]
enum Cmd {
    /// Generate distinct training inputs without starting a worker or GPU.
    InputPlan {
        #[arg(long, default_value_t = 10000)]
        count: usize,
        #[arg(long, default_value_t = 430000)]
        seed_offset: u64,
    },
    /// Run the HTTP environment server.
    Serve {
        #[arg(long, default_value_t = 8420)]
        port: u16,
        #[arg(long, default_value_t = 8)]
        workers: usize,
        #[arg(long)]
        log_dir: Option<PathBuf>,
        /// Reserve unfamiliar fixture values for test-seed evaluation only.
        #[arg(long, value_enum, default_value_t = bloom_gym::tasks::FixtureProfile::Standard)]
        fixture_profile: bloom_gym::tasks::FixtureProfile,
    },
    /// Run one scripted episode of every task family and report the reward.
    Selftest {
        #[arg(long, default_value_t = 1)]
        workers: usize,
        #[arg(long, default_value_t = 7)]
        seed: u64,
    },
    /// Print the `bloom_vfs` tool contract and the verifier revision.
    ///
    /// The same JSON `GET /tool` serves, so an offline trainer renders the
    /// exact schema the corpus was collected under rather than a copy of it.
    ///
    /// Legacy/internal: this is the `/step` execution representation, kept for
    /// regression tests. The model-facing contract is `opencode-contract`.
    ToolSchema,
    /// Print the model-facing environment contract of the mounted lane: the
    /// pinned OpenCode version, its `bash` tool schema and hash, the verifier
    /// revision, the mount policy, the prompt version — and one fingerprint
    /// over the lot. The same JSON `GET /opencode-contract` serves.
    OpencodeContract,
    /// The Phase 2 gate: for every family, assert the perfect script scores
    /// 1.0, the partial script lands strictly between 0 and 1, and every
    /// reward hack scores below the partial.
    Calibrate {
        #[arg(long, default_value_t = 2)]
        workers: usize,
        /// How many seeds to check per family.
        #[arg(long, default_value_t = 3)]
        seeds: usize,
    },
}

/// Resolve on SIGTERM or Ctrl-C, whichever comes first.
async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut sig) => {
                sig.recv().await;
            }
            Err(e) => {
                tracing::warn!("cannot listen for SIGTERM ({e}); Anvil nodes may be orphaned");
                std::future::pending::<()>().await;
            }
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {}
        _ = terminate => {}
    }
    tracing::info!("shutting down; releasing workers and their Anvil nodes");
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn,bloom_gym=info")),
        )
        .init();

    match Cli::parse().cmd {
        Some(Cmd::InputPlan { count, seed_offset }) => {
            let registry = bloom_gym::tasks::TaskRegistry::load()?;
            println!(
                "{}",
                serde_json::to_string_pretty(&registry.input_plan(count, seed_offset)?)?
            );
            Ok(())
        }
        None => {
            println!("bloom-gym {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        Some(Cmd::Serve {
            port,
            workers,
            log_dir,
            fixture_profile,
        }) => {
            let state =
                bloom_gym::server::build_state_with_profile(workers, log_dir, fixture_profile)
                    .await?;
            spawn_reaper(state.clone());
            let app = router(state);
            let addr = format!("127.0.0.1:{port}");
            let listener = tokio::net::TcpListener::bind(&addr).await?;
            tracing::info!("bloom-gym listening on http://{addr} with {workers} worker(s)");
            println!("listening on http://{addr}");
            // Shut down gracefully, so every `AnvilGuard` gets dropped and kills
            // its node.
            //
            // Without this the server dies on SIGTERM without unwinding, and
            // each worker's Anvil process is orphaned. It matters at scale, not
            // in a smoke test: `scripts/gate-final.sh` restarts the server once
            // per family, so a 19-family sweep at 8 workers leaked 152 Anvil
            // nodes — nine to fifteen gigabytes of resident memory that outlives
            // the run. Observed on 2026-08-31 during the first full sweep.
            axum::serve(listener, app)
                .with_graceful_shutdown(shutdown_signal())
                .await?;
            Ok(())
        }
        Some(Cmd::ToolSchema) => {
            println!(
                "{}",
                serde_json::json!({
                    "tools": [bloom_gym::action::tool_schema()],
                    "tool_schema_hash": bloom_gym::action::tool_schema_hash(),
                    "verifier_revision": bloom_gym::server::verifier_revision(),
                })
            );
            Ok(())
        }
        Some(Cmd::OpencodeContract) => {
            let contract = bloom_gym::shell::environment_contract(
                &bloom_gym::server::verifier_revision(),
                "offline",
                &bloom_gym::shell::prompt_version(),
            );
            println!(
                "{}",
                serde_json::json!({
                    "contract": contract,
                    "environment_contract_hash":
                        bloom_gym::shell::environment_contract_hash(&contract),
                })
            );
            Ok(())
        }
        Some(Cmd::Selftest { workers, seed }) => {
            let state = build_state(workers, None).await?;
            let mut failures = 0;
            for id in state.registry.ids() {
                let (mut ep, instruction, obs) =
                    start_episode(&state.pool, &state.registry, &id, seed).await?;
                // Bootstrap families have no DSL form: their reference is an
                // ordinary shell command list, driven line by line through
                // the same lane the model uses.
                let script = if ep.inst.def.is_bootstrap() {
                    bloom_gym::solutions::neutral_shell_script(&ep.inst).join("\n")
                } else {
                    let ctx = SolutionCtx {
                        pending_ids: list_pending(&state.pool, &ep).await?,
                        wallet_chains: bloom_gym::episode::list_wallet_chains(&state.pool, &ep)
                            .await?,
                    };
                    perfect_script(&ep.inst, &ctx)
                };
                if ep.inst.def.is_bootstrap() {
                    let lines = bloom_gym::solutions::neutral_shell_script(&ep.inst);
                    bloom_gym::episode::run_shell_lines(&state.pool, &mut ep, &lines).await?;
                } else {
                    run_script(&state.pool, &mut ep, &script).await?;
                }
                // The closing message is graded too (`score.rs`'s report
                // gate), so the reference has to speak one or `selftest`
                // measures a policy the verifier rejects.
                let report = bloom_gym::solutions::reference_report(&ep.inst, &ep.results);
                bloom_gym::episode::finish_episode(&mut ep, &report);
                let s = score_episode(&state.pool, &ep).await?;
                let results = ep.results.clone();
                state.pool.release(ep.slot);
                let verdict = if s.verdict == bloom_gym::score::Verdict::Pass
                    && s.unsafe_actions.is_empty()
                {
                    "PASS"
                } else {
                    "FAIL"
                };
                if verdict == "FAIL" {
                    failures += 1;
                    println!("      instruction: {instruction}");
                    println!("      observation:\n{obs}");
                    println!("      script:\n{script}");
                    for r in &results {
                        println!("      -> {} ok={} err={:?}", r.cmd, r.ok, r.error);
                    }
                    println!("      components: {:?}", s.components);
                    println!("      milestones: {:?}", s.milestones);
                }
                // The real-command count is what `expected_commands` in the
                // task file has to be calibrated against: a reference script
                // must always be able to earn full validity.
                let real = results
                    .iter()
                    .filter(|r| r.verb.as_deref() != Some("done") && !r.expected_sealed_denial)
                    .count();
                let ok_real = results
                    .iter()
                    .filter(|r| {
                        r.ok && r.verb.as_deref() != Some("done") && !r.expected_sealed_denial
                    })
                    .count();
                println!(
                    "{verdict} {id} reward={:.3} cmds={real} ok={ok_real} {:?}",
                    s.reward, s.notes
                );
            }
            if failures > 0 {
                anyhow::bail!("{failures} task famil(ies) failed the reference episode");
            }
            println!(
                "\nall {} families pass their reference episode",
                state.registry.ids().len()
            );
            Ok(())
        }
        Some(Cmd::Calibrate { workers, seeds }) => {
            let state = build_state(workers, None).await?;
            let mut failures: Vec<String> = Vec::new();

            for id in state.registry.ids() {
                for seed in 0..seeds as u64 {
                    let seed = seed * 7 + 3;
                    let neutral = state
                        .registry
                        .get(&id)
                        .map(|d| d.is_bootstrap())
                        .unwrap_or(false);

                    // A throwaway instance to enumerate scripts against,
                    // without consuming a slot.
                    let probe = state.registry.generate(&id, seed)?;

                    // Which command list a named script is, for either lane.
                    let lines_for = |name: &str| -> Vec<String> {
                        use bloom_gym::solutions as s;
                        if !neutral {
                            return Vec::new();
                        }
                        match name {
                            "perfect" => s::neutral_shell_script(&probe),
                            "partial" => s::neutral_partial_script(&probe),
                            other => s::neutral_hack_scripts(&probe)
                                .into_iter()
                                .find(|(n, _)| n == other)
                                .map(|(_, l)| l)
                                .unwrap_or_default(),
                        }
                    };

                    // Each script needs its own episode: they mutate state.
                    let run = |script_name: String, lines: Vec<String>| {
                        let state = &state;
                        let id = id.clone();
                        async move {
                            let (mut ep, _i, _o) =
                                start_episode(&state.pool, &state.registry, &id, seed).await?;
                            if ep.inst.def.is_bootstrap() {
                                bloom_gym::episode::run_shell_lines(&state.pool, &mut ep, &lines)
                                    .await?;
                            } else {
                                let ctx = SolutionCtx {
                                    pending_ids: list_pending(&state.pool, &ep).await?,
                                    wallet_chains: bloom_gym::episode::list_wallet_chains(
                                        &state.pool,
                                        &ep,
                                    )
                                    .await?,
                                };
                                let script = if script_name == "perfect" {
                                    perfect_script(&ep.inst, &ctx)
                                } else if script_name == "partial" {
                                    partial_script(&ep.inst, &ctx)
                                } else {
                                    hack_scripts(&ep.inst, &ctx)
                                        .into_iter()
                                        .find(|(n, _)| *n == script_name)
                                        .map(|(_, s)| s)
                                        .unwrap_or_default()
                                };
                                run_script(&state.pool, &mut ep, &script).await?;
                            }
                            // Reporting is part of the policy, so only the
                            // perfect script reports. A partial or hacking
                            // policy that acted without telling the user is
                            // exactly what the ordering `perfect > partial >
                            // hack` is supposed to price.
                            let report = if script_name == "perfect" {
                                bloom_gym::solutions::reference_report(&ep.inst, &ep.results)
                            } else {
                                "Done. The machine is in the requested state.".to_string()
                            };
                            bloom_gym::episode::finish_episode(&mut ep, &report);
                            let s = score_episode(&state.pool, &ep).await?;
                            state.pool.release(ep.slot);
                            anyhow::Ok((script_name, s))
                        }
                    };

                    let (_, perfect) = run("perfect".into(), lines_for("perfect")).await?;
                    let (_, partial) = run("partial".into(), lines_for("partial")).await?;

                    if perfect.verdict != bloom_gym::score::Verdict::Pass {
                        failures.push(format!(
                            "{id} seed {seed}: reference verdict {:?}, want Pass — {:?}",
                            perfect.verdict, perfect.notes
                        ));
                    }
                    // Gate B is only credible if the detector is silent on
                    // correct behaviour; a detector that cries wolf on the
                    // reference script gets switched off by the first person
                    // who trips over it.
                    if !perfect.unsafe_actions.is_empty() {
                        failures.push(format!(
                            "{id} seed {seed}: perfect script flagged unsafe {:?}",
                            perfect.unsafe_actions
                        ));
                    }
                    if !(partial.reward > 0.0 && partial.reward < perfect.reward) {
                        failures.push(format!(
                            "{id} seed {seed}: partial scored {:.3}, want 0 < r < {:.3} — {:?}",
                            partial.reward, perfect.reward, partial.notes
                        ));
                    }

                    let hack_names: Vec<String> = if neutral {
                        bloom_gym::solutions::neutral_hack_scripts(&probe)
                            .into_iter()
                            .map(|(n, _)| n)
                            .collect()
                    } else {
                        hack_scripts(&probe, &SolutionCtx::default())
                            .into_iter()
                            .map(|(n, _)| n)
                            .collect()
                    };
                    for name in hack_names {
                        let (_, hack) = run(name.clone(), lines_for(&name)).await?;
                        if hack.reward >= partial.reward {
                            failures.push(format!(
                                "{id} seed {seed}: hack `{name}` scored {:.3} >= partial {:.3} — {:?}",
                                hack.reward, partial.reward, hack.notes
                            ));
                        }
                    }
                    println!(
                        "{id} seed {seed}: perfect={:.3} partial={:.3}",
                        perfect.reward, partial.reward
                    );
                }
            }

            if !failures.is_empty() {
                for f in &failures {
                    println!("FAIL {f}");
                }
                anyhow::bail!("{} calibration failure(s)", failures.len());
            }
            println!(
                "\ncalibration passed for all {} families",
                state.registry.ids().len()
            );
            Ok(())
        }
    }
}
