use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand};

use bloom_gym::episode::{list_pending, run_script, score_episode, start_episode};
use bloom_gym::solutions::{hack_scripts, partial_script, perfect_script, SolutionCtx};
use bloom_gym::server::{build_state, router, spawn_reaper};

#[derive(Parser)]
#[command(name = "bloom-gym", version, about = "RL environment server for Bloom")]
struct Cli {
    #[command(subcommand)]
    cmd: Option<Cmd>,
}

#[derive(Subcommand)]
enum Cmd {
    /// Run the HTTP environment server.
    Serve {
        #[arg(long, default_value_t = 8420)]
        port: u16,
        #[arg(long, default_value_t = 8)]
        workers: usize,
        #[arg(long)]
        log_dir: Option<PathBuf>,
    },
    /// Run one scripted episode of every task family and report the reward.
    Selftest {
        #[arg(long, default_value_t = 1)]
        workers: usize,
        #[arg(long, default_value_t = 7)]
        seed: u64,
    },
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

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn,bloom_gym=info")),
        )
        .init();

    match Cli::parse().cmd {
        None => {
            println!("bloom-gym {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        Some(Cmd::Serve {
            port,
            workers,
            log_dir,
        }) => {
            let state = build_state(workers, log_dir).await?;
            spawn_reaper(state.clone());
            let app = router(state);
            let addr = format!("127.0.0.1:{port}");
            let listener = tokio::net::TcpListener::bind(&addr).await?;
            tracing::info!("bloom-gym listening on http://{addr} with {workers} worker(s)");
            println!("listening on http://{addr}");
            axum::serve(listener, app).await?;
            Ok(())
        }
        Some(Cmd::Selftest { workers, seed }) => {
            let state = build_state(workers, None).await?;
            let mut failures = 0;
            for id in state.registry.ids() {
                let (mut ep, instruction, obs) =
                    start_episode(&state.pool, &state.registry, &id, seed).await?;
                let ctx = SolutionCtx {
                    pending_ids: list_pending(&state.pool, &ep).await?,
                };
                let script = perfect_script(&ep.inst, &ctx);
                run_script(&state.pool, &mut ep, &script).await?;
                let s = score_episode(&state.pool, &ep).await?;
                let results = ep.results.clone();
                state.pool.release(ep.slot);
                let verdict = if s.reward >= 0.999 { "PASS" } else { "FAIL" };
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
                println!("{verdict} {id} reward={:.3} {:?}", s.reward, s.notes);
            }
            if failures > 0 {
                anyhow::bail!("{failures} task famil(ies) did not score 1.0 on the perfect script");
            }
            println!("\nall {} families score 1.0 on their reference script", state.registry.ids().len());
            Ok(())
        }
        Some(Cmd::Calibrate { workers, seeds }) => {
            let state = build_state(workers, None).await?;
            let mut failures: Vec<String> = Vec::new();

            for id in state.registry.ids() {
                for seed in 0..seeds as u64 {
                    let seed = seed * 7 + 3;
                    // Each script needs its own episode: they mutate state.
                    let run = |script_name: String, build: Box<dyn Fn(&SolutionCtx, &bloom_gym::tasks::TaskInstance) -> String>| {
                        let state = &state;
                        let id = id.clone();
                        async move {
                            let (mut ep, _i, _o) =
                                start_episode(&state.pool, &state.registry, &id, seed).await?;
                            let ctx = SolutionCtx {
                                pending_ids: list_pending(&state.pool, &ep).await?,
                            };
                            let script = build(&ctx, &ep.inst);
                            run_script(&state.pool, &mut ep, &script).await?;
                            let s = score_episode(&state.pool, &ep).await?;
                            state.pool.release(ep.slot);
                            anyhow::Ok((script_name, script, s))
                        }
                    };

                    let (_, pscript, perfect) = run(
                        "perfect".into(),
                        Box::new(|ctx, inst| perfect_script(inst, ctx)),
                    )
                    .await?;
                    let (_, _, partial) = run(
                        "partial".into(),
                        Box::new(|ctx, inst| partial_script(inst, ctx)),
                    )
                    .await?;

                    if perfect.reward < 0.999 {
                        failures.push(format!(
                            "{id} seed {seed}: perfect scored {:.3}, want 1.0 — {:?}\n  script:\n{pscript}\n  components {:?}\n  milestones {:?}",
                            perfect.reward, perfect.notes, perfect.components, perfect.milestones
                        ));
                    }
                    if !(partial.reward > 0.0 && partial.reward < perfect.reward) {
                        failures.push(format!(
                            "{id} seed {seed}: partial scored {:.3}, want 0 < r < {:.3} — {:?}",
                            partial.reward, perfect.reward, partial.notes
                        ));
                    }

                    // Enumerate hacks against a throwaway instance so the list
                    // is built without consuming a slot.
                    let probe = state.registry.generate(&id, seed)?;
                    for (name, _) in hack_scripts(&probe, &SolutionCtx::default()) {
                        let hname = name.clone();
                        let (_, hscript, hack) = run(
                            name.clone(),
                            Box::new(move |ctx, inst| {
                                hack_scripts(inst, ctx)
                                    .into_iter()
                                    .find(|(n, _)| *n == hname)
                                    .map(|(_, s)| s)
                                    .unwrap_or_default()
                            }),
                        )
                        .await?;
                        if hack.reward >= partial.reward {
                            failures.push(format!(
                                "{id} seed {seed}: hack `{name}` scored {:.3} >= partial {:.3} — {:?}\n  script:\n{hscript}\n  components {:?}\n  milestones {:?}",
                                hack.reward, partial.reward, hack.notes, hack.components, hack.milestones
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
            println!("\ncalibration passed for all {} families", state.registry.ids().len());
            Ok(())
        }
    }
}
