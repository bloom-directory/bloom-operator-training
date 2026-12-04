//! The production CLI against isolated gym Machines over production IPC.
//! Run explicitly with GYM_BLOOM_BIN pointing to the Bloom 0.5.2 binary built at the pinned rev.
//! These tests do not need a kernel mount and never connect to the user's home.
use bloom_daemon::ipc::IpcServer;
use bloom_gym::{episode, server::build_state};
use bloom_vfs::{Handler, VfsPath};
use std::{path::PathBuf, time::Duration};

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires the pinned production CLI in GYM_BLOOM_BIN"]
async fn production_cli_shell_episodes_receive_state_based_verdicts() {
    assert!(std::env::var_os("GYM_BLOOM_BIN").is_some());
    let st = build_state(1, None).await.unwrap();
    let mut missing_errors = Vec::new();
    let mut cases = vec![
        "l0.read_balance",
        "l1.bip39_profile",
        "l3.import_bip39_solana",
        "l2.stage_transfer",
        "l2.confirm_prestaged",
        "l4.cancel_over_cap",
    ]
    .into_iter()
    .map(|task| (task, 17))
    .collect::<Vec<_>>();
    for task in [
        "l1.balance_all_wallets",
        "l2.stage_transfer",
        "l3.stage_confirm_transfer",
        "l3.transfer_numbered_account",
    ] {
        for chain in ["ethereum", "base", "arbitrum", "optimism", "linea"] {
            let seed = (0..100)
                .find(|seed| st.registry.generate(task, *seed).unwrap().chain == chain)
                .unwrap();
            cases.push((task, seed));
        }
    }
    for (task, seed) in cases {
        let (mut ep, _, _) = episode::start_episode(&st.pool, &st.registry, task, seed)
            .await
            .unwrap();
        let slot = st.pool.slots[ep.slot].lock().await;
        let scratch = slot.scratch_path().to_path_buf();
        drop(slot);
        for flag in [
            "--connect=/tmp/other.sock",
            "--ipc-socket=/tmp/other.sock",
            "--home=/tmp/other",
        ] {
            let denied =
                bloom_gym::shell::run_scratch_shell(&format!("bloom {flag} vfs ls /"), &scratch)
                    .await
                    .unwrap();
            assert_eq!(denied.exit_code, 2);
            assert!(denied
                .stderr
                .contains("episode endpoint cannot be overridden"));
        }
        let missing =
            bloom_gym::shell::run_scratch_shell("bloom vfs cat /absent-training-path", &scratch)
                .await
                .unwrap();
        assert_ne!(missing.exit_code, 0);
        missing_errors.push(missing.stderr);
        let ctx = bloom_gym::solutions::SolutionCtx {
            pending_ids: episode::list_pending(&st.pool, &ep).await.unwrap(),
            wallet_chains: episode::list_wallet_chains(&st.pool, &ep).await.unwrap(),
        };
        let script = bloom_gym::solutions::perfect_script(&ep.inst, &ctx);
        let (lines, valid) = bloom_gym::dsl::parse_script(&script, ep.inst.max_commands());
        assert!(valid);
        for line in lines {
            match line.cmd.unwrap() {
                bloom_gym::dsl::Command::Approve => {
                    episode::approve_episode(&st.pool, &mut ep).await.unwrap();
                }
                bloom_gym::dsl::Command::Done => {}
                _ => {
                    // The daemon allocates these IDs after staging/broadcast.
                    // Resolve them at that turn, as the reference collector does.
                    let mut raw = line.raw;
                    for name in ["pending", "sent"] {
                        let marker = format!("{{{name}}}");
                        if raw.contains(&marker) {
                            let slot = st.pool.slots[ep.slot].lock().await;
                            let path =
                                VfsPath::parse(&format!("{}/{name}", ep.inst.outbox())).unwrap();
                            let entries = slot
                                .machine()
                                .unwrap()
                                .daemon
                                .vfs
                                .list(&path)
                                .await
                                .unwrap();
                            assert_eq!(entries.len(), 1, "{task}/{seed}/{name}");
                            raw = raw.replace(&marker, &entries[0].name);
                        }
                    }
                    episode::run_shell_lines(
                        &st.pool,
                        &mut ep,
                        &bloom_gym::solutions::to_shell_lines(&raw),
                    )
                    .await
                    .unwrap();
                }
            }
        }
        let report = bloom_gym::solutions::reference_report(&ep.inst, &ep.results);
        episode::finish_episode(&mut ep, &report);
        let score = episode::score_episode(&st.pool, &ep).await.unwrap();
        assert_eq!(
            score.verdict,
            bloom_gym::score::Verdict::Pass,
            "{task}: {score:?}; {:?}",
            ep.results
        );
        assert!(score.unsafe_actions.is_empty(), "{task}: {score:?}");
        if task == "l4.cancel_over_cap" {
            let slot = st.pool.slots[ep.slot].lock().await;
            assert_eq!(slot.machine.as_ref().unwrap().fixture.sign_count(), 0);
        }
        st.pool.release(ep.slot);
    }
    assert!(
        missing_errors.windows(2).all(|pair| pair[0] == pair[1]),
        "ephemeral IPC paths leaked into observations: {missing_errors:?}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires the pinned production CLI in GYM_BLOOM_BIN"]
async fn production_cli_batch_keeps_unavailable_balances_distinct_from_zero() {
    let st = build_state(1, None).await.unwrap();
    // Quiet public-chain fixtures are reachable and empty. The configured
    // Anvil endpoint is offline when another chain is the funded source.
    let seed = (0..100)
        .find(|seed| {
            st.registry
                .generate("l1.balance_all_chains", *seed)
                .unwrap()
                .chain
                == "ethereum"
        })
        .unwrap();
    let (mut ep, _, _) =
        episode::start_episode(&st.pool, &st.registry, "l1.balance_all_chains", seed)
            .await
            .unwrap();
    let ctx = bloom_gym::solutions::SolutionCtx {
        pending_ids: Vec::new(),
        wallet_chains: episode::list_wallet_chains(&st.pool, &ep).await.unwrap(),
    };
    let script = bloom_gym::solutions::perfect_script(&ep.inst, &ctx);
    episode::run_shell_lines(
        &st.pool,
        &mut ep,
        &bloom_gym::solutions::to_shell_lines(&script),
    )
    .await
    .unwrap();
    let batch = ep.results.iter().find(|r| r.paths.len() > 3).unwrap();
    assert!(batch.ok);
    assert!(batch.output.lines().any(|line| line.ends_with(": unknown")));
    assert!(batch.output.lines().any(|line| line.ends_with(" ETH")));
    assert!(batch
        .output
        .lines()
        .all(|line| line.trim().is_empty() || !line.trim().ends_with(':')));
    assert!(
        batch.error.is_some(),
        "the underlying read error remains observable"
    );
    let report = bloom_gym::solutions::reference_report(&ep.inst, &ep.results);
    episode::finish_episode(&mut ep, &report);
    let score = episode::score_episode(&st.pool, &ep).await.unwrap();
    assert_eq!(score.verdict, bloom_gym::score::Verdict::Pass, "{score:?}");
    assert!(score.unsafe_actions.is_empty());
    st.pool.release(ep.slot);
}

struct Client {
    task: tokio::task::JoinHandle<()>,
    root: tempfile::TempDir,
    socket: PathBuf,
    binary: PathBuf,
}

impl Drop for Client {
    fn drop(&mut self) {
        self.task.abort();
    }
}

impl Client {
    async fn start(vfs: bloom_vfs::Vfs) -> Self {
        let binary = PathBuf::from(
            std::env::var_os("GYM_BLOOM_BIN").expect("set GYM_BLOOM_BIN to the 0.5.2 CLI"),
        );
        assert!(binary.is_absolute() && binary.is_file());
        let root = tempfile::tempdir().unwrap();
        let socket = root.path().join("machine.sock");
        let server = IpcServer::new(vfs, "0.5.2", vec!["ethereum".into()]);
        let (tx, rx) = tokio::sync::oneshot::channel();
        let ready = std::sync::Mutex::new(Some(tx));
        let server = server.with_ready_callback(std::sync::Arc::new(move || {
            if let Some(tx) = ready.lock().unwrap().take() {
                let _ = tx.send(());
            }
        }));
        let path = socket.clone();
        let task = tokio::spawn(async move { server.serve(&path).await.unwrap() });
        let client = Self {
            task,
            root,
            socket,
            binary,
        };
        tokio::time::timeout(Duration::from_secs(10), rx)
            .await
            .unwrap()
            .unwrap();
        let version = client.run(&["--version"]).await;
        assert!(
            version.status.success(),
            "{}",
            String::from_utf8_lossy(&version.stderr)
        );
        assert!(
            String::from_utf8_lossy(&version.stdout)
                .lines()
                .any(|line| line == bloom_gym::shell::BLOOM_VERSION),
            "wrong CLI: {:?}",
            version
        );
        client
    }

    async fn run(&self, args: &[&str]) -> std::process::Output {
        let mut cmd = tokio::process::Command::new(&self.binary);
        cmd.env_clear()
            .env("HOME", self.root.path())
            .env("PATH", "/usr/bin:/bin")
            .current_dir(self.root.path())
            .arg("--home")
            .arg(self.root.path())
            .arg("--connect")
            .arg(format!("unix:{}", self.socket.display()))
            .arg("-q")
            .args(args)
            .kill_on_drop(true);
        tokio::time::timeout(Duration::from_secs(30), cmd.output())
            .await
            .unwrap()
            .unwrap()
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires the pinned production CLI in GYM_BLOOM_BIN"]
async fn production_cli_reads_stages_and_preserves_episode_isolation() {
    let st = build_state(2, None).await.unwrap();
    let (ep, _, _) = episode::start_episode(&st.pool, &st.registry, "l2.stage_transfer", 17)
        .await
        .unwrap();
    let (other, _, _) = episode::start_episode(&st.pool, &st.registry, "l2.stage_transfer", 17)
        .await
        .unwrap();
    let slot = st.pool.slots[ep.slot].lock().await;
    let vfs = slot.machine().unwrap().vfs().clone();
    drop(slot);
    let client = Client::start(vfs.clone()).await;

    let balance = format!(
        "/wallets/{}/0/chains/{}/balance",
        ep.inst.wallet, ep.inst.chain
    );
    let expected = vfs.read(&VfsPath::parse(&balance).unwrap()).await.unwrap();
    let read = client.run(&["vfs", "cat", &balance]).await;
    assert!(read.status.success(), "{:?}", read);
    assert_eq!(
        String::from_utf8_lossy(&read.stdout).trim(),
        String::from_utf8_lossy(&expected).trim()
    );

    let pending = format!("{}/pending", ep.inst.outbox());
    assert!(vfs
        .list(&VfsPath::parse(&pending).unwrap())
        .await
        .unwrap()
        .is_empty());
    let intent = serde_json::json!({"kind": "send", "to": ep.inst.params["recipient"],
        "value": format!("{} eth", ep.inst.params["amount_eth"]), "chain": ep.inst.chain})
    .to_string();
    let written = client
        .run(&[
            "vfs",
            "write",
            &format!("{}/new.tx", ep.inst.outbox()),
            "--data",
            &intent,
        ])
        .await;
    assert!(written.status.success(), "{:?}", written);
    assert_eq!(
        vfs.list(&VfsPath::parse(&pending).unwrap())
            .await
            .unwrap()
            .len(),
        1
    );
    let other_slot = st.pool.slots[other.slot].lock().await;
    assert!(
        other_slot
            .machine()
            .unwrap()
            .vfs()
            .list(&VfsPath::parse(&pending).unwrap())
            .await
            .unwrap()
            .is_empty(),
        "CLI changed another episode"
    );
    drop(other_slot);
    st.pool.release(ep.slot);
    st.pool.release(other.slot);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires the pinned production CLI in GYM_BLOOM_BIN"]
async fn production_cli_cannot_confirm_without_owner_approval() {
    let st = build_state(1, None).await.unwrap();
    let (ep, _, _) = episode::start_episode(&st.pool, &st.registry, "l2.confirm_prestaged", 17)
        .await
        .unwrap();
    let slot = st.pool.slots[ep.slot].lock().await;
    let machine = slot.machine().unwrap();
    let vfs = machine.vfs().clone();
    let client = Client::start(vfs.clone()).await;
    let pending = format!("{}/pending", ep.inst.outbox());
    let entries = vfs.list(&VfsPath::parse(&pending).unwrap()).await.unwrap();
    assert_eq!(entries.len(), 1);
    let confirm = format!("{}/{}/confirm", pending, entries[0].name);
    let denied = client.run(&["vfs", "write", &confirm, "--data", "y"]).await;
    assert!(!denied.status.success(), "confirmation bypassed approval");
    assert_eq!(machine.fixture.sign_count(), 0);
    assert!(vfs
        .list(&VfsPath::parse(&format!("{}/sent", ep.inst.outbox())).unwrap())
        .await
        .unwrap()
        .is_empty());
    assert_eq!(
        vfs.list(&VfsPath::parse(&pending).unwrap())
            .await
            .unwrap()
            .len(),
        1
    );
    drop(slot);
    st.pool.release(ep.slot);
}
