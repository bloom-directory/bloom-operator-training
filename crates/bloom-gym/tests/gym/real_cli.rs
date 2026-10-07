//! The production CLI against isolated gym Machines over production IPC.
//! Run explicitly with GYM_BLOOM_BIN pointing to the pinned Bloom 0.3.1 binary.
//! These tests do not need a kernel mount and never connect to the user's home.
use bloom_daemon::ipc::IpcServer;
use bloom_gym::{episode, server::build_state};
use bloom_vfs::{Handler, VfsPath};
use std::{path::PathBuf, time::Duration};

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
            std::env::var_os("GYM_BLOOM_BIN").expect("set GYM_BLOOM_BIN to the pinned 0.3.1 CLI"),
        );
        assert!(binary.is_absolute() && binary.is_file());
        let root = tempfile::tempdir().unwrap();
        let socket = root.path().join("machine.sock");
        let server = IpcServer::new(vfs, "0.3.1", vec!["anvil".into()]);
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
                .any(|line| line == "bloom 0.3.1"),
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
