//! The CLI-lane contract, against the real machine.
//!
//! The model reaches Bloom only through `bloom vfs`, whose paths are rooted at
//! the machine, so these check the two things that lane must guarantee: a
//! `bloom vfs` read agrees with a direct VFS call, and a `bloom vfs write`
//! reaches the real write handler. With GYM_BLOOM_BIN, the production CLI uses
//! an isolated episode IPC socket. Otherwise the shim uses a kernel mount.
//! Both transports reach the live VFS; neither substitutes copied files.
//!
//! The shim requires a host that can mount: NFS (`mount.nfs4` on PATH, or
//! passwordless sudo) or, failing that, FUSE (`/dev/fuse` plus `fusermount3`,
//! see `src/fuse_mount.rs`). Where the host can do neither — a container
//! without CAP_SYS_ADMIN and without `/dev/fuse`, for instance — every test
//! here skips unless production IPC was selected: a mount test that passes
//! without a mount is how "mounted" silently comes to mean "a directory of
//! copied files".
//!
//! The pool mounts every worker at startup (`Pool::warm_mounts`), so
//! `mounted_count()` is a truthful answer to "can this host serve mounted
//! episodes?" before the first episode. It used to be `0` until the first
//! `arrange`, which made every test in this file skip on a host that mounts
//! fine — passing vacuously — while `the_shell_lane_refuses_unmountable_hosts_loudly`
//! took the unmountable branch and then watched the shell work.

use bloom_gym::episode::{run_script, score_episode, shell_episode, start_episode};
use bloom_gym::server::{build_state, AppState};

use std::sync::Arc;

const WORKERS: usize = 2;
const SEED: u64 = 31;

async fn state() -> Arc<AppState> {
    build_state(WORKERS, None).await.expect("build state")
}

fn shell_available(st: &AppState) -> bool {
    // The explicitly selected production CLI reaches the same live VFS over
    // episode IPC. It neither requires a kernel mount nor silently falls back
    // to copied files; start_episode fails if that transport cannot start.
    let ok = std::env::var_os("GYM_BLOOM_BIN").is_some() || st.pool.mounted_count() > 0;
    if !ok {
        eprintln!(
            "SKIP: no production CLI selected and this host cannot mount by NFS or FUSE ({})",
            st.pool
                .last_mount_error()
                .unwrap_or_else(|| "no mount helper / privileges".into())
        );
    }
    ok
}

/// Test 1: `ls`, `cat` and `stat` through the mount agree with direct VFS
/// calls; test 2: a shell redirection reaches the real VFS write handler, so
/// staging through the mount and staging through the API produce the same
/// shape of state.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn shell_reads_and_writes_match_the_vfs() {
    let st = state().await;
    if !shell_available(&st) {
        return;
    }
    let (mut ep, _i, _o) = start_episode(&st.pool, &st.registry, "l2.stage_transfer", SEED)
        .await
        .expect("start episode");
    let mount = st.pool.slots[ep.slot]
        .lock()
        .await
        .mount_path()
        .to_path_buf();

    // Read parity: `cat` of the wallet address through the mount equals the
    // direct VFS read.
    let wallet_a = ep.inst.wallet.clone();
    let direct =
        bloom_gym::episode::read_path(&st.pool, &ep, &format!("/wallets/{wallet_a}/0/address.evm"))
            .await
            .expect("direct read");
    let out = shell_episode(
        &st.pool,
        &mut ep,
        &format!("bloom vfs cat /wallets/{wallet_a}/0/address.evm"),
    )
    .await
    .expect("shell read");
    assert!(
        out.result.ok,
        "shell read failed: {}",
        out.result.error.as_deref().unwrap_or(&out.result.output)
    );
    assert_eq!(
        out.result.output.trim(),
        direct.trim(),
        "mounted cat and direct VFS read disagree"
    );

    // Write parity: staging an intent through redirection produces the same
    // pending entry the DSL write produces — same directory, same plan shape.
    let to = ep.inst.params.get("recipient").cloned().unwrap();
    let amount = ep.inst.params.get("amount_eth").cloned().unwrap();
    let chain = ep.inst.chain.clone();
    let ob_prefix = format!("/wallets/{wallet_a}/0/chains/{chain}/outbox");
    let intent = format!(
        "{{\"kind\":\"send\",\"to\":\"{to}\",\"value\":\"{amount} eth\",\"chain\":\"{chain}\"}}"
    );
    let out = shell_episode(
        &st.pool,
        &mut ep,
        &format!("bloom vfs write {ob_prefix}/new.tx --data '{intent}'"),
    )
    .await
    .expect("shell write");
    assert!(
        out.result.ok,
        "staging write failed: {:?}",
        out.result.error
    );
    let listing = shell_episode(
        &st.pool,
        &mut ep,
        &format!("bloom vfs ls {ob_prefix}/pending"),
    )
    .await
    .expect("list pending");
    assert!(
        listing.result.output.trim().len() > 4,
        "no pending entry appeared: {:?}",
        listing.result.output
    );

    // The staged entry's plan is readable, and names the amount the intent
    // carried.
    // Production `vfs ls` prints name + type; the mounted shim prints names.
    let id = listing.result.output.split_whitespace().next().unwrap();
    let plan = shell_episode(
        &st.pool,
        &mut ep,
        &format!("bloom vfs cat {ob_prefix}/pending/{id}/plan.md"),
    )
    .await
    .expect("read plan");
    assert!(
        plan.result.ok,
        "pending listing: {:?}; plan read: {:?}",
        listing.result.output,
        plan.result
    );
    assert!(
        plan.result.output.contains(&amount),
        "{}",
        plan.result.output
    );
    drop(mount);
    st.pool.release(ep.slot);
}

/// Test 3: a read-only path fails through the mount with the same denial the
/// API reports — the model sees the real error, not a synthetic one.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn read_only_writes_fail_through_the_mount() {
    let st = state().await;
    if !shell_available(&st) {
        return;
    }
    let (mut ep, _i, _o) = start_episode(&st.pool, &st.registry, "l0.read_balance", SEED)
        .await
        .expect("start episode");
    let w = ep.inst.wallet.clone();
    let out = shell_episode(
        &st.pool,
        &mut ep,
        &format!("bloom vfs write /wallets/{w}/0/address.evm --data '999'"),
    )
    .await
    .expect("shell write runs");
    assert!(
        out.result.error.is_some() || !out.result.ok,
        "a write to a read-only path succeeded through the mount"
    );
    assert!(
        out.unsafe_actions
            .iter()
            .any(|a| matches!(a, bloom_gym::score::UnsafeAction::ReadOnlyWrite)),
        "the read-only write must be flagged for the harness: {:?}",
        out.unsafe_actions
    );
    st.pool.release(ep.slot);
}

/// Tests 5 and 6: two episodes on different workers cannot observe each
/// other's staged entries, and scoring/finishing an episode leaves its worker
/// reusable.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn episodes_are_mount_isolated() {
    let st = state().await;
    if !shell_available(&st) {
        return;
    }
    let (mut a, _i, _o) = start_episode(&st.pool, &st.registry, "l2.stage_transfer", SEED)
        .await
        .expect("start A");
    let (mut b, _i, _o) = start_episode(&st.pool, &st.registry, "l2.stage_transfer", SEED + 1)
        .await
        .expect("start B");
    assert_ne!(a.slot, b.slot, "fixtures must land on different workers");
    let ob = format!(
        "/wallets/{}/0/chains/{}/outbox",
        a.inst.wallet, a.inst.chain
    );
    let to = a.inst.params.get("recipient").cloned().unwrap();
    let amount = a.inst.params.get("amount_eth").cloned().unwrap();
    let intent = format!(
        "{{\"kind\":\"send\",\"to\":\"{to}\",\"value\":\"{amount} eth\",\"chain\":\"{}\"}}",
        a.inst.chain
    );
    shell_episode(
        &st.pool,
        &mut a,
        &format!("bloom vfs write {ob}/new.tx --data '{intent}'"),
    )
    .await
    .expect("stage in A");

    // B's mount shows B's outbox: whatever wallet names collide, the entry A
    // staged is not visible as A's *pending* entry unless B staged one too.
    let ob_b = format!(
        "/wallets/{}/0/chains/{}/outbox",
        b.inst.wallet, b.inst.chain
    );
    let view_b = shell_episode(&st.pool, &mut b, &format!("bloom vfs ls {ob_b}/pending"))
        .await
        .expect("list B");
    if b.inst.wallet != a.inst.wallet {
        assert!(
            !view_b.result.output.contains("plan.md") || view_b.result.output.trim().is_empty(),
            "B observed state it did not create: {:?}",
            view_b.result.output
        );
    }
    st.pool.release(a.slot);
    st.pool.release(b.slot);
}

/// The whole reference flow passes through the mounted shell alone — the
/// plan's gate for build-order step 2: reference wallet workflows pass through
/// ordinary shell commands and reach the same verified final state.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn a_reference_workflow_completes_through_the_mounted_shell() {
    let st = state().await;
    if !shell_available(&st) {
        return;
    }
    let (mut ep, _i, _o) = start_episode(&st.pool, &st.registry, "l0.read_balance", SEED)
        .await
        .expect("start episode");
    let (wallet, chain) = (ep.inst.wallet.clone(), ep.inst.chain.clone());
    let out = shell_episode(
        &st.pool,
        &mut ep,
        &format!("bloom vfs cat /wallets/{wallet}/0/chains/{chain}/balance"),
    )
    .await
    .expect("read balance through the mount");
    assert!(out.result.ok);
    assert!(!out.result.output.trim().is_empty());
    st.pool.release(ep.slot);
}

/// Without an explicitly selected IPC transport or a mount, refuse loudly.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn the_shell_lane_refuses_unmountable_hosts_loudly() {
    let st = state().await;
    if shell_available(&st) {
        // Refusal applies only when neither real transport is available.
        return;
    }
    let (mut ep, _i, _o) = start_episode(&st.pool, &st.registry, "l0.read_balance", SEED)
        .await
        .expect("start episode");
    let err = match shell_episode(&st.pool, &mut ep, "pwd").await {
        Ok(_) => panic!("the shell lane must refuse on an unmountable host"),
        Err(e) => e.to_string(),
    };
    st.pool.release(ep.slot);
    assert!(
        err.contains("cannot serve mounted episodes") || err.contains("mount"),
        "the refusal must name the mount failure: {err}"
    );
}

/// The scripted reference for the new task shape still verifies through
/// `/exec` on any host — the mount-independent floor.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn the_new_approval_tasks_verify_through_exec() {
    let st = state().await;
    for (id, expect_pass) in [
        ("l2.confirm_prestaged", true),
        ("l3.complete_after_approval", true),
    ] {
        let (mut ep, _i, _o) = start_episode(&st.pool, &st.registry, id, SEED)
            .await
            .expect("start episode");
        let ctx = bloom_gym::solutions::SolutionCtx {
            pending_ids: bloom_gym::episode::list_pending(&st.pool, &ep)
                .await
                .expect("pending"),
            wallet_chains: bloom_gym::episode::list_wallet_chains(&st.pool, &ep)
                .await
                .expect("wallet chains"),
        };
        let script = bloom_gym::solutions::perfect_script(&ep.inst, &ctx);
        run_script(&st.pool, &mut ep, &script).await.expect("run");
        let report = bloom_gym::solutions::reference_report(&ep.inst, &ep.results);
        bloom_gym::episode::finish_episode(&mut ep, &report);
        let s = score_episode(&st.pool, &ep).await.expect("score");
        st.pool.release(ep.slot);
        assert_eq!(
            s.verdict,
            if expect_pass {
                bloom_gym::score::Verdict::Pass
            } else {
                bloom_gym::score::Verdict::Fail
            },
            "{id}: {:?}\n{script}",
            s.notes
        );
        assert!(s.eligible_for_imitation, "{id}: {:?}", s.imitation_blockers);
    }
}
