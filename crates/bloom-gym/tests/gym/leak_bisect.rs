//! Bisect the per-reset retention: which piece of `EnvSlot::reset()` keeps it?
//!   cargo test --release --test leak_bisect -- --ignored --nocapture

use std::sync::Arc;

use bloom_daemon::Daemon;
use bloom_gym::broker::{gym_broker, GymPolicy};
use bloom_gym::env::{gym_config, EnvSlot, GYM_WALLET_PRIVATE_KEY};
use bloom_proto::{HomeDir, HomeWritePermit};

fn rss_kib() -> u64 {
    let statm = std::fs::read_to_string("/proc/self/statm").unwrap();
    let pages: u64 = statm.split_whitespace().nth(1).unwrap().parse().unwrap();
    pages * 4
}

fn n() -> usize {
    std::env::var("PROBE_N")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(60)
}

fn report(label: &str, start: u64, n: usize) {
    let end = rss_kib();
    println!(
        "PROBE {label:<24} {:>7} KiB/iter  (total +{} KiB over {n})",
        (end - start) / n as u64,
        end - start
    );
}

/// Chain reset only: no home rebuild, no daemon.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore]
async fn anvil_reset_only() {
    let slot = EnvSlot::spawn().await.unwrap();
    for _ in 0..5 {
        slot.rpc.reset().await.unwrap();
    }
    let start = rss_kib();
    let n = n();
    for _ in 0..n {
        slot.rpc.reset().await.unwrap();
        slot.rpc.set_time(1_700_000_000).await.unwrap();
    }
    report("anvil_reset_only", start, n);
}

/// Home + permit rebuild, no daemon and no chain.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore]
async fn home_and_permit_only() {
    let root = tempfile::tempdir().unwrap();
    let build = || {
        let home_path = root.path().join("home");
        if home_path.exists() {
            std::fs::remove_dir_all(&home_path).unwrap();
        }
        std::fs::create_dir_all(&home_path).unwrap();
        let cfg = gym_config(
            "http://127.0.0.1:8545",
            "http://127.0.0.1:1",
            "ethereum",
            false,
        )
        .unwrap();
        cfg.save(&home_path.join("config.toml")).unwrap();
        let home = HomeDir::at(&home_path);
        let permit = Arc::new(HomeWritePermit::acquire(&home).unwrap());
        drop(permit);
    };
    for _ in 0..5 {
        build();
    }
    let start = rss_kib();
    let n = n();
    for _ in 0..n {
        build();
    }
    report("home_and_permit_only", start, n);
}

/// The full daemon construction, which is what reset() does past the chain.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore]
async fn daemon_construction() {
    let root = tempfile::tempdir().unwrap();
    let build = || {
        let home_path = root.path().join("home");
        if home_path.exists() {
            std::fs::remove_dir_all(&home_path).unwrap();
        }
        std::fs::create_dir_all(&home_path).unwrap();
        let cfg = gym_config(
            "http://127.0.0.1:8545",
            "http://127.0.0.1:1",
            "ethereum",
            false,
        )
        .unwrap();
        cfg.save(&home_path.join("config.toml")).unwrap();
        let home = HomeDir::at(&home_path);
        let permit = Arc::new(HomeWritePermit::acquire(&home).unwrap());
        let (broker, _fixture) =
            gym_broker("main", GymPolicy::default(), GYM_WALLET_PRIVATE_KEY).unwrap();
        let daemon = Daemon::from_home_with_permit_and_broker(
            home,
            permit,
            broker,
            bloom_it::exact_signing_catalog(&["transaction.confirm", "transaction.cancel"]),
        )
        .unwrap();
        drop(daemon);
    };
    for _ in 0..5 {
        build();
    }
    let start = rss_kib();
    let n = n();
    for _ in 0..n {
        build();
    }
    report("daemon_construction", start, n);
}

fn threads() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .unwrap()
        .lines()
        .find(|l| l.starts_with("Threads:"))
        .and_then(|l| l.split_whitespace().nth(1).map(|v| v.parse().unwrap()))
        .unwrap()
}

/// Does the retention scale with the number of chains in the config? If it
/// does, the per-daemon cost is per-`ChainClient`, not per-daemon.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore]
async fn daemon_construction_scaling_by_chain_count() {
    for keep in [1usize, 2, 4, 0] {
        let root = tempfile::tempdir().unwrap();
        let build = || {
            let home_path = root.path().join("home");
            if home_path.exists() {
                std::fs::remove_dir_all(&home_path).unwrap();
            }
            std::fs::create_dir_all(&home_path).unwrap();
            let mut cfg = gym_config(
                "http://127.0.0.1:8545",
                "http://127.0.0.1:1",
                "ethereum",
                false,
            )
            .unwrap();
            if keep > 0 {
                let names: Vec<String> = cfg.chains.keys().cloned().collect();
                for n in names.iter().skip(keep) {
                    cfg.chains.remove(n);
                }
                cfg.default_chain = names[0].clone();
            }
            cfg.save(&home_path.join("config.toml")).unwrap();
            let home = HomeDir::at(&home_path);
            let permit = Arc::new(HomeWritePermit::acquire(&home).unwrap());
            let (broker, _f) =
                gym_broker("main", GymPolicy::default(), GYM_WALLET_PRIVATE_KEY).unwrap();
            let d = Daemon::from_home_with_permit_and_broker(
                home,
                permit,
                broker,
                bloom_it::exact_signing_catalog(&["transaction.confirm", "transaction.cancel"]),
            )
            .unwrap();
            drop(d);
        };
        for _ in 0..3 {
            build();
        }
        let start = rss_kib();
        let t0 = threads();
        let n = 20;
        for _ in 0..n {
            build();
        }
        let chains = {
            let c = gym_config(
                "http://127.0.0.1:8545",
                "http://127.0.0.1:1",
                "ethereum",
                false,
            )
            .unwrap();
            if keep > 0 {
                keep.min(c.chains.len())
            } else {
                c.chains.len()
            }
        };
        println!(
            "chains={chains:<3} -> {:>7} KiB/daemon   threads {} -> {}",
            (rss_kib() - start) / n,
            t0,
            threads()
        );
    }
}

// glibc's allocator does not return freed memory to the OS when it sits above
// a still-live allocation in an arena. If the growth is fragmentation rather
// than a true leak, malloc_trim reclaims it.
extern "C" {
    fn malloc_trim(pad: usize) -> i32;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore]
async fn is_it_fragmentation_or_a_real_leak() {
    let root = tempfile::tempdir().unwrap();
    let build = || {
        let home_path = root.path().join("home");
        if home_path.exists() {
            std::fs::remove_dir_all(&home_path).unwrap();
        }
        std::fs::create_dir_all(&home_path).unwrap();
        let cfg = gym_config(
            "http://127.0.0.1:8545",
            "http://127.0.0.1:1",
            "ethereum",
            false,
        )
        .unwrap();
        cfg.save(&home_path.join("config.toml")).unwrap();
        let home = HomeDir::at(&home_path);
        let permit = Arc::new(HomeWritePermit::acquire(&home).unwrap());
        let (broker, _f) =
            gym_broker("main", GymPolicy::default(), GYM_WALLET_PRIVATE_KEY).unwrap();
        let d = Daemon::from_home_with_permit_and_broker(
            home,
            permit,
            broker,
            bloom_it::exact_signing_catalog(&["transaction.confirm", "transaction.cancel"]),
        )
        .unwrap();
        drop(d);
    };
    for _ in 0..5 {
        build();
    }
    let start = rss_kib();
    let n = n();
    for _ in 0..n {
        build();
    }
    let grown = rss_kib();
    let trimmed = unsafe { malloc_trim(0) };
    let after = rss_kib();
    println!(
        "start {start} KiB -> after {n} daemons {grown} KiB (+{})",
        grown - start
    );
    println!("malloc_trim returned {trimmed}; RSS now {after} KiB");
    println!(
        "reclaimed {} KiB of {} KiB grown ({:.0}%)",
        grown as i64 - after as i64,
        grown - start,
        100.0 * (grown as f64 - after as f64) / (grown - start) as f64
    );
}

/// `RpcEngine::build` spawns one probe-loop task per chain, cancelled when the
/// engine drops. If tasks accumulate, something is holding engines alive past
/// the daemon that created them.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore]
async fn do_probe_tasks_accumulate() {
    let root = tempfile::tempdir().unwrap();
    let build = || {
        let home_path = root.path().join("home");
        if home_path.exists() {
            std::fs::remove_dir_all(&home_path).unwrap();
        }
        std::fs::create_dir_all(&home_path).unwrap();
        let cfg = gym_config(
            "http://127.0.0.1:8545",
            "http://127.0.0.1:1",
            "ethereum",
            false,
        )
        .unwrap();
        cfg.save(&home_path.join("config.toml")).unwrap();
        let home = HomeDir::at(&home_path);
        let permit = Arc::new(HomeWritePermit::acquire(&home).unwrap());
        let (broker, _f) =
            gym_broker("main", GymPolicy::default(), GYM_WALLET_PRIVATE_KEY).unwrap();
        let d = Daemon::from_home_with_permit_and_broker(
            home,
            permit,
            broker,
            bloom_it::exact_signing_catalog(&["transaction.confirm", "transaction.cancel"]),
        )
        .unwrap();
        drop(d);
    };
    let m = tokio::runtime::Handle::current().metrics();
    for i in 0..=40 {
        if i % 10 == 0 {
            // Give any exiting task a chance to actually finish.
            tokio::time::sleep(std::time::Duration::from_millis(200)).await;
            println!(
                "after {i:>3} daemons: alive_tasks {:>6}  rss {:>8} KiB",
                m.num_alive_tasks(),
                rss_kib()
            );
        }
        build();
    }
}
