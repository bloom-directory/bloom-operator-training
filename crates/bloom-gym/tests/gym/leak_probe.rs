//! Memory probe: how much does one slot retain per `reset()`?
//!
//! Not part of the normal suite — it takes minutes and needs anvil. Run with
//!   cargo test --release --test leak_probe -- --ignored --nocapture

use bloom_gym::broker::GymPolicy;
use bloom_gym::env::EnvSlot;

/// Resident set size of this process, in KiB.
fn rss_kib() -> u64 {
    let statm = std::fs::read_to_string("/proc/self/statm").unwrap();
    let pages: u64 = statm.split_whitespace().nth(1).unwrap().parse().unwrap();
    pages * 4
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore]
async fn reset_does_not_retain_memory() {
    let mut slot = EnvSlot::spawn().await.expect("spawn slot");
    let n: usize = std::env::var("PROBE_N")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(60);

    // Warm up: the first few resets allocate caches that are legitimately kept.
    for _ in 0..5 {
        slot.reset("main", "ethereum", GymPolicy::default(), 1_700_000_000)
            .await
            .expect("warmup reset");
    }
    let start = rss_kib();
    println!("after warmup: {start} KiB");

    for i in 1..=n {
        slot.reset("main", "ethereum", GymPolicy::default(), 1_700_000_000)
            .await
            .expect("reset");
        if i % 10 == 0 {
            let now = rss_kib();
            println!(
                "reset {i:>4}: {now:>9} KiB  (+{:>7} KiB total, {:>6} KiB/reset)",
                now - start,
                (now - start) / i as u64
            );
        }
    }
    let end = rss_kib();
    let per = (end - start) / n as u64;
    println!("PROBE reset-only: {per} KiB/reset over {n} resets");
}
