//! `bench-machine`: a Machine daemon on repository-HEAD Bloom whose custody
//! is a multi-wallet Broker fixture, exposed over the production IPC socket
//! and, where the host allows, a real kernel mount of the live VFS.
//!
//! This exists so the interface benchmark in `vfs-research` can drive the
//! *current* product unattended. Since the triad change, `bloom` on HEAD can
//! neither create a wallet nor approve a transfer without a browser ceremony;
//! this binary supplies both from the fixture, exactly as the gym's episodes
//! and `bloom-it`'s integration tests already do.
//!
//! The unmodified HEAD `bloom` CLI talks to it with
//! `bloom --connect unix:<socket> vfs ...`; a shell can operate the mount
//! directly. Writing the `--approve-file` plays the owner: every pending
//! approval becomes active and a retried confirm broadcasts on the local
//! chain. Writing the `--stop-file` unmounts and exits.
//!
//! Nothing here is a production path. The gym's `bloom-daemon` dependency
//! enables `unsigned-audit-test-seam`, and this binary must never ship.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{anyhow, Context, Result};
use bloom_daemon::ipc::IpcServer;
use bloom_daemon::Daemon;
use bloom_gym::bench_fixture::bench_broker_with_petals;
use bloom_gym::env::gym_config;
use bloom_proto::{HomeDir, HomeWritePermit};
use clap::Parser;

#[derive(Parser, Debug)]
#[command(name = "bench-machine", about = "HEAD Bloom with fixture custody, for the interface benchmark")]
struct Args {
    /// Machine home. Created if missing; config.toml is (re)written to point
    /// every chain at --rpc-url.
    #[arg(long)]
    home: PathBuf,
    /// Unix socket for the production IPC protocol (`bloom --connect unix:<socket>`).
    #[arg(long)]
    socket: PathBuf,
    /// Mount the live VFS here (NFS if privileged, else FUSE). Optional.
    #[arg(long)]
    mount: Option<PathBuf>,
    #[arg(long, default_value = "http://127.0.0.1:8545")]
    rpc_url: String,
    #[arg(long, default_value = "anvil")]
    chain: String,
    /// Wallet names the fixture owns (repeatable). Keys derive from the names.
    #[arg(long = "wallet", required = true)]
    wallets: Vec<String>,
    /// `WALLET=ADDRESS` — allow WALLET to send to ADDRESS on --chain (repeatable).
    /// A wallet with no entries is fail-closed: every transfer from it is denied.
    #[arg(long = "allow")]
    allow: Vec<String>,
    /// Hex SHA-256 of a Petal package every wallet's policy allows
    /// (repeatable). A Petal session is refused unless its package hash is
    /// listed, so a benchmark driving a real Petal names the exact package.
    #[arg(long = "allow-petal")]
    allow_petals: Vec<String>,
    /// Extra operation class the installer provenance authorizes for exact
    /// signing by the Machine itself (repeatable). Added to the transfer
    /// classes, which the daemon requires at construction and this cannot
    /// remove.
    #[arg(long = "sign-intent")]
    sign_intents: Vec<String>,
    /// `PACKAGE_HASH=ROUTE_ID=OPERATION_CLASS` — authorize one Petal route to
    /// sign one operation class (repeatable).
    ///
    /// A Petal's signing request is checked against a provenance record whose
    /// subject is the *Petal* — its package hash and route id — not the
    /// Machine. `--sign-intent` cannot satisfy it, because those records name
    /// a System subject. Without a matching record the request is refused
    /// with a message the Petal never sees, since a denial crosses the WIT
    /// boundary as a bare status. In production these records come from
    /// installer enrollment; here they are stated explicitly.
    #[arg(long = "petal-sign")]
    petal_signs: Vec<String>,
    /// Creating this file plays the owner: pending approvals become active.
    #[arg(long)]
    approve_file: Option<PathBuf>,
    /// Creating this file stops the daemon (unmounting first).
    #[arg(long)]
    stop_file: PathBuf,
    #[arg(long, default_value_t = 3_600_000)]
    approval_lifetime_ms: u64,
}

/// Add one `ProvenanceSubject::Petal` record per `PACKAGE_HASH=ROUTE_ID=CLASS`.
///
/// `bloom_it::exact_signing_catalog` only produces `System` subjects, but a
/// Petal's exact signing is matched against a record whose subject is the Petal
/// itself. Records for the same package and route are merged so one route can
/// be authorized for several classes.
fn petal_signing_catalog(
    mut catalog: bloom_broker_api::ProvenanceCatalog,
    entries: &[String],
) -> Result<bloom_broker_api::ProvenanceCatalog> {
    for entry in entries {
        let parts: Vec<&str> = entry.split('=').collect();
        let [hash, route, class] = parts[..] else {
            return Err(anyhow!(
                "--petal-sign expects PACKAGE_HASH=ROUTE_ID=OPERATION_CLASS, got {entry:?}"
            ));
        };
        let bytes: [u8; 32] = hex::decode(hash)
            .ok()
            .and_then(|b| b.try_into().ok())
            .ok_or_else(|| anyhow!("--petal-sign package hash is not 32 hex bytes: {hash:?}"))?;
        let subject = bloom_broker_api::ProvenanceSubject::Petal {
            package_hash: bloom_broker_api::Digest32::from_bytes(bytes),
            route: route.to_string(),
        };
        let operation_class = bloom_broker_api::ProvenanceOperationClass {
            operation_class: bloom_broker_api::Token::new(class)
                .map_err(|e| anyhow!("--petal-sign operation class {class:?}: {e}"))?,
            fee_asset: None,
        };
        match catalog.records.iter_mut().find(|r| r.subject == subject) {
            Some(record) => {
                if !record.operation_classes.contains(&operation_class) {
                    record.operation_classes.push(operation_class);
                }
            }
            None => catalog.records.push(bloom_broker_api::ProvenanceRecord {
                subject,
                publisher: bloom_broker_api::Token::new("bloom-installer").unwrap(),
                petal_lineage: None,
                operation_classes: vec![operation_class],
                installer_key_id: bloom_broker_api::Token::new("installer-key").unwrap(),
                installer_signature: bloom_broker_api::Base64UrlBytes::from_bytes(&[11; 64]),
            }),
        }
    }
    Ok(catalog)
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn")),
        )
        .with_writer(std::io::stderr)
        .init();
    let args = Args::parse();

    let mut allow = Vec::new();
    for entry in &args.allow {
        let (wallet, address) = entry
            .split_once('=')
            .ok_or_else(|| anyhow!("--allow expects WALLET=ADDRESS, got {entry:?}"))?;
        allow.push((wallet.to_string(), args.chain.clone(), address.to_string()));
    }

    std::fs::create_dir_all(&args.home).context("create home")?;
    let mut cfg = gym_config(&args.rpc_url, &args.chain)?;
    // Study-owned endpoint, using Bloom's normal policy and TLS validation.
    // One HTTPS origin serves the four APIs; no custom trust roots.
    if let Ok(origin) = std::env::var("BLOOM_RECOVERY_ORIGIN") {
        let runtime = cfg.petals.runtime.entry("polymarket".into()).or_default();
        for binding in ["gamma", "data", "clob", "relayer"] {
            runtime.endpoints.insert(binding.into(), origin.clone());
        }
        cfg.validate().map_err(|e| anyhow!("recovery endpoint: {e}"))?;
    }
    cfg.save(&args.home.join("config.toml"))
        .map_err(|e| anyhow!("save config: {e}"))?;

    let home = HomeDir::at(&args.home);
    let permit = Arc::new(HomeWritePermit::acquire(&home).map_err(|e| anyhow!("home permit: {e}"))?);
    let mut allowed_petals = Vec::new();
    for hex_hash in &args.allow_petals {
        let bytes: [u8; 32] = hex::decode(hex_hash)
            .ok()
            .and_then(|b| b.try_into().ok())
            .ok_or_else(|| anyhow!("--allow-petal expects 32 hex-encoded bytes, got {hex_hash:?}"))?;
        allowed_petals.push(bloom_broker_api::Digest32::from_bytes(bytes));
    }
    let mut signing_classes: Vec<&str> = vec!["transaction.confirm", "transaction.cancel"];
    for class in &args.sign_intents {
        if !signing_classes.contains(&class.as_str()) {
            signing_classes.push(class);
        }
    }

    let (broker, fixture) = bench_broker_with_petals(
        &args.wallets,
        &allow,
        args.approval_lifetime_ms,
        &allowed_petals,
    )?;
    let daemon = Daemon::from_home_with_permit_and_broker(
        home,
        permit,
        broker,
        petal_signing_catalog(
            bloom_it::exact_signing_catalog(&signing_classes),
            &args.petal_signs,
        )?,
    )
    .map_err(|e| anyhow!("daemon: {e}"))?;

    let mount = match &args.mount {
        Some(dir) => {
            std::fs::create_dir_all(dir).context("create mountpoint")?;
            match bloom_gym::fuse_mount::mount_best(daemon.vfs.clone(), dir).await {
                Ok(m) => Some(m),
                Err(e) => {
                    eprintln!("bench-machine: mount unavailable: {e}");
                    None
                }
            }
        }
        None => None,
    };

    let chains: Vec<String> = daemon.chains.list_names();
    // `petals.*` over IPC is opt-in on the server; without this the CLI's
    // `bloom petals install|ls` answer "petals not enabled on this daemon"
    // even though the daemon built a runner and routes `petals/` in the VFS.
    let server =
        IpcServer::new(daemon.vfs.clone(), "bench", chains).with_petals(daemon.petals.clone());
    let socket = args.socket.clone();
    if socket.exists() {
        let _ = std::fs::remove_file(&socket);
    }
    let serve = tokio::spawn(async move { server.serve(&socket).await });

    // Wait for the socket, then announce.
    for _ in 0..200 {
        if args.socket.exists() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let ready = serde_json::json!({
        "socket": args.socket,
        "mount": mount.as_ref().map(|m| serde_json::json!({
            "path": args.mount.as_ref().unwrap(),
            "backend": m.backend(),
        })),
        "wallets": fixture.addresses().into_iter().collect::<BTreeMap<_, _>>(),
    });
    println!("{ready}");
    use std::io::Write as _;
    std::io::stdout().flush().ok();

    // Run until the stop file appears; play the owner when the approve file does.
    loop {
        if args.stop_file.exists() {
            break;
        }
        if let Some(f) = &args.approve_file {
            if f.exists() && !fixture.is_active() {
                fixture.activate();
                eprintln!("bench-machine: approvals activated");
            }
        }
        if serve.is_finished() {
            return Err(anyhow!("ipc server exited unexpectedly"));
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
    if let Some(m) = mount {
        if let Err(e) = m.unmount().await {
            eprintln!("bench-machine: unmount: {e}");
        }
    }
    serve.abort();
    let _ = std::fs::remove_file(&args.socket);
    Ok(())
}
