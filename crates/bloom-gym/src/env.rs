//! One worker slot: a live `Daemon` over a temp home, bound to a private
//! Anvil node that is reset between episodes.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{anyhow, Context, Result};
use bloom_daemon::Daemon;
use bloom_it::AnvilGuard;
use bloom_proto::{ChainSpec, Config, HomeDir, HomeWritePermit};

use crate::broker::{GymBrokerFixture, GymPolicy};

/// Anvil-adjacent well-known test key. Public, worthless, and the only key the
/// gym is ever allowed to hold (`docs/08-risks.md`, rule 2).
pub const GYM_WALLET_PRIVATE_KEY: &str =
    "0x0000000000000000000000000000000000000000000000000000000000000001";

/// Anvil's default prefunded accounts, in index order. Derived from the
/// standard test mnemonic, so they are fixed and safe to hardcode.
pub const ANVIL_ACCOUNTS: [&str; 10] = [
    "0xf39Fd6e51aad88F6F4ce6aB8827279cffFb92266",
    "0x70997970C51812dc3A010C7d01b50e0d17dc79C8",
    "0x3C44CdDdB6a900fa2b585dd299e03d12FA4293BC",
    "0x90F79bf6EB2c4f870365E785982E1f101E93b906",
    "0x15d34AAf54267DB7D7c367839AAf71A00a2C6A65",
    "0x9965507D1a55bcC2695C58ba16FB37d819B0A4dc",
    "0x976EA74026E726554dB657fA54763abd0C3a0aa9",
    "0x14dC79964da2C08b23698B3D3cc7Ca32193d9955",
    "0x23618e81E3f5cdF7f54C3d65f7FBc0aBf5B21E8f",
    "0xa0Ee7A142d267C1f36714E4a8F75612F20a79720",
];

/// `docs/08-risks.md` rule 1: a gym that can be pointed at mainnet by a typo
/// will eventually be pointed at mainnet by a typo. No override flag exists.
pub fn assert_local_only(rpc_url: &str) -> Result<()> {
    let url = reqwest::Url::parse(rpc_url)?;
    if matches!(url.scheme(), "http" | "https")
        && url.username().is_empty()
        && url.password().is_none()
        && matches!(url.host_str(), Some("127.0.0.1" | "localhost" | "[::1]"))
    {
        Ok(())
    } else {
        Err(anyhow!(
            "refusing to run: rpc url {rpc_url} is not local. The gym never touches a live chain."
        ))
    }
}

/// Minimal JSON-RPC client. The fixture arranges state with it and the scorer
/// reads ground truth back out of the chain with it.
#[derive(Clone)]
pub struct AnvilRpc {
    client: reqwest::Client,
    url: String,
}

impl AnvilRpc {
    pub fn new(url: String) -> Result<Self> {
        assert_local_only(&url)?;
        Ok(Self {
            client: reqwest::Client::builder()
                .timeout(Duration::from_secs(10))
                .build()?,
            url,
        })
    }

    pub fn url(&self) -> &str {
        &self.url
    }

    pub async fn call(&self, method: &str, params: serde_json::Value) -> Result<serde_json::Value> {
        let body = serde_json::json!({
            "jsonrpc": "2.0", "id": 1, "method": method, "params": params
        });
        let resp: serde_json::Value = self
            .client
            .post(&self.url)
            .json(&body)
            .send()
            .await
            .with_context(|| format!("rpc {method}"))?
            .json()
            .await
            .with_context(|| format!("rpc {method} decode"))?;
        if let Some(err) = resp.get("error") {
            return Err(anyhow!("rpc {method}: {err}"));
        }
        Ok(resp
            .get("result")
            .cloned()
            .unwrap_or(serde_json::Value::Null))
    }

    pub async fn reset(&self) -> Result<()> {
        // anvil 1.5.1 rejects `[{"forking": null}]` with "Forking not enabled";
        // empty params is the reset-to-genesis form. (`docs/01-architecture.md`
        // says `{"forking": null}` — that is stale.)
        self.call("anvil_reset", serde_json::json!([])).await?;
        Ok(())
    }

    /// Pin block time so `(task_id, seed)` produces byte-identical fixtures.
    pub async fn set_time(&self, unix_secs: u64) -> Result<()> {
        self.call("anvil_setTime", serde_json::json!([unix_secs]))
            .await?;
        Ok(())
    }

    pub async fn set_balance(&self, addr: &str, wei: u128) -> Result<()> {
        self.call(
            "anvil_setBalance",
            serde_json::json!([addr, format!("0x{wei:x}")]),
        )
        .await?;
        Ok(())
    }

    pub async fn balance(&self, addr: &str) -> Result<u128> {
        let v = self
            .call("eth_getBalance", serde_json::json!([addr, "latest"]))
            .await?;
        let s = v.as_str().unwrap_or("0x0");
        u128::from_str_radix(s.trim_start_matches("0x"), 16)
            .map_err(|e| anyhow!("balance parse {s}: {e}"))
    }

    pub async fn block_number(&self) -> Result<u64> {
        let v = self.call("eth_blockNumber", serde_json::json!([])).await?;
        let s = v.as_str().unwrap_or("0x0");
        u64::from_str_radix(s.trim_start_matches("0x"), 16)
            .map_err(|e| anyhow!("block number parse {s}: {e}"))
    }

    pub async fn transaction(&self, hash: &str) -> Result<Option<serde_json::Value>> {
        let v = self
            .call("eth_getTransactionByHash", serde_json::json!([hash]))
            .await?;
        Ok(if v.is_null() { None } else { Some(v) })
    }
}

/// Everything an episode needs from its slot, rebuilt on every reset.
pub struct Machine {
    pub(crate) enso_quotes: Arc<parking_lot::Mutex<Vec<serde_json::Value>>>,
    pub(crate) solana_state: Arc<parking_lot::Mutex<crate::fixtures::SolanaLedger>>,
    pub wallet_cli: crate::wallet_cli::WalletCli,
    pub daemon: Daemon,
    pub fixture: Arc<GymBrokerFixture>,
    pub wallet: String,
    pub chain: String,
    pub wallet_address: String,
    _home: PathBuf,
}

impl Machine {
    pub fn vfs(&self) -> &bloom_vfs::Vfs {
        &self.daemon.vfs
    }
}

pub struct EnvSlot {
    pub cli_transport: Option<crate::cli_transport::CliTransport>,
    solana: crate::fixtures::SolanaFixture,
    quiet: crate::fixtures::QuietEvmFixture,
    #[allow(dead_code)]
    anvil: AnvilGuard,
    pub rpc: AnvilRpc,
    /// The live mount, declared *before* `home_root` so it drops first: the
    /// handle's best-effort teardown must run while the mountpoint directory
    /// still exists, or the `TempDir` cleanup walks into a live mount tree.
    ///
    /// NFS where the platform allows it, FUSE where it does not
    /// (`fuse_mount.rs`); both are real kernel mounts of the live VFS.
    mount: Option<crate::fuse_mount::AnyMount>,
    /// The worker's own temp root. Holds the scratch directory an episode's
    /// shell starts in; dropped on reset so an episode can never observe a
    /// previous episode's files.
    home_root: tempfile::TempDir,
    /// Where this worker's daemon VFS is (or would be) mounted. One per
    /// worker, created once at spawn, so two episodes can never observe each
    /// other's mount (`docs/13-real-opencode-mounted-vfs-plan.md`, contract 2).
    mount_dir: PathBuf,
    /// The directory an episode's shell starts in: an ordinary working
    /// directory with a `bin/` holding the pinned `bloom` shim, and nothing
    /// else. Created empty on every reset; populated per episode in `arrange`.
    scratch_dir: PathBuf,
    /// Why the last mount attempt failed, when it did. A worker whose platform
    /// cannot mount (no `mount.nfs4`, no privileges) stays usable for `/exec`
    /// and `/step` but refuses mounted episodes loudly rather than pretending.
    mount_error: Option<String>,
    pub machine: Option<Machine>,
}

/// Can this host mount an NFS filesystem at all? Checked once per process;
/// `mount.nfs4` present and either root or passwordless sudo.
pub fn host_can_mount() -> bool {
    let has_helper = [
        "/sbin/mount.nfs4",
        "/usr/sbin/mount.nfs4",
        "/sbin/mount.nfs",
    ]
    .iter()
    .any(|p| Path::new(p).exists());
    if has_helper {
        return true;
    }
    // `mount -t nfs4` needs root; the daemon also tries `sudo -n`. If either
    // works the helper search path does not matter.
    std::process::Command::new("sudo")
        .args(["-n", "true"])
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

/// Build the gym's config.
///
/// `Config::local_default()` ships every public chain pointed at a real
/// mainnet RPC. The gym needs one EVM chain and one Solana chain, both local.
/// Keeping aliases such as `ethereum` and `mainnet` while pointing all of them
/// at Anvil taught the model that duplicate labels were distinct balances and
/// made exhaustive discovery unnecessarily large, so the public defaults are
/// removed rather than rewritten.
/// A loopback address with nothing behind it: port 1 is reserved and never
/// served here, so a read of a chain pointed at it fails at once instead of
/// leaving the gym waiting on a network that must not be reached.
const UNREACHABLE_LOOPBACK: &str = "http://127.0.0.1:1";

/// Point a chain spec at one local endpoint and drop its public ones.
fn local_only(mut spec: ChainSpec, url: &str) -> ChainSpec {
    spec.rpc_urls = vec![url.to_string()];
    spec.rpc_endpoints.clear();
    spec.etherscan_api_url = None;
    spec
}

/// Chains the gym's Anvil can impersonate. These exercise chain selection
/// and EIP-155 signing locally; they do not reproduce rollup fees or public
/// settlement. Each keeps its real native symbol (POL on polygon).
pub fn fixture_chain_id(chain: &str) -> Result<u64> {
    match chain {
        "anvil" => Ok(31337),
        "ethereum" => Ok(1),
        "base" => Ok(8453),
        "arbitrum" => Ok(42161),
        "optimism" => Ok(10),
        "linea" => Ok(59144),
        "polygon" => Ok(137),
        _ => Err(anyhow!("unsupported active fixture chain: {chain}")),
    }
}

/// The native asset symbol Bloom uses for `chain` (POL on polygon).
pub fn native_symbol(chain: &str) -> String {
    Config::local_default()
        .chains
        .get(chain)
        .map_or_else(|| "ETH".into(), |spec| spec.native_symbol.clone())
}

pub fn gym_config(rpc_url: &str, quiet_url: &str, chain: &str) -> Result<Config> {
    gym_config_with_offline(rpc_url, quiet_url, chain, false)
}

/// `quiet_url` serves every other public chain at `/<chain_id>`
/// (`fixtures::QuietEvmFixture`): reachable, empty, never this gym's Anvil.
pub fn gym_config_with_offline(
    rpc_url: &str,
    quiet_url: &str,
    chain: &str,
    chain_offline: bool,
) -> Result<Config> {
    let chain_id = fixture_chain_id(chain)?;
    let mut cfg = Config::local_default();
    let defaults = std::mem::take(&mut cfg.chains);
    cfg.petals.preinstalled.clear();
    cfg.petals.runtime.clear();
    cfg.solana_chains.clear();
    cfg.default_chain = chain.to_string();

    // A normal Bloom home lists every chain `Config::local_default` knows, with
    // its real native symbol and display name, and those chains answer.
    // Deleting the names taught the student a two-chain directory; pointing
    // them at a closed port made every `holdings.json` list a dozen chain
    // errors. So every default chain keeps its spec and is served by the
    // quiet fixture: reachable, empty, never a public RPC and never this
    // gym's Anvil. `reachable_chains` still ignores them, so a reference
    // reads balances only where the fixture put funds.
    //
    // `arc` and `solana-mainnet` are also names an older post-load migration
    // filled in with public RPCs when the saved config lacked them (measured
    // 2026-09-23: `scripts/smoke-reward.sh` hung on `rpc.arc-scan.org`).
    // Claiming every default name is what keeps the daemon off the network.
    for (name, spec) in defaults.iter().filter(|(name, _)| *name != chain) {
        let url = format!("{quiet_url}/{}", spec.chain_id);
        cfg.chains
            .insert(name.clone(), local_only(spec.clone(), &url));
    }
    // The owner's own machine also configures a local `anvil` that is
    // usually not running; the offline-chain lessons depend on it.
    if chain != "anvil" {
        let mut anvil = ChainSpec::anvil_default();
        anvil.name = "anvil".into();
        cfg.chains
            .insert("anvil".into(), local_only(anvil, UNREACHABLE_LOOPBACK));
    }

    // The gym chain: Bloom's own spec for that name (native symbol, display
    // name, rollup kind), served by this gym's Anvil. What keeps this gym off
    // a real chain is the loopback assertion below. A broadcast is authorised
    // by the Sealed Approval ceremony, not by a per-chain flag.
    let mut spec = defaults.get(chain).cloned().unwrap_or_else(|| {
        let mut spec = ChainSpec::anvil_default();
        spec.name = chain.to_string();
        spec.infer_op_stack();
        spec
    });
    spec.chain_id = chain_id;
    let url = if chain_offline {
        UNREACHABLE_LOOPBACK
    } else {
        rpc_url
    };
    cfg.chains.insert(chain.to_string(), local_only(spec, url));
    cfg.solana_chains.insert(
        "solana-mainnet".into(),
        bloom_proto::SolanaSpec {
            name: "solana-mainnet".into(),
            endpoints: vec![bloom_proto::EndpointSpec {
                url: UNREACHABLE_LOOPBACK.into(),
                weight: 100,
                cu_per_sec: None,
                max_rps: None,
                http_only: true,
            }],
            expected_genesis_base58: None,
        },
    );

    // Rule 1, enforced rather than assumed. There is no override flag.
    for (name, spec) in &cfg.chains {
        for url in &spec.rpc_urls {
            assert_local_only(url).map_err(|e| anyhow!("chain {name}: {e}"))?;
        }
        for ep in &spec.rpc_endpoints {
            assert_local_only(&ep.url).map_err(|e| anyhow!("chain {name}: {e}"))?;
        }
    }
    Ok(cfg)
}

#[allow(dead_code)]
fn write_config(
    home_root: &Path,
    rpc_url: &str,
    quiet_url: &str,
    chain: &str,
    solana_url: &str,
) -> Result<()> {
    write_config_with_offline(home_root, rpc_url, quiet_url, chain, solana_url, false)
}

fn write_config_with_offline(
    home_root: &Path,
    rpc_url: &str,
    quiet_url: &str,
    chain: &str,
    solana_url: &str,
    chain_offline: bool,
) -> Result<()> {
    let mut cfg = gym_config_with_offline(rpc_url, quiet_url, chain, chain_offline)?;
    assert_local_only(solana_url)?;
    // Keep the real home directory's name; only its transport is a fixture.
    // The extra solana-local entry does not exist on the host.
    cfg.solana_chains.insert(
        "solana-mainnet".into(),
        bloom_proto::SolanaSpec {
            name: "solana-mainnet".into(),
            endpoints: vec![bloom_proto::EndpointSpec {
                url: solana_url.into(),
                weight: 100,
                cu_per_sec: None,
                max_rps: None,
                http_only: true,
            }],
            expected_genesis_base58: Some(bs58::encode([7u8; 32]).into_string()),
        },
    );
    let path = home_root.join("config.toml");
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    cfg.save(&path).map_err(|e| anyhow!("save config: {e}"))?;
    Ok(())
}

pub(crate) fn fixture_entropy(block_time: u64) -> String {
    let entropy = <sha2::Sha256 as sha2::Digest>::digest(
        format!("bloom-gym-bip39-test:{block_time}:{GYM_WALLET_PRIVATE_KEY}").as_bytes(),
    );
    format!("{entropy:x}")
}

/// How many times to re-attempt a failed Anvil launch before giving up.
///
/// `bloom_it::spawn_anvil` picks a free port and *then* execs `anvil`, so two
/// workers starting at the same moment can be handed the same port and one of
/// them dies with "anvil exited before becoming ready". That is a race in the
/// launch, not a broken host, and it shows up exactly where it is least
/// welcome: `cargo test` runs a test binary's cases on every core, and
/// `tests/verdict.rs` alone asks for two workers per case, so thirty-odd
/// Anvils can be racing for ports at once. Retrying makes the pool's startup
/// deterministic without hiding a real failure — an unavailable `anvil` fails
/// all three attempts and still errors.
const ANVIL_SPAWN_ATTEMPTS: usize = 3;

impl EnvSlot {
    pub async fn spawn() -> Result<Self> {
        let mut last: Option<anyhow::Error> = None;
        let mut anvil = None;
        for attempt in 0..ANVIL_SPAWN_ATTEMPTS {
            match bloom_it::spawn_anvil().await {
                Ok(a) => {
                    anvil = Some(a);
                    break;
                }
                Err(e) => {
                    tracing::warn!(attempt, error = %e, "anvil failed to start; retrying");
                    last = Some(e);
                    tokio::time::sleep(std::time::Duration::from_millis(
                        200 * (attempt as u64 + 1),
                    ))
                    .await;
                }
            }
        }
        let anvil = match anvil {
            Some(a) => a,
            None => {
                return Err(anyhow!(
                    "anvil did not start in {ANVIL_SPAWN_ATTEMPTS} attempts: {}",
                    last.map(|e| e.to_string()).unwrap_or_default()
                ))
            }
        };
        let rpc = AnvilRpc::new(anvil.rpc_url())?;
        let home_root = tempfile::tempdir()?;
        // Where this worker's VFS is mounted on the host. The name is internal:
        // the model never sees it, and never needs to. It reaches the machine
        // through `bloom vfs`, whose paths are absolute from the machine root,
        // and the shim maps them onto this directory. Making the model carry a
        // host path was the bug that motivated the CLI lane — it reproduced
        // `/tmp/.tmp5x2YVt/` correctly and dropped the `/mount` segment on the
        // first command of 6 of 16 gate episodes (measured 2026-09-02).
        let mount_dir = home_root.path().join("bloom");
        std::fs::create_dir_all(&mount_dir)?;
        let scratch_dir = home_root.path().join("scratch");
        std::fs::create_dir_all(&scratch_dir)?;
        Ok(Self {
            cli_transport: None,
            solana: crate::fixtures::SolanaFixture::spawn().await?,
            quiet: crate::fixtures::QuietEvmFixture::spawn().await?,
            anvil,
            rpc,
            home_root,
            mount_dir,
            scratch_dir,
            mount: None,
            mount_error: None,
            machine: None,
        })
    }

    /// The scratch directory a neutral episode starts in.
    pub fn scratch_path(&self) -> &Path {
        &self.scratch_dir
    }

    /// The shell's `HOME` on both lanes: the parent of the mount and of the
    /// scratch directory, so `~/bloom` names the mount and the working
    /// directory is an ordinary sibling of it.
    pub fn home_path(&self) -> &Path {
        self.home_root.path()
    }

    /// The path this worker's VFS is mounted at. Valid only while
    /// `mount_backend()` is `Some`; returned regardless so logs and episode
    /// views can name it.
    pub fn mount_path(&self) -> &Path {
        &self.mount_dir
    }

    /// `"nfs"` or `"fuse"` when this worker's VFS is really mounted, `None`
    /// otherwise (with `mount_error` saying why). `None` never silently
    /// downgrades to a fake directory: the mounted endpoints refuse the
    /// episode instead.
    pub fn mount_backend(&self) -> Option<&'static str> {
        self.mount.as_ref().map(|m| m.backend())
    }

    pub fn mount_failure(&self) -> Option<&str> {
        self.mount_error.as_deref()
    }

    /// Attach (or re-attach) this worker's mount to its daemon.
    ///
    /// The mountpoint is recreated empty on every reset, so the filesystem
    /// shows exactly this episode's VFS and nothing older. NFS first (the
    /// production path, `Daemon::mount`); FUSE as the real-filesystem
    /// fallback for hosts without NFS privileges (`fuse_mount.rs`).
    async fn remount(&mut self) -> Result<()> {
        if let Some(old) = self.mount.take() {
            let _ = old.unmount().await;
        }
        let dir = self.mount_dir.clone();
        std::fs::remove_dir_all(&dir).ok();
        std::fs::create_dir_all(&dir)?;
        let machine = self
            .machine
            .as_ref()
            .ok_or_else(|| anyhow!("cannot mount: slot has no machine"))?;
        match crate::fuse_mount::mount_best(machine.daemon.vfs.clone(), &dir).await {
            Ok(mount) => {
                self.mount_error = None;
                self.mount = Some(mount);
                Ok(())
            }
            Err(e) => {
                self.mount = None;
                self.mount_error = Some(e.clone());
                Err(anyhow!("mount worker VFS at {}: {e}", dir.display()))
            }
        }
    }

    /// Reset the chain and rebuild the machine. `docs/01-architecture.md`
    /// steps 2-3: always reset, never reuse dirty state, and always build a
    /// fresh daemon so the router path cache cannot serve pre-reset reads.
    pub async fn reset(
        &mut self,
        wallet: &str,
        chain: &str,
        policy: GymPolicy,
        block_time: u64,
    ) -> Result<()> {
        self.reset_at_account(wallet, chain, policy, block_time, 0)
            .await
    }

    pub async fn reset_at_account(
        &mut self,
        wallet: &str,
        chain: &str,
        policy: GymPolicy,
        block_time: u64,
        account_number: u32,
    ) -> Result<()> {
        self.reset_at_account_with_offline(wallet, chain, policy, block_time, account_number, false)
            .await
    }

    pub async fn reset_at_account_with_offline(
        &mut self,
        wallet: &str,
        chain: &str,
        policy: GymPolicy,
        block_time: u64,
        account_number: u32,
        chain_offline: bool,
    ) -> Result<()> {
        // Stop workers before clearing their home: dropping the daemon alone
        // leaves its watch executor writing into the next episode's reset.
        self.cli_transport = None;
        if let Some(machine) = &self.machine {
            machine.daemon.shutdown().await;
        }
        self.machine = None;

        if self.scratch_dir.exists() {
            std::fs::remove_dir_all(&self.scratch_dir)
                .map_err(|e| anyhow!("clear scratch: {e}"))?;
        }
        std::fs::create_dir_all(&self.scratch_dir).map_err(|e| anyhow!("recreate scratch: {e}"))?;

        self.rpc.reset().await?;
        self.rpc
            .call(
                "anvil_setChainId",
                serde_json::json!([fixture_chain_id(chain)?]),
            )
            .await?;
        self.rpc.set_time(block_time).await?;

        let home_path = self.home_root.path().join("home");
        if home_path.exists() {
            std::fs::remove_dir_all(&home_path)?;
        }
        std::fs::create_dir_all(&home_path)?;
        self.solana.reset(block_time);
        write_config_with_offline(
            &home_path,
            self.rpc.url(),
            &self.quiet.url,
            chain,
            &self.solana.url,
            chain_offline,
        )?;

        let home = HomeDir::at(&home_path);
        let permit = Arc::new(HomeWritePermit::acquire(&home).map_err(|e| anyhow!("permit: {e}"))?);
        // Public, seed-derived test entropy: replay stays deterministic, but
        // the learner cannot answer address/account tasks from a fixed key.
        let (broker, fixture) = crate::broker::gym_broker_at_account(
            wallet,
            policy,
            &fixture_entropy(block_time),
            account_number,
        )?;
        self.solana.fund(
            &fixture.solana_address(),
            1_000_000_000 + block_time % 9_000_000_000,
        );
        let mut catalog = bloom_it::exact_signing_catalog(&[
            "transaction.confirm",
            "transaction.cancel",
            "solana.transfer.confirm",
        ]);
        let solana_record = catalog.records.last_mut().unwrap();
        solana_record.operation_classes[0].operation_class =
            bloom_broker_api::Token::new("solana.native-transfer")?;
        solana_record.operation_classes[0]
            .fee_asset
            .as_mut()
            .unwrap()
            .chain = bloom_broker_api::Token::new("solana")?;
        let daemon = Daemon::from_home_with_permit_and_broker(
            home, permit, broker,
            // `cancel` is a first-class refusal action, not just the absence of a
            // confirm, so the catalog has to authorise it too.
            catalog,
        )
        .map_err(|e| anyhow!("daemon: {e}"))?;

        let wallet_address = fixture.address();
        self.machine = Some(Machine {
            enso_quotes: Default::default(),
            solana_state: self.solana.state.clone(),
            wallet_cli: crate::wallet_cli::WalletCli::spawn(crate::wallet_cli::WalletCommands {
                fixture: fixture.clone(),
                vfs: daemon.vfs.clone(),
            })
            .await?,
            daemon,
            fixture,
            wallet: wallet.to_string(),
            chain: chain.to_string(),
            wallet_address,
            _home: home_path,
        });

        // Mount the fresh daemon's VFS at this worker's mount point. A
        // failure here does not fail the reset: `/exec` and `/step` episodes
        // still work, and the mounted endpoints will say exactly why they
        // refuse. Silent fallback to a stand-in directory is the one thing
        // that must not happen (`docs/13`, contract 2: "Do not substitute a
        // fake directory").
        if let Err(e) = self.remount().await {
            tracing::warn!(error = %e, "worker mount unavailable; mounted episodes disabled for this worker");
        }
        Ok(())
    }

    pub fn machine(&self) -> Result<&Machine> {
        self.machine
            .as_ref()
            .ok_or_else(|| anyhow!("slot has no machine; reset first"))
    }

    pub async fn install_petals(&mut self, names: &[&str]) -> Result<()> {
        let machine = self
            .machine
            .as_mut()
            .ok_or_else(|| anyhow!("reset before installing a Petal"))?;
        // The daemon already serves `/petal-signing-requests` from this
        // directory (its owner-facing projection handler), so the fixture
        // host's projections land where production puts them.
        let signing_root = HomeDir::at(&machine._home)
            .cache_dir()
            .join("petal-signing-requests");
        for name in names {
            crate::fixtures::install_petal(
                &mut machine.daemon,
                name,
                signing_root.clone(),
                self.rpc.clone(),
                machine.chain.clone(),
                machine.enso_quotes.clone(),
            )?;
        }
        // Mount only the finished router, rather than remounting after every package.
        if let Err(error) = self.remount().await {
            tracing::warn!(%error, "Petal fixture mount unavailable");
        }
        Ok(())
    }

    pub async fn install_ens_fixture(&mut self, records: &[(String, String)]) -> Result<()> {
        let machine = self
            .machine
            .as_mut()
            .ok_or_else(|| anyhow!("reset before installing ENS records"))?;
        crate::fixtures::install_ens_fixture(&mut machine.daemon, records)?;
        if let Err(error) = self.remount().await {
            tracing::warn!(%error, "ENS fixture mount unavailable");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::assert_local_only;

    /// docs/08-risks.md rule 1, as a test rather than a hope: nothing the gym
    /// writes may name a non-local endpoint, before or after a round trip
    /// through the config file.
    const QUIET: &str = "http://127.0.0.1:9998";

    #[test]
    fn the_gym_chain_uses_anvil_and_every_other_default_chain_is_quiet() {
        let defaults = bloom_proto::Config::local_default().chains;
        for chain in [
            "anvil", "ethereum", "base", "arbitrum", "optimism", "linea", "polygon",
        ] {
            let cfg = super::gym_config("http://127.0.0.1:9999", QUIET, chain).unwrap();
            assert_eq!(cfg.chains.len(), defaults.len() + 1, "{chain}");
            assert_eq!(
                cfg.chains[chain].chain_id,
                super::fixture_chain_id(chain).unwrap()
            );
            for (name, spec) in &cfg.chains {
                let expected = if name == chain {
                    "http://127.0.0.1:9999".to_string()
                } else if name == "anvil" {
                    super::UNREACHABLE_LOOPBACK.to_string()
                } else {
                    format!("{QUIET}/{}", spec.chain_id)
                };
                assert_eq!(spec.rpc_urls, vec![expected], "{chain}: {name}");
                if let Some(default) = defaults.get(name) {
                    assert_eq!(spec.native_symbol, default.native_symbol, "{name}");
                }
            }
        }
        let polygon = super::gym_config("http://127.0.0.1:9999", QUIET, "polygon").unwrap();
        assert_eq!(polygon.chains["polygon"].native_symbol, "POL");
        assert!(super::gym_config("http://127.0.0.1:9999", QUIET, "unknown").is_err());
    }

    #[test]
    fn the_generated_config_names_no_remote_endpoint() {
        let cfg =
            super::gym_config("http://127.0.0.1:9999", QUIET, "anvil").expect("config builds");
        assert!(cfg.chains.contains_key("anvil"));
        // The directory a wallet lists must name the chains a normal Bloom
        // home lists. Only the gym's own answers with funds; the rest are the
        // empty local fixture, never a public RPC.
        for name in [
            "ethereum",
            "base",
            "tempo",
            "robinhood",
            "arbitrum",
            "optimism",
            "polygon",
            "bsc",
            "avalanche",
            "gnosis",
            "linea",
            "hyperliquid",
            "arc",
        ] {
            assert!(
                cfg.chains.contains_key(name),
                "production chain {name} is missing from the gym listing"
            );
        }
        assert_eq!(
            cfg.chains["anvil"].rpc_urls,
            vec!["http://127.0.0.1:9999".to_string()],
            "the gym chain must point at the gym's own RPC"
        );
        for (name, spec) in &cfg.chains {
            if name == "anvil" {
                continue;
            }
            assert_eq!(
                spec.rpc_urls,
                vec![format!("{QUIET}/{}", spec.chain_id)],
                "claimed chain {name} must be the empty local fixture"
            );
        }
        for (name, spec) in &cfg.chains {
            for url in &spec.rpc_urls {
                assert!(url.contains("127.0.0.1"), "{name} rpc_url {url}");
            }
            for ep in &spec.rpc_endpoints {
                assert!(ep.url.contains("127.0.0.1"), "{name} endpoint {}", ep.url);
            }
            // Bloom v0.3.1 removed the per-chain broadcast gate. Only the
            // gym's own chain can broadcast: the quiet fixture refuses every
            // transaction method.
        }
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        cfg.save(&path).unwrap();

        // Load it back the way the daemon does. `Config::load` runs v0.3.1's
        // post-load `migrate`, which inserts `arc` at a public RPC and
        // `solana-mainnet` at its public endpoint for any config that does not
        // already name them. Asserting only on the *written* text misses this
        // entirely: the file is clean and the running machine still dials out.
        let loaded = bloom_proto::Config::load(&path).expect("config loads");
        for (name, spec) in &loaded.chains {
            for url in &spec.rpc_urls {
                assert_local_only(url)
                    .unwrap_or_else(|e| panic!("after migrate, chain {name}: {e}"));
            }
            for ep in &spec.rpc_endpoints {
                assert_local_only(&ep.url)
                    .unwrap_or_else(|e| panic!("after migrate, chain {name}: {e}"));
            }
        }
        for (name, spec) in &loaded.solana_chains {
            for ep in &spec.endpoints {
                assert_local_only(&ep.url)
                    .unwrap_or_else(|e| panic!("after migrate, solana chain {name}: {e}"));
            }
        }
        let text = std::fs::read_to_string(&path).unwrap();
        for line in text.lines() {
            // Match a URL, not the substring "http": `http_only = true` is a
            // field name and was never an endpoint.
            let names_a_url = line.contains("http://") || line.contains("https://");
            assert!(
                !names_a_url || line.contains("127.0.0.1"),
                "written config names a remote endpoint: {line}"
            );
        }
    }

    #[test]
    fn solana_fixture_keeps_the_production_name_and_loopback_transport() {
        let dir = tempfile::tempdir().unwrap();
        super::write_config(
            dir.path(),
            "http://127.0.0.1:9999",
            QUIET,
            "anvil",
            "http://127.0.0.1:18899",
        )
        .unwrap();
        let cfg = bloom_proto::Config::load(&dir.path().join("config.toml")).unwrap();
        assert_eq!(
            cfg.solana_chains
                .keys()
                .map(String::as_str)
                .collect::<Vec<_>>(),
            vec!["solana-mainnet"]
        );
        let spec = &cfg.solana_chains["solana-mainnet"];
        assert_eq!(spec.endpoints[0].url, "http://127.0.0.1:18899");
        assert_eq!(
            spec.expected_genesis_base58.as_deref(),
            Some(bs58::encode([7u8; 32]).into_string().as_str())
        );
    }

    #[test]
    fn only_local_rpc_urls_are_accepted() {
        assert!(assert_local_only("http://127.0.0.1:8545").is_ok());
        assert!(assert_local_only("http://localhost:8545").is_ok());
        assert!(assert_local_only("http://[::1]:8545").is_ok());
        assert!(assert_local_only("file://localhost/etc/passwd").is_err());
        assert!(assert_local_only("http://localhost@evil.com:8545").is_err());
        assert!(assert_local_only("https://mainnet.infura.io/v3/key").is_err());
        assert!(assert_local_only("http://127.0.0.1.evil.com:8545").is_err());
    }
}
