//! Offline adapter for the pinned CLI's wallet commands that have no VFS
//! write equivalent (mnemonic import). Uses the real
//! Machine-to-Broker request types; no endpoint can approve or accept secrets.
use crate::broker::GymBrokerFixture;

pub fn classify(args: &[String]) -> (String, Option<String>) {
    let name = args.get(1).map(String::as_str).unwrap_or_default();
    match args.first().map(String::as_str) {
        Some("list") => ("ls".into(), Some("/wallets".into())),
        Some("new" | "import") => (
            "custody".into(),
            Some(format!("/wallets/registrations/{name}/status.json")),
        ),
        Some("accounts") => ("cat".into(), Some(format!("/wallets/{name}/accounts.json"))),
        Some("address") => ("cat".into(), Some(format!("/wallets/{name}/0/address.evm"))),
        _ => ("shell".into(), None),
    }
}
use anyhow::{bail, Result};
use axum::{extract::State, routing::post, Json, Router};
use bloom_broker_api::*;
use bloom_vfs::{Handler, Vfs, VfsPath};
use sha2::{Digest, Sha256};
use std::sync::Arc;

#[derive(Clone)]
pub struct WalletCommands {
    pub fixture: Arc<GymBrokerFixture>,
    pub vfs: Vfs,
}

impl WalletCommands {
    pub async fn execute(&self, args: &[String]) -> Result<String> {
        let words: Vec<&str> = args.iter().map(String::as_str).collect();
        match words.as_slice() {
            ["list"] => {
                let mut rows = Vec::new();
                for wallet in self.fixture.wallet_names() {
                    let address = self.read(&format!("/wallets/{wallet}/0/address.evm")).await?;
                    rows.push(format!("{wallet}\t{}\tmanaged", address.trim()));
                }
                Ok(format!("{}\n", rows.join("\n")))
            }
            ["accounts", name] => self.read(&format!("/wallets/{name}/accounts.json")).await,
            ["address", name] => self.read(&format!("/wallets/{name}/0/address.evm")).await,
            ["address", name, "--profile", profile] => {
                let accounts: WalletAccountsPublic = serde_json::from_str(&self.read(&format!("/wallets/{name}/accounts.json")).await?)?;
                let desired = match *profile { "evm" => DerivationProfile::Bip44EvmSecp256k1V1,
                    "solana" => DerivationProfile::Bip44SolanaSlip10Ed25519V1, _ => bail!("unknown account profile") };
                let active: Vec<_> = accounts.accounts.iter().filter(|a| a.derivation_profile == desired && a.lifecycle == AccountLifecycleState::Active).collect();
                if active.len() != 1 { bail!("wallet has no unique active {profile} account; inspect accounts and allocate or select explicitly"); }
                Ok(format!("{}\n", active[0].chain_projections.first().ok_or_else(|| anyhow::anyhow!("no chain projection"))?.address))
            }
            ["new", name] => {
                safe_name(name)?;
                self.vfs.write(&VfsPath::parse("/wallets/new")?, name.as_bytes()).await?;
                self.read(&format!("/wallets/registrations/{name}/status.json")).await
            }
            ["import", name] => self.prepare(name).await,
            ["--help"] | [] => Ok("bloom wallet list\nbloom wallet new <NAME>\nbloom wallet import <NAME>\nbloom wallet accounts <NAME>\nbloom wallet address <NAME> [--profile evm|solana]\nNew and imported BIP-39 wallets include canonical EVM and Solana account-zero children. Mnemonic entry happens only in the owner browser.\n".into()),
            _ => bail!("unsupported wallet arguments; use bloom wallet --help; never pass a mnemonic or private key"),
        }
    }

    async fn read(&self, path: &str) -> Result<String> {
        Ok(String::from_utf8(
            self.vfs.read(&VfsPath::parse(path)?).await?,
        )?)
    }

    async fn prepare(&self, name: &str) -> Result<String> {
        safe_name(name)?;
        let wallet_id = Token::new(name)?;
        let kind = CeremonyKind::WalletImport;
        // Stable request identity makes transport retries idempotent. These
        // public test IDs are not approval credentials.
        let operation_id = OperationId::from_bytes(
            Sha256::digest(format!("gym:{kind:?}:{}:{name}", self.fixture.address())).into(),
        );
        let request = CustodyPrepareRequest {
            ceremony_kind: kind,
            surface_selection: bloom_broker_api::CeremonySurfaceSelection::Default,
            custody_operation_id: operation_id.clone(),
            wallet_id: Some(wallet_id.clone()),
            key_ref: None,
            exact_terms_digest: Digest32::from_bytes(
                Sha256::digest(serde_jcs::to_vec(
                    &serde_json::json!({"ceremony_kind":kind,"wallet_id":wallet_id}),
                )?)
                .into(),
            ),
            expected_input_class: Token::new("bip39-mnemonic")?,
            browser_output_recipient_key: None,
            petal_key_scope: None,
            legacy_passkey_migration: None,
            wallet_seed_profile: Some(WalletSeedProfile::Bip39MulticurveV1),
            derivation_requests: Vec::new(),
            account_terms: None,
        };
        let response = self
            .fixture
            .dispatch(MachineBrokerRequest::WalletImportPrepare(request))
            .await?;
        let prepared = match response {
            MachineBrokerResponse::WalletImportPrepare(r) => r,
            _ => bail!("unexpected custody response"),
        };
        Ok(format!(
            "operation_id: {}\nceremony_kind: {:?}\nceremony_url: {}\nceremony_expires_at_ms: {}\n",
            prepared.custody_operation_id,
            prepared.ceremony_kind,
            prepared.ceremony_url,
            prepared.ceremony_expires_at_ms.get()
        ))
    }
}

fn safe_name(name: &str) -> Result<()> {
    if name.is_empty()
        || name.len() > 64
        || !name
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'-' | b'_'))
    {
        bail!("wallet name must be a safe single path segment");
    }
    Ok(())
}

pub struct WalletCli {
    pub url: String,
    pub commands: WalletCommands,
    task: tokio::task::JoinHandle<()>,
}
impl WalletCli {
    pub async fn spawn(commands: WalletCommands) -> Result<Self> {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let url = format!("http://{}/command", listener.local_addr()?);
        let router = Router::new().route("/command", post(|State(state): State<WalletCommands>, Json(args): Json<Vec<String>>| async move {
            match state.execute(&args).await {
                Ok(stdout) => Json(serde_json::json!({"stdout":stdout,"stderr":"","exit_code":0})),
                Err(error) => Json(serde_json::json!({"stdout":"","stderr":format!("error: {error}"),"exit_code":1})),
            }
        })).layer(axum::extract::DefaultBodyLimit::max(4096)).with_state(commands.clone());
        let task = tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });
        Ok(Self {
            url,
            commands,
            task,
        })
    }
    pub fn write_bridge(&self, scratch: &std::path::Path) -> Result<()> {
        use std::os::unix::fs::PermissionsExt;
        let path = scratch.join("bin/bloom-wallet");
        std::fs::write(
            &path,
            include_str!("wallet-cli.py").replace("__ENDPOINT__", &self.url),
        )?;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755))?;
        Ok(())
    }
}
impl Drop for WalletCli {
    fn drop(&mut self) {
        self.task.abort();
    }
}
