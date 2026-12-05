//! Offline protocol fixtures, behind the real Bloom handlers and Petal VM.
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use axum::{extract::State, routing::post, Json, Router};
use bloom_daemon::Daemon;
use bloom_petals::PetalRouter;
use bloom_vfs::{Entry, Handler, HandlerError, Vfs, VfsPath};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

pub const PETAL_PINS: &str = include_str!("../../../fixtures/petals.toml");

pub fn enso_usdc(chain: &str) -> Result<&'static str> {
    match chain {
        "base" => Ok("0x833589fcd6edb6e08f4c7c32d4f71b54bda02913"),
        "ethereum" => Ok("0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48"),
        "arbitrum" => Ok("0xaf88d065e77c8cc2239327c5edb3a432268e5831"),
        "optimism" => Ok("0x0b2c639c533813f4aa9d7837caf62653d097ff85"),
        "polygon" => Ok("0x3c499c542cef5e3811e1192ce70d8cc03d5c3359"),
        other => bail!("Bloom v0.4.2 knows no USDC on {other}"),
    }
}

/// A deterministic ENS surface for an offline episode.
///
/// Production resolves through the configured Ethereum client. The gym is
/// forbidden from contacting public RPCs, so it mounts the same
/// ``/ens/<name>/address`` route shape over task-declared synthetic records.
struct OfflineEns {
    records: BTreeMap<String, String>,
}

#[async_trait::async_trait]
impl Handler for OfflineEns {
    async fn lookup(&self, path: &VfsPath) -> Result<Entry, HandlerError> {
        let segments = path.segments();
        match segments {
            [] => Ok(Entry::dir("")),
            [name] if self.records.contains_key(name) => Ok(Entry::dir(name)),
            [name, file] if file == "address" && self.records.contains_key(name) => {
                Ok(Entry::file("address"))
            }
            _ => Err(HandlerError::NotFound(path.to_string_path())),
        }
    }

    async fn read(&self, path: &VfsPath) -> Result<Vec<u8>, HandlerError> {
        let segments = path.segments();
        match segments {
            [name, file] if file == "address" => self
                .records
                .get(name)
                .map(|address| format!("{address}\n").into_bytes())
                .ok_or_else(|| HandlerError::NotFound(path.to_string_path())),
            _ => Err(HandlerError::NotAFile(path.to_string_path())),
        }
    }

    async fn list(&self, path: &VfsPath) -> Result<Vec<Entry>, HandlerError> {
        let segments = path.segments();
        match segments {
            [] => Ok(self.records.keys().map(|name| Entry::dir(name)).collect()),
            [name] if self.records.contains_key(name) => Ok(vec![Entry::file("address")]),
            _ => Err(HandlerError::NotADir(path.to_string_path())),
        }
    }
}

pub fn install_ens_fixture(daemon: &mut Daemon, records: &[(String, String)]) -> Result<()> {
    let records = records.iter().cloned().collect::<BTreeMap<_, _>>();
    let mut builder = Vfs::builder().with_audit(daemon.audit.clone());
    for prefix in daemon.vfs.top_segments() {
        if prefix != "ens" {
            builder = builder.mount(&prefix, daemon.vfs.handler(&prefix).unwrap().clone());
        }
    }
    daemon.vfs = builder
        .mount("ens", Arc::new(OfflineEns { records }))
        .build();
    Ok(())
}

#[derive(Deserialize)]
struct Pins {
    petal: Vec<Pin>,
}
#[derive(Deserialize)]
struct Pin {
    name: String,
    version: String,
    sha256: String,
}

struct CachedPackage {
    // This store is populated only by installation, never by guest execution.
    _directory: tempfile::TempDir,
    store: bloom_petals::store::PetalStore,
    meta: bloom_petals::meta::PetalMeta,
}

fn copy_public_store(
    source: &std::path::Path,
    destination: &std::path::Path,
    immutable: bool,
) -> Result<()> {
    std::fs::create_dir_all(destination)?;
    for entry in std::fs::read_dir(source)? {
        let entry = entry?;
        let target = destination.join(entry.file_name());
        let kind = entry.file_type()?;
        if kind.is_dir() {
            copy_public_store(&entry.path(), &target, immutable)?;
        } else if kind.is_file() {
            // Objects and package artifacts are immutable by content hash.
            // Metadata/owners and every guest's private store remain copies.
            if immutable && target.exists() {
                continue;
            }
            if !immutable || std::fs::hard_link(entry.path(), &target).is_err() {
                std::fs::copy(entry.path(), target)?;
            }
        } else {
            bail!("nonregular file in verified fixture package store");
        }
    }
    Ok(())
}

fn install_cached_package(
    pin: &Pin,
    bytes: &[u8],
    destination: &bloom_petals::store::PetalStore,
) -> Result<bloom_petals::meta::PetalMeta> {
    // Recheck input bytes even on a cache hit. A replaced archive must never
    // inherit an earlier archive's validation result.
    if format!("{:x}", Sha256::digest(bytes)) != pin.sha256 {
        bail!(
            "Petal archive checksum mismatch: {} {}",
            pin.name,
            pin.version
        );
    }
    static CACHE: std::sync::OnceLock<parking_lot::Mutex<BTreeMap<String, CachedPackage>>> =
        std::sync::OnceLock::new();
    let mut cache = CACHE.get_or_init(Default::default).lock();
    if !cache.contains_key(&pin.sha256) {
        let directory = tempfile::Builder::new()
            .prefix("gym-verified-petal-")
            .tempdir()?;
        let store = bloom_petals::store::PetalStore::open(directory.path().join("store"))?;
        let package = bloom_petals::package::PreparedPetalPackage::from_reader(
            flate2::read::GzDecoder::new(bytes),
        )?;
        let (_, meta, _) = store.install_prepared_petal_package(package)?;
        cache.insert(
            pin.sha256.clone(),
            CachedPackage {
                _directory: directory,
                store,
                meta,
            },
        );
    }
    let package = &cache[&pin.sha256];
    if package.meta.name.as_deref() != Some(pin.name.as_str()) {
        bail!("Petal archive identity does not match {}", pin.name);
    }
    // Copy public installation records and artifacts into the fresh episode.
    // Private guest data lives beside `store`, not in any of these directories.
    // Mutation locks, registries, signing projections and venue state are never copied.
    for directory in ["objects", "meta", "packages", "owners"] {
        copy_public_store(
            &package.store.base().join(directory),
            &destination.base().join(directory),
            matches!(directory, "objects" | "packages"),
        )?;
    }
    Ok(package.meta.clone())
}

#[cfg(test)]
mod package_cache_tests {
    use super::*;

    #[test]
    fn quiet_chains_answer_their_own_id_and_hold_nothing() {
        let call = |method: &str| {
            quiet_evm_reply(
                137,
                0,
                &json!({"jsonrpc": "2.0", "id": 7, "method": method}),
            )
        };
        assert_eq!(call("eth_chainId")["result"], "0x89");
        assert_eq!(call("eth_getBalance")["result"], "0x0");
        assert_eq!(call("eth_call")["result"], format!("0x{}", "0".repeat(64)));
        assert_eq!(call("eth_call")["id"], 7);
        // Nothing can be sent through a quiet chain.
        assert!(call("eth_sendRawTransaction")["error"].is_object());
        // A funded quiet chain reports its native balance and still sends nothing.
        let funded = |method: &str| quiet_evm_reply(8453, 5, &json!({"id": 1, "method": method}));
        assert_eq!(funded("eth_getBalance")["result"], "0x5");
        assert_eq!(funded("eth_getTransactionCount")["result"], "0x0");
        assert!(funded("eth_sendRawTransaction")["error"].is_object());
    }

    #[test]
    fn cached_installation_rechecks_archive_and_preserves_episode_isolation() {
        let pin = toml::from_str::<Pins>(PETAL_PINS)
            .unwrap()
            .petal
            .into_iter()
            .find(|pin| pin.name == "enso")
            .unwrap();
        let root = std::env::var_os("GYM_PETAL_ARCHIVES")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../.tools/petals")
            });
        let bytes =
            std::fs::read(root.join(format!("{}-{}.petal.tar.gz", pin.name, pin.version))).unwrap();
        let first = tempfile::tempdir().unwrap();
        let first_store =
            bloom_petals::store::PetalStore::open(first.path().join("store")).unwrap();
        let meta = install_cached_package(&pin, &bytes, &first_store).unwrap();
        std::fs::create_dir_all(first_store.private_data_root()).unwrap();
        std::fs::write(
            first_store.private_data_root().join("episode-only"),
            b"mutable",
        )
        .unwrap();
        // A local metadata change must not modify the verified cache either.
        std::fs::write(
            first_store
                .base()
                .join("meta")
                .join(format!("{}.json", meta.hash)),
            b"{}",
        )
        .unwrap();
        let second = tempfile::tempdir().unwrap();
        let second_store =
            bloom_petals::store::PetalStore::open(second.path().join("store")).unwrap();
        let next = install_cached_package(&pin, &bytes, &second_store).unwrap();
        assert_eq!(next.hash, meta.hash);
        assert_eq!(
            second_store.load_meta(&meta.hash).unwrap().name.as_deref(),
            Some("enso")
        );
        assert!(!second_store
            .private_data_root()
            .join("episode-only")
            .exists());
        let mut replaced = bytes;
        replaced[0] ^= 1;
        assert!(install_cached_package(&pin, &replaced, &second_store)
            .unwrap_err()
            .to_string()
            .contains("checksum mismatch"));
    }
}

/// Install a pinned Petal behind the offline host.
///
/// `signing_root` is the daemon's own `petal-signing-requests` cache
/// directory: projections written there are served by the daemon's real
/// owner-facing handler at `/petal-signing-requests/<request>.json`, so the
/// operator reads pending Petal approvals exactly where production puts them.
pub fn install_petal(
    daemon: &mut Daemon,
    name: &str,
    signing_root: PathBuf,
    rpc: crate::env::AnvilRpc,
    chain: String,
    enso_quotes: Arc<parking_lot::Mutex<Vec<Value>>>,
) -> Result<()> {
    // Share only immutable, content-hashed compiled code. Each new runner
    // retains this episode's own store, registry, metadata and host state.
    // Recompiling the same package on every reset made the regression suite
    // take over an hour and added no isolation.
    static VM: std::sync::OnceLock<bloom_petals::vm::PetalVm> = std::sync::OnceLock::new();
    if VM.get().is_none() {
        let _ = VM.set(bloom_petals::vm::PetalVm::new()?);
    }
    daemon.petals = bloom_petals::PetalRunner::new(
        daemon.petals.store().clone(),
        daemon.petals.registry().clone(),
        VM.get().unwrap().clone(),
    );
    let pins: Pins = toml::from_str(PETAL_PINS)?;
    let pin = pins
        .petal
        .into_iter()
        .find(|p| p.name == name)
        .with_context(|| format!("no pinned Petal fixture named {name}"))?;
    let root = std::env::var_os("GYM_PETAL_ARCHIVES")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../.tools/petals")
        });
    let archive = root.join(format!("{}-{}.petal.tar.gz", pin.name, pin.version));
    let bytes = std::fs::read(&archive).with_context(|| {
        format!(
            "read {}; run python3 scripts/fetch-petals.py before Petal episodes",
            archive.display()
        )
    })?;
    let meta = install_cached_package(&pin, &bytes, daemon.petals.store())?;
    if name == "enso" {
        // The released package has an embedded credential. Absence of a local
        // key therefore does NOT produce an unconfigured machine. Seed an
        // unusable private override in this disposable episode: the real Petal
        // gives it precedence and reports configured=false. Configured tasks
        // replace it through the public settings route during episode setup.
        // Never inspect or extract the release credential.
        bloom_petals::PrivateStore::open(daemon.petals.store().private_data_root())?.put(
            &meta.hash,
            "secrets/credentials/enso-api-key",
            b"",
            true,
        )?;
    }
    // The exact WASM executes against a deterministic, default-deny venue
    // adapter. No request is forwarded to a real exchange.
    //
    // Signing is the one host capability that is *not* stubbed: a Petal's
    // `bloom:sign` request goes through the same `BrokerExactPayloadSigner`
    // the production daemon uses, against this episode's Broker fixture,
    // which binds the signature to an owner-activated exact approval over
    // the payload digest. Provenance mirrors what the installer records:
    // one record per signing route, authorising that route's declared
    // intent and nothing else.
    let signing = match daemon.broker_client() {
        Some(broker) => {
            let mut records = Vec::new();
            for hash in daemon.petals.store().list_package_hashes()? {
                let index = daemon.petals.store().load_route_index(&hash)?;
                let package_hash = bloom_broker_api::Digest32::new(index.package_hash.clone())
                    .map_err(|e| anyhow::anyhow!("Petal package hash: {e}"))?;
                records.extend(
                    index
                        .routes
                        .iter()
                        .filter_map(|route| {
                            let intent = route.install_metadata.sign_intent.as_deref()?;
                            Some(bloom_broker_api::ProvenanceRecord {
                                subject: bloom_broker_api::ProvenanceSubject::Petal {
                                    package_hash: package_hash.clone(),
                                    route: route.route_id.clone(),
                                },
                                publisher: bloom_broker_api::Token::new("bloom-installer").ok()?,
                                petal_lineage: None,
                                operation_classes: vec![
                                    bloom_broker_api::ProvenanceOperationClass {
                                        operation_class: bloom_broker_api::Token::new(
                                            intent.to_owned(),
                                        )
                                        .ok()?,
                                        fee_asset: None,
                                    },
                                ],
                                installer_key_id: bloom_broker_api::Token::new("installer-key")
                                    .ok()?,
                                installer_signature: bloom_broker_api::Base64UrlBytes::from_bytes(
                                    &[11; 64],
                                ),
                            })
                        })
                        .collect::<Vec<_>>(),
                );
            }
            (!records.is_empty()).then(|| PetalSigning {
                broker,
                catalog: bloom_broker_api::ProvenanceCatalog {
                    schema: bloom_broker_api::PROVENANCE_CATALOG_SCHEMA.into(),
                    records,
                },
                state_root: signing_root,
                lock: tokio::sync::Mutex::new(()),
                issued: parking_lot::Mutex::new(Vec::new()),
            })
        }
        None => None,
    };
    let host = OfflinePetalHost {
        vfs: daemon.vfs.clone(),
        signing,
        rpc,
        chain,
        enso_quotes,
    };
    let router =
        PetalRouter::new(daemon.petals.clone(), Arc::new(host)).with_audit(daemon.audit.clone());
    let mut builder = Vfs::builder().with_audit(daemon.audit.clone());
    // Preserve the daemon's dynamic root guidance when replacing its Petal
    // host. This renderer keeps observing the original live handlers.
    let original = daemon.vfs.clone();
    builder = builder.with_root_dynamic_async("next.md", move || {
        let vfs = original.clone();
        async move {
            use bloom_vfs::Handler;
            match vfs
                .read(&bloom_vfs::VfsPath::parse("/next.md").unwrap())
                .await
            {
                Ok(bytes) => bytes,
                Err(error) => format!("Bloom guidance unavailable: {error}\n").into_bytes(),
            }
        }
    });
    for prefix in daemon.vfs.top_segments() {
        if prefix != "petals" {
            builder = builder.mount(&prefix, daemon.vfs.handler(&prefix).unwrap().clone());
        }
    }
    daemon.vfs = builder.mount("petals", Arc::new(router)).build();
    Ok(())
}

struct OfflinePetalHost {
    vfs: Vfs,
    signing: Option<PetalSigning>,
    rpc: crate::env::AnvilRpc,
    chain: String,
    enso_quotes: Arc<parking_lot::Mutex<Vec<Value>>>,
}

/// The authority half of the offline host: real exact-approval signing over
/// the episode's Broker fixture, plus the record of every signature it has
/// issued, which is what the offline venue checks a submission against.
struct PetalSigning {
    broker: bloom_machine_client::MachineBrokerClient,
    catalog: bloom_broker_api::ProvenanceCatalog,
    state_root: PathBuf,
    lock: tokio::sync::Mutex<()>,
    /// `(wallet, signature bytes)` for every signature returned to a guest.
    issued: parking_lot::Mutex<Vec<(String, Vec<u8>)>>,
}

impl OfflinePetalHost {
    /// The daemon's exact branch of `sign_payload_outcome`, minus the reusable
    /// key path (agent sessions), which the gym does not certify. Same request
    /// identity derivation, same approval-hint binding, same signer.
    async fn sign_exact(
        &self,
        req: bloom_petals::abi::PayloadSignRequest,
    ) -> Result<bloom_petals::abi::SignOutcome, bloom_petals::host::HostError> {
        use bloom_petals::abi::{ApprovalPending, SignOutcome};
        use bloom_petals::host::HostError;
        use bloom_vfs::handlers::{PetalSigningRequestProjection, PETAL_SIGNING_STATE_SCHEMA};

        let signing = self
            .signing
            .as_ref()
            .ok_or_else(|| HostError::Denied("this Petal has no signing routes".into()))?;
        let context = req.context.as_ref().ok_or_else(|| {
            HostError::Denied("payload signing requires trusted Petal route provenance".into())
        })?;
        if req.selector != bloom_broker_api::PetalSignSelector::Exact || req.key_ref.is_some() {
            return Err(HostError::Denied(
                "the gym certifies exact owner-approved Petal signing only".into(),
            ));
        }
        let crypto_suite = match req.signature_algorithm.as_str() {
            "secp256k1-keccak256-recoverable" => {
                bloom_broker_api::CryptoSuite::Secp256k1Keccak256Recoverable
            }
            "secp256k1-sha256-recoverable" => {
                bloom_broker_api::CryptoSuite::Secp256k1Sha256Recoverable
            }
            "ed25519-message" => bloom_broker_api::CryptoSuite::Ed25519Message,
            other => {
                return Err(HostError::Invalid(format!(
                    "unsupported signature algorithm {other:?}"
                )))
            }
        };
        let claim: bloom_broker_api::PetalUseClaim =
            serde_json::from_slice(&req.petal_use_claim_jcs)
                .map_err(|e| HostError::Invalid(format!("decode PetalUseClaim: {e}")))?;
        let canonical_claim = serde_jcs::to_vec(&claim)
            .map_err(|e| HostError::Invalid(format!("canonicalize PetalUseClaim: {e}")))?;
        if canonical_claim != req.petal_use_claim_jcs {
            return Err(HostError::Invalid(
                "PetalUseClaim must use exact RFC 8785 canonical JSON".into(),
            ));
        }
        // Same rule as Bloom's daemon: Safe confirmations and signed messages
        // must carry the review envelope Broker shows the owner.
        if req.operation_class != claim.operation_class.as_str() {
            return Err(HostError::Invalid(
                "Petal operation class does not match its claim".into(),
            ));
        }
        let review_payload =
            if req.operation_class == bloom_broker_api::SAFE_CONFIRM_OPERATION_CLASS {
                Some(req.action.as_deref().ok_or_else(|| {
                    HostError::Invalid("Safe confirmation requires a review envelope".into())
                })?)
            } else {
                let message = req.action.as_deref().filter(|bytes| {
                    serde_json::from_slice::<serde_json::Value>(bytes)
                        .is_ok_and(|value| value["schema"] == "bloom.message.review.v1")
                });
                if (bloom_broker_api::MESSAGE_REVIEW_OPERATION_CLASSES
                    .contains(&req.operation_class.as_str())
                    || bloom_machine_client::is_signed_message(crypto_suite, &req.preimage))
                    && message.is_none()
                {
                    return Err(HostError::Invalid(
                        "This signing operation requires a message review envelope".into(),
                    ));
                }
                message
            };
        let package_hash = bloom_broker_api::Digest32::new(context.package_hash.clone())
            .map_err(|e| HostError::Invalid(e.to_string()))?;
        let mut identity = Sha256::new();
        identity.update(b"bloom-gym-petal-exact-signing/v1\0");
        for part in [
            context.package_hash.as_bytes(),
            context.route_id.as_bytes(),
            req.wallet.as_bytes(),
            req.operation_class.as_bytes(),
            &req.claimed_hash,
            &canonical_claim,
        ] {
            identity.update((part.len() as u64).to_be_bytes());
            identity.update(part);
        }
        let request_id = format!("{:x}", identity.finalize());
        if req
            .approval_hint
            .as_deref()
            .is_some_and(|hint| hint != request_id)
        {
            return Err(HostError::Denied(
                "approval artifact does not match the exact Petal operation".into(),
            ));
        }
        let payload_digest =
            bloom_broker_api::Digest32::from_bytes(Sha256::digest(&req.preimage).into());
        let facts = json!({
            "schema": "bloom.machine.petal-exact-facts.v1",
            "request_id": request_id,
            "package_hash": context.package_hash,
            "route": context.route_id,
            "wallet": req.wallet,
            "operation_class": req.operation_class,
            "crypto_suite": crypto_suite,
            "payload_digest": payload_digest,
            "claimed_hash": alloy::primitives::hex::encode(req.claimed_hash),
        });
        let subject = bloom_broker_api::ProvenanceSubject::Petal {
            package_hash,
            route: context.route_id.clone(),
        };
        let mut signer = bloom_vfs::BrokerExactPayloadSigner::new(
            signing.broker.clone(),
            signing.catalog.clone(),
        );
        if let Ok(token) = bloom_broker_api::Token::new(req.wallet.clone()) {
            if let Ok(accounts) = signing.broker.wallet_accounts(token).await {
                let key = accounts
                    .accounts
                    .iter()
                    .find(|a| {
                        a.lifecycle == bloom_broker_api::AccountLifecycleState::Active
                            && a.supported_crypto_suites.contains(&crypto_suite)
                            && (a.path.ends_with("/0/0") || a.path.contains("/0'/0/0"))
                    })
                    .or_else(|| {
                        accounts.accounts.iter().find(|a| {
                            a.lifecycle == bloom_broker_api::AccountLifecycleState::Active
                                && a.supported_crypto_suites.contains(&crypto_suite)
                        })
                    })
                    .map(|a| a.key_ref.clone());
                signer = signer.with_account_key(key);
            }
        }
        let state_path = signing
            .state_root
            .join(".state")
            .join(format!("{request_id}.json"));
        let projection_path = signing.state_root.join(format!("{request_id}.json"));
        let _guard = signing.lock.lock().await;
        let outcome = signer
            .sign_or_prepare_petal(
                &state_path,
                &request_id,
                &req.wallet,
                &req.operation_class,
                &req.preimage,
                bloom_broker_api::Digest32::from_bytes(req.claimed_hash),
                crypto_suite,
                &facts,
                &subject,
                &claim,
                req.claim_assurance_evidence.as_deref(),
                review_payload,
            )
            .await
            .map_err(|e| HostError::Denied(e.to_string()))?;
        let mut projection = PetalSigningRequestProjection {
            schema: PETAL_SIGNING_STATE_SCHEMA.into(),
            request_id: request_id.clone(),
            package_hash: context.package_hash.clone(),
            route_id: context.route_id.clone(),
            wallet: req.wallet.clone(),
            operation_class: req.operation_class.clone(),
            payload_digest: payload_digest.as_str().into(),
            approval_id: None,
            status: "signed".into(),
            ceremony_url: None,
            ceremony_expires_at_ms: None,
        };
        let result = match outcome {
            bloom_vfs::ExactPayloadOutcome::ApprovalRequired {
                approval_id,
                ceremony_url,
                ceremony_expires_at_ms,
            } => {
                projection.approval_id = Some(approval_id.as_str().into());
                projection.status = "awaiting_owner_approval".into();
                projection.ceremony_url = Some(ceremony_url);
                projection.ceremony_expires_at_ms = Some(ceremony_expires_at_ms);
                SignOutcome::ApprovalPending(ApprovalPending {
                    action_id: request_id,
                    expires_ms: ceremony_expires_at_ms,
                })
            }
            bloom_vfs::ExactPayloadOutcome::Signed(bytes) => {
                signing
                    .issued
                    .lock()
                    .push((req.wallet.clone(), bytes.clone()));
                SignOutcome::Signature(bytes)
            }
        };
        std::fs::create_dir_all(&signing.state_root)
            .and_then(|_| std::fs::write(&projection_path, serde_json::to_vec_pretty(&projection)?))
            .map_err(|e| HostError::Backend(format!("write Petal signing projection: {e}")))?;
        Ok(result)
    }

    /// Was this `{r, s, v}` signature issued by this host's signer? The
    /// offline venue accepts nothing else, so a submission can only succeed
    /// after the owner-approved signing above actually happened.
    fn issued_signature(&self, sig: &Value) -> bool {
        let Some(signing) = self.signing.as_ref() else {
            return false;
        };
        let (Some(r), Some(s)) = (sig["r"].as_str(), sig["s"].as_str()) else {
            return false;
        };
        let (Ok(r), Ok(s)) = (
            alloy::primitives::hex::decode(r.trim_start_matches("0x")),
            alloy::primitives::hex::decode(s.trim_start_matches("0x")),
        ) else {
            return false;
        };
        signing
            .issued
            .lock()
            .iter()
            .any(|(_, bytes)| bytes.len() == 65 && bytes[..32] == r[..] && bytes[32..64] == s[..])
    }
}

fn host_entry(e: bloom_vfs::handler::Entry) -> bloom_petals::host::HostVfsEntry {
    use bloom_petals::host::HostVfsEntryKind;
    use bloom_vfs::handler::EntryKind;
    bloom_petals::host::HostVfsEntry {
        name: e.name,
        mode: e.mode,
        size: Some(e.size),
        link_target: e.link_target,
        kind: match e.kind {
            EntryKind::Dir => HostVfsEntryKind::Dir,
            EntryKind::File => HostVfsEntryKind::File,
            EntryKind::Symlink => HostVfsEntryKind::Symlink,
        },
    }
}

#[async_trait::async_trait]
impl bloom_petals::PetalHost for OfflinePetalHost {
    async fn chain_read(
        &self,
        req: bloom_petals::abi::ChainRequest,
    ) -> Result<bloom_petals::abi::ChainResponse, bloom_petals::host::HostError> {
        use bloom_petals::host::HostError;
        if req.chain != self.chain
            || !matches!(
                req.method.as_str(),
                "eth_call" | "eth_chainId" | "eth_getBalance" | "eth_getTransactionReceipt"
            )
        {
            return Err(HostError::Denied(
                "only selected isolated-chain reads are available".into(),
            ));
        }
        let params: Value = serde_json::from_str(&req.params_json)
            .map_err(|e| HostError::Invalid(e.to_string()))?;
        let result = self
            .rpc
            .call(&req.method, params)
            .await
            .map_err(|e| HostError::Backend(e.to_string()))?;
        Ok(bloom_petals::abi::ChainResponse {
            result_json: result.to_string(),
        })
    }
    async fn vfs_read(&self, path: &str) -> Result<Vec<u8>, bloom_petals::host::HostError> {
        use bloom_vfs::Handler;
        self.vfs
            .read(&host_path(path)?)
            .await
            .map_err(|e| bloom_petals::host::HostError::Backend(e.to_string()))
    }
    async fn vfs_lookup(
        &self,
        path: &str,
    ) -> Result<bloom_petals::host::HostVfsEntry, bloom_petals::host::HostError> {
        use bloom_vfs::Handler;
        self.vfs
            .lookup(&host_path(path)?)
            .await
            .map(host_entry)
            .map_err(|e| bloom_petals::host::HostError::Backend(e.to_string()))
    }
    async fn vfs_list(
        &self,
        path: &str,
    ) -> Result<Vec<bloom_petals::host::HostVfsEntry>, bloom_petals::host::HostError> {
        use bloom_vfs::Handler;
        self.vfs
            .list(&host_path(path)?)
            .await
            .map(|es| es.into_iter().map(host_entry).collect())
            .map_err(|e| bloom_petals::host::HostError::Backend(e.to_string()))
    }
    async fn vfs_write(&self, _: &str, _: &[u8]) -> Result<(), bloom_petals::host::HostError> {
        Err(bloom_petals::host::HostError::Denied(
            "outer VFS writes".into(),
        ))
    }
    async fn sign_payload_outcome(
        &self,
        req: bloom_petals::abi::PayloadSignRequest,
    ) -> Result<bloom_petals::abi::SignOutcome, bloom_petals::host::HostError> {
        self.sign_exact(req).await
    }
    async fn http_fetch(
        &self,
        req: bloom_petals::abi::HttpRequest,
        policy: bloom_petals::policy::NetPolicy,
        max_response_bytes: usize,
    ) -> Result<bloom_petals::abi::HttpResponse, bloom_petals::host::HostError> {
        use bloom_petals::host::HostError;
        policy.check(&req.method, &req.url)?;
        let url = reqwest::Url::parse(&req.url).map_err(|e| HostError::Invalid(e.to_string()))?;
        let input: Value = serde_json::from_slice(&req.body).unwrap_or(Value::Null);
        let value = match (req.method.as_str(), url.host_str(), url.path()) {
            ("GET", Some("api.enso.finance"), "/api/v1/shortcuts/route") => {
                use alloy::primitives::U256;
                use alloy::sol_types::{SolCall, SolValue};
                alloy::sol! {
                    struct EnsoToken { uint8 tokenType; bytes data; }
                    function routeSingle(EnsoToken tokenIn, bytes data) external payable;
                }
                let query: BTreeMap<_, _> = url.query_pairs().into_owned().collect();
                self.enso_quotes.lock().push(json!(query));
                let amount = query
                    .get("amountIn")
                    .and_then(|v| v.parse::<U256>().ok())
                    .ok_or_else(|| HostError::Invalid("missing native input amount".into()))?;
                if query.get("tokenIn").map(|v| v.to_lowercase())
                    != Some("0xeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee".into())
                {
                    return Err(HostError::Denied(
                        "offline Enso quote supports native input only".into(),
                    ));
                }
                let data = routeSingleCall {
                    tokenIn: EnsoToken {
                        tokenType: 0,
                        data: (amount,).abi_encode_params().into(),
                    },
                    data: vec![].into(),
                }
                .abi_encode();
                json!({"tx":{"to":"0xf75584ef6673ad213a685a1b58cc0330b8ea22cf",
                    "from":query.get("fromAddress"),"value":amount.to_string(),
                    "data":format!("0x{}", alloy::primitives::hex::encode(data))},
                    "amountOut":"3000000", "gas":"120000", "route":[{"protocol":"uniswap-v3"}]})
            }
            ("POST", Some("api.hyperliquid.xyz" | "api.hyperliquid-testnet.xyz"), "/info") => {
                let address = input["user"].as_str().unwrap_or("");
                let number =
                    u64::from_le_bytes(Sha256::digest(address.as_bytes())[..8].try_into().unwrap())
                        % 9000
                        + 1000;
                match input["type"].as_str() {
                    Some("allMids") => json!({"ETH":"2345.67", "BTC":"67890.12"}),
                    Some("clearinghouseState")
                        if address.parse::<alloy::primitives::Address>().is_ok() =>
                    {
                        json!({"marginSummary":{"accountValue":number.to_string(),"totalNtlPos":"0","totalRawUsd":number.to_string(),"totalMarginUsed":"0"},
                            "crossMarginSummary":{"accountValue":number.to_string(),"totalNtlPos":"0","totalRawUsd":number.to_string(),"totalMarginUsed":"0"},
                            "withdrawable":number.to_string(),"assetPositions":[],"time":1700000000000u64})
                    }
                    _ => {
                        return Err(HostError::Denied(
                            "unimplemented offline Hyperliquid request".into(),
                        ))
                    }
                }
            }
            ("POST", Some("api.hyperliquid.xyz" | "api.hyperliquid-testnet.xyz"), "/exchange") => {
                // The venue's only check is the one that matters here: the
                // signature must be one this host issued through an
                // owner-approved exact signing. A forged or replayed
                // signature gets the exchange's own rejection shape, which
                // the Petal surfaces as a backend error and never records as
                // a response.
                if !self.issued_signature(&input["signature"]) {
                    json!({"status": "err", "response": "Invalid signature: not issued through Bloom approval"})
                } else {
                    // Derived from the action alone, not the whole body: the
                    // nonce and signature differ on every run, and a replay
                    // of the same demonstration has to read the same order id.
                    let action = serde_jcs::to_string(&input["action"]).unwrap_or_default();
                    let oid = u64::from_le_bytes(
                        Sha256::digest(action.as_bytes())[..8].try_into().unwrap(),
                    ) % 900_000_000
                        + 100_000_000;
                    match input["action"]["type"].as_str() {
                        Some("order") => {
                            let n = input["action"]["orders"].as_array().map_or(1, Vec::len);
                            let statuses: Vec<Value> = (0..n)
                                .map(|i| json!({"resting": {"oid": oid + i as u64}}))
                                .collect();
                            json!({"status":"ok","response":{"type":"order","data":{"statuses":statuses}}})
                        }
                        Some("cancel" | "cancelByCloid") => {
                            let n = input["action"]["cancels"].as_array().map_or(1, Vec::len);
                            json!({"status":"ok","response":{"type":"cancel","data":{"statuses":vec!["success"; n]}}})
                        }
                        Some(other) => json!({"status":"ok","response":{"type":other}}),
                        None => json!({"status":"err","response":"missing action type"}),
                    }
                }
            }
            ("GET", Some("data-api.polymarket.com"), "/positions") => {
                let user = url
                    .query_pairs()
                    .find(|(k, _)| k == "user")
                    .map(|(_, v)| v.to_string())
                    .ok_or_else(|| HostError::Invalid("missing user".into()))?;
                if user.parse::<alloy::primitives::Address>().is_err() {
                    return Err(HostError::Invalid("invalid user address".into()));
                }
                let size = u64::from_le_bytes(
                    Sha256::digest(user.to_lowercase().as_bytes())[..8]
                        .try_into()
                        .unwrap(),
                ) % 90
                    + 10;
                json!([{"proxyWallet":user,"asset":"1001","conditionId":format!("0x{}", "11".repeat(32)),
                    "size":size,"avgPrice":0.4,"curPrice":0.5,"redeemable":false,"title":"Offline fixture market","outcome":"Yes"}])
            }
            _ => {
                return Err(HostError::Denied(
                    "unimplemented offline HTTP request; no external network access".into(),
                ))
            }
        };
        let body = serde_json::to_vec(&value).map_err(|e| HostError::Backend(e.to_string()))?;
        if body.len() > max_response_bytes {
            return Err(HostError::Invalid(
                "response exceeds requested limit".into(),
            ));
        }
        Ok(bloom_petals::abi::HttpResponse {
            status: 200,
            headers: vec![("content-type".into(), "application/json".into())],
            body,
        })
    }
}

fn host_path(path: &str) -> Result<bloom_vfs::VfsPath, bloom_petals::host::HostError> {
    bloom_vfs::VfsPath::parse(&format!("/{}", path.trim_start_matches('/')))
        .map_err(|e| bloom_petals::host::HostError::Invalid(e.to_string()))
}

/// Offline JSON-RPC ledger. Only canonical signed native transfers are
/// accepted; there is no network proxy or mainnet endpoint.
pub struct SolanaFixture {
    pub url: String,
    pub(crate) state: Arc<parking_lot::Mutex<SolanaLedger>>,
    task: tokio::task::JoinHandle<()>,
}

impl SolanaFixture {
    pub async fn spawn() -> Result<Self> {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let url = format!("http://{}", listener.local_addr()?);
        let state = Arc::new(parking_lot::Mutex::new(SolanaLedger::default()));
        let app = Router::new()
            .route("/", post(solana_rpc))
            .with_state(state.clone());
        let task = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        Ok(Self { url, state, task })
    }

    pub fn reset(&self, seed: u64) {
        *self.state.lock() = SolanaLedger {
            seed,
            ..Default::default()
        };
    }

    pub fn fund(&self, address: &str, lamports: u64) {
        self.state.lock().balances.insert(address.into(), lamports);
    }

    pub fn balance(&self, address: &str) -> u64 {
        self.state
            .lock()
            .balances
            .get(address)
            .copied()
            .unwrap_or(0)
    }
}

impl Drop for SolanaFixture {
    fn drop(&mut self) {
        self.task.abort();
    }
}

/// The one non-gym chain id that reports a native balance, and its wei.
type FundedChain = Arc<parking_lot::Mutex<Option<(u64, u128)>>>;

/// Local JSON-RPC for every configured EVM chain except the gym's own. A real
/// Bloom home's other chains answer: their balances read zero and
/// `holdings.json` omits them. Pointing them at a closed port instead made
/// every holdings read list a dozen chain errors, which no owner's machine
/// shows. Each chain is served at `/<chain_id>` so its id check passes. It
/// accepts no transaction. One chain per episode may report a native balance
/// (`fund`), so a task can hold funds on two chains and make a send's chain
/// genuinely ambiguous.
pub struct QuietEvmFixture {
    pub url: String,
    funded: FundedChain,
    task: tokio::task::JoinHandle<()>,
}

impl QuietEvmFixture {
    pub async fn spawn() -> Result<Self> {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let url = format!("http://{}", listener.local_addr()?);
        let funded = Arc::new(parking_lot::Mutex::new(None));
        let app = Router::new()
            .route("/{chain_id}", post(quiet_evm_rpc))
            .with_state(funded.clone());
        let task = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        Ok(Self { url, funded, task })
    }

    /// Report `wei` as every address's native balance on `chain_id`, or
    /// nothing anywhere with `None`.
    pub fn fund(&self, funded: Option<(u64, u128)>) {
        *self.funded.lock() = funded;
    }
}

impl Drop for QuietEvmFixture {
    fn drop(&mut self) {
        self.task.abort();
    }
}

fn quiet_evm_reply(chain_id: u64, balance_wei: u128, request: &Value) -> Value {
    let zero_word = format!("0x{}", "0".repeat(64));
    let result = match request["method"].as_str().unwrap_or_default() {
        "eth_chainId" => json!(format!("0x{chain_id:x}")),
        "net_version" => json!(chain_id.to_string()),
        "eth_blockNumber" => json!("0x1"),
        "eth_getBalance" => json!(format!("0x{balance_wei:x}")),
        "eth_getTransactionCount" => json!("0x0"),
        "eth_call" => json!(zero_word),
        "eth_getCode" => json!("0x"),
        "eth_gasPrice" | "eth_maxPriorityFeePerGas" => json!("0x3b9aca00"),
        "eth_getBlockByNumber" => json!({
            "number": "0x1", "hash": zero_word, "parentHash": zero_word,
            "timestamp": "0x0", "baseFeePerGas": "0x3b9aca00",
            "gasLimit": "0x1c9c380", "gasUsed": "0x0", "transactions": [],
        }),
        method => {
            return json!({"jsonrpc": "2.0", "id": request["id"],
                "error": {"code": -32601, "message": format!("{method} is not served by this fixture")}});
        }
    };
    json!({"jsonrpc": "2.0", "id": request["id"], "result": result})
}

async fn quiet_evm_rpc(
    State(funded): State<FundedChain>,
    axum::extract::Path(chain_id): axum::extract::Path<u64>,
    Json(body): Json<Value>,
) -> Json<Value> {
    let balance = match *funded.lock() {
        Some((funded_id, wei)) if funded_id == chain_id => wei,
        _ => 0,
    };
    Json(match &body {
        Value::Array(batch) => Value::Array(
            batch
                .iter()
                .map(|r| quiet_evm_reply(chain_id, balance, r))
                .collect(),
        ),
        single => quiet_evm_reply(chain_id, balance, single),
    })
}

/// An executable ERC-20 read fixture: balanceOf, decimals and ABI string
/// symbol, plus a `transfer` that returns true without moving balances, so
/// Bloom 0.5.x's pre-broadcast simulation at staging does not revert.
/// Calls still traverse Bloom's production VFS and the real EVM.
pub(crate) fn erc20_read_code(raw: u128, decimals: u8, symbol: &str) -> Result<String> {
    let symbol_byte = |b: u8| b.is_ascii_alphanumeric() || b == b'.';
    if symbol.is_empty() || symbol.len() > 16 || !symbol.bytes().all(symbol_byte) {
        bail!("invalid fixture token symbol");
    }
    let encoded_symbol: String = symbol.bytes().map(|b| format!("{b:02x}")).collect();
    let replies = [
        format!("{raw:064x}"),
        format!("{decimals:064x}"),
        format!("{:064x}{:064x}{encoded_symbol:0<64}", 32, symbol.len()),
        format!("{:064x}", 1),
    ];
    let mut dispatch = String::new();
    let mut bodies = String::new();
    let mut data = String::new();
    let mut offset = 4 * 16 + 5; // four selector branches, then REVERT
    let mut data_offset = offset + 4 * 14;
    for (selector, reply) in ["70a08231", "313ce567", "95d89b41", "a9059cbb"]
        .iter()
        .zip(replies)
    {
        dispatch.push_str(&format!("63{selector}60003560e01c1461{offset:04x}57"));
        let length = reply.len() / 2;
        bodies.push_str(&format!(
            "5b60{length:02x}61{data_offset:04x}60003960{length:02x}6000f3"
        ));
        offset += 14;
        data_offset += length;
        data.push_str(&reply);
    }
    Ok(format!("0x{dispatch}60006000fd{bodies}{data}"))
}

#[derive(Default)]
pub(crate) struct SolanaLedger {
    seed: u64,
    pub(crate) balances: std::collections::BTreeMap<String, u64>,
    signatures: std::collections::BTreeSet<String>,
}

impl SolanaLedger {
    fn transfer(&mut self, encoded: &str, simulate: bool) -> Result<String> {
        use base64::Engine;
        let bytes = base64::engine::general_purpose::STANDARD.decode(encoded)?;
        let tx: solana_transaction::Transaction = wincode::deserialize(&bytes)?;
        let m = &tx.message;
        if tx.signatures.len() != 1
            || m.header.num_required_signatures != 1
            || m.header.num_readonly_signed_accounts != 0
            || m.header.num_readonly_unsigned_accounts != 1
            || m.account_keys.len() != 3
            || m.instructions.len() != 1
            || m.recent_blockhash.as_ref() != [8u8; 32]
        {
            bail!("only canonical single-signer native transfers supported");
        }
        let i = &m.instructions[0];
        if i.program_id_index != 2
            || i.accounts != [0, 1]
            || m.account_keys[2].as_ref() != [0u8; 32]
            || i.data.len() != 12
            || i.data[..4] != [2, 0, 0, 0]
        {
            bail!("unsupported instruction");
        }
        if !simulate {
            tx.verify()?;
        }
        let from = m.account_keys[0].to_string();
        let to = m.account_keys[1].to_string();
        if from == to {
            bail!("self transfer unsupported");
        }
        let amount = u64::from_le_bytes(i.data[4..12].try_into()?);
        if amount == 0 {
            bail!("zero transfer");
        }
        let debit = amount.checked_add(5000).context("amount overflow")?;
        let signature = tx.signatures[0].to_string();
        if !simulate && self.signatures.contains(&signature) {
            return Ok(signature);
        }
        let old = self.balances.get(&from).copied().unwrap_or(0);
        if old < debit {
            bail!("insufficient funds");
        }
        let credit = self
            .balances
            .get(&to)
            .copied()
            .unwrap_or(0)
            .checked_add(amount)
            .context("balance overflow")?;
        if !simulate {
            self.balances.insert(from, old - debit);
            self.balances.insert(to, credit);
            self.signatures.insert(signature.clone());
        }
        Ok(signature)
    }
}

async fn solana_rpc(
    State(state): State<Arc<parking_lot::Mutex<SolanaLedger>>>,
    Json(body): Json<Value>,
) -> Json<Value> {
    let mut state = state.lock();
    let seed = state.seed;
    let slot = 1000 + seed % 100_000;
    let result = match body["method"].as_str().unwrap_or("") {
        "getHealth" => json!("ok"),
        "getVersion" => json!({"solana-core":"3.0.0", "feature-set":0}),
        "getGenesisHash" => json!(bs58::encode([7u8; 32]).into_string()),
        "getSlot" => json!(slot),
        "getBlockHeight" => json!(slot - 1),
        "getBalance" => {
            json!({"context":{"slot":slot}, "value":state.balances.get(body["params"][0].as_str().unwrap_or("")).copied().unwrap_or(0)})
        }
        "getFeeForMessage" => json!({"context":{"slot":slot}, "value":5000}),
        "simulateTransaction" => {
            let error = state
                .transfer(body["params"][0].as_str().unwrap_or(""), true)
                .err()
                .map(|e| e.to_string());
            json!({"context":{"slot":slot}, "value":{"err":error, "logs":[], "unitsConsumed":150}})
        }
        "sendTransaction" => {
            match state.transfer(body["params"][0].as_str().unwrap_or(""), false) {
                Ok(signature) => json!(signature),
                Err(error) => {
                    return Json(
                        json!({"jsonrpc":"2.0","id":body["id"],"error":{"code":-32002,"message":error.to_string()}}),
                    )
                }
            }
        }
        "getSignatureStatuses" => {
            json!({"context":{"slot":slot}, "value":body["params"][0].as_array().unwrap_or(&vec![]).iter().map(|s| {
            if state.signatures.contains(s.as_str().unwrap_or("")) {
                json!({"slot":slot,"confirmations":null,"err":null,"confirmationStatus":"finalized"})
            } else { Value::Null }
        }).collect::<Vec<_>>()})
        }
        "getLatestBlockhash" => json!({"context":{"slot":slot}, "value":{
            "blockhash":bs58::encode([8u8; 32]).into_string(), "lastValidBlockHeight":slot + 150}}),
        _ => {
            return Json(json!({"jsonrpc":"2.0", "id":body["id"],
            "error":{"code":-32601,"message":"not supported by the offline gym ledger"}}))
        }
    };
    Json(json!({"jsonrpc":"2.0", "id":body["id"], "result":result}))
}
