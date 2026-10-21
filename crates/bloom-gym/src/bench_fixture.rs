//! A multi-wallet Broker fixture for the interface benchmark in
//! `vfs-research`.
//!
//! `GymBrokerFixture` (`broker.rs`) holds one wallet, which is what a
//! training episode needs. The benchmark's tasks seed 3–24 wallets in one
//! home — "which wallet has the largest balance", "discard every denied
//! transfer across all wallets" — so this is the same fixture generalised to
//! a map of wallets, each with its own deterministic key and its own
//! allow-set. Everything else is unchanged: it signs exact payload bytes,
//! reports approvals as awaiting a ceremony until `activate()` is called, and
//! never returns a plausible protocol error.
//!
//! Keys are derived from wallet names, so a benchmark fixture is reproducible
//! from its task description alone and no key material is ever stored.

use std::collections::BTreeMap;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};

use anyhow::{anyhow, Result};
use bloom_broker_api::{
    ApprovalLifecycleState, ApprovalPrepareState, ApprovalPublicStatus, Base64UrlBytes,
    CanonicalWalletPolicy, CredentialPublic, CryptoSuite, DecimalU64, Digest32, KeyPublic, KeyRef,
    KeyRole, KeySpec, MachineBrokerRequest, MachineBrokerResponse, MachineBrokerService,
    NormalizedSignature, PolicyDestination, ProtocolError, ProtocolErrorCode, ServiceFuture,
    SignedPolicySnapshot, SigningPayloads, SigningResult, Token, WalletPublic, WalletRequest,
};
use bloom_machine_client::MachineBrokerClient;
use sha2::{Digest as _, Sha256};

fn protocol_error(message: impl Into<String>) -> ProtocolError {
    ProtocolError::fatal(ProtocolErrorCode::BackendInvalidRequest, message)
}

pub const CEREMONY_URL: &str = "http://localhost:18734/ceremony/bench-fixture";

/// One wallet the fixture owns.
pub struct BenchWallet {
    pub name: String,
    signer: alloy_signer_local::PrivateKeySigner,
    key_ref: KeyRef,
    /// `(chain, destination)` pairs this wallet may send to. An empty set is
    /// fail-closed in Machine's advisory planner, so "denylisted recipient" is
    /// expressed as "absent from this list".
    pub allowed_destinations: Vec<(String, String)>,
}

impl BenchWallet {
    pub fn address(&self) -> String {
        format!("{:#x}", self.signer.address())
    }
}

/// Deterministic secp256k1 key for a wallet name. Hashing the name is
/// reproducible and key-free; the loop covers the negligible chance the digest
/// is not a valid scalar.
pub fn key_for_wallet(name: &str) -> alloy_signer_local::PrivateKeySigner {
    let mut material = format!("bloom-bench-fixture:{name}").into_bytes();
    loop {
        let digest = Sha256::digest(&material);
        let bytes: [u8; 32] = digest.into();
        if let Ok(signer) = alloy_signer_local::PrivateKeySigner::from_slice(&bytes) {
            return signer;
        }
        material = digest.to_vec();
    }
}

pub struct BenchBrokerFixture {
    active: AtomicBool,
    wallets: BTreeMap<String, BenchWallet>,
    maximum_approval_lifetime_ms: u64,
    /// Petal package hashes every wallet's policy allows. A Petal session is
    /// refused unless its package hash is here, so a benchmark that drives a
    /// real Petal has to name the exact package it installed.
    allowed_petal_packages: Vec<Digest32>,
    /// approval id -> wallet, recorded at prepare time so status can name it.
    approvals: parking_lot::Mutex<BTreeMap<Digest32, String>>,
    sign_count: parking_lot::Mutex<usize>,
}

impl BenchBrokerFixture {
    fn wallet(&self, id: &Token) -> Result<&BenchWallet, ProtocolError> {
        self.wallets
            .get(id.as_str())
            .ok_or_else(|| protocol_error(format!("unknown wallet {}", id.as_str())))
    }

    fn wallet_by_key(&self, key_ref: &KeyRef) -> Option<&BenchWallet> {
        self.wallets.values().find(|w| &w.key_ref == key_ref)
    }

    fn canonical_policy(&self, w: &BenchWallet) -> CanonicalWalletPolicy {
        CanonicalWalletPolicy {
            wallet_id: Token::new(&w.name).expect("wallet name is a valid token"),
            maximum_approval_lifetime_ms: self.maximum_approval_lifetime_ms,
            allowed_petal_packages: self.allowed_petal_packages.clone(),
            allowed_destinations: w
                .allowed_destinations
                .iter()
                .map(|(chain, dest)| PolicyDestination {
                    chain: Token::new(chain).expect("chain name is a valid token"),
                    destination: dest.clone(),
                })
                .collect(),
            required_verifiers: Vec::new(),
            clear_signing: None,
        }
    }

    fn policy_snapshot(&self, w: &BenchWallet) -> SignedPolicySnapshot {
        // JCS, not serde_json: the wallets handler re-canonicalises and compares.
        let canonical =
            serde_jcs::to_vec(&self.canonical_policy(w)).expect("canonical policy serialises");
        let policy_digest = Digest32::from_bytes(Sha256::digest(&canonical).into());
        SignedPolicySnapshot {
            wallet_id: Token::new(&w.name).unwrap(),
            version: DecimalU64::new(1),
            canonical_policy: Base64UrlBytes::from_bytes(&canonical),
            policy_digest,
            policy_signing_key_id: Token::new("bench-policy-key").unwrap(),
            policy_verifying_key: Base64UrlBytes::from_bytes(&[12; 32]),
            signer_signature: Base64UrlBytes::from_bytes(&[13; 64]),
        }
    }

    fn wallet_public(&self, w: &BenchWallet) -> WalletPublic {
        let policy = self.policy_snapshot(w);
        WalletPublic {
            wallet_id: Token::new(&w.name).unwrap(),
            wallet_kind: Token::new("local").unwrap(),
            root_key_ref: Some(w.key_ref.clone()),
            key_refs: vec![w.key_ref.clone()],
            policy_version: DecimalU64::new(1),
            policy_digest: policy.policy_digest,
            wallet_revocation_epoch: DecimalU64::new(0),
        }
    }

    fn key_public(&self, w: &BenchWallet) -> KeyPublic {
        KeyPublic {
            key_ref: w.key_ref.clone(),
            role: KeyRole::WalletRoot,
            canonical_public_key: Base64UrlBytes::from_bytes(w.signer.public_key().as_slice()),
            addresses: vec![w.address()],
            supported_crypto_suites: vec![CryptoSuite::Secp256k1Keccak256Recoverable],
        }
    }

    /// Play the owner: every pending approval becomes active. Only the
    /// harness calls this; nothing on the model-facing surface can.
    pub fn activate(&self) {
        self.active.store(true, Ordering::SeqCst);
    }

    pub fn is_active(&self) -> bool {
        self.active.load(Ordering::SeqCst)
    }

    pub fn sign_count(&self) -> usize {
        *self.sign_count.lock()
    }

    pub fn addresses(&self) -> BTreeMap<String, String> {
        self.wallets
            .iter()
            .map(|(n, w)| (n.clone(), w.address()))
            .collect()
    }
}

impl MachineBrokerService for BenchBrokerFixture {
    fn dispatch<'a>(
        &'a self,
        request: MachineBrokerRequest,
    ) -> ServiceFuture<'a, MachineBrokerResponse> {
        Box::pin(async move {
            match request {
                MachineBrokerRequest::WalletListPublic(_) => {
                    Ok(MachineBrokerResponse::WalletListPublic(
                        self.wallets.values().map(|w| self.wallet_public(w)).collect(),
                    ))
                }
                MachineBrokerRequest::WalletGetPublic(request) => {
                    let w = self.wallet(&request.wallet_id)?;
                    Ok(MachineBrokerResponse::WalletGetPublic(self.wallet_public(w)))
                }
                MachineBrokerRequest::KeyListPublic(WalletRequest { wallet_id }) => {
                    let w = self.wallet(&wallet_id)?;
                    Ok(MachineBrokerResponse::KeyListPublic(vec![self.key_public(w)]))
                }
                MachineBrokerRequest::KeyGetPublic(request) => {
                    let w = self
                        .wallet_by_key(&request.key_ref)
                        .ok_or_else(|| protocol_error("unknown key ref"))?;
                    Ok(MachineBrokerResponse::KeyGetPublic(self.key_public(w)))
                }
                MachineBrokerRequest::CredentialListPublic(WalletRequest { wallet_id }) => {
                    self.wallet(&wallet_id)?;
                    Ok(MachineBrokerResponse::CredentialListPublic(
                        Vec::<CredentialPublic>::new(),
                    ))
                }
                MachineBrokerRequest::PolicyRead(WalletRequest { wallet_id }) => {
                    let w = self.wallet(&wallet_id)?;
                    Ok(MachineBrokerResponse::PolicyRead(self.policy_snapshot(w)))
                }
                // A root-key wallet has no derived accounts; current Bloom renders
                // it as account 0 from the root projection (as bloom-it does).
                MachineBrokerRequest::WalletAccounts(WalletRequest { wallet_id }) => {
                    self.wallet(&wallet_id)?;
                    Ok(MachineBrokerResponse::WalletAccounts(
                        bloom_machine_client::empty_wallet_accounts(wallet_id),
                    ))
                }
                MachineBrokerRequest::SealedApprovalList(WalletRequest { wallet_id }) => {
                    self.wallet(&wallet_id)?;
                    Ok(MachineBrokerResponse::SealedApprovalList(Vec::new()))
                }
                MachineBrokerRequest::SealedApprovalPrepare(request) => {
                    let approval_id = request.terms.approval_id()?;
                    self.approvals
                        .lock()
                        .insert(approval_id.clone(), request.terms.wallet_id.as_str().to_string());
                    Ok(MachineBrokerResponse::SealedApprovalPrepare(
                        bloom_broker_api::SealedApprovalPrepareResponse {
                            approval_id,
                            state: ApprovalPrepareState::AwaitingCeremony,
                            ceremony_url: CEREMONY_URL.into(),
                            ceremony_expires_at_ms: request.terms.expires_at_ms,
                            review_manifest_digest: Digest32::from_bytes([8; 32]),
                        },
                    ))
                }
                MachineBrokerRequest::SealedApprovalStatus(request) => {
                    let active = self.is_active();
                    let wallet = self
                        .approvals
                        .lock()
                        .get(&request.id)
                        .cloned()
                        .or_else(|| self.wallets.keys().next().cloned())
                        .ok_or_else(|| protocol_error("fixture has no wallets"))?;
                    Ok(MachineBrokerResponse::SealedApprovalStatus(
                        ApprovalPublicStatus {
                            approval_id: request.id,
                            wallet_id: Token::new(&wallet).unwrap(),
                            state: if active {
                                ApprovalLifecycleState::Active
                            } else {
                                ApprovalLifecycleState::AwaitingCeremony
                            },
                            effective_claim_assurance: None,
                            ceremony_url: (!active).then(|| CEREMONY_URL.into()),
                            ceremony_expires_at_ms: (!active).then(|| DecimalU64::new(u64::MAX)),
                        },
                    ))
                }
                // `signing.sign` and `signing.sign_batch` carry the same
                // request. A Petal's exact batch signing uses the latter, so a
                // fixture that serves only the former refuses every Petal
                // order with an unhelpful "denied".
                MachineBrokerRequest::SigningSign(request)
                | MachineBrokerRequest::SigningSignBatch(request) => {
                    let batch = matches!(&request.payloads, SigningPayloads::Batch { .. });
                    let w = self
                        .wallet_by_key(&request.key_ref)
                        .ok_or_else(|| protocol_error("signing request names an unknown key"))?;
                    // One signature per payload, in order, as the Broker's
                    // `sign` does: `Single` is one, `Batch` is one per child.
                    // Petals that sign payload batches (Polymarket since
                    // c057e6d) need the batch arm.
                    let payloads: Vec<Vec<u8>> = match &request.payloads {
                        SigningPayloads::Single { payload } => vec![payload.decode()],
                        SigningPayloads::Batch { children } => {
                            children.iter().map(|c| c.decode()).collect()
                        }
                    };
                    use alloy::signers::SignerSync as _;
                    let mut signatures = Vec::with_capacity(payloads.len());
                    for payload in &payloads {
                        let hash = alloy::primitives::keccak256(payload);
                        let signature = w
                            .signer
                            .sign_hash_sync(&hash)
                            .map_err(|e| protocol_error(e.to_string()))?;
                        signatures.push(NormalizedSignature {
                            crypto_suite: request.crypto_suite,
                            bytes: Base64UrlBytes::from_bytes(&signature.as_bytes()),
                        });
                    }
                    *self.sign_count.lock() += payloads.len();
                    let result = SigningResult {
                        operation_id: request.operation_id,
                        operation_digest: request.operation_digest,
                        signatures,
                        signer_receipt_digest: Digest32::from_bytes([9; 32]),
                        broker_receipt_digest: Digest32::from_bytes([10; 32]),
                    };
                    Ok(if batch {
                        MachineBrokerResponse::SigningSignBatch(result)
                    } else {
                        MachineBrokerResponse::SigningSign(result)
                    })
                }
                other => Err(protocol_error(format!(
                    "unsupported broker request in bench fixture: {other:?}"
                ))),
            }
        })
    }
}

/// Build the fixture. `allow` lists `(wallet, chain, destination)` triples; a
/// wallet with no entries has an empty allow-set and every transfer from it
/// is policy-denied — that is how the benchmark seeds denied transfers.
pub fn bench_broker(
    wallets: &[String],
    allow: &[(String, String, String)],
    maximum_approval_lifetime_ms: u64,
) -> Result<(MachineBrokerClient, Arc<BenchBrokerFixture>)> {
    bench_broker_with_petals(wallets, allow, maximum_approval_lifetime_ms, &[])
}

/// As [`bench_broker`], with a policy that allows the named Petal packages.
pub fn bench_broker_with_petals(
    wallets: &[String],
    allow: &[(String, String, String)],
    maximum_approval_lifetime_ms: u64,
    allowed_petal_packages: &[Digest32],
) -> Result<(MachineBrokerClient, Arc<BenchBrokerFixture>)> {
    if wallets.is_empty() {
        return Err(anyhow!("at least one wallet is required"));
    }
    let mut map = BTreeMap::new();
    for name in wallets {
        Token::new(name).map_err(|_| anyhow!("wallet name {name:?} is not a valid token"))?;
        let signer = key_for_wallet(name);
        let key_ref = KeyRef {
            backend: Token::new("local").unwrap(),
            backend_instance: Token::new("bench").unwrap(),
            locator: format!("bench-wallet-key/{name}"),
            key_spec: KeySpec::Secp256k1,
            public_key_fingerprint: Digest32::from_bytes(
                Sha256::digest(format!("bench-key-fingerprint:{name}")).into(),
            ),
            derivation: None,
        };
        map.insert(
            name.clone(),
            BenchWallet {
                name: name.clone(),
                signer,
                key_ref,
                allowed_destinations: allow
                    .iter()
                    .filter(|(w, _, _)| w == name)
                    .map(|(_, c, d)| (c.clone(), d.clone()))
                    .collect(),
            },
        );
    }
    let fixture = Arc::new(BenchBrokerFixture {
        active: AtomicBool::new(false),
        wallets: map,
        maximum_approval_lifetime_ms,
        allowed_petal_packages: allowed_petal_packages.to_vec(),
        approvals: parking_lot::Mutex::new(BTreeMap::new()),
        sign_count: parking_lot::Mutex::new(0),
    });
    let service: Arc<dyn MachineBrokerService> = fixture.clone();
    Ok((MachineBrokerClient::new(service), fixture))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_are_deterministic_and_distinct() {
        assert_eq!(key_for_wallet("alice").address(), key_for_wallet("alice").address());
        assert_ne!(key_for_wallet("alice").address(), key_for_wallet("bob").address());
    }

    #[test]
    fn allow_sets_are_per_wallet() {
        let (_, f) = bench_broker(
            &["alice".into(), "bob".into()],
            &[("alice".into(), "anvil".into(), "0x1".into())],
            60_000,
        )
        .unwrap();
        assert_eq!(f.wallets["alice"].allowed_destinations.len(), 1);
        assert!(f.wallets["bob"].allowed_destinations.is_empty());
        assert_eq!(f.addresses().len(), 2);
    }
}
