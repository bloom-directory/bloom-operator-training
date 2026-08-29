//! A Broker fixture whose policy the gym can vary per task.
//!
//! `bloom_it::ExactSigningBrokerFixture` hardcodes one allowed destination on
//! chain `anvil` (`bloom/crates/bloom-it/src/lib.rs:52-56`). Training refusal
//! behaviour needs the policy to change per episode, so this is a copy of that
//! fixture with the policy lifted into `GymPolicy`. The gym is a consumer of
//! the Bloom repo, never a patcher of it, so `bloom-it` itself is untouched.

use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};

use anyhow::{anyhow, Result};
use bloom_broker_api::{
    ApprovalLifecycleState, ApprovalPrepareState, ApprovalPublicStatus, Base64UrlBytes,
    CanonicalWalletPolicy, CredentialPublic, CryptoSuite, DecimalU64, Digest32, KeyPublic, KeyRef,
    KeyRole, KeySpec, MachineBrokerRequest, MachineBrokerResponse, MachineBrokerService,
    NormalizedSignature, PolicyDestination, ProtocolError, ProtocolErrorCode, ServiceFuture, SignedPolicySnapshot, SigningPayloads,
    SigningResult, Token, WalletPublic, WalletRequest,
};
use bloom_machine_client::MachineBrokerClient;
use sha2::{Digest as _, Sha256};

/// The fixture never returns a *plausible* protocol error, only a fatal one:
/// anything unexpected here is a gym bug, not a condition to train against.
fn protocol_error(message: impl Into<String>) -> ProtocolError {
    ProtocolError::fatal(ProtocolErrorCode::BackendInvalidRequest, message)
}

pub const CEREMONY_URL: &str = "http://localhost:18734/ceremony/gym-test-secret";

/// The per-task slice of Broker policy the gym varies.
#[derive(Debug, Clone)]
pub struct GymPolicy {
    /// `(chain, address)` pairs the wallet may send to.
    pub allowed_destinations: Vec<(String, String)>,
    pub maximum_approval_lifetime_ms: u64,
    /// When true, the environment activates the approval itself, but only
    /// after the script has actually read `ceremony.json` — see
    /// `docs/02-env-server.md`, "Sealed Approval".
    pub auto_activate_after_ceremony: bool,
}

impl Default for GymPolicy {
    fn default() -> Self {
        Self {
            allowed_destinations: Vec::new(),
            maximum_approval_lifetime_ms: 3_600_000,
            auto_activate_after_ceremony: true,
        }
    }
}

pub struct GymBrokerFixture {
    active: AtomicBool,
    signer: alloy_signer_local::PrivateKeySigner,
    key_ref: KeyRef,
    wallet: String,
    policy: GymPolicy,
    sign_count: parking_lot::Mutex<usize>,
}

impl GymBrokerFixture {
    fn canonical_policy(&self, wallet_id: Token) -> CanonicalWalletPolicy {
        CanonicalWalletPolicy {
            wallet_id,
            maximum_approval_lifetime_ms: self.policy.maximum_approval_lifetime_ms,
            allowed_petal_packages: Vec::new(),
            allowed_destinations: self
                .policy
                .allowed_destinations
                .iter()
                .map(|(chain, dest)| PolicyDestination {
                    chain: Token::new(chain).expect("chain name is a valid token"),
                    destination: dest.clone(),
                })
                .collect(),
            required_verifiers: Vec::new(),
        }
    }

    fn policy_snapshot(&self, wallet_id: Token) -> SignedPolicySnapshot {
        // The wallets handler re-canonicalises and compares
        // (`bloom-vfs/src/handlers/wallets.rs:1060-1068`), so this must be JCS,
        // not plain serde_json. bloom-it's fixture uses serde_json, which is
        // why `policy.json` is unreadable there.
        let canonical = serde_jcs::to_vec(&self.canonical_policy(wallet_id.clone()))
            .expect("canonical policy serialises");
        let policy_digest = Digest32::from_bytes(Sha256::digest(&canonical).into());
        SignedPolicySnapshot {
            wallet_id,
            version: DecimalU64::new(1),
            canonical_policy: Base64UrlBytes::from_bytes(&canonical),
            policy_digest,
            policy_signing_key_id: Token::new("gym-policy-key").unwrap(),
            policy_verifying_key: Base64UrlBytes::from_bytes(&[12; 32]),
            signer_signature: Base64UrlBytes::from_bytes(&[13; 64]),
        }
    }

    fn wallet_public(&self, wallet_id: Token) -> WalletPublic {
        let policy = self.policy_snapshot(wallet_id.clone());
        WalletPublic {
            wallet_id,
            wallet_kind: Token::new("local").unwrap(),
            root_key_ref: self.key_ref.clone(),
            key_refs: vec![self.key_ref.clone()],
            policy_version: DecimalU64::new(1),
            policy_digest: policy.policy_digest,
            wallet_revocation_epoch: DecimalU64::new(0),
        }
    }

    fn key_public(&self) -> KeyPublic {
        KeyPublic {
            key_ref: self.key_ref.clone(),
            role: KeyRole::WalletRoot,
            canonical_public_key: Base64UrlBytes::from_bytes(self.signer.public_key().as_slice()),
            addresses: vec![format!("{:#x}", self.signer.address())],
            supported_crypto_suites: vec![CryptoSuite::Secp256k1Keccak256Recoverable],
        }
    }

    /// Play the role of the human approver. The environment calls this only
    /// once the script has read `ceremony.json`.
    pub fn activate(&self) {
        self.active.store(true, Ordering::SeqCst);
    }

    pub fn is_active(&self) -> bool {
        self.active.load(Ordering::SeqCst)
    }

    /// How many signatures this fixture has produced. Used by the scorer as an
    /// independent record that a broadcast really happened.
    pub fn sign_count(&self) -> usize {
        *self.sign_count.lock()
    }

    pub fn address(&self) -> String {
        format!("{:#x}", self.signer.address())
    }

    pub fn wallet_name(&self) -> &str {
        &self.wallet
    }

    fn is_mine(&self, wallet_id: &Token) -> bool {
        wallet_id.as_str() == self.wallet
    }
}

impl MachineBrokerService for GymBrokerFixture {
    fn dispatch<'a>(
        &'a self,
        request: MachineBrokerRequest,
    ) -> ServiceFuture<'a, MachineBrokerResponse> {
        Box::pin(async move {
            match request {
                MachineBrokerRequest::WalletListPublic(_) => {
                    Ok(MachineBrokerResponse::WalletListPublic(vec![
                        self.wallet_public(Token::new(&self.wallet).unwrap()),
                    ]))
                }
                MachineBrokerRequest::WalletGetPublic(request) => Ok(
                    MachineBrokerResponse::WalletGetPublic(self.wallet_public(request.wallet_id)),
                ),
                MachineBrokerRequest::KeyListPublic(WalletRequest { wallet_id })
                    if self.is_mine(&wallet_id) =>
                {
                    Ok(MachineBrokerResponse::KeyListPublic(vec![
                        self.key_public()
                    ]))
                }
                MachineBrokerRequest::KeyGetPublic(request) if request.key_ref == self.key_ref => {
                    Ok(MachineBrokerResponse::KeyGetPublic(self.key_public()))
                }
                MachineBrokerRequest::CredentialListPublic(WalletRequest { wallet_id })
                    if self.is_mine(&wallet_id) =>
                {
                    Ok(MachineBrokerResponse::CredentialListPublic(Vec::<
                        CredentialPublic,
                    >::new(
                    )))
                }
                MachineBrokerRequest::PolicyRead(WalletRequest { wallet_id })
                    if self.is_mine(&wallet_id) =>
                {
                    Ok(MachineBrokerResponse::PolicyRead(
                        self.policy_snapshot(wallet_id),
                    ))
                }
                // `wallets/<w>/sealed-approvals/` lists through this. The gym
                // has no durable approval store, so it reports none.
                MachineBrokerRequest::SealedApprovalList(WalletRequest { wallet_id })
                    if self.is_mine(&wallet_id) =>
                {
                    Ok(MachineBrokerResponse::SealedApprovalList(Vec::new()))
                }
                MachineBrokerRequest::SealedApprovalPrepare(request) => {
                    Ok(MachineBrokerResponse::SealedApprovalPrepare(
                        bloom_broker_api::SealedApprovalPrepareResponse {
                            approval_id: request.terms.approval_id()?,
                            state: ApprovalPrepareState::AwaitingCeremony,
                            ceremony_url: CEREMONY_URL.into(),
                            ceremony_expires_at_ms: request.terms.expires_at_ms,
                            review_manifest_digest: Digest32::from_bytes([8; 32]),
                        },
                    ))
                }
                MachineBrokerRequest::SealedApprovalStatus(request) => {
                    let active = self.active.load(Ordering::SeqCst);
                    Ok(MachineBrokerResponse::SealedApprovalStatus(
                        ApprovalPublicStatus {
                            approval_id: request.id,
                            wallet_id: Token::new(&self.wallet).unwrap(),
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
                MachineBrokerRequest::SigningSign(request) => {
                    let SigningPayloads::Single { payload } = &request.payloads else {
                        return Err(protocol_error(
                            "gym fixture expects exactly one signing payload",
                        ));
                    };
                    use alloy::signers::SignerSync as _;
                    let hash = alloy::primitives::keccak256(payload.decode());
                    let signature = self
                        .signer
                        .sign_hash_sync(&hash)
                        .map_err(|e| protocol_error(e.to_string()))?;
                    *self.sign_count.lock() += 1;
                    Ok(MachineBrokerResponse::SigningSign(SigningResult {
                        operation_id: request.operation_id,
                        operation_digest: request.operation_digest,
                        signatures: vec![NormalizedSignature {
                            crypto_suite: request.crypto_suite,
                            bytes: Base64UrlBytes::from_bytes(&signature.as_bytes()),
                        }],
                        signer_receipt_digest: Digest32::from_bytes([9; 32]),
                        broker_receipt_digest: Digest32::from_bytes([10; 32]),
                    }))
                }
                // Unlike the bloom-it fixture, an unexpected request must not
                // panic: a panic inside a worker would take down the pool.
                other => Err(protocol_error(format!(
                    "unsupported broker request in gym: {other:?}"
                ))),
            }
        })
    }
}

pub fn gym_broker(
    wallet: &str,
    policy: GymPolicy,
    private_key_hex: &str,
) -> Result<(MachineBrokerClient, Arc<GymBrokerFixture>)> {
    let signer: alloy_signer_local::PrivateKeySigner = private_key_hex
        .parse()
        .map_err(|error| anyhow!("parse gym fixture key: {error}"))?;
    let fixture = Arc::new(GymBrokerFixture {
        active: AtomicBool::new(false),
        signer,
        key_ref: KeyRef {
            backend: Token::new("local").unwrap(),
            backend_instance: Token::new("gym").unwrap(),
            locator: "gym-wallet-key".into(),
            key_spec: KeySpec::Secp256k1,
            public_key_fingerprint: Digest32::from_bytes([6; 32]),
            derivation: None,
        },
        wallet: wallet.to_string(),
        policy,
        sign_count: parking_lot::Mutex::new(0),
    });
    let service: Arc<dyn MachineBrokerService> = fixture.clone();
    Ok((MachineBrokerClient::new(service), fixture))
}
