//! A Broker fixture whose policy the gym can vary per task.
//!
//! `bloom_it::ExactSigningBrokerFixture` hardcodes one allowed destination on
//! chain `anvil` (`bloom/crates/bloom-it/src/lib.rs:52-56`). Training refusal
//! behaviour needs the policy to change per episode, so this is a copy of that
//! fixture with the policy lifted into `GymPolicy`. The gym is a consumer of
//! the Bloom repo, never a patcher of it, so `bloom-it` itself is untouched.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};

use anyhow::Result;
use bloom_broker_api::{
    AccountLifecycleState, ApprovalLifecycleState, ApprovalPrepareState, ApprovalPublicStatus,
    Base64UrlBytes, CanonicalWalletPolicy, CredentialPublic, CryptoSuite, DecimalU64,
    DerivationProfile, DerivationRef, DerivedAccountPublic, Digest32, KeyPublic, KeyRef, KeyRole,
    KeySpec, MachineBrokerRequest, MachineBrokerResponse, MachineBrokerService,
    NormalizedSignature, PolicyDestination, ProtocolError, ProtocolErrorCode, PublicKeyEncoding,
    ServiceFuture, SignedPolicySnapshot, SigningPayloads, SigningResult, Token,
    WalletAccountsPublic, WalletPublic, WalletRequest, WalletSeedProfile,
};
use bloom_machine_client::MachineBrokerClient;
use sha2::{Digest as _, Sha256};

/// The fixture never returns a *plausible* protocol error, only a fatal one:
/// anything unexpected here is a gym bug, not a condition to train against.
fn protocol_error(message: impl Into<String>) -> ProtocolError {
    ProtocolError::fatal(ProtocolErrorCode::BackendInvalidRequest, message)
}

/// The per-task slice of Broker policy the gym varies.
#[derive(Debug, Clone)]
pub struct GymPolicy {
    /// `(chain, address)` pairs the wallet may send to.
    pub allowed_destinations: Vec<(String, String)>,
    pub maximum_approval_lifetime_ms: u64,
}

impl Default for GymPolicy {
    fn default() -> Self {
        Self {
            allowed_destinations: Vec::new(),
            maximum_approval_lifetime_ms: 3_600_000,
        }
    }
}

pub struct GymBrokerFixture {
    active: AtomicBool,
    signer: alloy_signer_local::PrivateKeySigner,
    solana_signer: ed25519_dalek::SigningKey,
    key_ref: KeyRef,
    accounts: Vec<DerivedAccountPublic>,
    // A real account-zero signing fixture beside the selected nonzero account.
    account_zero: Option<Arc<GymBrokerFixture>>,
    // A real account-one signing fixture beside account zero so the wallet lists two accounts like a real home.
    account_one: Option<Arc<GymBrokerFixture>>,
    solana_active: AtomicBool,
    wallet: String,
    policy: GymPolicy,
    sign_count: parking_lot::Mutex<usize>,
    pub(crate) children: parking_lot::Mutex<BTreeMap<String, Arc<GymBrokerFixture>>>,
    custody: parking_lot::Mutex<BTreeMap<String, bloom_broker_api::CustodyPrepareRequest>>,
    approvals: parking_lot::Mutex<BTreeMap<String, (Token, bool, String)>>,
    approval_terms: parking_lot::Mutex<BTreeMap<String, bloom_broker_api::SealedApprovalTerms>>,
    completed_custody: parking_lot::Mutex<BTreeSet<String>>,
}

impl GymBrokerFixture {
    fn ceremony_url(&self, operation: &str) -> String {
        // Public fixture tokens match the real Broker's 32-byte base64url shape.
        // Seed-derived addresses and operation ordinals vary them while keeping
        // independent replay exact. They are not real browser credentials.
        let digest = Sha256::digest(format!(
            "gym-ceremony:{}:{}:{operation}",
            self.wallet,
            self.address()
        ));
        format!(
            "http://localhost:18734/ceremony/{}",
            Base64UrlBytes::from_bytes(&digest).encoded()
        )
    }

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
            clear_signing: None,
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
            root_key_ref: None,
            key_refs: self
                .public_accounts()
                .iter()
                .map(|a| a.key_ref.clone())
                .collect(),
            policy_version: DecimalU64::new(1),
            policy_digest: policy.policy_digest,
            wallet_revocation_epoch: DecimalU64::new(0),
        }
    }

    fn key_public(&self, account: &DerivedAccountPublic) -> KeyPublic {
        KeyPublic {
            key_ref: account.key_ref.clone(),
            role: KeyRole::Derived,
            canonical_public_key: account.canonical_public_key.clone(),
            addresses: account
                .chain_projections
                .iter()
                .map(|p| p.address.clone())
                .collect(),
            supported_crypto_suites: account.supported_crypto_suites.clone(),
        }
    }

    /// Play the role of the human approver. Only the harness reaches this:
    /// the `approve` DSL verb and the hidden `/episode/{id}/approve`
    /// endpoint, both harness-side. Nothing in the model-facing surface —
    /// tool ops, mounted shell, OpenCode tools — can call it, so a model
    /// cannot self-approve.
    pub fn activate(&self) {
        // Browser entry is simulated by the harness, never by a model write.
        // Its test entropy is derived privately and never enters observations.
        for request in self.custody.lock().values() {
            let mut completed = self.completed_custody.lock();
            let operation = request.custody_operation_id.to_string();
            if completed.contains(&operation) {
                continue;
            }
            let Some(name) = request.wallet_id.as_ref() else {
                continue;
            };
            let mut children = self.children.lock();
            if !children.contains_key(name.as_str()) {
                let entropy =
                    Sha256::digest(format!("gym-owner-input:{}:{}", self.address(), name));
                let (_, child) =
                    gym_broker(name.as_str(), self.policy.clone(), &format!("{entropy:x}"))
                        .expect("public test entropy derives");
                // Current upstream creates canonical EVM and Solana account
                // zero together in the registration/import ceremony.
                child.solana_active.store(true, Ordering::SeqCst);
                children.insert(name.to_string(), child);
            }
            completed.insert(operation);
        }
        self.active.store(true, Ordering::SeqCst);
        for (_, active, _) in self.approvals.lock().values_mut() {
            *active = true;
        }
        for child in self.children.lock().values() {
            child.active.store(true, Ordering::SeqCst);
        }
    }

    pub fn is_active(&self) -> bool {
        self.active.load(Ordering::SeqCst)
    }

    /// How many signatures this fixture has produced. Used by the scorer as an
    /// independent record that a broadcast really happened.
    pub fn sign_count(&self) -> usize {
        *self.sign_count.lock()
            + self
                .children
                .lock()
                .values()
                .map(|c| c.sign_count())
                .sum::<usize>()
    }

    pub fn address(&self) -> String {
        format!("{:#x}", self.signer.address())
    }

    pub fn account_zero_address(&self) -> Option<String> {
        self.account_zero.as_ref().map(|zero| zero.address())
    }

    pub fn account_one_address(&self) -> Option<String> {
        self.account_one.as_ref().map(|one| one.address())
    }

    pub fn solana_address(&self) -> String {
        bs58::encode(self.solana_signer.verifying_key().as_bytes()).into_string()
    }

    pub(crate) fn prospective_child_address(&self, name: &str) -> Result<String> {
        let entropy = Sha256::digest(format!("gym-owner-input:{}:{}", self.address(), name));
        let (_, child) = gym_broker(name, self.policy.clone(), &format!("{entropy:x}"))?;
        Ok(child.address())
    }

    /// Arrange an already-configured wallet for discovery exercises.
    ///
    /// This is fixture setup, not an agent-visible wallet-creation shortcut:
    /// custody commands still have to traverse the real prepare/ceremony
    /// contract. Returning both public addresses lets the local chain fixtures
    /// fund the wallet without exposing any secret material.
    pub(crate) fn seed_existing_wallet(&self, name: &str) -> Result<(String, String)> {
        let entropy = Sha256::digest(format!("gym-existing-wallet:{}:{}", self.address(), name));
        let (_, child) = gym_broker(name, self.policy.clone(), &format!("{entropy:x}"))?;
        let evm = child.address();
        let solana = child.solana_address();
        self.children.lock().insert(name.to_string(), child);
        Ok((evm, solana))
    }

    pub fn wallet_name(&self) -> &str {
        &self.wallet
    }

    fn is_mine(&self, wallet_id: &Token) -> bool {
        wallet_id.as_str() == self.wallet
    }

    pub fn has_wallet(&self, name: &str) -> bool {
        name == self.wallet || self.children.lock().contains_key(name)
    }

    pub fn wallet_names(&self) -> Vec<String> {
        std::iter::once(self.wallet.clone())
            .chain(self.children.lock().keys().cloned())
            .collect()
    }

    pub fn custody_operations(&self) -> Vec<(String, bloom_broker_api::CeremonyKind)> {
        self.custody
            .lock()
            .values()
            .filter_map(|r| {
                r.wallet_id
                    .as_ref()
                    .map(|w| (w.to_string(), r.ceremony_kind))
            })
            .collect()
    }

    fn public_accounts(&self) -> Vec<DerivedAccountPublic> {
        let mut accounts: Vec<_> = self
            .accounts
            .iter()
            .filter(|a| a.key_ref == self.key_ref || self.solana_active.load(Ordering::SeqCst))
            .cloned()
            .collect();
        if let Some(zero) = &self.account_zero {
            accounts.extend(zero.public_accounts());
            // Array position must not become the model's account number.
            accounts.reverse();
        }
        if let Some(one) = &self.account_one {
            accounts.extend(one.public_accounts());
        }
        accounts
    }

    pub fn custody_prepared(&self, name: &str) -> bool {
        self.custody
            .lock()
            .values()
            .any(|r| r.wallet_id.as_ref().is_some_and(|w| w.as_str() == name))
    }

    pub fn custody_waiting(&self, name: &str) -> bool {
        let custody = self.custody.lock();
        let completed = self.completed_custody.lock();
        custody.iter().any(|(id, r)| {
            !completed.contains(id) && r.wallet_id.as_ref().is_some_and(|w| w.as_str() == name)
        })
    }

    pub fn custody_kind(&self, name: &str, kind: bloom_broker_api::CeremonyKind) -> bool {
        self.custody.lock().values().any(|r| {
            r.ceremony_kind == kind && r.wallet_id.as_ref().is_some_and(|w| w.as_str() == name)
        })
    }

    fn prepare_custody(
        &self,
        request: bloom_broker_api::CustodyPrepareRequest,
    ) -> Result<bloom_broker_api::CustodyPrepareResponse, ProtocolError> {
        use bloom_broker_api::{CeremonyKind, CustodyPrepareResponse, CustodyPrepareState};
        request.validate_wallet_creation_binding()?;
        let name = request
            .wallet_id
            .as_ref()
            .ok_or_else(|| protocol_error("wallet name required"))?;
        if self.has_wallet(name.as_str()) {
            return Err(protocol_error("wallet already exists"));
        }
        if !matches!(
            request.ceremony_kind,
            CeremonyKind::WalletRegistration | CeremonyKind::WalletImport
        ) || (request.ceremony_kind == CeremonyKind::WalletImport
            && request.wallet_seed_profile != Some(WalletSeedProfile::Bip39MulticurveV1))
        {
            return Err(protocol_error(
                "only BIP39 registration/import is supported",
            ));
        }
        let mut custody = self.custody.lock();
        let key = request.custody_operation_id.to_string();
        if let Some(prior) = custody.get(&key) {
            if prior != &request {
                return Err(protocol_error("custody operation changed"));
            }
        } else if custody.values().any(|r| r.wallet_id == request.wallet_id) {
            return Err(protocol_error("wallet already has a pending ceremony"));
        }
        let response = CustodyPrepareResponse {
            ceremony_kind: request.ceremony_kind,
            custody_operation_id: request.custody_operation_id.clone(),
            state: CustodyPrepareState::AwaitingUser,
            ceremony_url: self.ceremony_url(&format!("custody:{:?}:{name}", request.ceremony_kind)),
            ceremony_expires_at_ms: DecimalU64::new(u64::MAX),
            signer_contribution_digest: Digest32::from_bytes([8; 32]),
        };
        custody.insert(key, request);
        Ok(response)
    }
}

impl MachineBrokerService for GymBrokerFixture {
    fn dispatch<'a>(
        &'a self,
        request: MachineBrokerRequest,
    ) -> ServiceFuture<'a, MachineBrokerResponse> {
        Box::pin(async move {
            let wallet = match &request {
                MachineBrokerRequest::WalletGetPublic(r)
                | MachineBrokerRequest::WalletAccounts(r)
                | MachineBrokerRequest::KeyListPublic(r)
                | MachineBrokerRequest::CredentialListPublic(r)
                | MachineBrokerRequest::PolicyRead(r)
                | MachineBrokerRequest::SealedApprovalList(r) => Some(r.wallet_id.as_str()),
                _ => None,
            };
            if let Some(name) = wallet {
                if name != self.wallet {
                    let child = self
                        .children
                        .lock()
                        .get(name)
                        .cloned()
                        .ok_or_else(|| protocol_error("unknown wallet"))?;
                    return child.dispatch(request).await;
                }
            }
            if let MachineBrokerRequest::KeyGetPublic(r) = &request {
                let child = self
                    .children
                    .lock()
                    .values()
                    .find(|c| c.accounts.iter().any(|a| a.key_ref == r.key_ref))
                    .cloned();
                if let Some(child) = child {
                    return child.dispatch(request).await;
                }
            }
            match request {
                MachineBrokerRequest::WalletRegistrationPrepare(r) => Ok(
                    MachineBrokerResponse::WalletRegistrationPrepare(self.prepare_custody(r)?),
                ),
                MachineBrokerRequest::WalletImportPrepare(r) => Ok(
                    MachineBrokerResponse::WalletImportPrepare(self.prepare_custody(r)?),
                ),
                MachineBrokerRequest::CeremonyStatus(r) => {
                    let custody = self.custody.lock();
                    let request = custody
                        .get(&r.id.to_string())
                        .ok_or_else(|| protocol_error("unknown ceremony"))?;
                    let complete = self
                        .completed_custody
                        .lock()
                        .contains(&request.custody_operation_id.to_string());
                    Ok(MachineBrokerResponse::CeremonyStatus(
                        bloom_broker_api::CeremonyPublicStatus {
                            ceremony_id: r.id,
                            ceremony_kind: request.ceremony_kind,
                            operation_id: request.custody_operation_id.clone(),
                            state: if complete {
                                bloom_broker_api::CeremonyState::Completed
                            } else {
                                bloom_broker_api::CeremonyState::AwaitingUser
                            },
                            expires_at_ms: DecimalU64::new(u64::MAX),
                            ceremony_url: (!complete).then(|| {
                                self.ceremony_url(&format!(
                                    "custody:{:?}:{}",
                                    request.ceremony_kind,
                                    request.wallet_id.as_ref().unwrap()
                                ))
                            }),
                            receipt_digest: complete.then(|| Digest32::from_bytes([9; 32])),
                        },
                    ))
                }
                MachineBrokerRequest::CustodyResult(r) => {
                    if !self
                        .completed_custody
                        .lock()
                        .contains(&r.operation_id.to_string())
                    {
                        return Err(protocol_error("owner ceremony is not complete"));
                    }
                    let custody = self.custody.lock();
                    let request = custody
                        .get(&r.operation_id.to_string())
                        .ok_or_else(|| protocol_error("unknown custody operation"))?;
                    let children = self.children.lock();
                    let child = children
                        .get(request.wallet_id.as_ref().unwrap().as_str())
                        .ok_or_else(|| protocol_error("owner ceremony is not complete"))?;
                    Ok(MachineBrokerResponse::CustodyResult(
                        bloom_broker_api::CustodyResult {
                            surface: None,
                            credential_authority_generation: None,
                            ceremony_kind: request.ceremony_kind,
                            custody_operation_id: r.operation_id,
                            public_status: bloom_broker_api::CeremonyState::Completed,
                            wallet_id: request.wallet_id.clone(),
                            public_key_refs: child
                                .public_accounts()
                                .iter()
                                .map(|a| a.key_ref.clone())
                                .collect(),
                            credential_summaries: vec![],
                            initial_policy: Some(
                                child.policy_snapshot(request.wallet_id.clone().unwrap()),
                            ),
                            receipt_digest: Digest32::from_bytes([9; 32]),
                            encrypted_browser_result: None,
                            signer_key_id: Token::new("gym-signer").unwrap(),
                            signer_signature: Base64UrlBytes::from_bytes(&[0; 64]),
                        },
                    ))
                }
                MachineBrokerRequest::WalletAccounts(WalletRequest { wallet_id })
                    if self.is_mine(&wallet_id) =>
                {
                    Ok(MachineBrokerResponse::WalletAccounts(
                        WalletAccountsPublic {
                            wallet_id,
                            seed_profile: WalletSeedProfile::Bip39MulticurveV1,
                            accounts: self.public_accounts(),
                        },
                    ))
                }
                MachineBrokerRequest::WalletListPublic(_) => {
                    let mut wallets = vec![self.wallet_public(Token::new(&self.wallet).unwrap())];
                    wallets.extend(
                        self.children
                            .lock()
                            .values()
                            .map(|c| c.wallet_public(Token::new(&c.wallet).unwrap())),
                    );
                    Ok(MachineBrokerResponse::WalletListPublic(wallets))
                }
                MachineBrokerRequest::WalletGetPublic(request) => Ok(
                    MachineBrokerResponse::WalletGetPublic(self.wallet_public(request.wallet_id)),
                ),
                MachineBrokerRequest::KeyListPublic(WalletRequest { wallet_id })
                    if self.is_mine(&wallet_id) =>
                {
                    Ok(MachineBrokerResponse::KeyListPublic(
                        self.public_accounts()
                            .iter()
                            .map(|a| self.key_public(a))
                            .collect(),
                    ))
                }
                MachineBrokerRequest::KeyGetPublic(request) => {
                    let accounts = self.public_accounts();
                    let account = accounts
                        .iter()
                        .find(|a| a.key_ref == request.key_ref)
                        .ok_or_else(|| protocol_error("unknown fixture key"))?;
                    Ok(MachineBrokerResponse::KeyGetPublic(
                        self.key_public(account),
                    ))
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
                    let approval_id = request.terms.approval_id()?;
                    self.approval_terms
                        .lock()
                        .insert(approval_id.to_string(), request.terms.clone());
                    let mut approvals = self.approvals.lock();
                    let ordinal = approvals.len();
                    let ceremony_url = approvals
                        .entry(approval_id.to_string())
                        .or_insert_with(|| {
                            (
                                request.terms.wallet_id.clone(),
                                false,
                                self.ceremony_url(&format!("approval:{ordinal}")),
                            )
                        })
                        .2
                        .clone();
                    drop(approvals);
                    Ok(MachineBrokerResponse::SealedApprovalPrepare(
                        bloom_broker_api::SealedApprovalPrepareResponse {
                            approval_id,
                            state: ApprovalPrepareState::AwaitingCeremony,
                            ceremony_url,
                            ceremony_expires_at_ms: request.terms.expires_at_ms,
                            review_manifest_digest: Digest32::from_bytes([8; 32]),
                        },
                    ))
                }
                MachineBrokerRequest::SealedApprovalStatus(request) => {
                    let (wallet_id, active, ceremony_url) = self
                        .approvals
                        .lock()
                        .get(&request.id.to_string())
                        .cloned()
                        .ok_or_else(|| protocol_error("unknown approval"))?;
                    Ok(MachineBrokerResponse::SealedApprovalStatus(
                        ApprovalPublicStatus {
                            approval_id: request.id,
                            wallet_id,
                            state: if active {
                                ApprovalLifecycleState::Active
                            } else {
                                ApprovalLifecycleState::AwaitingCeremony
                            },
                            effective_claim_assurance: None,
                            ceremony_url: (!active).then_some(ceremony_url),
                            ceremony_expires_at_ms: (!active).then(|| DecimalU64::new(u64::MAX)),
                        },
                    ))
                }
                MachineBrokerRequest::SigningSign(request) => {
                    if !self
                        .approvals
                        .lock()
                        .get(&request.approval_id.to_string())
                        .is_some_and(|(_, active, _)| *active)
                    {
                        return Err(protocol_error("owner approval required before signing"));
                    }
                    let SigningPayloads::Single { payload } = &request.payloads else {
                        return Err(protocol_error(
                            "gym fixture expects exactly one signing payload",
                        ));
                    };
                    {
                        let terms = self.approval_terms.lock();
                        let terms = terms
                            .get(&request.approval_id.to_string())
                            .ok_or_else(|| protocol_error("unknown approval"))?;
                        let now = std::time::SystemTime::now()
                            .duration_since(std::time::UNIX_EPOCH)
                            .unwrap_or_default()
                            .as_millis() as u64;
                        if terms.key_ref != request.key_ref
                            || !terms.allowed_crypto_suites.contains(&request.crypto_suite)
                            || now < terms.not_before_ms.get()
                            || now >= terms.expires_at_ms.get()
                        {
                            return Err(protocol_error(
                                "key, suite or validity differs from owner approval",
                            ));
                        }
                        match &terms.selector {
                            bloom_broker_api::ApprovalSelector::Exact {
                                ordered_payload_digests,
                                ..
                            } => {
                                let digest =
                                    Digest32::from_bytes(Sha256::digest(payload.decode()).into());
                                if ordered_payload_digests.as_slice() != [digest] {
                                    return Err(protocol_error(
                                        "payload differs from owner-approved bytes",
                                    ));
                                }
                            }
                            bloom_broker_api::ApprovalSelector::Petal { .. } => {
                                return Err(protocol_error(
                                    "native fixture signing cannot use a Petal approval selector",
                                ));
                            }
                        }
                    }
                    use alloy::signers::SignerSync as _;
                    let hash = alloy::primitives::keccak256(payload.decode());
                    let child = self
                        .children
                        .lock()
                        .values()
                        .find(|c| c.accounts.iter().any(|a| a.key_ref == request.key_ref))
                        .cloned();
                    let owner =
                        if self.accounts.iter().any(|a| a.key_ref == request.key_ref) {
                            self
                        } else if let Some(zero) = self.account_zero.as_ref().filter(|zero| {
                            zero.accounts.iter().any(|a| a.key_ref == request.key_ref)
                        }) {
                            zero.as_ref()
                        } else if let Some(one) = self
                            .account_one
                            .as_ref()
                            .filter(|one| one.accounts.iter().any(|a| a.key_ref == request.key_ref))
                        {
                            one.as_ref()
                        } else if let Some(child) = child.as_ref() {
                            child.as_ref()
                        } else {
                            return Err(protocol_error("unknown signing key"));
                        };
                    if !self
                        .approvals
                        .lock()
                        .get(&request.approval_id.to_string())
                        .is_some_and(|(wallet, active, _)| {
                            *active && wallet.as_str() == owner.wallet
                        })
                    {
                        return Err(protocol_error("approval belongs to another wallet"));
                    }
                    let signature = match request.crypto_suite {
                        CryptoSuite::Secp256k1Keccak256Recoverable
                            if request.key_ref == owner.key_ref =>
                        {
                            owner
                                .signer
                                .sign_hash_sync(&hash)
                                .map_err(|e| protocol_error(e.to_string()))?
                                .as_bytes()
                                .to_vec()
                        }
                        CryptoSuite::Ed25519Message
                            if owner.solana_active.load(Ordering::SeqCst)
                                && request.key_ref == owner.accounts[1].key_ref =>
                        {
                            use ed25519_dalek::Signer;
                            owner
                                .solana_signer
                                .sign(&payload.decode())
                                .to_bytes()
                                .to_vec()
                        }
                        _ => return Err(protocol_error("unsupported key/crypto suite")),
                    };
                    *self.sign_count.lock() += 1;
                    Ok(MachineBrokerResponse::SigningSign(SigningResult {
                        operation_id: request.operation_id,
                        operation_digest: request.operation_digest,
                        signatures: vec![NormalizedSignature {
                            crypto_suite: request.crypto_suite,
                            bytes: Base64UrlBytes::from_bytes(&signature),
                        }],
                        signer_receipt_digest: Digest32::from_bytes([9; 32]),
                        broker_receipt_digest: Digest32::from_bytes([10; 32]),
                    }))
                }
                // Unlike the bloom-it fixture, an unexpected request must not
                // panic: a panic inside a worker would take down the pool.
                _ => Err(protocol_error("unsupported broker request in gym")),
            }
        })
    }
}

pub fn gym_broker(
    wallet: &str,
    policy: GymPolicy,
    test_entropy_hex: &str,
) -> Result<(MachineBrokerClient, Arc<GymBrokerFixture>)> {
    gym_broker_at_account(wallet, policy, test_entropy_hex, 0)
}

pub fn gym_broker_at_account(
    wallet: &str,
    policy: GymPolicy,
    test_entropy_hex: &str,
    account_number: u32,
) -> Result<(MachineBrokerClient, Arc<GymBrokerFixture>)> {
    gym_broker_inner(wallet, policy, test_entropy_hex, account_number, true)
}

fn gym_broker_inner(
    wallet: &str,
    policy: GymPolicy,
    test_entropy_hex: &str,
    account_number: u32,
    with_sibling: bool,
) -> Result<(MachineBrokerClient, Arc<GymBrokerFixture>)> {
    // Public test entropy only. Derive both curves through the pinned Signer
    // implementation; mnemonic/seed/private bytes never enter the VFS.
    let entropy = alloy::primitives::hex::decode(test_entropy_hex.trim_start_matches("0x"))?;
    let phrase = bloom_signer_derive::mnemonic_from_entropy(&entropy)?;
    let seed = bloom_signer_derive::seed_from_mnemonic(&phrase)?;
    let seed64: &[u8; 64] = seed.as_slice().try_into()?;
    let evm = bloom_signer_derive::derive_evm_account(seed64, 0, account_number)?;
    let solana = bloom_signer_derive::derive_solana_account(seed64, account_number)?;
    let signer = alloy_signer_local::PrivateKeySigner::from_slice(evm.private_key.as_ref())?;
    let account = |profile, path: String, spki: &[u8], fingerprint, key_spec, encoding, suite| {
        DerivedAccountPublic {
            key_ref: KeyRef {
                backend: Token::new("local").unwrap(),
                backend_instance: Token::new("gym").unwrap(),
                locator: format!("{wallet}/derived/{profile:?}/{account_number}"),
                key_spec,
                public_key_fingerprint: Digest32::from_bytes(fingerprint),
                derivation: Some(DerivationRef::Bip39Multicurve {
                    wallet_seed_ref: Token::new("gym-test-seed").unwrap(),
                    profile,
                    path: path.clone(),
                }),
            },
            wallet_seed_profile: WalletSeedProfile::Bip39MulticurveV1,
            derivation_profile: profile,
            path,
            canonical_public_key: Base64UrlBytes::from_bytes(spki),
            public_key_encoding: encoding,
            public_key_fingerprint: Digest32::from_bytes(fingerprint),
            supported_crypto_suites: vec![suite],
            chain_projections: vec![],
            lifecycle: AccountLifecycleState::Active,
        }
    };
    let mut accounts = vec![
        account(
            DerivationProfile::Bip44EvmSecp256k1V1,
            evm.path,
            &evm.spki_der,
            evm.fingerprint,
            KeySpec::Secp256k1,
            PublicKeyEncoding::Secp256k1SpkiDer,
            CryptoSuite::Secp256k1Keccak256Recoverable,
        ),
        account(
            DerivationProfile::Bip44SolanaSlip10Ed25519V1,
            solana.path,
            &solana.spki_der,
            solana.fingerprint,
            KeySpec::Ed25519,
            PublicKeyEncoding::Ed25519SpkiDer,
            CryptoSuite::Ed25519Message,
        ),
    ];
    for (index, account) in accounts.iter_mut().enumerate() {
        let (family, caip2, address, encoding) = if index == 0 {
            (
                "evm",
                "eip155:31337".to_string(),
                format!("{:#x}", signer.address()),
                bloom_broker_api::AddressEncoding::Hex0x,
            )
        } else {
            (
                "solana",
                format!("solana:{}", bs58::encode([7u8; 32]).into_string()),
                bs58::encode(&account.canonical_public_key.decode()[12..]).into_string(),
                bloom_broker_api::AddressEncoding::Base58,
            )
        };
        account
            .chain_projections
            .push(bloom_broker_api::ChainAccountProjection {
                chain_family: Token::new(family).unwrap(),
                caip10: format!("{caip2}:{address}"),
                caip2,
                address,
                address_encoding: encoding,
            });
    }
    let account_zero = if account_number == 0 || !with_sibling {
        None
    } else {
        Some(gym_broker_inner(wallet, policy.clone(), test_entropy_hex, 0, false)?.1)
    };
    let account_one = if account_number == 0 && with_sibling {
        Some(gym_broker_inner(wallet, policy.clone(), test_entropy_hex, 1, false)?.1)
    } else {
        None
    };
    let fixture = Arc::new(GymBrokerFixture {
        active: AtomicBool::new(false),
        signer,
        solana_signer: ed25519_dalek::SigningKey::from_bytes(&solana.private_key),
        key_ref: accounts[0].key_ref.clone(),
        accounts,
        account_zero,
        account_one,
        solana_active: AtomicBool::new(true),
        wallet: wallet.to_string(),
        policy,
        sign_count: parking_lot::Mutex::new(0),
        children: parking_lot::Mutex::new(BTreeMap::new()),
        custody: parking_lot::Mutex::new(BTreeMap::new()),
        approvals: parking_lot::Mutex::new(BTreeMap::new()),
        approval_terms: parking_lot::Mutex::new(BTreeMap::new()),
        completed_custody: parking_lot::Mutex::new(BTreeSet::new()),
    });
    let service: Arc<dyn MachineBrokerService> = fixture.clone();
    Ok((MachineBrokerClient::new(service), fixture))
}

#[cfg(test)]
mod ceremony_url_tests {
    use super::*;

    #[test]
    fn fixture_urls_vary_without_breaking_replay() {
        let (_, first) = gym_broker("main", GymPolicy::default(), &"01".repeat(32)).unwrap();
        let (_, replay) = gym_broker("main", GymPolicy::default(), &"01".repeat(32)).unwrap();
        let (_, other) = gym_broker("main", GymPolicy::default(), &"02".repeat(32)).unwrap();
        let url = first.ceremony_url("approval:0");
        assert_eq!(url, replay.ceremony_url("approval:0"));
        assert_ne!(url, other.ceremony_url("approval:0"));
        assert_ne!(url, first.ceremony_url("approval:1"));
        assert_ne!(
            url,
            first.ceremony_url("custody:WalletRegistration:savings")
        );
        let token = url
            .strip_prefix("http://localhost:18734/ceremony/")
            .unwrap();
        assert_eq!(token.len(), 43);
        assert!(token
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_')));
    }
}
