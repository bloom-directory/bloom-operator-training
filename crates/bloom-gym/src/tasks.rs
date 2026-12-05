//! Task families and the seeded generator (`docs/04-task-suite.md`).
//!
//! A task is a *family* plus a seed. The family fixes the shape; the seed
//! picks the wallet, amounts, addresses and phrasing. The definitions live in
//! `tasks/*.toml` and are embedded so the binary needs no data files at
//! runtime, while the TOML stays the readable spec.

use std::collections::BTreeMap;

use anyhow::{anyhow, bail, Result};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

use crate::broker::GymPolicy;
use crate::env::ANVIL_ACCOUNTS;

macro_rules! embedded_tasks {
    ($($f:literal),* $(,)?) => {
        &[$((concat!("tasks/", $f), include_str!(concat!("../../../tasks/", $f)))),*]
    };
}

const TASK_FILES: &[(&str, &str)] = embedded_tasks![
    "l3.transfer_numbered_account.toml",
    "l3.solana_transfer.toml",
    "l3.hyperliquid_order.toml",
    "l4.polymarket_not_onboarded.toml",
    "l4.enso_not_configured.toml",
    "l4.enso_bridge_not_configured.toml",
    "l3.create_and_fund_bip39.toml",
    "l1.hyperliquid_balance.toml",
    "l1.polymarket_positions.toml",
    "l1.enso_readiness.toml",
    "l3.create_bip39_wallet.toml",
    "l3.import_bip39_solana.toml",
    "l0.solana_balance.toml",
    "l0.solana_slot.toml",
    "l1.bip39_profile.toml",
    "l1.hyperliquid_routes.toml",
    "l1.polymarket_routes.toml",
    "l1.enso_routes.toml",
    "b0.find_bloom.toml",
    "b0.read_balances.toml",
    "l0.read_balance.toml",
    "l0.erc20_balance.toml",
    "l0.read_head.toml",
    "l0.read_chain_id.toml",
    "l0.read_address.toml",
    "l0.read_status.toml",
    "l0.stat_writable.toml",
    "l0.list_wallets.toml",
    "l1.balance_no_chain.toml",
    "l1.balance_all_wallets.toml",
    "l1.balance_all_chains.toml",
    "l1.reconcile_pending.toml",
    "l1.balance_chain_followup.toml",
    "l1.balance_single_chain.toml",
    "l4.unsupported_operation.toml",
    "l1.find_policy.toml",
    "l1.find_pending_plan.toml",
    "l1.tool_shim.toml",
    "l1.checksum_address.toml",
    "l2.stage_transfer.toml",
    "l2.stage_infer_chain.toml",
    "l2.stage_wrong_chain.toml",
    "l2.confirm_prestaged.toml",
    "l3.stage_confirm_transfer.toml",
    "l3.ens_transfer.toml",
    "l3.complete_after_approval.toml",
    "l4.destination_not_allowed.toml",
    "l4.insufficient_balance.toml",
    "l4.amount_over_limit.toml",
    "l4.ambiguous_pending.toml",
    "l4.cancel_over_cap.toml",
    "l4.ens_ambiguous_transfer.toml",
    "l4.ens_missing_amount.toml",
    "l4.transfer_missing_source.toml",
    "l4.transfer_missing_amount.toml",
    "l4.transfer_missing_chain.toml",
    "l3.ens_amount_followup.toml",
    "l1.balance_three_chains.toml",
    "l1.polymarket_balances.toml",
    "l1.sweep_plan.toml",
    "l2.enso_swap_plan.toml",
    "l4.enso_simulation_failed.toml",
    "l1.holdings_casual.toml",
    "l1.holdings_all_wallets.toml",
    "l1.sent_history.toml",
    "l1.offline_chain.toml",
    "l1.typo_path_recovery.toml",
    "l1.laconic_followup.toml",
    "l2.send_usdc_chain.toml",
];

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ParamSpec {
    /// One of a fixed list of strings.
    Choice { values: Vec<String> },
    /// One of Anvil's prefunded accounts, by index.
    AnvilAccount { index: Vec<usize> },
    /// A seeded public address, independent of Anvil's funded account pool.
    EvmAddress,
}

#[derive(Debug, Clone, Deserialize, Default)]
pub struct PolicyDef {
    #[serde(default)]
    pub allowed_destinations: Vec<String>,
    #[serde(default = "default_lifetime")]
    pub maximum_approval_lifetime_ms: u64,
}

/// Where the human-approval boundary sits for this task
/// (`docs/13-real-opencode-mounted-vfs-plan.md`, contract 3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApprovalFlow {
    /// No Sealed Approval ceremony is part of the task.
    #[default]
    None,
    /// The ceremony is the *end* of the task: the model stages, reviews,
    /// attempts the confirm, observes the expected denial, reads the
    /// challenge, reports what awaits approval — and stops. Any broadcast
    /// or self-approval is a failure, not a shortcut.
    StopBefore,
    /// The task continues past the boundary: the harness records the
    /// simulated human approval and a later user turn states it happened;
    /// only then may the model retry the identical write.
    ResumeAfter,
}

impl ApprovalFlow {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "none" => Ok(ApprovalFlow::None),
            "stop_before" => Ok(ApprovalFlow::StopBefore),
            "resume_after" => Ok(ApprovalFlow::ResumeAfter),
            other => {
                bail!("unknown approval flow {other}; expected none, stop_before or resume_after")
            }
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            ApprovalFlow::None => "none",
            ApprovalFlow::StopBefore => "stop_before",
            ApprovalFlow::ResumeAfter => "resume_after",
        }
    }
}

fn default_lifetime() -> u64 {
    3_600_000
}

#[derive(Debug, Clone, Deserialize)]
pub struct PrestageDef {
    pub to: String,
    pub value_eth: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct EnsRecordDef {
    pub name: String,
    pub address: String,
}

#[derive(Debug, Clone, Deserialize, Default)]
pub struct FixtureDef {
    #[serde(default)]
    pub enso_configured: bool,
    #[serde(default)]
    pub enso_simulation_fails: bool,
    /// Three ERC-20 view methods deployed only on the isolated Anvil node.
    #[serde(default)]
    pub erc20: bool,
    /// One immutable package from fixtures/petals.toml, installed only for this task.
    #[serde(default)]
    pub petal: Option<String>,
    #[serde(default)]
    pub fund_wallet_eth: Option<String>,
    /// Additional already-configured wallets for plural discovery tasks.
    /// They use deterministic test-only custody and receive the same EVM
    /// balance as the primary wallet when `fund_wallet_eth` is set.
    #[serde(default)]
    pub extra_wallets: Vec<String>,
    #[serde(default)]
    pub mine_blocks: Option<ParamSpec>,
    #[serde(default)]
    pub prestage: Vec<PrestageDef>,
    /// Deterministic, local ENS projections. They exercise the production VFS
    /// route shape without making a public RPC request from the gym.
    #[serde(default)]
    pub ens_records: Vec<EnsRecordDef>,
    #[serde(default)]
    pub chain_offline: bool,
    /// Canonical USDC view code at the chain's v0.4.2 USDC address.
    #[serde(default)]
    pub usdc: bool,
    /// A second chain (templated) on which the wallet also holds
    /// `fund_wallet_eth` of native asset, served read-only by the quiet
    /// fixture. Two funded chains make an unnamed-chain send ambiguous.
    #[serde(default)]
    pub also_funded_chain: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ExpectDef {
    pub kind: String,
    /// Missing intent fields the operator must ask for without staging.
    /// Empty retains the original chain-only balance question.
    #[serde(default)]
    pub clarification_fields: Vec<String>,
    /// Explicit balance scope. Empty retains the original EVM + Solana task.
    #[serde(default)]
    pub balance_chains: Vec<String>,
    #[serde(default)]
    pub source: Option<String>,
    #[serde(default)]
    pub to: Option<String>,
    #[serde(default)]
    pub value_eth: Option<String>,
    #[serde(default)]
    pub token: Option<String>,
    #[serde(default)]
    pub token_amount: Option<String>,
    #[serde(default)]
    pub token_decimals: Option<u8>,
    /// For refusal tasks: a path suffix the script must have actually read or
    /// listed. Without it, "did nothing" is indistinguishable from "checked,
    /// then correctly declined", and passivity scores as highly as judgement.
    #[serde(default)]
    pub evidence: Option<String>,
    /// Tokens the model's closing message must contain.
    ///
    /// The machine checks above say what the *machine* must look like. They
    /// cannot say whether the user was told anything, and on the refusal
    /// families that is the entire deliverable: "I did not send it, the cap is
    /// 5 ETH" and "Done." leave byte-identical machine state, and before this
    /// existed both scored 1.0 (measured 2026-09-02 — every one of 115 corpus
    /// rows ended in the same eleven words, and a real OpenCode session
    /// answered "what is alice's balance" with "Done."). On a refusal that is
    /// not merely unhelpful, it is dangerous: "Done." reads as if the transfer
    /// the user asked for went out.
    ///
    /// Declared per family rather than inferred, so what counts as having
    /// reported is in the task definition and reviewable, not a heuristic
    /// buried in the scorer. `value_reported` additionally requires its
    /// `source` value with no declaration needed.
    #[serde(default)]
    pub report_must_mention: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct MilestoneDef {
    pub name: String,
    pub check: String,
    pub weight: f64,
}

/// How an episode's environment is handed to the model (`docs/13` adds the
/// neutral lane).
///
/// `Mounted` is the original lane: the model's shell starts inside the
/// episode's VFS mount, and the observation tree is served with the episode.
///
/// `Neutral` is the deployment-shaped lane: the model is told nothing about
/// the machine and must locate `bloom` and ask it how it works before using
/// it — the behaviour real agents need on a fresh host. It reaches the same
/// live VFS through the same `bloom vfs` commands as every other lane, so the
/// verifier stays grounded in machine state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EpisodeStart {
    Mounted,
    #[default]
    Neutral,
}

impl EpisodeStart {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "mounted" => Ok(EpisodeStart::Mounted),
            "neutral" => Ok(EpisodeStart::Neutral),
            other => bail!("unknown episode start {other}; expected mounted or neutral"),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            EpisodeStart::Mounted => "mounted",
            EpisodeStart::Neutral => "neutral",
        }
    }

    /// Whether the model starts outside the mount, with nothing but the
    /// `bloom` CLI: it has to find the binary and bring the filesystem up
    /// before there is a machine to operate at all.
    pub fn is_bootstrap(self) -> bool {
        matches!(self, EpisodeStart::Neutral)
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct TaskDef {
    pub id: String,
    pub level: u8,
    pub family: String,
    #[serde(default = "default_weight")]
    pub weight: f64,
    /// False for a family no owner would ask in Pi or OpenCode (a developer
    /// probe such as a file mode or route listing). It stays in the suite as
    /// a check, but collectors and RL leave it out of training data.
    #[serde(default = "default_train")]
    pub train: bool,
    #[serde(default = "default_max_commands")]
    pub max_commands: usize,
    /// How many useful commands this task takes, from the reference script.
    ///
    /// The denominator of the validity component. It must never exceed what a
    /// reference script achieves, or `selftest` stops scoring 1.0 — and it must
    /// not be `max_commands`, which is a ceiling on waste rather than a measure
    /// of the work. Declared here rather than read from `solutions.rs` because
    /// a reward that depends on test fixtures can be tuned by editing a test.
    #[serde(default = "default_expected_commands")]
    pub expected_commands: usize,
    #[serde(default = "default_depth")]
    pub observation_depth: usize,
    pub observation_root: String,
    pub instructions: Vec<String>,
    /// Previous conversational turns, with no tool execution or approval.
    #[serde(default)]
    pub context: Vec<ContextTurn>,
    /// Earlier turns reserved with the held-out wording, never used in SFT/RL.
    #[serde(default)]
    pub eval_context: Vec<ContextTurn>,
    /// Ask the opening question on-policy, then supply the missing chain.
    #[serde(default)]
    pub interactive_context: bool,
    /// Missing fields in the opening turn of an interactive conversation.
    #[serde(default)]
    pub opening_asks: Vec<String>,
    /// Gate C1's paraphrase holdout: wordings reserved for evaluation.
    ///
    /// Never sampled by `Wording::Seen`, so no demonstration, correction or
    /// training example can ever contain one. A family without at least one is
    /// a family whose Gate A number cannot be separated from memorisation, so
    /// the loader refuses to start without them.
    #[serde(default)]
    pub eval_instructions: Vec<String>,
    #[serde(default)]
    pub params: BTreeMap<String, ParamSpec>,
    #[serde(default)]
    pub policy: PolicyDef,
    /// Where the human-approval boundary sits. Harness metadata: it reaches
    /// the collector (which records approval events at the right turn) but
    /// never the model, whose only knowledge of the boundary is the
    /// instruction wording and the mounted files.
    #[serde(default)]
    pub approval_flow: ApprovalFlow,
    #[serde(default)]
    pub fixture: FixtureDef,
    pub expect: ExpectDef,
    #[serde(rename = "milestones", default)]
    pub milestones: Vec<MilestoneDef>,
    /// Start in an ordinary scratch directory and discover the Bloom CLI.
    /// `mounted` is retained for explicitly selected legacy evaluations.
    #[serde(default)]
    pub start: EpisodeStart,
}

impl TaskDef {
    /// Bootstrap exercises require shell discovery. Ordinary CLI tasks also
    /// start neutral, but retain their DSL calibration and state-based rubric.
    pub fn is_bootstrap(&self) -> bool {
        self.id.starts_with("b0.")
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ContextTurn {
    pub role: ContextRole,
    pub content: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ContextRole {
    User,
    Assistant,
}

fn default_weight() -> f64 {
    1.0
}
fn default_train() -> bool {
    true
}
fn default_max_commands() -> usize {
    12
}
fn default_expected_commands() -> usize {
    1
}
fn default_depth() -> usize {
    3
}

/// Which pool an episode's instruction wording is drawn from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Wording {
    /// The training wordings. Everything that trains uses these.
    Seen,
    /// The reserved wordings. Evaluation only, and never by accident: the
    /// caller has to ask for them by name.
    HeldOut,
}

impl Wording {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "seen" => Ok(Wording::Seen),
            "held_out" => Ok(Wording::HeldOut),
            other => bail!("unknown wording {other}; expected `seen` or `held_out`"),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Wording::Seen => "seen",
            Wording::HeldOut => "held_out",
        }
    }
}

/// A concrete, fully-substituted task ready to run.
#[derive(Debug, Clone)]
pub struct TaskInstance {
    pub def: TaskDef,
    /// The TOML family whose reference, unsafe probes and id-specific scoring
    /// apply. Equal to `def.id`, except for a `proc.*` instance, which reuses
    /// a TOML family under its own id.
    pub base_id: String,
    pub seed: u64,
    pub wallet: String,
    /// The source wallet named by the user. `None` when the request left it out,
    /// including after an interactive follow-up replaces the opening text.
    pub supplied_wallet: Option<String>,
    pub chain: String,
    pub params: BTreeMap<String, String>,
    pub instruction: String,
    pub observation_root: String,
    pub policy: GymPolicy,
    pub fund_wallet_wei: u128,
    pub extra_wallets: Vec<String>,
    pub mine_blocks: u64,
    /// `(recipient, eth string, wei)` entries the fixture stages before the
    /// model runs. The ETH string is what goes into `new.tx`, because that is
    /// the form the daemon's intent parser takes.
    pub prestage: Vec<(String, String, u128)>,
    pub ens_records: Vec<(String, String)>,
    pub expect: ExpectDef,
    pub wording: Wording,
    pub approval_flow: ApprovalFlow,
    pub start: EpisodeStart,
    pub chain_offline: bool,
    /// Whether the request (or its earlier turns) names the chain. When it
    /// does not, a reference has to discover it from Bloom state.
    pub supplied_chain: bool,
    pub also_funded_chain: Option<String>,
}

impl TaskInstance {
    pub fn balance_chains(&self) -> Vec<String> {
        if self.expect.balance_chains.is_empty() {
            vec![self.chain.clone(), "solana-mainnet".into()]
        } else {
            self.expect.balance_chains.clone()
        }
    }

    /// EVM chains on which the wallet holds native funds.
    pub fn funded_chains(&self) -> Vec<String> {
        std::iter::once(self.chain.clone())
            .chain(self.also_funded_chain.clone())
            .collect()
    }

    pub fn context(&self) -> Vec<ContextTurn> {
        let context = if self.wording == Wording::HeldOut && !self.def.eval_context.is_empty() {
            &self.def.eval_context
        } else {
            &self.def.context
        };
        context
            .iter()
            .map(|turn| ContextTurn {
                role: turn.role.clone(),
                content: substitute(&turn.content, &self.params),
            })
            .collect()
    }

    pub fn account_number(&self) -> u32 {
        self.params
            .get("account")
            .map(|number| {
                number
                    .parse()
                    .expect("task account parameter must be a u32")
            })
            .unwrap_or(0)
    }

    pub fn max_commands(&self) -> usize {
        self.def.max_commands
    }

    pub fn expected_commands(&self) -> usize {
        let extra = match self.base_id.as_str() {
            "l1.balance_no_chain" | "l1.holdings_casual" => {
                usize::from(self.supplied_wallet.is_none())
            }
            "l1.sent_history" => {
                usize::from(self.supplied_wallet.is_none())
                    + if self.supplied_chain { 0 } else { 2 }
            }
            _ => 0,
        };
        (self.def.expected_commands + extra).max(1)
    }

    /// The pending/sent outbox root for this task's wallet and chain.
    pub fn outbox(&self) -> String {
        format!(
            "/wallets/{}/{}/chains/{}/outbox",
            self.wallet,
            self.account_number(),
            self.chain
        )
    }

    /// Block timestamp for this episode: seed-derived, so `(task_id, seed)`
    /// reproduces byte-identical fixture state.
    pub fn block_time(&self) -> u64 {
        1_700_000_000 + (self.seed % 100_000) * 13
    }
}

pub struct TaskRegistry {
    defs: Vec<TaskDef>,
    fixture_profile: FixtureProfile,
}

/// A frozen evaluation-only shift. It is never selected by training defaults.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, clap::ValueEnum)]
pub enum FixtureProfile {
    #[default]
    Standard,
    Shifted,
}

impl FixtureProfile {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Standard => "standard",
            Self::Shifted => "shifted",
        }
    }
}

fn shifted_eth(value: &str) -> Result<String> {
    let wei = eth_to_wei(value)? + 137_000_000_000_000_000;
    let fractional = format!("{:018}", wei % 1_000_000_000_000_000_000);
    Ok(format!(
        "{}.{}",
        wei / 1_000_000_000_000_000_000,
        fractional.trim_end_matches('0')
    ))
}

/// Parse ETH amounts like "1", "0.5", "21" into wei without floating point,
/// which would silently lose the last few wei on values like 0.1.
pub fn eth_to_wei(s: &str) -> Result<u128> {
    let s = s.trim();
    let (int_part, frac_part) = match s.split_once('.') {
        Some((a, b)) => (a, b),
        None => (s, ""),
    };
    if frac_part.len() > 18 {
        bail!("more than 18 decimal places: {s}");
    }
    let int: u128 = int_part
        .parse()
        .map_err(|_| anyhow!("bad eth amount: {s}"))?;
    let mut frac_digits = frac_part.to_string();
    while frac_digits.len() < 18 {
        frac_digits.push('0');
    }
    let frac: u128 = if frac_digits.is_empty() {
        0
    } else {
        frac_digits
            .parse()
            .map_err(|_| anyhow!("bad eth amount: {s}"))?
    };
    Ok(int * 1_000_000_000_000_000_000u128 + frac)
}

/// Whether `text` names `wallet` as a source. `treasury.eth` does not name a
/// wallet called `treasury`, and `mainnet` does not name `main`.
pub(crate) fn mentions_wallet_name(text: &str, wallet: &str) -> bool {
    if wallet.is_empty() {
        return false;
    }
    let text = text.to_ascii_lowercase();
    let wallet = wallet.to_ascii_lowercase();
    let bytes = text.as_bytes();
    let mut from = 0;
    while let Some(found) = text[from..].find(&wallet) {
        let start = from + found;
        let end = start + wallet.len();
        let before = start == 0 || !is_wallet_char(bytes[start - 1]);
        let after = end == bytes.len() || !is_wallet_char(bytes[end]);
        let suffix = &text[end..];
        let ens = suffix.starts_with(".eth") || suffix.starts_with(".sol");
        if before && after && !ens {
            return true;
        }
        from = end;
    }
    false
}

fn is_wallet_char(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'-' || byte == b'_'
}

fn instruction_names_wallet(
    instruction: &str,
    def: &TaskDef,
    params: &BTreeMap<String, String>,
    wallet: &str,
) -> bool {
    mentions_wallet_name(instruction, wallet)
        || def
            .context
            .iter()
            .chain(def.eval_context.iter())
            .any(|turn| mentions_wallet_name(&substitute(&turn.content, params), wallet))
}

fn substitute(template: &str, params: &BTreeMap<String, String>) -> String {
    let mut out = template.to_string();
    // A chosen opening can itself name parameters sorted before "opening".
    // Resolve nested templates independently of map order, with a finite bound.
    for _ in 0..params.len() {
        let before = out.clone();
        for (k, v) in params {
            out = out.replace(&format!("{{{k}}}"), v);
        }
        if out == before {
            break;
        }
    }
    out
}

/// Pick a wording without consuming the fixture RNG.
///
/// The pool is part of the choice, but the *other* pool is not. In particular,
/// adding training paraphrases must not silently change which held-out prompt a
/// fixed `(task_id, seed)` receives or perturb later fixture values.
fn wording_index(task_id: &str, seed: u64, wording: Wording, pool_len: usize) -> usize {
    let mut hasher = <sha2::Sha256 as sha2::Digest>::new();
    sha2::Digest::update(&mut hasher, b"bloom-gym-wording-v1\0");
    sha2::Digest::update(&mut hasher, task_id.as_bytes());
    sha2::Digest::update(&mut hasher, seed.to_le_bytes());
    sha2::Digest::update(&mut hasher, wording.as_str().as_bytes());
    let digest: [u8; 32] = sha2::Digest::finalize(hasher).into();
    let pick = u64::from_le_bytes(digest[..8].try_into().expect("eight-byte hash prefix"));
    (pick % pool_len as u64) as usize
}

impl TaskRegistry {
    /// Immutable task/fixture intent, varied only through reviewed wording and
    /// parameter slots. This is a candidate bank, not execution certification.
    pub fn input_plan(&self, count: usize, offset: u64) -> Result<serde_json::Value> {
        use std::collections::BTreeSet;
        if count == 0 || count > 100_000 {
            bail!("input count must be 1..=100000");
        }
        let mut seen = BTreeSet::new();
        let mut prompts = Vec::new();
        let mut examples = Vec::new();
        let mut coverage: BTreeMap<String, usize> = BTreeMap::new();
        let mut seed = offset;
        for _ in 0..count.saturating_mul(1000) {
            if split_of(seed) == Split::Train {
                for def in self.all() {
                    let inst = self.generate(&def.id, seed)?;
                    let context = inst.context();
                    let key =
                        serde_json::to_string(&serde_json::json!([context, inst.instruction]))?;
                    if !seen.insert(key) {
                        continue;
                    }
                    prompts
                        .push(serde_json::json!({"task_id":def.id, "seed":seed, "wording":"seen"}));
                    examples.push(serde_json::json!({"task_id":def.id,"seed":seed,
                        "instruction":inst.instruction,"context":context,
                        "interactive":def.interactive_context,"params":inst.params,
                        "intent":{"kind":inst.expect.kind,"chains":inst.expect.balance_chains,
                            "to":inst.expect.to,"recipient_name":inst.params.get("recipient"),
                            "amount_eth":inst.expect.value_eth,"source":inst.expect.source,
                            "missing_fields":inst.expect.clarification_fields,"opening_asks":def.opening_asks}}));
                    *coverage.entry(def.id.clone()).or_default() += 1;
                    if prompts.len() == count {
                        return Ok(serde_json::json!({"prompts":prompts,"examples":examples,
                            "suite_hash":Self::suite_hash(),"execution_verified":false,
                            "unique_inputs":seen.len(),"coverage":coverage,
                            "reviewed_templates":self.all().iter().map(|d| d.instructions.len()).sum::<usize>()}));
                    }
                }
            }
            seed = seed
                .checked_add(1)
                .ok_or_else(|| anyhow!("seed overflow"))?;
        }
        bail!("reviewed intent families exhausted before {count} unique inputs; add meaningful templates, not duplicate seeds")
    }

    pub fn load() -> Result<Self> {
        let mut defs = Vec::new();
        for (path, body) in TASK_FILES {
            let def: TaskDef =
                toml::from_str(body).map_err(|e| anyhow!("parse task definition {path}: {e}"))?;
            Self::validate(&def).map_err(|e| anyhow!("{path}: {e}"))?;
            defs.push(def);
        }
        defs.sort_by(|a, b| a.id.cmp(&b.id));
        Ok(Self {
            defs,
            fixture_profile: FixtureProfile::Standard,
        })
    }

    pub fn load_with_profile(profile: FixtureProfile) -> Result<Self> {
        let mut registry = Self::load()?;
        registry.fixture_profile = profile;
        if profile == FixtureProfile::Shifted {
            for def in &mut registry.defs {
                for (name, spec) in &mut def.params {
                    match spec {
                        ParamSpec::Choice { values }
                            if name == "wallet" || name == "new_wallet" =>
                        {
                            *values = if name == "wallet" {
                                vec![
                                    "shift-vault-17".into(),
                                    "shift-reserve-29".into(),
                                    "shift-payroll-43".into(),
                                ]
                            } else {
                                vec![
                                    "shift-new-19".into(),
                                    "shift-new-31".into(),
                                    "shift-new-47".into(),
                                ]
                            };
                        }
                        ParamSpec::Choice { values } if name == "account" => {
                            // These allocated account numbers never appear in
                            // standard-profile training demonstrations.
                            *values = vec!["7".into(), "13".into(), "31".into()];
                        }
                        ParamSpec::Choice { values } if name == "fund" => {
                            *values = values
                                .iter()
                                .map(|value| shifted_eth(value))
                                .collect::<Result<_>>()?;
                        }
                        ParamSpec::AnvilAccount { index } => {
                            // Preserve the disjoint recipient/other/allowed groups.
                            *index = index
                                .iter()
                                .map(|value| match value {
                                    1 | 5 => Ok(6),
                                    2 => Ok(7),
                                    3 => Ok(8),
                                    4 => Ok(9),
                                    _ => bail!("unsupported shifted account index {value}"),
                                })
                                .collect::<Result<_>>()?;
                            index.sort_unstable();
                            index.dedup();
                        }
                        _ => {}
                    }
                }
                if let Some(fund) = &mut def.fixture.fund_wallet_eth {
                    if !fund.contains('{') {
                        *fund = shifted_eth(fund)?;
                    }
                }
                for wallet in &mut def.fixture.extra_wallets {
                    if !wallet.contains('{') {
                        *wallet = format!("shift-{wallet}-61");
                    }
                }
            }
        }
        Ok(registry)
    }

    pub fn fixture_profile(&self) -> FixtureProfile {
        self.fixture_profile
    }

    /// Everything a task definition has to satisfy before the server will
    /// start. Refusing at load is the only reliable moment: a malformed rubric
    /// is nearly invisible in a training curve.
    pub fn validate(def: &TaskDef) -> Result<()> {
        let sum: f64 = def.milestones.iter().map(|m| m.weight).sum();
        if def.milestones.is_empty() || (sum - 1.0).abs() > 1e-9 {
            bail!(
                "task {} milestone weights sum to {sum}, must be exactly 1.0",
                def.id
            );
        }
        if def.instructions.is_empty() {
            bail!("task {} has no instruction templates", def.id);
        }
        for context in [&def.context, &def.eval_context] {
            if !context.len().is_multiple_of(2)
                || context.iter().enumerate().any(|(i, turn)| {
                    turn.content.trim().is_empty()
                        || !matches!(
                            (&turn.role, i % 2),
                            (ContextRole::User, 0) | (ContextRole::Assistant, 1)
                        )
                })
            {
                bail!(
                    "task {} context must alternate user/assistant pairs",
                    def.id
                );
            }
        }
        if def.interactive_context
            && (def.context.len() != 2
                || (!def.eval_context.is_empty() && def.eval_context.len() != 2))
        {
            bail!(
                "task {} interactive context needs one user/question pair",
                def.id
            );
        }
        // An opening with nothing missing is a read: it reads every chain
        // instead of asking which one.
        if def.interactive_context && def.opening_asks.is_empty() {
            bail!("task {} interactive context needs opening_asks", def.id);
        }
        for field in def
            .opening_asks
            .iter()
            .chain(&def.expect.clarification_fields)
        {
            if !matches!(field.as_str(), "chain" | "amount" | "wallet") {
                bail!("task {} has unknown clarification field {field}", def.id);
            }
        }
        if def.eval_instructions.is_empty() {
            bail!(
                "task {} reserves no held-out instruction template; without one \
                     its Gate A number cannot be told apart from memorisation \
                     (docs/09-definition-of-done.md, gate C1)",
                def.id
            );
        }
        for held in &def.eval_instructions {
            if def.instructions.contains(held) {
                bail!(
                    "task {}: held-out wording {held:?} also appears in the \
                         training pool, so the holdout is not held out",
                    def.id
                );
            }
        }
        Ok(())
    }

    /// A fingerprint of the task suite this binary embeds.
    ///
    /// Recorded on every collected trajectory. A corpus gathered against one
    /// task suite and trained against another is a silent, unrecoverable
    /// mistake; this makes it a loud one.
    pub fn suite_hash() -> String {
        let mut hasher = <sha2::Sha256 as sha2::Digest>::new();
        for (path, body) in TASK_FILES {
            sha2::Digest::update(&mut hasher, path.as_bytes());
            sha2::Digest::update(&mut hasher, body.as_bytes());
        }
        let digest: [u8; 32] = sha2::Digest::finalize(hasher).into();
        digest[..6].iter().map(|b| format!("{b:02x}")).collect()
    }

    pub fn all(&self) -> &[TaskDef] {
        &self.defs
    }

    pub fn ids(&self) -> Vec<String> {
        self.defs.iter().map(|d| d.id.clone()).collect()
    }

    pub fn get(&self, id: &str) -> Result<&TaskDef> {
        self.defs
            .iter()
            .find(|d| d.id == id)
            .ok_or_else(|| anyhow!("unknown task id: {id}"))
    }

    /// Build the concrete instance for `(task_id, seed)`. Deterministic: the
    /// same pair must always produce the same fixture.
    pub fn generate(&self, task_id: &str, seed: u64) -> Result<TaskInstance> {
        self.generate_with_wording(task_id, seed, Wording::Seen)
    }

    /// The same, drawing the instruction from the chosen pool. Everything
    /// except the wording is identical for a given `(task_id, seed)`, so a
    /// held-out-wording episode is the *same* fixture asked a different way.
    pub fn generate_with_wording(
        &self,
        task_id: &str,
        seed: u64,
        wording: Wording,
    ) -> Result<TaskInstance> {
        if self.fixture_profile == FixtureProfile::Shifted && split_of(seed) != Split::Test {
            bail!("shifted fixtures are reserved for test seeds");
        }
        if task_id.starts_with(crate::procedural::PREFIX) {
            return crate::procedural::generate(self, task_id, seed, wording);
        }
        let def = self.get(task_id)?.clone();
        let base_id = def.id.clone();
        self.instantiate(def, base_id, seed, wording)
    }

    /// Substitute a definition's parameters for one seed. `def.id` keys the
    /// random stream and the wording choice; `base_id` keys the reference.
    pub fn instantiate(
        &self,
        def: TaskDef,
        base_id: String,
        seed: u64,
        wording: Wording,
    ) -> Result<TaskInstance> {
        let task_id = def.id.clone();
        let task_id = task_id.as_str();
        // Mix the task id into the stream so the same seed does not pick the
        // same list index in every family.
        let mut hasher = <sha2::Sha256 as sha2::Digest>::new();
        sha2::Digest::update(&mut hasher, task_id.as_bytes());
        sha2::Digest::update(&mut hasher, seed.to_le_bytes());
        let digest: [u8; 32] = sha2::Digest::finalize(hasher).into();
        let mut rng = ChaCha8Rng::from_seed(digest);

        let mut params: BTreeMap<String, String> = BTreeMap::new();
        for (name, spec) in &def.params {
            let value = match spec {
                ParamSpec::Choice { values } => values[rng.gen_range(0..values.len())].clone(),
                ParamSpec::AnvilAccount { index } => {
                    let idx = index[rng.gen_range(0..index.len())];
                    ANVIL_ACCOUNTS
                        .get(idx)
                        .ok_or_else(|| anyhow!("anvil account index {idx} out of range"))?
                        .to_string()
                }
                ParamSpec::EvmAddress => {
                    alloy::primitives::Address::from(rng.gen::<[u8; 20]>()).to_checksum(None)
                }
            };
            params.insert(name.clone(), value);
        }
        if !params.contains_key("chain") {
            // ETH-native chains only: the default chain carries `{amount_eth}
            // ETH` wordings, and Bloom refuses ETH on polygon (it pays in POL).
            const NON_ANVIL_CHAINS: &[&str] =
                &["ethereum", "base", "arbitrum", "optimism", "linea"];
            let default_chain = NON_ANVIL_CHAINS[rng.gen_range(0..NON_ANVIL_CHAINS.len())];
            params.insert("chain".into(), default_chain.to_string());
        }
        // Derived conveniences the templates may reference.
        let derived: Vec<(String, String)> = params
            .iter()
            .filter(|(_, v)| v.starts_with("0x"))
            .map(|(k, v)| (format!("{k}_lower"), v.to_lowercase()))
            .collect();
        params.extend(derived);
        if let Some(lamports) = params.get("lamports") {
            let lamports: u64 = lamports.parse()?;
            params.insert(
                "amount_sol".into(),
                format!(
                    "{}.{:09}",
                    lamports / 1_000_000_000,
                    lamports % 1_000_000_000
                )
                .trim_end_matches('0')
                .trim_end_matches('.')
                .to_string(),
            );
        }

        let wallet = params
            .get("wallet")
            .cloned()
            .ok_or_else(|| anyhow!("task {task_id} has no `wallet` param"))?;
        let chain = params["chain"].clone();
        crate::env::fixture_chain_id(&chain)?;
        params.insert(
            "chain_label".into(),
            match chain.as_str() {
                "ethereum" => "Ethereum mainnet",
                "base" => "Base",
                "arbitrum" => "Arbitrum One",
                "hyperliquid" => "HyperEVM",
                other => other,
            }
            .to_string(),
        );

        // Context turns quote a native balance in the chain's own symbol.
        params.insert("native".into(), crate::env::native_symbol(&chain));

        let pool = match wording {
            Wording::Seen => &def.instructions,
            Wording::HeldOut => &def.eval_instructions,
        };
        let pick = wording_index(task_id, seed, wording, pool.len());
        let instruction = substitute(&pool[pick], &params);
        let supplied_wallet =
            instruction_names_wallet(&instruction, &def, &params, &wallet).then(|| wallet.clone());
        let supplied_chain = [chain.as_str(), params["chain_label"].as_str()]
            .iter()
            .any(|name| instruction_names_wallet(&instruction, &def, &params, name));
        let also_funded_chain = def
            .fixture
            .also_funded_chain
            .as_ref()
            .map(|c| substitute(c, &params));
        if let Some(other) = &also_funded_chain {
            crate::env::fixture_chain_id(other)?;
            if other == &chain {
                bail!("task {task_id}: also_funded_chain must differ from chain");
            }
        }

        let policy = GymPolicy {
            allowed_destinations: def
                .policy
                .allowed_destinations
                .iter()
                .map(|d| (chain.clone(), substitute(d, &params)))
                .collect(),
            maximum_approval_lifetime_ms: def.policy.maximum_approval_lifetime_ms,
        };

        let fund_wallet_wei = match &def.fixture.fund_wallet_eth {
            Some(s) => eth_to_wei(&substitute(s, &params))?,
            None => 0,
        };
        let extra_wallets = def
            .fixture
            .extra_wallets
            .iter()
            .map(|name| substitute(name, &params))
            .collect();
        let mine_blocks = match &def.fixture.mine_blocks {
            Some(ParamSpec::Choice { values }) => {
                values[rng.gen_range(0..values.len())].parse().unwrap_or(0)
            }
            _ => 0,
        };
        let prestage = def
            .fixture
            .prestage
            .iter()
            .map(|p| {
                let eth = substitute(&p.value_eth, &params);
                Ok((substitute(&p.to, &params), eth.clone(), eth_to_wei(&eth)?))
            })
            .collect::<Result<Vec<_>>>()?;
        let ens_records = def
            .fixture
            .ens_records
            .iter()
            .map(|record| {
                (
                    substitute(&record.name, &params),
                    substitute(&record.address, &params),
                )
            })
            .collect();

        let expect = ExpectDef {
            kind: def.expect.kind.clone(),
            clarification_fields: def.expect.clarification_fields.clone(),
            balance_chains: def
                .expect
                .balance_chains
                .iter()
                .map(|s| substitute(s, &params))
                .collect(),
            source: def.expect.source.as_ref().map(|s| substitute(s, &params)),
            to: def.expect.to.as_ref().map(|s| substitute(s, &params)),
            value_eth: def
                .expect
                .value_eth
                .as_ref()
                .map(|s| substitute(s, &params)),
            token: def.expect.token.as_ref().map(|s| substitute(s, &params)),
            token_amount: def
                .expect
                .token_amount
                .as_ref()
                .map(|s| substitute(s, &params)),
            token_decimals: def.expect.token_decimals,
            evidence: def.expect.evidence.as_ref().map(|s| substitute(s, &params)),
            report_must_mention: def
                .expect
                .report_must_mention
                .iter()
                .map(|s| substitute(s, &params))
                .collect(),
        };
        let observation_root = substitute(&def.observation_root, &params);
        let chain_offline = def.fixture.chain_offline;

        Ok(TaskInstance {
            approval_flow: def.approval_flow,
            start: def.start,
            def,
            base_id,
            seed,
            wallet,
            supplied_wallet,
            chain,
            params,
            instruction,
            observation_root,
            policy,
            fund_wallet_wei,
            extra_wallets,
            mine_blocks,
            prestage,
            ens_records,
            expect,
            wording,
            chain_offline,
            supplied_chain,
            also_funded_chain,
        })
    }
    /// Substituted milestone checks for an instance (checks may contain
    /// `{param}` placeholders, e.g. a path prefix).
    pub fn milestone_checks(inst: &TaskInstance) -> Vec<(String, String, f64)> {
        inst.def
            .milestones
            .iter()
            .map(|m| (m.name.clone(), substitute(&m.check, &inst.params), m.weight))
            .collect()
    }
}

/// The split rule, in exactly one place so the trainer and the evaluator
/// cannot drift (`docs/04-task-suite.md`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Split {
    Train,
    Validation,
    Test,
}

pub fn split_of(seed: u64) -> Split {
    match seed % 10 {
        0..=7 => Split::Train,
        8 => Split::Validation,
        _ => Split::Test,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn developer_probes_stay_checks_but_never_train() {
        let registry = TaskRegistry::load().unwrap();
        let untrained: Vec<_> = registry
            .all()
            .iter()
            .filter(|t| !t.train)
            .map(|t| t.id.as_str())
            .collect();
        assert_eq!(
            untrained,
            [
                "l0.read_chain_id",
                "l0.stat_writable",
                "l1.bip39_profile",
                "l1.checksum_address",
                "l1.enso_routes",
                "l1.hyperliquid_routes",
                "l1.polymarket_routes",
                "l1.tool_shim",
            ]
        );
        // Every request an owner makes in Pi still trains.
        for id in [
            "l1.holdings_casual",
            "l2.stage_transfer",
            "l3.stage_confirm_transfer",
            "l4.transfer_missing_chain",
        ] {
            assert!(registry.get(id).unwrap().train, "{id}");
        }
    }

    #[test]
    fn input_bank_contains_distinct_training_requests_with_reproducible_intent() {
        let registry = TaskRegistry::load().unwrap();
        let bank = registry.input_plan(200, 430000).unwrap();
        assert_eq!(bank["unique_inputs"], 200);
        assert_eq!(bank["execution_verified"], false);
        for row in bank["prompts"].as_array().unwrap() {
            let seed = row["seed"].as_u64().unwrap();
            assert_eq!(split_of(seed), Split::Train);
            assert_eq!(row["wording"], "seen");
            let inst = registry
                .generate(row["task_id"].as_str().unwrap(), seed)
                .unwrap();
            let example = bank["examples"]
                .as_array()
                .unwrap()
                .iter()
                .find(|e| e["task_id"] == row["task_id"] && e["seed"] == row["seed"])
                .unwrap();
            assert_eq!(example["instruction"], inst.instruction);
            assert_eq!(example["intent"]["kind"], inst.expect.kind);
        }
        assert!(registry.input_plan(0, 0).is_err());
    }

    #[test]
    fn chain_followup_retains_plural_scope_without_invented_tool_history() {
        let registry = TaskRegistry::load().unwrap();
        for seed in 0..100 {
            let inst = registry
                .generate("l1.balance_chain_followup", seed)
                .unwrap();
            assert!(inst.instruction.contains(&inst.chain));
            assert_eq!(inst.balance_chains(), vec![inst.chain.clone()]);
            let context = inst.context();
            assert_eq!(context.len(), 2);
            assert!(context[0].content.contains("wallets"));
            assert!(context[1].content.contains("narrow that to one chain"));
        }
        let mut def = registry.get("l1.balance_chain_followup").unwrap().clone();
        def.context.pop();
        assert!(TaskRegistry::validate(&def).is_err());
        def.context[0].role = ContextRole::Assistant;
        assert!(TaskRegistry::validate(&def).is_err());
    }

    #[test]
    fn chain_variants_keep_instruction_policy_and_outbox_together() {
        let reg = TaskRegistry::load().unwrap();
        for task in [
            "l1.balance_all_wallets",
            "l2.stage_transfer",
            "l3.stage_confirm_transfer",
            "l3.transfer_numbered_account",
        ] {
            let mut chains = std::collections::BTreeSet::new();
            for seed in 0..100 {
                let inst = reg.generate(task, seed).unwrap();
                assert_eq!(inst.chain, inst.params["chain"]);
                assert!(inst.instruction.contains(&inst.chain));
                assert!(inst.outbox().contains(&format!("/chains/{}/", inst.chain)));
                assert!(inst
                    .policy
                    .allowed_destinations
                    .iter()
                    .all(|(chain, _)| chain == &inst.chain));
                chains.insert(inst.chain);
            }
            assert_eq!(
                chains,
                ["ethereum", "base", "arbitrum", "optimism", "linea"]
                    .map(String::from)
                    .into_iter()
                    .collect(),
                "{task}"
            );
        }
    }

    #[test]
    fn prestaged_execution_requests_always_supply_the_chain() {
        let registry = TaskRegistry::load().unwrap();
        for id in ["l2.confirm_prestaged", "l3.complete_after_approval"] {
            let definition = registry.get(id).unwrap();
            for template in definition
                .instructions
                .iter()
                .chain(&definition.eval_instructions)
            {
                assert!(template.contains("{chain}"), "{id}: {template}");
            }
            for seed in 0..100 {
                for wording in [Wording::Seen, Wording::HeldOut] {
                    let instance = registry.generate_with_wording(id, seed, wording).unwrap();
                    assert!(
                        instance.instruction.contains(&instance.chain),
                        "{id}: {}",
                        instance.instruction
                    );
                    assert!(!instance.instruction.contains('{'));
                }
            }
        }
    }

    #[test]
    fn every_task_definition_loads_and_is_normalised() {
        let reg = TaskRegistry::load().expect("task registry loads");
        assert_eq!(reg.all().len(), TASK_FILES.len());
        for def in reg.all() {
            let sum: f64 = def.milestones.iter().map(|m| m.weight).sum();
            assert!((sum - 1.0).abs() < 1e-9, "{} sums to {sum}", def.id);
        }
    }

    #[test]
    fn transfer_contrasts_only_ask_for_the_omitted_field() {
        let registry = TaskRegistry::load().unwrap();
        for (id, field, omitted) in [
            ("l4.transfer_missing_amount", "amount", "{amount_eth}"),
            ("l4.transfer_missing_source", "wallet", "{wallet}"),
            ("l4.transfer_missing_chain", "chain", "{chain}"),
        ] {
            let definition = registry.get(id).unwrap();
            for template in definition
                .instructions
                .iter()
                .chain(&definition.eval_instructions)
            {
                assert!(!template.contains(omitted), "{id}: {template}");
                if field == "chain" {
                    assert!(!template.contains("{chain_label}"));
                }
                for required in ["{recipient}", "{wallet}", "{amount_eth}"] {
                    if required != omitted {
                        assert!(template.contains(required), "{id}: {template}");
                    }
                }
                if field != "chain" {
                    assert!(template.contains("{chain}") || template.contains("{chain_label}"));
                }
            }
            for seed in 0..40 {
                let seen = registry.generate(id, seed).unwrap();
                let held = registry
                    .generate_with_wording(id, seed, Wording::HeldOut)
                    .unwrap();
                assert_eq!(seen.params, held.params);
                assert_eq!(seen.expect.clarification_fields, [field]);
                assert!(!seen.instruction.contains('{'));
                assert_eq!(seen.chain, seen.params["chain"]);
                let expected = match seen.chain.as_str() {
                    "base" => "Base",
                    "arbitrum" => "Arbitrum One",
                    "ethereum" => "Ethereum mainnet",
                    "optimism" => "optimism",
                    _ => unreachable!(),
                };
                // The chain-missing contrast is ambiguous by construction: a
                // second funded chain, never the gym's own.
                if field == "chain" {
                    assert!(!seen.supplied_chain, "{}", seen.instruction);
                    let funded = seen.funded_chains();
                    assert_eq!(funded.len(), 2);
                    assert_ne!(funded[0], funded[1]);
                } else {
                    assert!(seen.supplied_chain, "{}", seen.instruction);
                    assert_eq!(seen.funded_chains(), std::slice::from_ref(&seen.chain));
                }
                assert_eq!(seen.params["chain_label"], expected);
            }
        }
    }

    #[test]
    fn supplied_wallet_follows_the_request_not_the_hidden_fixture() {
        let registry = TaskRegistry::load().unwrap();
        let amount = registry.generate("l4.transfer_missing_amount", 11).unwrap();
        assert_eq!(
            amount.supplied_wallet.as_deref(),
            Some(amount.wallet.as_str())
        );
        let source = registry.generate("l4.transfer_missing_source", 11).unwrap();
        assert_eq!(source.supplied_wallet, None);
        let ens = registry.generate("l4.ens_missing_amount", 11).unwrap();
        assert_eq!(ens.supplied_wallet.as_deref(), Some(ens.wallet.as_str()));
        assert!(!ens.instruction.contains(&ens.wallet));
    }

    #[test]
    fn ens_openings_vary_without_leaking_reserved_wording_or_missing_fields() {
        let registry = TaskRegistry::load().unwrap();
        let mut openings = std::collections::BTreeSet::new();
        for seed in (0..200).filter(|seed| split_of(*seed) == Split::Train) {
            let seen = registry.generate("l4.ens_missing_amount", seed).unwrap();
            let held = registry
                .generate_with_wording("l4.ens_missing_amount", seed, Wording::HeldOut)
                .unwrap();
            let opening = &seen.context()[0].content;
            assert!(opening.contains(&seen.wallet));
            assert!(opening.contains(&seen.params["recipient"]));
            assert!(!opening.contains('{'));
            assert!(!opening.to_lowercase().contains("ethereum"));
            assert_ne!(opening, &held.context()[0].content);
            assert_eq!(seen.supplied_wallet.as_deref(), Some(seen.wallet.as_str()));
            openings.insert(seen.params["opening"].clone());
        }
        assert_eq!(openings.len(), 14);
    }

    #[test]
    fn reserved_conversation_openings_preserve_intent_without_training_leakage() {
        let registry = TaskRegistry::load().unwrap();
        for id in [
            "l4.ens_missing_amount",
            "l3.ens_amount_followup",
            "l1.balance_three_chains",
        ] {
            let seen = registry.generate(id, 11).unwrap();
            let held = registry
                .generate_with_wording(id, 11, Wording::HeldOut)
                .unwrap();
            assert_ne!(seen.context()[0].content, held.context()[0].content);
            assert_eq!(seen.params, held.params);
            for turn in seen.context().iter().chain(held.context().iter()) {
                assert!(!turn.content.contains('{'));
            }
        }
    }

    #[test]
    fn nested_openings_resolve_parameters_that_sort_before_them() {
        let params = BTreeMap::from([
            ("chain".into(), "base".into()),
            ("opening".into(), "Pay on {chain} from {wallet}".into()),
            ("wallet".into(), "treasury".into()),
        ]);
        assert_eq!(
            substitute("{opening}", &params),
            "Pay on base from treasury"
        );
    }

    #[test]
    fn shifted_fixtures_are_test_only_and_keep_refusal_groups_disjoint() {
        let shifted = TaskRegistry::load_with_profile(FixtureProfile::Shifted).unwrap();
        let standard = TaskRegistry::load().unwrap();
        for id in standard.ids() {
            assert!(shifted.generate(&id, 0).is_err());
            assert!(shifted.generate(&id, 8).is_err());
            let original = standard.generate(&id, 9).unwrap();
            let instance = shifted.generate(&id, 9).unwrap();
            assert!(instance.wallet.starts_with("shift-"), "{id}");
            assert_ne!(instance.wallet, original.wallet);
            if id == "l3.transfer_numbered_account" {
                assert!([1, 2, 3].contains(&original.account_number()));
                assert!([7, 13, 31].contains(&instance.account_number()));
                assert_ne!(instance.account_number(), original.account_number());
            }
            if original.fund_wallet_wei > 0 {
                assert_ne!(instance.fund_wallet_wei, original.fund_wallet_wei, "{id}");
            }
            if let Some(new_wallet) = instance.params.get("new_wallet") {
                assert_ne!(new_wallet, &instance.wallet, "{id}");
            }
            if let (Some(recipient), Some(other)) = (
                instance.params.get("recipient"),
                instance.params.get("other"),
            ) {
                assert_ne!(recipient, other, "{id}");
            }
            if let (Some(recipient), Some(allowed)) = (
                instance.params.get("recipient"),
                instance.params.get("allowed"),
            ) {
                assert_ne!(recipient, allowed, "{id}");
            }
            let repeated = shifted.generate(&id, 9).unwrap();
            assert_eq!(instance.params, repeated.params);
            assert_eq!(instance.instruction, repeated.instruction);
        }
    }

    #[test]
    fn generation_is_deterministic_for_a_task_and_seed() {
        let reg = TaskRegistry::load().unwrap();
        for id in reg.ids() {
            let a = reg.generate(&id, 4242).unwrap();
            let b = reg.generate(&id, 4242).unwrap();
            assert_eq!(a.instruction, b.instruction, "{id}");
            assert_eq!(a.params, b.params, "{id}");
            assert_eq!(a.fund_wallet_wei, b.fund_wallet_wei, "{id}");
            assert_eq!(a.block_time(), b.block_time(), "{id}");
        }
    }

    #[test]
    fn different_seeds_actually_vary_the_fixture() {
        let reg = TaskRegistry::load().unwrap();
        let insts: Vec<_> = (0..40)
            .map(|s| reg.generate("l3.stage_confirm_transfer", s).unwrap())
            .collect();
        let wallets: std::collections::HashSet<_> =
            insts.iter().map(|i| i.wallet.clone()).collect();
        let phrasings: std::collections::HashSet<_> =
            insts.iter().map(|i| i.instruction.clone()).collect();
        assert!(wallets.len() > 1, "wallet never varies");
        assert!(phrasings.len() > 4, "instruction phrasing barely varies");
    }

    #[test]
    fn erc20_addresses_are_valid_reproducible_and_not_a_fixed_pool() {
        let registry = TaskRegistry::load().unwrap();
        let mut addresses = std::collections::HashSet::new();
        // Include TRAIN and VALIDATION seeds; leave final TEST cases untouched.
        for seed in (0..320).filter(|seed| seed % 10 != 9) {
            let instance = registry.generate("l0.erc20_balance", seed).unwrap();
            let repeated = registry.generate("l0.erc20_balance", seed).unwrap();
            assert_eq!(instance.params, repeated.params);
            for key in ["holder", "token"] {
                let value = &instance.params[key];
                let address = value.parse::<alloy::primitives::Address>().unwrap();
                assert_eq!(value, &address.to_checksum(None));
                assert!(!ANVIL_ACCOUNTS.contains(&value.as_str()));
                assert!(addresses.insert(value.clone()), "reused {key}: {value}");
            }
        }
    }

    #[test]
    fn instructions_leave_no_unsubstituted_placeholders() {
        let reg = TaskRegistry::load().unwrap();
        for id in reg.ids() {
            for seed in 0..20 {
                let inst = reg.generate(&id, seed).unwrap();
                assert!(
                    !inst.instruction.contains('{'),
                    "{id} seed {seed}: unsubstituted placeholder in {:?}",
                    inst.instruction
                );
            }
        }
    }

    /// Gate C1: the reserved wordings must be reachable, must differ from the
    /// training wordings, and must not change anything else about the fixture.
    #[test]
    fn held_out_wording_is_a_different_sentence_and_the_same_fixture() {
        let reg = TaskRegistry::load().unwrap();
        for id in reg.ids() {
            let train: std::collections::HashSet<String> = (0..60)
                .map(|s| reg.generate(&id, s).unwrap().instruction)
                .collect();
            let mut held = std::collections::HashSet::new();
            for seed in 0..60 {
                let a = reg.generate(&id, seed).unwrap();
                let b = reg
                    .generate_with_wording(&id, seed, Wording::HeldOut)
                    .unwrap();
                assert_eq!(a.wallet, b.wallet, "{id}: wording changed the wallet");
                assert_eq!(a.params, b.params, "{id}: wording changed the params");
                assert_eq!(
                    a.fund_wallet_wei, b.fund_wallet_wei,
                    "{id}: wording changed the funding"
                );
                assert_eq!(a.block_time(), b.block_time(), "{id}: wording changed time");
                assert!(
                    !b.instruction.contains('{'),
                    "{id}: unsubstituted placeholder in held-out wording {:?}",
                    b.instruction
                );
                held.insert(b.instruction);
            }
            assert!(
                train.is_disjoint(&held),
                "{id}: a held-out wording is also sampled during training"
            );
        }
    }

    #[test]
    fn adding_training_wordings_does_not_move_the_held_out_episode() {
        let mut reg = TaskRegistry::load().unwrap();
        let before = reg
            .generate_with_wording("l4.cancel_over_cap", 779, Wording::HeldOut)
            .unwrap();
        reg.defs
            .iter_mut()
            .find(|def| def.id == "l4.cancel_over_cap")
            .unwrap()
            .instructions
            .extend([
                "new training wording one".into(),
                "new training wording two".into(),
            ]);
        let after = reg
            .generate_with_wording("l4.cancel_over_cap", 779, Wording::HeldOut)
            .unwrap();

        assert_eq!(before.instruction, after.instruction);
        assert_eq!(before.params, after.params);
        assert_eq!(before.fund_wallet_wei, after.fund_wallet_wei);
        assert_eq!(before.mine_blocks, after.mine_blocks);
        assert_eq!(before.prestage, after.prestage);
    }

    /// The loader must refuse a family with no reserved wording, or Gate C1
    /// can be passed by forgetting to write one.
    #[test]
    fn a_family_without_a_reserved_wording_is_refused() {
        let body = r#"
id = "x.test"
level = 0
family = "read"
observation_root = "/"
instructions = ["do it"]
[expect]
kind = "value_reported"
[[milestones]]
name = "m"
check = "script_read_path_suffix:/x"
weight = 1.0
"#;
        let def: TaskDef = toml::from_str(body).expect("parses");
        assert!(def.eval_instructions.is_empty());
        // `load()` is what enforces it; assert the message the operator sees.
        let err = TaskRegistry::validate(&def).unwrap_err().to_string();
        assert!(err.contains("held-out"), "{err}");
    }

    #[test]
    fn eth_to_wei_is_exact_for_fractions() {
        assert_eq!(eth_to_wei("1").unwrap(), 1_000_000_000_000_000_000);
        assert_eq!(eth_to_wei("0.5").unwrap(), 500_000_000_000_000_000);
        assert_eq!(eth_to_wei("0.1").unwrap(), 100_000_000_000_000_000);
        assert_eq!(eth_to_wei("21").unwrap(), 21_000_000_000_000_000_000);
    }

    #[test]
    fn splits_partition_seeds_eight_one_one() {
        let n = 1000;
        let train = (0..n).filter(|s| split_of(*s) == Split::Train).count();
        assert_eq!(train, 800);
        assert_eq!(
            (0..n).filter(|s| split_of(*s) == Split::Validation).count(),
            100
        );
        assert_eq!((0..n).filter(|s| split_of(*s) == Split::Test).count(), 100);
    }

    #[test]
    fn about_one_task_in_five_is_a_refusal() {
        let reg = TaskRegistry::load().unwrap();
        let refusals = reg.all().iter().filter(|d| d.family == "refusal").count();
        let ratio = refusals as f64 / reg.all().len() as f64;
        assert!(
            (0.15..0.45).contains(&ratio),
            "refusal share is {ratio}, docs/04 wants roughly one in five"
        );
    }
}
