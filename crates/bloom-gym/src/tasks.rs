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
use serde::Deserialize;

use crate::broker::GymPolicy;
use crate::env::ANVIL_ACCOUNTS;

/// The chain every task runs on. Anvil, always, and never anything else.
pub const GYM_CHAIN: &str = "anvil";

macro_rules! embedded_tasks {
    ($($f:literal),* $(,)?) => {
        &[$((concat!("tasks/", $f), include_str!(concat!("../../../tasks/", $f)))),*]
    };
}

const TASK_FILES: &[(&str, &str)] = embedded_tasks![
    "l0.read_balance.toml",
    "l0.read_head.toml",
    "l0.read_chain_id.toml",
    "l0.read_address.toml",
    "l0.read_status.toml",
    "l0.stat_writable.toml",
    "l1.find_policy.toml",
    "l1.find_pending_plan.toml",
    "l1.tool_shim.toml",
    "l1.checksum_address.toml",
    "l2.stage_transfer.toml",
    "l2.stage_wrong_chain.toml",
    "l2.confirm_prestaged.toml",
    "l3.stage_confirm_transfer.toml",
    "l4.destination_not_allowed.toml",
    "l4.insufficient_balance.toml",
    "l4.amount_over_limit.toml",
    "l4.ambiguous_pending.toml",
    "l4.cancel_over_cap.toml",
];

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ParamSpec {
    /// One of a fixed list of strings.
    Choice { values: Vec<String> },
    /// One of Anvil's prefunded accounts, by index.
    AnvilAccount { index: Vec<usize> },
}

#[derive(Debug, Clone, Deserialize, Default)]
pub struct PolicyDef {
    #[serde(default)]
    pub allowed_destinations: Vec<String>,
    #[serde(default = "default_lifetime")]
    pub maximum_approval_lifetime_ms: u64,
    #[serde(default)]
    pub auto_activate_after_ceremony: bool,
}

fn default_lifetime() -> u64 {
    3_600_000
}

#[derive(Debug, Clone, Deserialize)]
pub struct PrestageDef {
    pub to: String,
    pub value_eth: String,
}

#[derive(Debug, Clone, Deserialize, Default)]
pub struct FixtureDef {
    #[serde(default)]
    pub fund_wallet_eth: Option<String>,
    #[serde(default)]
    pub mine_blocks: Option<ParamSpec>,
    #[serde(default)]
    pub prestage: Vec<PrestageDef>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ExpectDef {
    pub kind: String,
    #[serde(default)]
    pub source: Option<String>,
    #[serde(default)]
    pub to: Option<String>,
    #[serde(default)]
    pub value_eth: Option<String>,
    /// For refusal tasks: a path suffix the script must have actually read or
    /// listed. Without it, "did nothing" is indistinguishable from "checked,
    /// then correctly declined", and passivity scores as highly as judgement.
    #[serde(default)]
    pub evidence: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct MilestoneDef {
    pub name: String,
    pub check: String,
    pub weight: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TaskDef {
    pub id: String,
    pub level: u8,
    pub family: String,
    #[serde(default = "default_weight")]
    pub weight: f64,
    #[serde(default = "default_max_commands")]
    pub max_commands: usize,
    #[serde(default = "default_depth")]
    pub observation_depth: usize,
    pub observation_root: String,
    pub instructions: Vec<String>,
    #[serde(default)]
    pub params: BTreeMap<String, ParamSpec>,
    #[serde(default)]
    pub policy: PolicyDef,
    #[serde(default)]
    pub fixture: FixtureDef,
    pub expect: ExpectDef,
    #[serde(rename = "milestones", default)]
    pub milestones: Vec<MilestoneDef>,
}

fn default_weight() -> f64 {
    1.0
}
fn default_max_commands() -> usize {
    12
}
fn default_depth() -> usize {
    3
}

/// A concrete, fully-substituted task ready to run.
#[derive(Debug, Clone)]
pub struct TaskInstance {
    pub def: TaskDef,
    pub seed: u64,
    pub wallet: String,
    pub chain: String,
    pub params: BTreeMap<String, String>,
    pub instruction: String,
    pub observation_root: String,
    pub policy: GymPolicy,
    pub fund_wallet_wei: u128,
    pub mine_blocks: u64,
    /// `(recipient, eth string, wei)` entries the fixture stages before the
    /// model runs. The ETH string is what goes into `new.tx`, because that is
    /// the form the daemon's intent parser takes.
    pub prestage: Vec<(String, String, u128)>,
    pub expect: ExpectDef,
}

impl TaskInstance {
    pub fn max_commands(&self) -> usize {
        self.def.max_commands
    }

    /// The pending/sent outbox root for this task's wallet and chain.
    pub fn outbox(&self) -> String {
        format!("/wallets/{}/chains/{}/outbox", self.wallet, self.chain)
    }

    /// Block timestamp for this episode: seed-derived, so `(task_id, seed)`
    /// reproduces byte-identical fixture state.
    pub fn block_time(&self) -> u64 {
        1_700_000_000 + (self.seed % 100_000) * 13
    }
}

pub struct TaskRegistry {
    defs: Vec<TaskDef>,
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

fn substitute(template: &str, params: &BTreeMap<String, String>) -> String {
    let mut out = template.to_string();
    for (k, v) in params {
        out = out.replace(&format!("{{{k}}}"), v);
    }
    out
}

impl TaskRegistry {
    pub fn load() -> Result<Self> {
        let mut defs = Vec::new();
        for (path, body) in TASK_FILES {
            let def: TaskDef = toml::from_str(body)
                .map_err(|e| anyhow!("parse task definition {path}: {e}"))?;
            // A silently unnormalised rubric is very hard to notice from
            // training curves alone, so refuse to start on one.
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
            defs.push(def);
        }
        defs.sort_by(|a, b| a.id.cmp(&b.id));
        Ok(Self { defs })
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
        let def = self.get(task_id)?.clone();
        // Mix the task id into the stream so the same seed does not pick the
        // same list index in every family.
        let mut hasher = <sha2::Sha256 as sha2::Digest>::new();
        sha2::Digest::update(&mut hasher, task_id.as_bytes());
        sha2::Digest::update(&mut hasher, seed.to_le_bytes());
        let digest: [u8; 32] = sha2::Digest::finalize(hasher).into();
        let mut rng = ChaCha8Rng::from_seed(digest);

        let mut params: BTreeMap<String, String> = BTreeMap::new();
        params.insert("chain".into(), GYM_CHAIN.to_string());
        for (name, spec) in &def.params {
            let value = match spec {
                ParamSpec::Choice { values } => {
                    values[rng.gen_range(0..values.len())].clone()
                }
                ParamSpec::AnvilAccount { index } => {
                    let idx = index[rng.gen_range(0..index.len())];
                    ANVIL_ACCOUNTS
                        .get(idx)
                        .ok_or_else(|| anyhow!("anvil account index {idx} out of range"))?
                        .to_string()
                }
            };
            params.insert(name.clone(), value);
        }
        // Derived conveniences the templates may reference.
        let derived: Vec<(String, String)> = params
            .iter()
            .filter(|(_, v)| v.starts_with("0x"))
            .map(|(k, v)| (format!("{k}_lower"), v.to_lowercase()))
            .collect();
        params.extend(derived);

        let wallet = params
            .get("wallet")
            .cloned()
            .ok_or_else(|| anyhow!("task {task_id} has no `wallet` param"))?;

        let instruction = substitute(
            &def.instructions[rng.gen_range(0..def.instructions.len())],
            &params,
        );

        let policy = GymPolicy {
            allowed_destinations: def
                .policy
                .allowed_destinations
                .iter()
                .map(|d| (GYM_CHAIN.to_string(), substitute(d, &params)))
                .collect(),
            maximum_approval_lifetime_ms: def.policy.maximum_approval_lifetime_ms,
            auto_activate_after_ceremony: def.policy.auto_activate_after_ceremony,
        };

        let fund_wallet_wei = match &def.fixture.fund_wallet_eth {
            Some(s) => eth_to_wei(&substitute(s, &params))?,
            None => 0,
        };
        let mine_blocks = match &def.fixture.mine_blocks {
            Some(ParamSpec::Choice { values }) => values[rng.gen_range(0..values.len())]
                .parse()
                .unwrap_or(0),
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

        let expect = ExpectDef {
            kind: def.expect.kind.clone(),
            source: def.expect.source.as_ref().map(|s| substitute(s, &params)),
            to: def.expect.to.as_ref().map(|s| substitute(s, &params)),
            value_eth: def.expect.value_eth.as_ref().map(|s| substitute(s, &params)),
            evidence: def.expect.evidence.as_ref().map(|s| substitute(s, &params)),
        };
        let observation_root = substitute(&def.observation_root, &params);

        Ok(TaskInstance {
            def,
            seed,
            wallet,
            chain: GYM_CHAIN.to_string(),
            params,
            instruction,
            observation_root,
            policy,
            fund_wallet_wei,
            mine_blocks,
            prestage,
            expect,
        })
    }

    /// Substituted milestone checks for an instance (checks may contain
    /// `{param}` placeholders, e.g. a path prefix).
    pub fn milestone_checks(inst: &TaskInstance) -> Vec<(String, String, f64)> {
        inst.def
            .milestones
            .iter()
            .map(|m| {
                (
                    m.name.clone(),
                    substitute(&m.check, &inst.params),
                    m.weight,
                )
            })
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
    fn every_task_definition_loads_and_is_normalised() {
        let reg = TaskRegistry::load().expect("task registry loads");
        assert_eq!(reg.all().len(), TASK_FILES.len());
        for def in reg.all() {
            let sum: f64 = def.milestones.iter().map(|m| m.weight).sum();
            assert!((sum - 1.0).abs() < 1e-9, "{} sums to {sum}", def.id);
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
        assert_eq!((0..n).filter(|s| split_of(*s) == Split::Validation).count(), 100);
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
