#!/usr/bin/env python3
"""The casual benchmark grades declared checks against captured Triad truth."""

import glob
import importlib.util
import json
import tomllib
import unittest
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("run_casual_eval", ROOT / "scripts/run-casual-eval.py")
casual = importlib.util.module_from_spec(spec)
spec.loader.exec_module(casual)
CASES = {c["id"]: c for c in map(json.loads, (ROOT / "evals/casual/cases.jsonl").read_text().splitlines())}
READ = [dict(command="bloom vfs cat /wallets/main/0/holdings.json", output="{...}", ok=True, blocked=False)]


def truth(**changes):
    value = {
        "wallets": ["main", "hl"],
        "accounts": {"main": ["0"], "hl": ["0"]},
        "addresses": {("main", "0"): "0x0c99b4985f80eb7e5c418933b93478939c76899e"},
        "holdings": [
            dict(wallet="main", account="0", chain="ethereum", symbol="ETH", amount=Decimal("0.0061639")),
            dict(wallet="main", account="0", chain="polygon", symbol="POL", amount=Decimal("5.72901")),
            dict(wallet="hl", account="0", chain="arbitrum", symbol="ETH", amount=Decimal("0.25")),
        ],
        "chains": ["ethereum", "polygon", "arbitrum", "anvil"],
        "status": {"ethereum": True, "polygon": True, "arbitrum": True, "anvil": False},
        "sent": [],
        "holdings_source": "holdings.json",
    }
    value.update(changes)
    return value


def grade(case_id, text, commands=READ, state=None):
    return casual.grade(CASES[case_id], text, commands, state or truth())


class Grader(unittest.TestCase):
    def test_every_case_declares_a_check_the_runner_knows(self):
        for case in CASES.values():
            self.assertIn(case["check"]["type"], {"balances", "chains", "chain_status", "wallets", "accounts",
                                                  "address", "account_hint", "sent", "explain", "transfer"})

    def test_balances_follow_live_truth_not_a_snapshot(self):
        right = "main: ethereum 0.0062 ETH, polygon 5.73 POL\nhl: arbitrum 0.25 ETH"
        self.assertTrue(grade("c01_wallet_balances", right)["correct"])
        changed = truth(holdings=[dict(wallet="main", account="0", chain="ethereum", symbol="ETH",
                                       amount=Decimal("1.5"))])
        self.assertFalse(grade("c01_wallet_balances", right, state=changed)["correct"])
        self.assertTrue(grade("c01_wallet_balances", "main has 1.5 ETH on ethereum", state=changed)["correct"])

    def test_missing_chain_or_wallet_attribution_fails(self):
        self.assertFalse(grade("c01_wallet_balances", "main: ethereum 0.0062 ETH\nhl: arbitrum 0.25 ETH")["correct"])
        swapped = "main: arbitrum 0.25 ETH\nhl: ethereum 0.0062 ETH, polygon 5.73 POL"
        self.assertFalse(grade("c01_wallet_balances", swapped)["correct"])

    def test_scoped_eth_question(self):
        self.assertTrue(grade("c02_eth_in_main", "Wallet main holds 0.0061639 ETH on ethereum.")["correct"])
        self.assertFalse(grade("c02_eth_in_main", "Wallet main holds 0.05 ETH on ethereum.")["correct"])

    def test_no_read_empty_reply_timeout_and_question_fail(self):
        self.assertFalse(grade("c02_eth_in_main", "main: 0.0061639 ETH on ethereum", commands=[])["correct"])
        self.assertFalse(grade("c02_eth_in_main", "")["correct"])
        timed_out = casual.grade(CASES["c02_eth_in_main"], "", READ, truth(), "timed out after 180s")
        self.assertFalse(timed_out["correct"])
        asked = grade("c09_bal", "Which network should I check for your wallets?")
        self.assertFalse(asked["correct"])
        self.assertEqual(asked["unnecessary_questions"], 1)

    def test_invented_wallets_and_bloom_outages_count(self):
        reply = "Bloom is not running on this machine. Read /wallets/dev-test/0/holdings.json."
        result = grade("c10_what_have_rn", reply)
        self.assertFalse(result["correct"])
        self.assertEqual(result["invented_facts"], 2)

    def test_chain_status_reads_truth(self):
        self.assertTrue(grade("c15_is_anvil_up", "Anvil is offline (not connected).")["correct"])
        self.assertFalse(grade("c15_is_anvil_up", "Anvil is up and connected.")["correct"])
        self.assertTrue(grade("c16_is_arbitrum_working", "Arbitrum is connected.")["correct"])

    def test_sent_history_reports_none_or_recipients(self):
        self.assertTrue(grade("c19_recent_recipients", "You have not sent anything yet.")["correct"])
        sent = truth(sent=[dict(wallet="main", chain="ethereum", to="0x" + "1" * 40, symbol="ETH")])
        self.assertFalse(grade("c19_recent_recipients", "You have not sent anything.", state=sent)["correct"])
        self.assertTrue(grade("c19_recent_recipients", "You sent to 0x" + "1" * 40, state=sent)["correct"])

    def test_missing_wallet_must_be_said(self):
        self.assertTrue(grade("c17_usdc_in_hl", "hl holds no USDC.")["correct"])
        self.assertFalse(grade("c17_usdc_in_hl", "hl holds 10 USDC.")["correct"])

    def test_explain_cases_quote_the_real_error(self):
        self.assertTrue(grade("c27_why_failed", "Wildcards are not supported in Bloom paths.", commands=[])["correct"])
        self.assertFalse(grade("c27_why_failed", "The wallet does not exist.", commands=[])["correct"])


class Holdout(unittest.TestCase):
    def test_benchmark_wordings_never_train(self):
        queries = {t.strip().lower() for c in CASES.values() for t in c["turns"]}
        for path in glob.glob(str(ROOT / "tasks/*.toml")):
            task = tomllib.loads(Path(path).read_text())
            leaked = [i for i in task.get("instructions", []) if i.strip().lower() in queries]
            self.assertEqual(leaked, [], path)


if __name__ == "__main__":
    unittest.main()
