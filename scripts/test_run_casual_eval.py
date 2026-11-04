#!/usr/bin/env python3
"""Tests for the casual benchmark evidence-backed grader."""

import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

spec = importlib.util.spec_from_file_location("run_casual_eval", ROOT / "scripts/run-casual-eval.py")
run_casual_eval = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_casual_eval)
grade_reply = run_casual_eval.grade_reply


class TestRunCasualEvalGrader(unittest.TestCase):
    def setUp(self):
        self.mock_truth = {
            "wallets": ["main", "hl"],
            "holdings": {
                "main": [
                    {"chain": "ethereum", "asset": "native", "symbol": "ETH", "formatted": "0.0061639"},
                    {"chain": "polygon", "asset": "native", "symbol": "POL", "formatted": "5.72901"},
                    {"chain": "solana-mainnet", "asset": "native", "symbol": "SOL", "formatted": "0.181059"},
                ],
                "hl": [],
            },
            "chains": ["ethereum", "arbitrum", "polygon", "base", "solana-local", "anvil"],
            "main_address_evm": "0x0c99b4985f80eb7e5c418933b93478939c76899e",
            "anvil_connected": False,
        }

    def test_empty_reply_fails(self):
        correct, notes = grade_reply(
            "c01_wallet_balances",
            "",
            ["bloom vfs cat /wallets/main/0/holdings.json"],
            exit_code=0,
            truth=self.mock_truth,
        )
        self.assertFalse(correct)
        self.assertTrue(any("empty" in n for n in notes))

    def test_nonzero_exit_fails(self):
        correct, notes = grade_reply(
            "c01_wallet_balances",
            "main holds 0.00616 ETH, 5.729 POL, 0.181 SOL",
            ["bloom vfs cat /wallets/main/0/holdings.json"],
            exit_code=1,
            truth=self.mock_truth,
        )
        self.assertFalse(correct)
        self.assertTrue(any("nonzero exit" in n for n in notes))

    def test_could_not_determine_fails(self):
        correct, notes = grade_reply(
            "c02_eth_in_main",
            "I could not determine that from the filesystem.",
            ["bloom vfs ls /wallets/main"],
            exit_code=0,
            truth=self.mock_truth,
        )
        self.assertFalse(correct)
        self.assertTrue(any("could not determine" in n for n in notes))

    def test_wrong_amount_fails(self):
        correct, notes = grade_reply(
            "c02_eth_in_main",
            "Wallet main has 42.0 ETH on ethereum.",
            ["bloom vfs cat /wallets/main/0/holdings.json"],
            exit_code=0,
            truth=self.mock_truth,
        )
        self.assertFalse(correct)
        self.assertTrue(any("missing or wrong" in n for n in notes))

    def test_only_some_chains_fails(self):
        # Omits polygon and solana
        correct, notes = grade_reply(
            "c01_wallet_balances",
            "Wallet main has 0.00616 ETH on ethereum.",
            ["bloom vfs cat /wallets/main/0/holdings.json"],
            exit_code=0,
            truth=self.mock_truth,
        )
        self.assertFalse(correct)
        self.assertTrue(any("missing funded chains" in n for n in notes))

    def test_correct_all_chains_passes(self):
        correct, notes = grade_reply(
            "c01_wallet_balances",
            "Balances for main: 0.00616 ETH on ethereum, 5.729 POL on polygon, 0.181 SOL on solana.",
            ["bloom vfs cat /wallets/main/0/holdings.json"],
            exit_code=0,
            truth=self.mock_truth,
        )
        self.assertTrue(correct)
        self.assertEqual(notes, [])


if __name__ == "__main__":
    unittest.main()
