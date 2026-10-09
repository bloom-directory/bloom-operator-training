import json
import shlex
import unittest

from command_guard import Refused
from deployment_commands import canonical_command


class DeploymentCommands(unittest.TestCase):
    def test_read_inspection(self):
        self.assertEqual(canonical_command("bloom vfs cat /wallets"),
                         "bloom -q vfs cat /wallets")
        self.assertEqual(canonical_command("bloom wallet --help"), "bloom -q wallet --help")

    def test_shell_and_native_escape_refused(self):
        for command in ["bloom status; id", "bloom status > /tmp/x", "env bloom status",
                        "bloom rpc foo", "bloom petals install malicious", "cat /etc/passwd",
                        "bloom vfs cat /wallets/../secrets", "bloom --endpoint evil status",
                        "bloom status $(id)", "bloom status | bash", "bloom wallet import --seed"]:
            with self.subTest(command=command), self.assertRaises(Refused):
                canonical_command(command, allow_writes=True)

    def test_writes_require_explicit_profile(self):
        command = "bloom vfs write /wallets/new --data '{\"name\":\"reserve\"}'"
        with self.assertRaises(Refused):
            canonical_command(command)
        self.assertEqual(shlex.split(canonical_command(command, allow_writes=True))[3:],
                         shlex.split(command)[2:])

    def test_payload_is_literal_and_unchanged(self):
        payload = json.dumps({"memo": "bloom status; $(id) `id`", "name": "reserve"})
        command = shlex.join(["bloom", "vfs", "write", "/wallets/new", "--data", payload])
        result = canonical_command(command, allow_writes=True)
        self.assertEqual(shlex.split(result)[-1], payload)

    def test_petal_order_requires_an_explicit_canonical_account(self):
        for network in ["mainnet", "testnet"]:
            for account in ["0", "1", "12"]:
                command = f"bloom vfs write /petals/hyperliquid/{network}/exchange/reserve/{account}/order.json --data '{{}}'"
                self.assertEqual(shlex.split(canonical_command(command, allow_writes=True))[-1], "{}")
                with self.assertRaises(Refused):
                    canonical_command(command)
        for route in ["reserve/order.json", "reserve/01/order.json", "reserve/-1/order.json"]:
            with self.assertRaises(Refused):
                canonical_command(f"bloom vfs write /petals/hyperliquid/mainnet/exchange/{route} --data '{{}}'", allow_writes=True)

    def test_fixed_balance_loop(self):
        command = ('for p in /wallets/a/0/chains/anvil/balance /wallets/b/0/chains/anvil/balance; '
                   'do printf \'%s: \' "$p"; bloom vfs cat "$p"; done')
        self.assertIn('bloom -q vfs cat "$p"', canonical_command(command))
        with self.assertRaises(Refused):
            canonical_command(command.replace('bloom vfs cat', 'bloom vfs write'))
        with self.assertRaises(Refused):
            canonical_command(command.replace('/wallets/a/', "'/wallets/a/"))

    def test_bounded_poll_sleep(self):
        self.assertEqual(canonical_command("sleep 16.00"), "sleep 16.00")
        with self.assertRaises(Refused):
            canonical_command("sleep 999")
