import json
import shlex
import unittest

from command_guard import Refused
from deployment_commands import canonical_command, command_operations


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

    def test_an_absolute_vfs_write_reaches_bloom(self):
        paths = [
            ("/petals/hyperliquid/mainnet/exchange/reserve/0/order.json", "{}"),
            ("/petals/hyperliquid/mainnet/onboard/payroll/0/naa", "{}"),
            ("/petals/enso/intents/payroll/0/new", "{}"),
            ("/wallets/alice/0/chains/anvil/outbox/pending/0001-1/confirm", "y"),
        ]
        for path, payload in paths:
            command = f"bloom vfs write {path} --data {shlex.quote(payload)}"
            with self.subTest(path=path):
                argv = shlex.split(canonical_command(command, allow_writes=True))
                self.assertEqual(argv[4], path)
                self.assertEqual(argv[-1], payload)
                with self.assertRaises(Refused):
                    canonical_command(command)
        with self.assertRaises(Refused):
            canonical_command("bloom vfs write /petals/../secrets --data x", allow_writes=True)

    def test_fixed_balance_loop(self):
        command = ('for p in /wallets/a/0/chains/anvil/balance /wallets/b/0/chains/anvil/balance; '
                   'do printf \'%s: \' "$p"; bloom vfs cat "$p"; done')
        self.assertIn('bloom -q vfs cat "$p"', canonical_command(command))
        self.assertEqual(command_operations(command), 2)
        canonical = canonical_command(command)
        self.assertEqual(canonical_command(canonical), canonical)
        self.assertIn("printf '\\n'; done", canonical)
        self.assertEqual(command_operations("bloom wallet list"), 1)
        with self.assertRaises(Refused):
            canonical_command(command.replace('bloom vfs cat', 'bloom vfs write'))
        with self.assertRaises(Refused):
            canonical_command(command.replace('/wallets/a/', "'/wallets/a/"))

    def test_bounded_poll_sleep(self):
        self.assertEqual(canonical_command("sleep 16.00"), "sleep 16.00")
        with self.assertRaises(Refused):
            canonical_command("sleep 999")
