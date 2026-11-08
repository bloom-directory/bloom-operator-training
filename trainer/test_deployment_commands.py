import json
import shlex
import unittest
import subprocess
import tempfile
from pathlib import Path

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

    def test_short_help_flag_is_supported_without_extra_shell_syntax(self):
        for command in ("bloom -h", "bloom -q -h"):
            self.assertEqual(canonical_command(command), "bloom -q -h")
            self.assertEqual(canonical_command(command, allow_writes=True), "bloom -q -h")
        with self.assertRaises(Refused):
            canonical_command("bloom -h; id", allow_writes=True)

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
        self.assertIn("|| printf 'unknown'", canonical)
        self.assertEqual(command_operations("bloom wallet list"), 1)
        with self.assertRaises(Refused):
            canonical_command(command.replace('bloom vfs cat', 'bloom vfs write'))
        with self.assertRaises(Refused):
            canonical_command(command.replace('/wallets/a/', "'/wallets/a/"))
        for fallback in ["printf '0 ETH'", "touch /tmp/unrequested", "bloom vfs write /wallets/new --data x"]:
            with self.subTest(fallback=fallback), self.assertRaises(Refused):
                canonical_command(canonical.replace("printf 'unknown'", fallback), allow_writes=True)

    def test_batch_preserves_zero_and_marks_each_failed_read(self):
        paths = [f"/wallets/{name}/0/chains/anvil/balance" for name in ("a", "b", "c")]
        command = canonical_command(
            "for p in " + " ".join(paths)
            + "; do printf '%s: ' \"$p\"; bloom vfs cat \"$p\"; done")
        with tempfile.TemporaryDirectory() as temporary:
            binary = Path(temporary) / "bloom"
            binary.write_text(
                "#!/bin/sh\ncase \"$4\" in\n"
                " */a/*) printf '7 ETH\\n' ;;\n"
                " */b/*) printf '0 ETH\\n' ;;\n"
                " *) printf 'fixture RPC unavailable\\n' >&2; exit 1 ;;\nesac\n")
            binary.chmod(0o700)
            result = subprocess.run(
                ["/bin/bash", "-c", command], env={"PATH": temporary + ":/usr/bin:/bin"},
                capture_output=True, text=True, check=True)
        rows = [line for line in result.stdout.splitlines() if line]
        self.assertEqual(rows, [f"{paths[0]}: 7 ETH", f"{paths[1]}: 0 ETH",
                                f"{paths[2]}: unknown"])
        self.assertEqual(result.stderr, "fixture RPC unavailable\n")
        self.assertEqual(command_operations(command), 3)
        self.assertEqual(canonical_command(command), command)

    def test_bounded_poll_sleep(self):
        self.assertEqual(canonical_command("sleep 16.00"), "sleep 16.00")
        with self.assertRaises(Refused):
            canonical_command("sleep 999")

    def test_petals_ls_and_loop_subpath(self):
        self.assertEqual(canonical_command("bloom petals ls"), "bloom -q petals ls")
        self.assertEqual(canonical_command("bloom petals list"), "bloom -q petals list")
        subpath_cmd = (
            'for p in /wallets/a/0/chains/anvil /wallets/b/0/chains/base; '
            'do printf \'%s: \' "$p"; bloom vfs cat "$p/balance"; done'
        )
        canonical = canonical_command(subpath_cmd)
        self.assertIn('bloom -q vfs cat "$p/balance"', canonical)
        self.assertEqual(command_operations(subpath_cmd), 2)

        # Wildcards rejected
        with self.assertRaises(Refused) as ctx:
            canonical_command('for p in /wallets/a/0/chains/*; do printf \'%s: \' "$p"; bloom vfs cat "$p/balance"; done')
        self.assertIn("wildcards are not supported", str(ctx.exception))

        # Direct loop passed to bloom CLI rejected
        with self.assertRaises(Refused) as ctx:
            canonical_command("bloom -q 'for p in /wallets/a/0/chains/anvil; do bloom vfs cat \"$p\"; done'")
        self.assertIn("shell loops must be run directly", str(ctx.exception))

    def test_vfs_path_with_spaces_suggests_parent_ls(self):
        expected_msg = 'VFS paths contain no spaces; did you mean one path? Run "bloom vfs ls <parent>" to see exact names.'
        for cmd in [
            "bloom -q vfs ls /wallets/0/address book",
            "bloom -q vfs ls /wallets/0/address book/records",
            "bloom -q vfs ls /wallets/main/0/address book/records",
            "bloom vfs cat /wallets/0/address book",
            "bloom vfs stat /wallets/0/address book",
        ]:
            with self.subTest(command=cmd):
                with self.assertRaises(Refused) as ctx:
                    canonical_command(cmd, allow_writes=True)
                self.assertEqual(str(ctx.exception), expected_msg)

    def test_wildcard_refusal_suggests_list_parent(self):
        with self.assertRaises(Refused) as ctx:
            canonical_command("bloom vfs cat /wallets/*/balance", allow_writes=True)
        self.assertIn("wildcards are not supported in Bloom VFS paths; list parent directory first to discover exact paths.", str(ctx.exception))
        self.assertNotIn("holdings.json", str(ctx.exception))

    def test_generic_refusal_lists_accepted_forms(self):
        with self.assertRaises(Refused) as ctx:
            canonical_command("bloom unknown_subcommand", allow_writes=True)
        msg = str(ctx.exception)
        self.assertIn("bloom vfs ls|cat|stat <path>", msg)
        self.assertIn("bloom wallet list", msg)
        self.assertIn("bloom status", msg)
        self.assertIn("the inspection loop", msg)
        self.assertNotIn("outside the supported surface", msg)
