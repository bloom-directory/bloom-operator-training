from pathlib import Path
import os
import subprocess
import unittest


class ReleaseLauncher(unittest.TestCase):
    def test_unknown_write_mode_is_refused_before_startup(self):
        script = Path(__file__).resolve().parents[1] / "scripts" / "bloom-opencode.sh"
        result = subprocess.run(["bash", str(script)], capture_output=True, text=True,
                                timeout=5, env={**os.environ, "BLOOM_OPERATOR_MODE": "automatic"})
        self.assertEqual(result.returncode, 64)
        self.assertIn("must be inspection or supervised", result.stderr)
        self.assertNotIn("starting Bloom model server", result.stderr)

    def test_client_overrides_are_refused_before_startup(self):
        script = Path(__file__).resolve().parents[1] / "scripts" / "bloom-opencode.sh"
        for arguments in [["run", "--auto", "read balances"], ["--auto=true"],
                          ["--model", "other/model"], ["-mother/model"],
                          ["--agent=other"], ["run", "--attach=http://example.invalid"],
                          ["attach", "http://example.invalid"], ["run", "--share", "balances"]]:
            with self.subTest(arguments=arguments):
                result = subprocess.run(["bash", str(script), *arguments], capture_output=True,
                                        text=True, timeout=5)
                self.assertEqual(result.returncode, 64, result.stderr)
                self.assertNotIn("starting Bloom model server", result.stderr)


class Launchers(unittest.TestCase):
    def test_pi_refuses_a_reused_server_with_wrong_mode_or_adapter(self):
        self.check_launcher("bloom-pi.sh", "pi", "#!/bin/sh\necho PI_STARTED\n", "PI_STARTED")

    def test_opencode_refuses_a_reused_server_with_wrong_mode_or_adapter(self):
        fake = '#!/bin/sh\n[ "$1" = --version ] && { echo 1.18.16; exit 0; }\necho OPENCODE_STARTED\n'
        self.check_launcher("bloom-opencode.sh", "opencode", fake, "OPENCODE_STARTED")

    def check_launcher(self, script, binary, fake, started):
        import http.server
        import json
        import sys
        import tempfile
        import threading

        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from release_evidence import operator_identity

        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            # Run from an isolated project root so a real pinned OpenCode in
            # the checkout cannot replace this test's fake client.
            (work / "scripts").symlink_to(root / "scripts", target_is_directory=True)
            (work / "trainer").symlink_to(root / "trainer", target_is_directory=True)
            adapter = work / "adapter"
            adapter.mkdir()
            for name in ["adapter_model.safetensors", "tokenizer.json", "tokenizer_config.json"]:
                (adapter / name).write_text("fixture")
            (adapter / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "m"}))
            (adapter / "training-runtime.json").write_text(json.dumps({"base_revision": "a" * 40}))
            (work / binary).write_text(fake)
            (work / binary).chmod(0o755)
            from release_evidence import adapter_identity
            served = {"adapter_identity": adapter_identity(adapter), "operator_identity": operator_identity(),
                      "command_profile": "literal-v1", "decoder": "greedy", "mode": "tools",
                      "watch_weights": False, "allow_bloom_writes": True}

            class Models(http.server.BaseHTTPRequestHandler):
                def do_GET(self):
                    body = json.dumps({"data": [served]}).encode()
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(body)

                def log_message(self, *args):
                    pass

            server = http.server.HTTPServer(("127.0.0.1", 0), Models)
            threading.Thread(target=server.serve_forever, daemon=True).start()
            env = {**os.environ, "PATH": f"{work}:{os.environ['PATH']}", "PY": sys.executable,
                   "MODEL_URL": f"http://127.0.0.1:{server.server_port}", "ADAPTER": str(adapter)}
            try:
                def launch(mode):
                    return subprocess.run(["bash", str(work / "scripts" / script), "run", "hi"],
                                          capture_output=True, text=True, timeout=60,
                                          env={**env, "BLOOM_OPERATOR_MODE": mode})
                supervised = launch("supervised")
                self.assertIn(started, supervised.stdout, supervised.stderr)
                refused = launch("inspection")
                self.assertEqual(refused.returncode, 1)
                self.assertIn("does not serve", refused.stderr)
                served["adapter_identity"] = {"sha256": "other"}
                self.assertIn("does not serve", launch("supervised").stderr)
            finally:
                server.shutdown()
                server.server_close()


class OperatorIdentity(unittest.TestCase):
    def test_scripted_bash_permission_requires_a_development_scope(self):
        from opencode_gate import scripted_dev_bash_allowed
        self.assertFalse(scripted_dev_bash_allowed({}))
        env = dict(BLOOM_OPERATOR_SCRIPTED_DEV="1", BLOOM_TRIAD_DEVELOPER_ROOT="/tmp/operator-test/dev",
                   BLOOM_HOME="/tmp/operator-test/dev/home", BLOOM_RPC_ENDPOINT="unix:/tmp/operator-test/m.sock",
                   BLOOM_TRIAD_DEV_CEREMONY_ORIGIN="http://localhost:28749")
        self.assertTrue(scripted_dev_bash_allowed(env))
        for field, value in [("BLOOM_TRIAD_DEV_CEREMONY_ORIGIN", "http://localhost:18734"),
                             ("BLOOM_HOME", "/home/user/.bloom"),
                             ("BLOOM_RPC_ENDPOINT", "unix:/run/bloom/machine.sock")]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                scripted_dev_bash_allowed({**env, field: value})

    def test_pi_launcher_is_part_of_operator_identity(self):
        import hashlib
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from release_evidence import operator_identity
        script = Path(__file__).resolve().parents[1] / "scripts/bloom-pi.sh"
        sources = operator_identity()["sources"]
        self.assertEqual(sources["scripts/bloom-pi.sh"], hashlib.sha256(script.read_bytes()).hexdigest())
