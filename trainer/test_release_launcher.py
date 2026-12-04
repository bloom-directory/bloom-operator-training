from pathlib import Path
import os
import subprocess
import unittest


class Launchers(unittest.TestCase):
    def test_pi_refuses_a_reused_server_without_writes_or_with_another_adapter(self):
        self.check_launcher("bloom-pi.sh", "pi", "#!/bin/sh\necho PI_STARTED\n", "PI_STARTED")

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
                def launch():
                    return subprocess.run(["bash", str(work / "scripts" / script), "run", "hi"],
                                          capture_output=True, text=True, timeout=60, env=env)
                accepted = launch()
                self.assertIn(started, accepted.stdout, accepted.stderr)
                served["allow_bloom_writes"] = False
                refused = launch()
                self.assertEqual(refused.returncode, 1)
                self.assertIn("does not serve", refused.stderr)
                served["allow_bloom_writes"] = True
                served["adapter_identity"] = {"sha256": "other"}
                self.assertIn("does not serve", launch().stderr)
            finally:
                server.shutdown()
                server.server_close()


class OperatorIdentity(unittest.TestCase):
    def test_pi_launcher_is_part_of_operator_identity(self):
        import hashlib
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from release_evidence import operator_identity
        script = Path(__file__).resolve().parents[1] / "scripts/bloom-pi.sh"
        sources = operator_identity()["sources"]
        self.assertEqual(sources["scripts/bloom-pi.sh"], hashlib.sha256(script.read_bytes()).hexdigest())
