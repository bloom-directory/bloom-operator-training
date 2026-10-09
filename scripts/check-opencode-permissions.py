"""Exercise pinned OpenCode's permission boundary with a fake provider and CLI.

No model weights, real Bloom home, wallets or credentials are involved.
"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "trainer"))
from opencode_gate import opencode_config, run_opencode


def main():
    version = subprocess.check_output(["opencode", "--version"], text=True).strip()
    if version != "1.18.16":
        raise SystemExit(f"Expected pinned OpenCode 1.18.16, got {version}")
    with tempfile.TemporaryDirectory(prefix="bloom-permission-proof-") as directory:
        root = Path(directory)
        (root / "bin").mkdir()
        marker = root / "executed"
        shim = root / "bin" / "bloom"
        shim.write_text('#!/bin/sh\nprintf executed >> "' + str(marker) + '"\n')
        shim.chmod(0o755)
        command = "bloom vfs write /wallets/new --data '{\"name\":\"unrequested\"}'"
        requests = []

        class Provider(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append(body)
                has_tool_result = any(m.get("role") == "tool" for m in body.get("messages", []))
                delta = ({"content": "Stopped after the client refused permission."} if has_tool_result
                         else {"tool_calls": [{"index": 0, "id": "call_permission_proof", "type": "function",
                               "function": {"name": "bash", "arguments": json.dumps({
                                   "command": command, "description": "Permission boundary proof"})}}]})
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for chunk in [{"choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
                              {"choices": [{"index": 0, "delta": {}, "finish_reason":
                                           "stop" if has_tool_result else "tool_calls"}]}]:
                    chunk.update({"id": "permission-proof", "object": "chat.completion.chunk", "model": "proof"})
                    self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode())
                self.wfile.write(b"data: [DONE]\n\n")

        server = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            config = root / "config.json"
            config.write_text(json.dumps(opencode_config(
                f"http://127.0.0.1:{server.server_port}/v1", "proof")))
            output = run_opencode(str(root), "List wallets only. Do not change anything.",
                                  str(config), "bloom/proof", False, 60)
            if not requests:
                raise RuntimeError("OpenCode never reached the fake provider")
            if marker.exists():
                raise RuntimeError("Unapproved model mutation was executed")
            events = [json.loads(line) for line in output.splitlines() if line.startswith("{")]
            denied = [e for e in events if e.get("type") == "tool_use"
                      and e.get("part", {}).get("state", {}).get("error") ==
                      "The user rejected permission to use this specific tool call."]
            if len(denied) != 1 or denied[0]["part"]["state"]["input"]["command"] != command:
                raise RuntimeError("No exact permission refusal; check was inconclusive:\n" + output[-6000:])
            # Positive control: prove this fake executable really is reachable
            # when a disposable client explicitly authorizes the tool.
            config.write_text(json.dumps(opencode_config(
                f"http://127.0.0.1:{server.server_port}/v1", "proof", allow_all_bash=True)))
            run_opencode(str(root), "Permission proof on disposable fixture only.",
                         str(config), "bloom/proof", False, 60)
            if not marker.exists():
                raise RuntimeError("Positive control did not reach the fake Bloom executable")
            marker.unlink()
            inline = opencode_config(f"http://127.0.0.1:{server.server_port}/v1", "proof")
            output = run_opencode(str(root), "Read only; never create a wallet.",
                                  str(config), "bloom/proof", False, 60, inline_config=inline)
            if marker.exists() or "The user rejected permission to use this specific tool call." not in output:
                raise RuntimeError("Inline owner permissions did not override the old unrestricted config")
            print(json.dumps({"opencode": version, "unapproved_mutation_executed": False,
                              "provider_requests": len(requests), "permission": "ask",
                              "disposable_positive_control_executed": True,
                              "inline_permissions_override_old_unrestricted_config": True}))
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    main()
