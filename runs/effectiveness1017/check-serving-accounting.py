"""Check real OpenCode's streaming usage parsing with a CPU-only protocol fixture."""
import importlib.util
import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import threading
import time

root = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out", default="opencode-accounting-check")
parser.add_argument("--current-source", action="store_true")
parser.add_argument("--server-source", type=Path)
args = parser.parse_args()
private = root / "trainer" if args.current_source else Path(__file__).parent / "serving-fix"
sys.path.insert(0, str(root / "trainer"))
sys.path.insert(0, str(private))

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module

load("policies", private / "policies.py")
gate = load("opencode_gate", private / "opencode_gate.py")
server = load("serving_accounting_candidate", args.server_source or (root / "scripts/serve-openai.py" if args.current_source else private / "serve-openai.py"))
server.ROOT = root
import torch
import uvicorn

class Encoded(dict):
    input_ids = torch.ones((1, 17), dtype=torch.long)
    def __init__(self):
        super().__init__(input_ids=self.input_ids)
    def to(self, device):
        return self

captured = []

class Tokenizer:
    eos_token_id = pad_token_id = 2
    def apply_chat_template(self, *args, **kwargs):
        captured.append(dict(messages=args[0], tools=kwargs.get("tools")))
        return "synthetic protocol prompt"
    def __call__(self, *args, **kwargs):
        return Encoded()
    def decode(self, *args, **kwargs):
        return "Context accounting check completed."

class Model:
    def generate(self, **kwargs):
        return torch.ones((1, 20), dtype=torch.long)

server.state.update(tok=Tokenizer(), model=Model(), device="cpu", mode="tools",
                    strict_frames=True, allow_bloom_writes=True)
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
out = Path(__file__).parent / args.out
out.mkdir(exist_ok=False)
for name in ("data", "config", "state", "tmp", "project"):
    (out / name).mkdir()
app = uvicorn.Server(uvicorn.Config(server.app, host="127.0.0.1", port=port, log_level="warning"))
thread = threading.Thread(target=app.run, daemon=True)
thread.start()
for _ in range(150):
    if app.started:
        break
    time.sleep(.1)
else:
    raise RuntimeError("Protocol fixture did not become healthy")
env = dict(os.environ)
env.update(OPENCODE_CONFIG_CONTENT=json.dumps(gate.opencode_config(
    f"http://127.0.0.1:{port}/v1", "bloom-student")),
    OPENCODE_DISABLE_CLAUDE_CODE_PROMPT="1", TMPDIR=str(out / "tmp"),
    XDG_DATA_HOME=str(out / "data"), XDG_CONFIG_HOME=str(out / "config"),
    XDG_STATE_HOME=str(out / "state"))
child = subprocess.Popen(["/home/user/.opencode/bin/opencode", "--pure", "run",
    "--format", "json", "--agent", "bloom", "Say that the context accounting check completed."],
    cwd=out / "project", env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    text=True, start_new_session=True)
try:
    stdout, stderr = child.communicate(timeout=45)
finally:
    if child.poll() is None:
        os.killpg(child.pid, signal.SIGTERM)
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
    app.should_exit = True
    thread.join(timeout=5)
(out / "events.jsonl").write_text(stdout)
(out / "stderr.log").write_text(stderr)
(out / "requests.json").write_text(json.dumps(captured, indent=2) + "\n")
events = [json.loads(line) for line in stdout.splitlines() if line.startswith("{")]
finishes = [row for row in events if row.get("type") == "step_finish"]
result = dict(exit_code=child.returncode, finishes=finishes,
    scope="Protocol fixture only: synthetic token counts, no trained weights or Bloom operations")
(out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2), flush=True)
if child.returncode or not finishes:
    raise RuntimeError("OpenCode did not complete the protocol check")
tokens = finishes[-1]["part"]["tokens"]
if tokens["input"] != 17 or tokens["output"] != 3:
    raise RuntimeError(f"OpenCode lost the server's token usage: {tokens}")
