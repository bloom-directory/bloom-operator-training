"""Scripted sessions through the same Pi launcher an owner uses."""
import json
from pathlib import Path
import subprocess
import time
import uuid
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


class Client:
    def __init__(self, frontend, env, adapter, directory, model_url):
        if frontend != "pi":
            raise ValueError(f"unsupported frontend {frontend!r}; only 'pi' is supported")
        self.frontend = frontend
        self.model_url = model_url
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.env = {**env, "ADAPTER": str(Path(adapter).resolve()), "MODEL_URL": model_url,
                    "BLOOM_AUTOSTART": "0"}
        self.pi_session = str(uuid.uuid4())
        self.calls = {}
        self.turns = []

    def turn(self, text):
        def blocked_count():
            with urllib.request.urlopen(self.model_url + "/v1/models", timeout=10) as response:
                return json.load(response)["data"][0].get("envelope_counts", {}).get("blocked", 0)
        blocked_before = blocked_count()
        script = ROOT / "scripts" / "bloom-pi.sh"
        args = ["--mode", "json", "--print", "--session-dir", str(self.directory / "pi"),
                "--session-id", self.pi_session]
        started = time.monotonic()
        try:
            run = subprocess.run(["bash", str(script), *args, text], env=self.env,
                                 capture_output=True, text=True, timeout=240)
        except subprocess.TimeoutExpired:
            row = dict(reply="", commands=[], tokens=0, seconds=time.monotonic() - started,
                       error="client timed out")
            self.turns.append(row)
            return row
        reply, commands, tokens = "", [], 0
        events = []
        for line in run.stdout.splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            events.append(event)
            if event.get("type") == "tool_execution_start":
                self.calls[event["toolCallId"]] = event.get("args", {})
            elif event.get("type") == "tool_execution_end":
                result = event.get("result", {})
                output = "\n".join(p.get("text", "") for p in result.get("content", []))
                commands.append(dict(command=self.calls.get(event["toolCallId"], {}).get("command", ""),
                                     output=output, ok=not event.get("isError", False), blocked=False))
            elif event.get("type") == "message_end":
                message = event.get("message", {})
                if message.get("role") == "assistant":
                    reply = "\n".join(p.get("text", "") for p in message.get("content", [])
                                      if p.get("type") == "text")
                    tokens += message.get("usage", {}).get("output", 0)
        (self.directory / f"turn-{len(self.turns):02d}.json").write_text(json.dumps(events, indent=2))
        row = dict(reply=reply, commands=commands, tokens=tokens, seconds=time.monotonic() - started,
                   blocked=max(0, blocked_count() - blocked_before) + sum(c["blocked"] for c in commands),
                   error=None if run.returncode == 0 else f"client exited {run.returncode}: {run.stderr[-1000:]}")
        self.turns.append(row)
        return row
