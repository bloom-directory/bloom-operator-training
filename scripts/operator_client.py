"""Scripted sessions through the same Pi/OpenCode launchers an owner uses."""
import json
from pathlib import Path
import re
import subprocess
import time
import uuid
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
FAILED = re.compile(r"permission denied|not found|no such file|error:|refused", re.I)


class Client:
    def __init__(self, frontend, env, adapter, directory, model_url):
        self.frontend = frontend
        self.model_url = model_url
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.env = {**env, "ADAPTER": str(Path(adapter).resolve()), "MODEL_URL": model_url,
                    "BLOOM_AUTOSTART": "0", "BLOOM_OPERATOR_MODE": "supervised",
                    "BLOOM_OPERATOR_SCRIPTED_DEV": "1",
                    "OPENCODE_DATA_HOME": str(self.directory / "opencode"),
                    "OPENCODE_TMPDIR": str(self.directory / "tmp")}
        self.session = None
        self.pi_session = str(uuid.uuid4())
        self.calls = {}
        self.turns = []

    def turn(self, text):
        def blocked_count():
            with urllib.request.urlopen(self.model_url + "/v1/models", timeout=10) as response:
                return json.load(response)["data"][0].get("envelope_counts", {}).get("blocked", 0)
        blocked_before = blocked_count()
        script = ROOT / "scripts" / f"bloom-{self.frontend}.sh"
        if self.frontend == "opencode":
            args = ["run", "--format", "json"]
            if self.session:
                args += ["--session", self.session]
        else:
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
            self.session = event.get("sessionID") or self.session
            part = event.get("part", {})
            if part.get("type") == "tool" and part.get("tool") == "bash":
                state = part.get("state", {})
                output = str(state.get("output") or state.get("error") or "")
                commands.append(dict(command=state.get("input", {}).get("command", ""),
                    output=output, ok=state.get("status") == "completed" and not FAILED.search(output),
                    blocked=bool(re.search(r"Blocked a command from the local Bloom model|outside the supported|user rejected permission", output, re.I))))
            elif part.get("type") == "text":
                reply = part.get("text", "")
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
            if part.get("type") == "step-finish":
                tokens += part.get("tokens", {}).get("output", 0)
        (self.directory / f"turn-{len(self.turns):02d}.json").write_text(json.dumps(events, indent=2))
        row = dict(reply=reply, commands=commands, tokens=tokens, seconds=time.monotonic() - started,
                   blocked=max(0, blocked_count() - blocked_before) + sum(c["blocked"] for c in commands),
                   error=None if run.returncode == 0 else f"client exited {run.returncode}: {run.stderr[-1000:]}")
        self.turns.append(row)
        return row
