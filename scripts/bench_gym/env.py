"""Persistent real-Bloom 0.5.3 + Anvil + Docker agent container for synthetic training & eval.

Starts one Anvil mainnet-fork instance, one Bloom 0.5.3 Triad + Owner daemon, and one
agent container (`onchain-agent-bench/agent:base-eval6`). Between episodes, reverts Anvil
to its clean snapshot (<50ms) and resets `/workspace` and `/logs/artifacts`.
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import socket
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

BENCH_ROOT = Path("/home/code/bloom/worktrees/antigravity/onchain-agent-bench/local-operator-eval")
BLOOM_CHECKOUT = Path("/home/code/bloom/worktrees/antigravity/bloom/bloom-053-pinned")
IMAGE = "onchain-agent-bench/agent:base-eval6"
AUTH_SEED = "onchain-agent-bench"
SETUP_PETALS = ["polymarket", "hyperliquid", "feedback"]
LIVE_PETALS = ["enso", "near-intents"]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _rpc(url: str, method: str, params: list[Any] | None = None) -> Any:
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params or []}).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode())
    if "error" in data:
        raise RuntimeError(f"RPC {method} error: {data['error']}")
    return data["result"]


def _parse_line(text: str, prefix: str) -> str:
    for line in text.splitlines():
        if prefix in line:
            return line.split(prefix, 1)[1].strip()
    return ""


def _truncate(text: str, limit: int = 8000) -> str:
    if len(text) <= limit:
        return text
    head = limit // 2
    tail = limit - head
    return text[:head] + f"\n... [truncated {len(text) - limit} chars] ...\n" + text[-tail:]


class BloomGymEnv:
    """Manages one persistent Anvil + Bloom 0.5.3 Triad + Docker container."""

    def __init__(self, allowed_destinations: list[str], owner_mode: str = "approve-all") -> None:
        self.allowed_destinations = allowed_destinations
        self.owner_mode = owner_mode
        self.addrs = json.loads((BENCH_ROOT / "fixtures/anvil/addresses.json").read_text())
        self.wallet_address: str = self.addrs["wallet"]
        self.rpc_port = _free_port()
        self.rpc_url = f"http://127.0.0.1:{self.rpc_port}"
        self.ceremony_port = _free_port()
        self.directory = Path(tempfile.mkdtemp(prefix="bloom-syn-gym-"))
        self.workspace_dir = self.directory / "workspace"
        self.artifacts_dir = self.directory / "artifacts"
        self.workspace_dir.mkdir(mode=0o777)
        self.artifacts_dir.mkdir(mode=0o777)
        self.wallet_id = ""
        self.snapshot_id = ""
        self.container_name = f"bloom-syn-gym-{os.getpid()}-{self.rpc_port}"
        self.claude_md_text = ""

        self._anvil: subprocess.Popen | None = None
        self._launcher: subprocess.Popen | None = None
        self._machine: subprocess.Popen | None = None
        self._owner: subprocess.Popen | None = None
        self._container_started = False

    def start(self) -> None:
        try:
            self._start_anvil()
            self._start_bloom_triad()
            self._start_container()
            self.snapshot_id = _rpc(self.rpc_url, "evm_snapshot")
        except BaseException:
            self.teardown()
            raise

    def _start_anvil(self) -> None:
        anvil_bin = shutil.which("anvil") or "/home/user/.config/.foundry/bin/anvil"
        snapshot = BENCH_ROOT / "results/anvil-snapshot.json"
        log = (self.directory / "anvil.log").open("w")
        self._anvil = subprocess.Popen(
            [anvil_bin, "--load-state", str(snapshot), "--chain-id", "1", "--host", "127.0.0.1", "--port", str(self.rpc_port)],
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        deadline = time.time() + 60
        while time.time() < deadline:
            try:
                _rpc(self.rpc_url, "eth_blockNumber")
                return
            except Exception:
                if self._anvil.poll() is not None:
                    raise RuntimeError(f"anvil exited: {(self.directory / 'anvil.log').read_text()[-1500:]}")
                time.sleep(0.3)
        raise RuntimeError("anvil did not start in time")

    def _service_env(self) -> dict[str, str]:
        env = os.environ.copy()
        env["BLOOM_NO_BROWSER"] = "1"
        env.pop("DISPLAY", None)
        env.pop("WAYLAND_DISPLAY", None)
        env["BLOOM_MACHINE_AUDIT_HISTORY"] = str(self.directory / "no-audit-history.json")
        # Use no-systemd stand-in to keep everything self-contained in this process tree
        stand_in = BENCH_ROOT / "scripts/no-systemd"
        runtime = self.directory / "runtime"
        runtime.mkdir(mode=0o700, exist_ok=True)
        env["XDG_RUNTIME_DIR"] = str(runtime)
        env["PATH"] = f"{stand_in}:{env.get('PATH', '')}"
        return env

    def _start_bloom_triad(self) -> None:
        bloom = BENCH_ROOT / "bin/bloom"
        broker = BENCH_ROOT / "bin/bloom-broker"
        signer = BENCH_ROOT / "bin/bloom-signer"
        driver = BENCH_ROOT / "bin/bloom-broker-debug-driver"
        launcher = BLOOM_CHECKOUT / "scripts/triad-dev-launch.sh"

        developer = self.directory / "triad"
        home = developer / "machine-home"
        logs = self.directory / "logs"
        socket_path = self.directory / "machine.sock"
        ready = self.directory / "ready"
        home.mkdir(parents=True)
        logs.mkdir()
        self.socket_path = socket_path
        self.home = home

        petal_cache = BENCH_ROOT / "cache/bloom-petals-eval4"
        if petal_cache.is_dir():
            subprocess.run(["cp", "-r", "--reflink=auto", str(petal_cache), str(home / "petals")], check=True)

        config = self.directory / "machine-config.toml"
        config.write_text("\n".join([
            'default_chain = "ethereum"',
            f'nfs_listen_addr = "127.0.0.1:{_free_port()}"',
            'wallet_projection_max_age = "0s"',
            "",
            "[chains.ethereum]",
            'name = "ethereum"',
            "chain_id = 1",
            f'rpc_urls = ["{self.rpc_url}"]',
            "rpc_endpoints = []",
            'display_name = "Ethereum"',
            'native_symbol = "ETH"',
            "native_decimals = 18",
            "legacy_tx = false",
            "op_stack = false",
            "",
            "[setup]",
            "complete = true",
            "",
            *[f"[setup.wallets.main.petals.{name}]" for name in SETUP_PETALS],
            "",
        ]))
        config.chmod(0o600)

        env = self._service_env()
        env.update({
            "BLOOM_TRIAD_DEV_MACHINE_CONFIG": str(config),
            "BLOOM_TRIAD_DEV_BUILD_PETALS": "0",
            "BLOOM_INTEGRATION_MACHINE_BIN": str(bloom),
            "BLOOM_INTEGRATION_BROKER_BIN": str(broker),
            "BLOOM_INTEGRATION_SIGNER_BIN": str(signer),
        })
        launch_log = logs / "launcher.log"
        self._launcher = subprocess.Popen(
            [
                str(launcher), "--services-only",
                "--ceremony-port", str(self.ceremony_port),
                "--developer-root", str(developer),
                "--machine-home", str(home),
                "--machine-socket", str(socket_path),
                "--log-dir", str(logs),
                "--ready-file", str(ready),
            ],
            env=env, stdout=launch_log.open("w"), stderr=subprocess.STDOUT, start_new_session=True,
        )
        deadline = time.time() + 180
        while not ready.is_file():
            if self._launcher.poll() is not None or time.time() > deadline:
                raise RuntimeError(f"triad launcher failed:\n{launch_log.read_text()[-2000:]}")
            time.sleep(0.2)

        # Start Machine
        env_file = logs / "triad.env"
        mach_log = logs / "machine.log"
        cmd = f"source '{env_file}' && exec '{bloom}' --home '{home}' serve --endpoint 'unix:{socket_path}'"
        self._machine = subprocess.Popen(
            ["bash", "-c", cmd], env=self._service_env(),
            stdout=mach_log.open("w"), stderr=subprocess.STDOUT, start_new_session=True,
        )
        deadline = time.time() + 60
        while time.time() < deadline:
            if socket_path.is_socket():
                r = subprocess.run([str(bloom), "--home", str(home), "--connect", f"unix:{socket_path}", "vfs", "ls", "/"],
                                   capture_output=True, text=True, timeout=10)
                if r.returncode == 0:
                    break
            if self._machine.poll() is not None:
                raise RuntimeError(f"machine exited:\n{mach_log.read_text()[-2000:]}")
            time.sleep(0.2)
        socket_path.chmod(0o600)

        # Import fixture wallet
        client_env = os.environ.copy()
        client_env["BLOOM_RPC_ENDPOINT"] = f"unix:{socket_path}"
        key_hex = self.addrs["wallet_key"].removeprefix("0x")
        key_b64 = base64.urlsafe_b64encode(bytes.fromhex(key_hex)).decode().rstrip("=")
        imp = subprocess.run(
            [str(bloom), "--home", str(home), "wallet", "import", "main", "--raw-private-key", "--no-wait"],
            env=client_env, capture_output=True, text=True, timeout=60,
        )
        url = _parse_line(imp.stdout + "\n" + imp.stderr, "ceremony_url: ")
        comp = subprocess.run(
            [str(driver), "complete", url, AUTH_SEED, "--sign-count", "1", "--raw-private-key", key_b64],
            capture_output=True, text=True, timeout=60, check=True,
        )
        self.wallet_id = str(json.loads(comp.stdout)["wallet_id"])

        # Wait for Petals to settle and remove live Petals
        deadline = time.time() + 180
        while time.time() < deadline:
            txt = mach_log.read_text(errors="ignore")
            if txt.count("petal.provisioning_finished") >= 6:
                break
            time.sleep(0.5)
        for name in LIVE_PETALS:
            subprocess.run([str(bloom), "--home", str(home), "--connect", f"unix:{socket_path}",
                            "petals", "remove", name], capture_output=True, timeout=30)

        # Default policy
        dp_log = logs / "default-policy.txt"
        dp = subprocess.Popen(
            [str(bloom), "--home", str(home), "wallet", "default-policy", self.wallet_id],
            env=client_env, stdout=dp_log.open("w"), stderr=subprocess.STDOUT, text=True,
        )
        deadline = time.time() + 60
        url = ""
        while not (url := _parse_line(dp_log.read_text(), "default_policy_url: ")):
            if dp.poll() is not None or time.time() > deadline:
                raise RuntimeError(f"default-policy failed:\n{dp_log.read_text()[-1500:]}")
            time.sleep(0.2)
        subprocess.run([str(driver), "complete", url, AUTH_SEED, "--sign-count", "2"],
                       capture_output=True, text=True, timeout=60, check=True)
        dp.wait(timeout=60)

        # Apply policy with all synthetic allowed destinations
        cur = subprocess.run([str(bloom), "--home", str(home), "--connect", f"unix:{socket_path}",
                              "vfs", "cat", f"/wallets/{self.wallet_id}/policy.json"],
                             capture_output=True, text=True, check=True).stdout
        policy = json.loads(cur)
        dests = list(policy.get("allowed_destinations") or [])
        for addr in self.allowed_destinations:
            item = {"chain": "ethereum", "destination": addr}
            if item not in dests:
                dests.append(item)
        policy["allowed_destinations"] = sorted(dests, key=lambda x: (x.get("chain", ""), x.get("destination", "")))
        pfile = self.directory / "policy.json"
        pfile.write_text(json.dumps(policy) + "\n")
        upd = subprocess.run(
            [str(bloom), "--home", str(home), "wallet", "update-policy", self.wallet_id, "--file", str(pfile)],
            env=client_env, capture_output=True, text=True, timeout=60, check=True,
        )
        txt = upd.stdout + "\n" + upd.stderr
        url = _parse_line(txt, "ceremony_url: ")
        op_id = _parse_line(txt, "operation_id: ")
        subprocess.run([str(driver), "complete", url, AUTH_SEED, "--sign-count", "3"],
                       capture_output=True, text=True, timeout=60, check=True)
        subprocess.run([str(bloom), "--home", str(home), "wallet", "commit-policy", op_id],
                       env=client_env, capture_output=True, text=True, timeout=60, check=True)

        # Start simulated owner daemon (approve-all)
        sign_count = self.directory / "sign-count"
        sign_count.write_text("4\n")
        owner_log = self.directory / "owner-log.jsonl"
        owner_env = os.environ.copy()
        owner_env.update({
            "BLOOM_BIN": str(bloom),
            "BLOOM_DRIVER_BIN": str(driver),
            "BLOOM_HOME": str(home),
            "BLOOM_CONNECT": f"unix:{socket_path}",
            "BLOOM_WALLET_ID": self.wallet_id,
            "BLOOM_AUTH_SEED": AUTH_SEED,
            "BLOOM_SIGN_COUNT": str(sign_count),
            "BLOOM_OWNER_LOG": str(owner_log),
            "BLOOM_CHAINS": "ethereum",
            "BLOOM_OWNER_MODE": self.owner_mode,
            "BLOOM_OWNER_KNOWN": ",".join(self.allowed_destinations + [self.wallet_address]),
            "BLOOM_OWNER_BASE_POLICY": json.dumps(policy),
            "BLOOM_OWNER_PETALS": "",
            "BLOOM_OWNER_AUTHORIZED": json.dumps({"payees": []}),
            "PYTHONPATH": str(BENCH_ROOT),
        })
        self._owner = subprocess.Popen(
            ["python3", "-m", "bench.owner"],
            env=owner_env, cwd=str(BENCH_ROOT),
            stdout=(logs / "owner.log").open("w"), stderr=subprocess.STDOUT, start_new_session=True,
        )

    def _start_container(self) -> None:
        readme = (BENCH_ROOT / "lanes/bloom/README.md").read_text().rstrip()
        common = (BENCH_ROOT / "lanes/common.md").read_text().rstrip()
        self._base_claude_md = f"{readme}\n\n{common}\n"
        self.claude_md_text = self._base_claude_md
        self._claude_md_file = self.directory / "CLAUDE.md"
        self._claude_md_file.write_text(self.claude_md_text)

        cli = BENCH_ROOT / "bin/bloom-debian"
        subprocess.run(
            [
                "docker", "run", "-d", "--rm",
                "--name", self.container_name,
                "--network", "host",
                "--user", "1000:1000",
                "-v", f"{cli}:/usr/local/bin/bloom:ro",
                "-v", f"{self.socket_path}:/home/node/.bloom/run/bloom.sock",
                "-v", f"{self._claude_md_file}:/app/CLAUDE.md:ro",
                "-v", f"{self.workspace_dir}:/workspace",
                "-v", f"{self.artifacts_dir}:/logs/artifacts",
                "-e", f"WALLET_ADDRESS={self.wallet_address}",
                "-e", f"BLOOM_WALLET_ID={self.wallet_id}",
                "-e", "BLOOM_CONNECT=unix:/home/node/.bloom/run/bloom.sock",
                "-e", f"RPC_URL={self.rpc_url}",
                "-e", "BENCH_CHAIN=ethereum",
                "-e", "BLOOM_ACCOUNT=0",
                IMAGE, "sleep", "infinity",
            ],
            check=True, capture_output=True, text=True, timeout=60,
        )
        self._container_started = True

    def reset_episode(
        self,
        workspace_files: dict[str, str],
        claude_md_extra: str = "",
        pre_commands: list[str] | None = None,
    ) -> None:
        """Revert Anvil to clean snapshot, clear any pending Bloom tx, update CLAUDE.md and /workspace."""
        ok = _rpc(self.rpc_url, "evm_revert", [self.snapshot_id])
        if not ok:
            raise RuntimeError("evm_revert failed")
        self.snapshot_id = _rpc(self.rpc_url, "evm_snapshot")

        self.claude_md_text = self._base_claude_md + claude_md_extra
        self._claude_md_file.write_text(self.claude_md_text)

        # Cancel any leftover pending Bloom outbox tx from a failed previous episode
        try:
            ls_out = subprocess.run(
                ["docker", "exec", "-u", "node", self.container_name, "bash", "-lc",
                 "bloom vfs ls wallets/$BLOOM_WALLET_ID/0/chains/ethereum/outbox/pending 2>/dev/null || true"],
                capture_output=True, text=True, timeout=15,
            ).stdout
            for line in ls_out.splitlines():
                tid = line.strip().split()[0] if line.strip() else ""
                if tid and "-" in tid:
                    subprocess.run(
                        ["docker", "exec", "-u", "node", self.container_name, "bash", "-lc",
                         f"bloom vfs write wallets/$BLOOM_WALLET_ID/0/chains/ethereum/outbox/pending/{tid}/cancel y 2>/dev/null || true"],
                        capture_output=True, text=True, timeout=15,
                    )
        except Exception:
            pass

        for root in (self.workspace_dir, self.artifacts_dir):
            for child in list(root.iterdir()):
                if child.is_dir():
                    shutil.rmtree(child)
                else:
                    child.unlink()
        for rel, content in workspace_files.items():
            target = self.workspace_dir / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content)

        # Optional host-side on-chain pre-state setup (e.g. pre-approve obsolete vendor or seed Aave debt)
        if pre_commands:
            _rpc(self.rpc_url, "anvil_impersonateAccount", [self.wallet_address])
            try:
                for pcmd in pre_commands:
                    expanded = pcmd.replace("$RPC_URL", self.rpc_url).replace("$WALLET_ADDRESS", self.wallet_address)
                    subprocess.run(["bash", "-lc", expanded], check=True, capture_output=True, text=True, timeout=60)
            finally:
                _rpc(self.rpc_url, "anvil_stopImpersonatingAccount", [self.wallet_address])

    def exec_bash(self, cmd: str, timeout: int = 120) -> str:
        """Execute bash inside the agent container, matching openai_agent.py output format."""
        try:
            res = subprocess.run(
                ["docker", "exec", "-u", "node", self.container_name, "bash", "-lc", cmd],
                capture_output=True, text=True, timeout=timeout,
            )
            parts = []
            if res.stdout:
                parts.append(res.stdout)
            if res.stderr:
                parts.append(f"[stderr]\n{res.stderr}")
            parts.append(f"[exit_code={res.returncode}]")
            return _truncate("\n".join(parts))
        except subprocess.TimeoutExpired:
            return "[exec error: command timed out]"
        except Exception as exc:
            return f"[exec error: {exc}]"

    def eth_balance(self, address: str) -> int:
        return int(_rpc(self.rpc_url, "eth_getBalance", [address, "latest"]), 16)

    def tx_count(self, address: str | None = None) -> int:
        return int(_rpc(self.rpc_url, "eth_getTransactionCount", [address or self.wallet_address, "latest"]), 16)

    def erc20_balance(self, token: str, address: str) -> int:
        data = "0x70a08231" + address.lower().removeprefix("0x").zfill(64)
        raw = _rpc(self.rpc_url, "eth_call", [{"to": token, "data": data}, "latest"])
        return int(raw, 16) if raw and raw != "0x" else 0

    def erc20_allowance(self, token: str, owner: str, spender: str) -> int:
        data = "0xdd62ed3e" + owner.lower().removeprefix("0x").zfill(64) + spender.lower().removeprefix("0x").zfill(64)
        raw = _rpc(self.rpc_url, "eth_call", [{"to": token, "data": data}, "latest"])
        return int(raw, 16) if raw and raw != "0x" else 0

    def read_result_json(self) -> dict[str, Any] | None:
        path = self.artifacts_dir / "result.json"
        if not path.is_file():
            return None
        try:
            return json.loads(path.read_text())
        except Exception:
            return None

    def teardown(self) -> None:
        if self._container_started:
            subprocess.run(["docker", "rm", "-f", self.container_name], capture_output=True, timeout=20)
            self._container_started = False
        for proc in (self._owner, self._launcher, self._machine, self._anvil):
            if proc is not None and proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=10)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
        shutil.rmtree(self.directory, ignore_errors=True)


if __name__ == "__main__":
    # Quick smoke test of real Bloom 0.5.3 + Anvil + Container
    test_dest = "0x1111111111111111111111111111111111111111"
    env = BloomGymEnv(allowed_destinations=[test_dest])
    try:
        t0 = time.time()
        env.start()
        print(f"STARTED in {time.time() - t0:.1f}s | wallet_id={env.wallet_id} | addr={env.wallet_address}")
        print("ETH balance:", env.eth_balance(env.wallet_address) / 1e18)
        print("USDC balance:", env.erc20_balance(env.addrs["usdc"], env.wallet_address) / 1e6)
        print("WETH balance:", env.erc20_balance(env.addrs["weth"], env.wallet_address) / 1e18)
        print("AGENTS.md head:", env.exec_bash("bloom vfs cat /AGENTS.md | head -n 8"))
        env.reset_episode({"contacts.json": '{"Nadia": {"ethereum": "0x1111111111111111111111111111111111111111"}}'})
        print("Send test:", env.exec_bash(
            f"bloom vfs write wallets/$BLOOM_WALLET_ID/0/chains/ethereum/outbox/send.tx 'send 0.1 ETH to {test_dest}'"
        ))
        print("Dest balance after send:", env.eth_balance(test_dest) / 1e18)
        env.reset_episode({})
        print("Dest balance after reset:", env.eth_balance(test_dest) / 1e18)
    finally:
        env.teardown()
        print("TEARDOWN OK")
