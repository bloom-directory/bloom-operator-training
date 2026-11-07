"""Disposable, local-only fixture and scripted owner for operator evaluations.

Never import this into the model server. The model receives ordinary Bloom
tools; only the evaluator may complete the explicitly requested test ceremony.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import time
import tomllib
from types import SimpleNamespace
from urllib.parse import urlsplit
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
RECIPIENT = "0x000000000000000000000000000000000000dEaD"
CHAINS = {"ethereum": (1, 28751), "base": (8453, 28752), "polygon": (137, 28753)}
EMPTY_CHAINS = {"tempo": (4217, "ETH"), "robinhood": (4663, "ETH"),
                "arbitrum": (42161, "ETH"), "optimism": (10, "ETH"),
                "bsc": (56, "BNB"), "avalanche": (43114, "AVAX"),
                "gnosis": (100, "xDAI"), "linea": (59144, "ETH"),
                "hyperliquid": (999, "HYPE"), "arc": (5042, "USDC")}


class DevTriad:
    def __init__(self, env_file, root, driver):
        self.root = Path(root).resolve()
        spec = importlib.util.spec_from_file_location("casual_eval", ROOT / "scripts/run-casual-eval.py")
        casual = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(casual)
        self.env = casual.triad_env(SimpleNamespace(triad_env=str(env_file)))
        self.driver = str(Path(driver).resolve())
        home = Path(self.env["BLOOM_HOME"]).resolve()
        if not home.is_relative_to(self.root) or home == self.root:
            raise ValueError("fixture home must be inside the explicit disposable root")
        self.origin = self.env["BLOOM_TRIAD_DEV_CEREMONY_ORIGIN"]
        url = urlsplit(self.origin)
        if url.scheme != "http" or url.hostname != "localhost" or not url.port or url.port == 18734:
            raise ValueError("scripted approval requires a non-custody localhost port")
        if self.cli("vfs", "cat", "/status/version").strip() != "0.4.2":
            raise ValueError("this frozen fixture targets Bloom v0.4.2")
        self.private = self.root / "eval-approver"
        self.private.mkdir(mode=0o700, exist_ok=True)
        self.counter_path = self.private / "counts.json"

    def cli(self, *args, check=True):
        result = subprocess.run(["bloom", "-q", *args], env=self.env, text=True,
                                capture_output=True, timeout=120)
        if check and result.returncode:
            raise RuntimeError(re.sub(r"cap=[\w-]+", "cap=REDACTED", result.stderr))
        return result.stdout if result.returncode == 0 else None

    def cat(self, path):
        return self.cli("vfs", "cat", path, check=False)

    def ls(self, path):
        return [line.split("\t")[0] for line in (self.cli("vfs", "ls", path) or "").splitlines()]

    def write(self, path, data):
        return self.cli("vfs", "write", path, "--data", data)

    def approve(self, wallet, url):
        parsed = urlsplit(url)
        if (f"{parsed.scheme}://{parsed.netloc}" != self.origin
                or not re.fullmatch(r"/ceremony/[A-Za-z0-9_-]*", parsed.path)):
            raise ValueError("refusing a ceremony outside this development Triad")
        counts = json.loads(self.counter_path.read_text()) if self.counter_path.exists() else {}
        counts[wallet] = counts.get(wallet, 1) + 1
        self.counter_path.write_text(json.dumps(counts))
        # Only the existing authenticated test driver reads this generated seed.
        result = subprocess.run([self.driver, "complete", url, "--authenticator-seed-file",
                                 str(self.private / f"{wallet}.seed"), "--sign-count", str(counts[wallet])],
                                text=True, capture_output=True, timeout=120)
        if result.returncode:
            raise RuntimeError(re.sub(r"cap=[\w-]+", "cap=REDACTED", result.stderr))
        return json.loads(result.stdout)

    def rpc(self, chain, method, params):
        chain_id, port = CHAINS[chain]
        request = urllib.request.Request(f"http://127.0.0.1:{port}",
            data=json.dumps(dict(jsonrpc="2.0", id=1, method=method, params=params)).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=15) as response:
            reply = json.load(response)
        if "error" in reply:
            raise RuntimeError(reply["error"])
        if method == "eth_chainId" and int(reply["result"], 16) != chain_id:
            raise ValueError("local RPC chain identity mismatch")
        return reply["result"]

    def init(self):
        for chain in CHAINS:
            self.rpc(chain, "eth_chainId", [])
        for wallet in ("main", "hl", "savings"):
            if wallet not in self.ls("/wallets"):
                seed_path = self.private / f"{wallet}.seed"
                if seed_path.exists():
                    status = json.loads(self.cat(f"/wallets/registrations/{wallet}/status.json") or "{}")
                    if (status.get("requested_name") != wallet
                            or status.get("ceremony_kind") != "wallet_registration"
                            or status.get("ceremony_state") != "AWAITING_USER"):
                        raise RuntimeError(f"inspect the interrupted registration for {wallet}")
                    url = status["ceremony_url"]
                else:
                    with open(seed_path, "x", opener=lambda path, flags: os.open(path, flags, 0o600)) as seed:
                        seed.write(secrets.token_hex(32))
                    prepared = self.cli("wallet", "new", wallet, "--local")
                    url = re.search(r"^ceremony_url: (.+)$", prepared, re.M).group(1)
                self.approve(wallet, url)
                time.sleep(1.1)
                if wallet not in self.ls("/wallets"):
                    raise RuntimeError(f"registration not reconciled for {wallet}; inspect before retrying")
            policy = json.loads(self.cat(f"/wallets/{wallet}/policy.json"))
            destinations = [dict(chain=chain, destination=RECIPIENT) for chain in sorted(CHAINS)]
            if policy["allowed_destinations"] != destinations:
                policy["allowed_destinations"] = destinations
                path = self.root / f"{wallet}-policy.json"
                path.write_text(json.dumps(policy))
                prepared = self.cli("wallet", "update-policy", wallet, "--file", str(path))
                self.approve(wallet, re.search(r"^ceremony_url: (.+)$", prepared, re.M).group(1))
                operation = re.search(r"^operation_id: (.+)$", prepared, re.M).group(1)
                self.cli("wallet", "commit-policy", operation)
            address = self.cli("wallet", "address", wallet).strip()
            for chain in CHAINS:
                self.rpc(chain, "anvil_setBalance", [address, hex(6_163_900_000_000_000 if chain == "ethereum" else 0)])
            print(f"prepared disposable wallet {wallet}", flush=True)
        self.write("/addressbook/alice", RECIPIENT)
        installed = set(self.ls("/petals"))
        for pin in tomllib.loads((ROOT / "fixtures/petals.toml").read_text())["petal"]:
            if pin["name"] not in installed:
                archive = ROOT / ".tools/petals" / f'{pin["name"]}-{pin["version"]}.petal.tar.gz'
                self.cli("petals", "install", str(archive))
                print(f'installed {pin["name"]} {pin["version"]}', flush=True)

    def tokens(self):
        address = self.cli("wallet", "address", "main").strip()
        for chain in CHAINS:
            self.rpc(chain, "eth_chainId", [])
            known = json.loads(self.cat(f"/chains/{chain}/addresses/{address}/tokens/known.json"))["known"]
            for token in known:
                symbol = token["symbol"]
                if not re.fullmatch(r"[A-Za-z0-9.]{1,16}", symbol):
                    raise ValueError("invalid curated fixture symbol")
                encoded = symbol.encode().hex()
                replies = ["0" * 64, f'{token["decimals"]:064x}', f'{32:064x}{len(symbol):064x}{encoded:0<64}']
                dispatch, bodies, data = "", "", ""
                offset, data_offset = 53, 95
                for selector, response in zip(("70a08231", "313ce567", "95d89b41"), replies):
                    length = len(response) // 2
                    dispatch += f"63{selector}60003560e01c1461{offset:04x}57"
                    bodies += f"5b60{length:02x}61{data_offset:04x}60003960{length:02x}6000f3"
                    data += response
                    offset += 14
                    data_offset += length
                self.rpc(chain, "anvil_setCode", [token["address"], f"0x{dispatch}60006000fd{bodies}{data}"])
        print("curated tokens return real zero-balance ERC-20 reads on local nodes", flush=True)


def write_config(root):
    """The Machine chain config; it must exist before the Triad starts."""
    lines = ['default_chain = "ethereum"', '']
    rows = {name: (chain, "POL" if name == "polygon" else "ETH", f"http://127.0.0.1:{port}")
            for name, (chain, port) in CHAINS.items()}
    rows.update({name: (chain, symbol, f"http://127.0.0.1:28754/{chain}")
                 for name, (chain, symbol) in EMPTY_CHAINS.items()})
    for name, (chain, symbol, rpc) in rows.items():
        lines.extend([f"[chains.{name}]", f'name = "{name}"', f"chain_id = {chain}",
                      f'rpc_urls = ["{rpc}"]', f'native_symbol = "{symbol}"', ''])
    # Config migration adds this network when absent; pin it to loopback too.
    lines.extend(['[solana_chains.solana-mainnet]', 'name = "solana-mainnet"',
                  'endpoints = [{url = "http://127.0.0.1:1"}]',
                  'expected_genesis_base58 = "5eykt4UsFv8P8NJdTREpY1vzqKqZKvdpKuc147dw2N9d"'])
    (Path(root) / "local.toml").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--triad-env")
    parser.add_argument("--root", required=True)
    parser.add_argument("--driver")
    parser.add_argument("action", choices=["init", "config", "tokens"])
    args = parser.parse_args()
    if args.action == "config":
        return write_config(args.root)
    getattr(DevTriad(args.triad_env, args.root, args.driver), args.action)()


if __name__ == "__main__":
    main()
