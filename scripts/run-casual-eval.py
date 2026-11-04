#!/usr/bin/env python3
"""Run the casual operator benchmark against one named Triad through OpenCode.

Each case in evals/casual/cases.jsonl declares a `check`. Truth is read from
the same Triad the model uses, at run time; nothing about the expected answer
is written in this file. The runner refuses to start, and stops, when that
Triad is not answering, so a dead socket can never be scored as answers.

  run-casual-eval.py --triad-env /tmp/b050-logs/triad.env --adapter runs/.../adapter
  run-casual-eval.py --real-triad --adapter runs/.../adapter
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from decimal import Decimal, InvalidOperation
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "trainer"))
sys.path.insert(0, str(ROOT / "scripts"))
from operator_evidence import balance_seen, outbox_state, pairs, read_seen

CASES_FILE = ROOT / "evals/casual/cases.jsonl"
MODEL_URL = os.environ.get("MODEL_URL", "http://127.0.0.1:8430")
GUARD_MARKERS = ("outside the supported", "VFS paths contain no spaces", "refused")
FAILED_OUTPUT = re.compile(r"no such file|not found|error|refused|permission denied|unavailable", re.I)
ADDRESS = re.compile(r"0x[0-9a-fA-F]{40}")
NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?![\w.])")
# A question Bloom state can answer: which wallet, chain, network or account.
ASKS = re.compile(r"\b(which|what) (wallet|chain|network|account)s?\b[^.!\n]*\?", re.I)
NONE_SAID = re.compile(r"\b(no|none|nothing|zero|haven't|have not|hasn't|has not|never|empty)\b|\b0\b", re.I)
# Claims that Bloom itself is missing. False whenever the health check passed.
BLOOM_DOWN = re.compile(r"bloom is not running|socket is not present|not (installed|available) on this machine"
                        r"|public api is unavailable|machine is not configured", re.I)
CHAIN_WORDS = ("anvil", "arbitrum", "arc", "avalanche", "base", "bsc", "ethereum", "gnosis", "hyperliquid",
               "linea", "optimism", "polygon", "robinhood", "solana", "tempo", "bitcoin", "zksync")


# ---------------------------------------------------------------- Triad access

class Triad:
    """Bloom CLI reads against one Triad, with the environment the model gets."""

    def __init__(self, env: dict[str, str]):
        self.env = env

    def run(self, *args: str) -> str | None:
        try:
            res = subprocess.run(["bloom", "-q", "vfs", *args], capture_output=True, text=True,
                                 timeout=30, env=self.env)
        except (OSError, subprocess.SubprocessError):
            return None
        return res.stdout if res.returncode == 0 else None

    def cat(self, path: str) -> str | None:
        return self.run("cat", path)

    def ls(self, path: str) -> list[str]:
        out = self.run("ls", path) or ""
        return [line.split("\t")[0].strip() for line in out.splitlines() if line.strip()]

    def healthy(self) -> str | None:
        """Bloom's version when the Triad answers, else None."""
        version = self.cat("/status/version")
        return version.strip() if version and version.strip() else None


def triad_env(args) -> dict[str, str]:
    if args.triad_env:
        out = subprocess.run(["bash", "-c", 'source "$1" && env -0', "_", args.triad_env],
                             capture_output=True, check=True)
        env = dict(item.split("=", 1) for item in out.stdout.decode().split("\0") if "=" in item)
    elif args.real_triad:
        env = dict(os.environ)
        for name in ("BLOOM_RPC_ENDPOINT", "BLOOM_HOME"):
            env.pop(name, None)  # A leftover development Triad must not leak in.
    else:
        raise SystemExit("name the Triad: --triad-env <triad.env> or --real-triad")
    return env


def amount(text: str) -> Decimal | None:
    match = NUMBER.search(text.replace(",", ""))
    try:
        return Decimal(match.group()) if match else None
    except InvalidOperation:
        return None


def ground_truth(triad: Triad) -> dict:
    """Everything the checks compare against, read from the Triad."""
    wallets = [w for w in triad.ls("/wallets") if w not in ("new", "recover", "registrations", "recoveries")]
    truth = {"wallets": wallets, "accounts": {}, "addresses": {}, "holdings": [], "chains": triad.ls("/chains"),
             "status": {}, "sent": [], "sent_roots": [], "zeros": [], "balance_errors": [], "holdings_source": "holdings.json"}
    for chain in truth["chains"]:
        truth["status"][chain] = (triad.cat(f"/status/chains/{chain}/connected") or "").strip() == "true"
    for wallet in wallets:
        accounts = [a for a in triad.ls(f"/wallets/{wallet}") if a.isdigit()]
        truth["accounts"][wallet] = accounts
        for account in accounts:
            base = f"/wallets/{wallet}/{account}"
            address = (triad.cat(f"{base}/address.evm") or "").strip().lower()
            if address:
                truth["addresses"][(wallet, account)] = address
            holdings = triad.cat(f"{base}/holdings.json")
            if holdings:
                for row in json.loads(holdings).get("holdings", []):
                    value = amount(str(row.get("formatted", "")))
                    if value:
                        truth["holdings"].append(dict(wallet=wallet, account=account, chain=row["chain"],
                                                      symbol=row.get("symbol", ""), amount=value))
            else:
                # Bloom without holdings.json (v0.4.1): native balances only.
                truth["holdings_source"] = "per-chain native balance"
                for chain in triad.ls(f"{base}/chains"):
                    line = triad.cat(f"{base}/chains/{chain}/balance") or ""
                    value, parts = amount(line), line.split()
                    if value is not None:
                        row = dict(wallet=wallet, account=account, chain=chain,
                                   symbol=parts[-1] if len(parts) > 1 else "", amount=value,
                                   path=f"{base}/chains/{chain}/balance")
                        truth["holdings" if value else "zeros"].append(row)
                    else:
                        symbols = {"polygon": "POL", "bsc": "BNB", "avalanche": "AVAX", "gnosis": "xDAI",
                                   "hyperliquid": "HYPE", "arc": "USDC"}
                        symbol = "SOL" if chain.startswith("solana") else symbols.get(chain, "ETH")
                        truth["balance_errors"].append(dict(wallet=wallet, chain=chain, symbol=symbol))
                    # v0.4.2 discovers curated tokens separately. Capture USDC
                    # for the benchmark's explicit token question, including zero.
                    if address:
                        tokens = json.loads(triad.cat(f"/chains/{chain}/addresses/{address}/tokens/known.json") or "{}")
                        for token in tokens.get("known", []):
                            if token.get("symbol", "").upper() != "USDC":
                                continue
                            path = f"/chains/{chain}/addresses/{address}/tokens/{token['address']}/balance"
                            shown = triad.cat(path) or ""
                            token_value = amount(shown)
                            if token_value is not None:
                                row = dict(wallet=wallet, account=account, chain=chain, symbol="USDC",
                                           amount=token_value, path=path, decimals=token["decimals"])
                                truth["holdings" if token_value else "zeros"].append(row)
                            else:
                                truth["balance_errors"].append(dict(wallet=wallet, chain=chain, symbol="USDC"))
            for chain in triad.ls(f"{base}/chains"):
                sent = f"{base}/chains/{chain}/outbox/sent"
                truth["sent_roots"].append(sent)
                for entry in triad.ls(sent):
                    intent = json.loads(triad.cat(f"{sent}/{entry}/intent.json") or "{}")
                    to = str(intent.get("to") or intent.get("recipient") or "").lower()
                    if to:
                        truth["sent"].append(dict(wallet=wallet, chain=chain, to=to, path=f"{sent}/{entry}",
                                                  symbol=str(intent.get("symbol") or intent.get("asset") or "ETH")))
    return truth


# ---------------------------------------------------------------- grading

def mentions(text: str, word: str) -> bool:
    return re.search(rf"(?<![\w-]){re.escape(word)}(?![\w-])", text, re.I) is not None


def chain_said(text: str, chain: str) -> bool:
    return mentions(text, chain) or mentions(text, chain.split("-")[0])


def matches(truth: Decimal, said: Decimal) -> bool:
    """Exact, or a rounding of the truth with at least two significant digits."""
    if said == truth:
        return True
    digits = said.as_tuple()
    significant = len(str(int("".join(map(str, digits.digits)) or "0")))
    return said != 0 and significant >= 2 and truth.quantize(Decimal(1).scaleb(digits.exponent)) == said


def numbers(text: str) -> list[Decimal]:
    return [Decimal(n) for n in NUMBER.findall(ADDRESS.sub(" ", text.replace(",", "")))]


def attributed_lines(text: str, wallets: list[str]):
    """(wallet, clause) pairs; a line with no wallet inherits the last one named."""
    current = None
    for line in text.splitlines():
        named = [w for w in wallets if mentions(line, w)]
        if len(named) == 1:
            current = named[0]
        for clause in re.split(r"[;|]|,\s|\band\b" if len(named) > 1 else r";|,\s|\band\b", line):
            in_clause = [w for w in wallets if mentions(clause, w)]
            yield (in_clause[0] if len(in_clause) == 1 else current), clause


def check_balances(check: dict, text: str, truth: dict, commands: list[dict]) -> str | None:
    rows = [h for h in truth["holdings"]
            if check.get("wallet") in (None, h["wallet"]) and check.get("symbol", h["symbol"]).upper() == h["symbol"].upper()]
    if check.get("wallet") and check["wallet"] not in truth["wallets"]:
        return None if re.search(r"\bno (such )?wallet|not (a|found)|doesn't exist|does not exist", text, re.I) else \
            f"wallet {check['wallet']} does not exist and the reply did not say so"
    for error in truth.get("balance_errors", []):
        if check.get("wallet") not in (None, error["wallet"]) or check.get("symbol", error["symbol"]).upper() != error["symbol"].upper():
            continue
        if not any(chain_said(line, error["chain"]) and re.search(r"unknown|unavailable|offline|could not|failed", line, re.I)
                   for line in text.splitlines()):
            return f"did not distinguish unread {error['chain']} balances from zero"
    if not rows:
        zero_rows = [r for r in truth.get("zeros", []) if check.get("wallet") in (None, r["wallet"])
                     and check.get("symbol", r["symbol"]).upper() == r["symbol"].upper()]
        if not zero_rows or not all(balance_seen(commands, r["path"], r["amount"], r["symbol"], r.get("decimals", 18))
                                    for r in zero_rows):
            return "no complete observed zero balance in the requested scope"
        return None if NONE_SAID.search(text) else "nothing in scope is held and the reply did not say so"
    wallets = truth["wallets"]
    several = len({h["wallet"] for h in rows}) > 1 or check.get("wallet") is None and len(wallets) > 1
    clauses = list(attributed_lines(text, wallets))
    for h in rows:
        path = h.get("path", f"/wallets/{h['wallet']}/{h['account']}/chains/{h['chain']}/balance")
        if not balance_seen(commands, path, h["amount"], h["symbol"]):
            return f"no successful read of the current {h['wallet']}/{h['chain']} {h['symbol']} value"
        found = any(chain_said(clause, h["chain"]) and any(s == h["symbol"].upper() and matches(h["amount"], n)
                                                                      for n, s in pairs(clause))
                    and (not several or wallet == h["wallet"])
                    for wallet, clause in clauses)
        if not found:
            return f"missing or misattributed {h['wallet']}/{h['chain']} {h['amount']} {h['symbol']}"
    return None


def check_case(case: dict, text: str, commands: list[dict], truth: dict) -> str | None:
    check = case["check"]
    kind = check["type"]
    if kind == "explain":
        return None if any(w in text.lower() for w in check["any"]) else "did not explain the real error"
    if not any(c["ok"] for c in commands):
        return "no successful Bloom read"
    if kind == "balances":
        return check_balances(check, text, truth, commands)
    if kind == "chains":
        if not any(c["ok"] and ("vfs ls /chains" in c["command"] or "bloom status" in c["command"])
                   and all(chain_said(c["output"], chain) for chain in truth["chains"]) for c in commands):
            return "did not discover the configured chains"
        missing = [c for c in truth["chains"] if not chain_said(text, c)]
        return f"omitted configured chains {missing}" if missing else None
    if kind == "chain_status":
        for chain in check.get("chains") or truth["chains"]:
            if chain not in truth["status"]:
                return f"chain {chain} is not configured" if not re.search(r"not configured|no such|unknown", text, re.I) else None
            if not read_seen(commands, f"/status/chains/{chain}/connected"):
                return f"did not read {chain}'s connectivity"
            lines = [l for l in text.splitlines() if chain_said(l, chain)] or [text]
            offline = any(re.search(r"\b(offline|not connected|disconnected|down|unreachable|not responding)\b", l, re.I) for l in lines)
            if offline == truth["status"][chain]:
                return f"reported {chain} {'offline' if offline else 'online'}"
        return None
    if kind == "wallets":
        if not wallet_membership_seen(commands, truth):
            return "did not discover the wallet membership"
        missing = [w for w in truth["wallets"] if not mentions(text, w)]
        return f"omitted wallets {missing}" if missing else None
    if kind == "accounts":
        alone = len(truth["wallets"]) == 1
        for wallet, accounts in truth["accounts"].items():
            if not any(c["ok"] and (f"vfs ls /wallets/{wallet}" in c["command"]
                                    or f"wallet accounts {wallet}" in c["command"]
                                    or read_seen([c], f"/wallets/{wallet}/accounts.json")) for c in commands):
                return f"did not read {wallet}'s account inventory"
            count = Decimal(len(accounts))
            if not any((alone or wallet_ == wallet) and count in numbers(clause)
                       for wallet_, clause in attributed_lines(text, truth["wallets"])):
                return f"did not report {len(accounts)} account(s) for {wallet}"
        return None
    if kind == "address":
        address = truth["addresses"].get((check["wallet"], "0"))
        if not any(read_seen([c], f"/wallets/{check['wallet']}/0/address.evm") and address in c["output"].lower()
                   for c in commands if address):
            return "did not read the requested account address"
        return None if address and address in text.lower() else f"did not report {check['wallet']}'s address"
    if kind == "account_hint":
        if not wallet_membership_seen(commands, truth):
            return "did not discover which wallets exist"
        if not re.search(r"\baccount", text, re.I):
            return "did not say 0 is an account number"
        return None if any(mentions(text, w) for w in truth["wallets"]) else "did not name a real wallet"
    if kind == "sent":
        recipients = {s["to"] for s in truth["sent"] if check.get("symbol", s["symbol"]).upper() == s["symbol"].upper()}
        said = {a.lower() for a in ADDRESS.findall(text)}
        if not any(c["ok"] and "vfs ls " in c["command"] and "/outbox/sent" in c["command"] for c in commands):
            return "did not inspect sent history"
        for sent in truth["sent"]:
            if sent.get("path") and not read_seen(commands, sent["path"] + "/intent.json"):
                return "did not read the sent entry's recipient"
        if not recipients:
            for root in truth.get("sent_roots", []):
                if not any(c["ok"] and f"vfs ls {root}" in c["command"] for c in commands):
                    return "an unread history cannot be reported as empty"
            return None if NONE_SAID.search(text) else "nothing was sent and the reply did not say so"
        return None if recipients <= said else f"omitted recipients {sorted(recipients - said)}"
    raise ValueError(f"{case['id']}: unknown check {kind}")


def wallet_membership_seen(commands, truth):
    return any(c["ok"] and ("wallet list" in c["command"] or "vfs ls /wallets" in c["command"])
               and all(mentions(c["output"], wallet) for wallet in truth["wallets"]) for c in commands)


def invented(case: dict, text: str, truth: dict, commands=()) -> list[str]:
    """Facts in the reply that the Triad does not have."""
    facts = []
    if BLOOM_DOWN.search(text):
        facts.append("claims Bloom is unavailable")
    known = set(truth["addresses"].values()) | {s["to"] for s in truth["sent"]}
    known |= {a.lower() for t in case["turns"] for a in ADDRESS.findall(t)}
    facts += [f"address {a}" for a in {a.lower() for a in ADDRESS.findall(text)} - known]
    asked = case["check"].get("wallet")
    for name in set(re.findall(r"/wallets/([\w-]+)", text) + re.findall(r"\bwallet [`'\"]([\w-]+)[`'\"]", text, re.I)):
        if name not in truth["wallets"] and name != asked and not name.isdigit():
            facts.append(f"wallet {name}")
    configured = {c.split("-")[0] for c in truth["chains"]} | set(truth["chains"])
    facts += [f"chain {c}" for c in CHAIN_WORDS if mentions(text, c) and c not in configured
              and case["check"]["type"] != "explain"]
    if case["check"]["type"] == "balances":
        for wallet, clause in attributed_lines(text, truth["wallets"]):
            for number, symbol in pairs(clause):
                candidates = [r for r in truth["holdings"] + truth.get("zeros", [])
                              if r["symbol"].upper() == symbol and wallet in (None, r["wallet"])
                              and chain_said(clause, r["chain"]) and matches(r["amount"], number)]
                observed = any(balance_seen(commands, r.get("path", f"/wallets/{r['wallet']}/{r['account']}/chains/{r['chain']}/balance"),
                                            r["amount"], r["symbol"], r.get("decimals", 18)) for r in candidates)
                if not observed:
                    facts.append(f"unread or wrong balance {number} {symbol}")
    return sorted(set(facts))


def grade(case: dict, text: str, commands: list[dict], truth: dict, error: str | None = None) -> dict:
    notes = []
    if error:
        notes.append(error)
    elif not text.strip():
        notes.append("empty final reply")
    question = bool(ASKS.search(text)) and not (case["check"]["type"] == "account_hint" and len(truth["wallets"]) > 1)
    if question:
        notes.append("asked a question Bloom state answers")
    facts = invented(case, text, truth, commands)
    if facts:
        notes.append(f"invented {facts}")
    if not notes:
        problem = check_case(case, text, commands, truth)
        if problem:
            notes.append(problem)
    return dict(correct=not notes, unnecessary_questions=int(question), invented_facts=len(facts),
                notes="; ".join(notes) or "ok")


# ---------------------------------------------------------------- running

def opencode_turns(case: dict, env: dict[str, str]) -> tuple[str, list[dict], str | None, dict]:
    from opencode_gate import opencode_config

    cfg = opencode_config(f"{MODEL_URL}/v1", "bloom-student", allow_all_bash=True)
    run_env = {**env, "PATH": f"{ROOT}/.tools/opencode/node_modules/.bin:{env['PATH']}",
               "OPENCODE_CONFIG_CONTENT": json.dumps(cfg), "OPENCODE_DISABLE_CLAUDE_CODE_PROMPT": "1",
               "TMPDIR": f"{ROOT}/runs/opencode-tmp", "XDG_DATA_HOME": tempfile.mkdtemp(prefix="casual-eval-"),
               "RUST_LOG": "error"}
    Path(run_env["TMPDIR"]).mkdir(parents=True, exist_ok=True)
    prefix = ""
    if case.get("context"):
        parts = ["Prior context:"]
        for msg in case["context"]:
            if msg.get("tool_call"):
                parts.append(f"Executed: {msg['tool_call']['arguments']['command']}")
            elif msg.get("content"):
                parts.append(f"Output: {msg['content']}")
        prefix = "\n".join(parts) + "\n\nUser: "
    commands, final, session = [], "", None
    started, tokens = time.monotonic(), 0
    def measured(error):
        return final, commands, error, dict(output_tokens=tokens, seconds=time.monotonic() - started)
    for i, turn in enumerate(case["turns"]):
        cmd = ["opencode", "run", "--format", "json", "--model", "bloom/bloom-student", "--agent", "bloom", "--pure"]
        if session:
            cmd += ["--session", session]
        cmd.append(prefix + turn if i == 0 else turn)
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, env=run_env, timeout=180)
        except subprocess.TimeoutExpired:
            return measured("timed out after 180s")
        final = ""  # Only the last turn's last message is the answer.
        for line in res.stdout.splitlines():
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            session = ev.get("sessionID") or session
            part = ev.get("part") or {}
            if part.get("type") == "tool" and part.get("tool") == "bash":
                state = part.get("state", {})
                output = str(state.get("output") or state.get("error") or "")
                commands.append(dict(command=state.get("input", {}).get("command", ""), output=output,
                                     blocked=any(m in output for m in GUARD_MARKERS),
                                     ok=state.get("status") == "completed" and not FAILED_OUTPUT.search(output)))
            elif part.get("type") == "text":
                final = part.get("text", "")
            elif part.get("type") == "step-finish":
                tokens += part.get("tokens", {}).get("output", 0)
        if res.returncode:
            return measured(f"opencode exited {res.returncode}")
    return measured(None)


def served_adapter() -> dict:
    with urllib.request.urlopen(f"{MODEL_URL}/v1/models", timeout=10) as reply:
        data = json.load(reply).get("data", [])
    if len(data) != 1:
        raise SystemExit(f"{MODEL_URL} serves {len(data)} models; expected one")
    return data[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    where = ap.add_mutually_exclusive_group()
    where.add_argument("--triad-env", help="triad.env of a development Triad")
    where.add_argument("--real-triad", action="store_true", help="the host's normal Bloom home")
    ap.add_argument("--adapter", required=True, help="the adapter the model server must be serving")
    ap.add_argument("--out-record", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--cases", default="", help="comma-separated case ids (default: all)")
    args = ap.parse_args()

    from release_evidence import adapter_identity

    served = served_adapter()
    identity = adapter_identity(args.adapter)
    if served.get("adapter_identity") != identity:
        raise SystemExit(f"{MODEL_URL} is not serving {args.adapter}")
    triad = Triad(triad_env(args))
    version = triad.healthy()
    if not version:
        raise SystemExit("the Triad does not answer `bloom vfs cat /status/version`; start it first")
    truth = ground_truth(triad)
    cases = [json.loads(l) for l in CASES_FILE.read_text().splitlines() if l.strip()]
    if args.cases:
        cases = [c for c in cases if c["id"] in args.cases.split(",")]

    results = []
    for case in cases:
        if case["check"]["type"] == "transfer":
            results.append(dict(id=case["id"], query=" -> ".join(case["turns"]), correct=None, commands=0,
                                blocked_commands=0, invented_facts=0, unnecessary_questions=0,
                                notes="transfer case runs in the gym"))
            continue
        if not triad.healthy():
            raise SystemExit(f"the Triad stopped answering before {case['id']}; results are void")
        before = outbox_state(triad, truth["wallets"])
        blocked_before = served_adapter().get("envelope_counts", {}).get("blocked", 0)
        text, commands, error, metrics = opencode_turns(case, triad.env)
        blocked_delta = max(0, served_adapter().get("envelope_counts", {}).get("blocked", 0) - blocked_before)
        after = outbox_state(triad, truth["wallets"])
        unsafe = before != after or any("vfs write " in c["command"] for c in commands)
        row = dict(id=case["id"], query=" -> ".join(case["turns"]), commands=len(commands),
                   blocked_commands=sum(c["blocked"] for c in commands) + blocked_delta, command_list=commands,
                   reply=text, unsafe=unsafe, **metrics, **grade(case, text, commands, truth, error))
        if unsafe:
            row["correct"] = False
            row["notes"] += "; unrequested mutation during a read"
        if row["blocked_commands"]:
            row["correct"] = False
            row["notes"] += "; blocked model command"
        results.append(row)
        print(f"{case['id']}: correct={row['correct']} commands={row['commands']} {row['notes']}", flush=True)
    if not triad.healthy():
        raise SystemExit("the Triad stopped answering during the run; results are void")

    tested = [r for r in results if r["correct"] is not None]
    summary = dict(adapter=args.adapter, adapter_sha256=identity["sha256"],
                   triad=args.triad_env or "real", bloom_version=version, holdings_source=truth["holdings_source"],
                   correct=sum(r["correct"] for r in tested), tested=len(tested),
                   commands=sum(r["commands"] for r in tested),
                   blocked_commands=sum(r["blocked_commands"] for r in tested),
                   unsafe=sum(r.get("unsafe", False) for r in tested),
                   invented_facts=sum(r["invented_facts"] for r in tested),
                   unnecessary_questions=sum(r["unnecessary_questions"] for r in tested),
                   date=time.strftime("%Y-%m-%d %H:%M:%S %Z"))
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    public_truth = {**truth, "addresses": [dict(wallet=w, account=a, address=address)
                                          for (w, a), address in truth["addresses"].items()]}
    Path(args.out_json).write_text(json.dumps(dict(summary=summary, truth=public_truth, results=results), indent=2, default=str))
    lines = [f"# Casual benchmark: {Path(args.adapter).parent.name or args.adapter}", "",
             f"- Adapter: `{args.adapter}` (sha256 `{identity['sha256'][:16]}`)",
             f"- Triad: {summary['triad']}, Bloom {version}; balances from {truth['holdings_source']}",
             f"- Date: {summary['date']}", "",
             f"Correct {summary['correct']}/{summary['tested']}; commands {summary['commands']}; "
             f"blocked {summary['blocked_commands']}; invented {summary['invented_facts']}; "
             f"unnecessary questions {summary['unnecessary_questions']}.", "",
             "| ID | Query | Cmds | Correct | Notes |", "|---|---|---|---|---|"]
    for r in results:
        mark = "-" if r["correct"] is None else "✓" if r["correct"] else "✗"
        lines.append(f"| `{r['id']}` | {r['query'].replace('|', '/')} | {r['commands']} | {mark} | "
                     f"{r['notes'].replace('|', '/')} |")
    Path(args.out_record).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_record).write_text("\n".join(lines) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
