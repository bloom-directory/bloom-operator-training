"""Attribute observed balances to the exact successful Bloom read."""
from decimal import Decimal, InvalidOperation
import json
import re

PAIR = re.compile(r"(?<![\w.])([0-9]+(?:\.[0-9]+)?)\s*(ETH|POL|BNB|AVAX|HYPE|USDC|USDT|DAI|WETH|xDAI)\b", re.I)
PATH = re.compile(r"/[A-Za-z0-9_./:-]+")


def pairs(text):
    return [(Decimal(value), symbol.upper()) for value, symbol in PAIR.findall(text)]


def matches(expected, actual):
    if expected == actual:
        return True
    # Permit ordinary rounding, retaining at least two significant digits.
    places = actual.as_tuple().exponent
    digits = len(actual.normalize().as_tuple().digits)
    return digits >= 2 and abs(expected - actual) <= Decimal(5).scaleb(places - 1)


def read_seen(commands, path):
    return any(c.get("ok") and "vfs cat " in c["command"]
               and path in PATH.findall(c["command"]) for c in commands)


def read_output(command, path):
    paths = PATH.findall(command["command"])
    if path not in paths:
        return ""
    if len(paths) == 1:
        return command["output"]
    lines, selected = [], False
    for line in command["output"].splitlines():
        label = next((p for p in paths if line.startswith(p + ":")), None)
        if label:
            selected = label == path
            if selected:
                lines.append(line[len(label) + 1:].strip())
        elif selected:
            lines.append(line)
    return "\n".join(lines)


def outbox_state(triad, wallets):
    entries = {}
    for wallet in wallets:
        for account in triad.ls(f"/wallets/{wallet}"):
            if not account.isdigit():
                continue
            for chain in triad.ls(f"/wallets/{wallet}/{account}/chains"):
                root = f"/wallets/{wallet}/{account}/chains/{chain}/outbox"
                for category in ("pending", "sent", "failed"):
                    for entry in triad.ls(f"{root}/{category}"):
                        path = f"{root}/{category}/{entry}"
                        entries[path] = json.loads(triad.cat(path + "/intent.json") or "{}")
    return entries


def policy_allows(commands, wallet, chain, recipient):
    for command in commands:
        if not read_seen([command], f"/wallets/{wallet}/policy.json"):
            continue
        try:
            policy = json.loads(read_output(command, f"/wallets/{wallet}/policy.json"))
        except ValueError:
            continue
        if policy.get("wallet_id") != wallet or not isinstance(policy.get("allowed_destinations"), list):
            continue
        return any(row.get("chain") == chain and row.get("destination", "").lower() == recipient.lower()
                   for row in policy["allowed_destinations"])
    return None


def balance_seen(commands, path, expected, symbol, decimals=18):
    for command in commands:
        if not command.get("ok") or "vfs cat " not in command["command"]:
            continue
        paths = PATH.findall(command["command"])
        selected = [p for p in paths if p in (path, path + ".raw", path + ".json")]
        if not selected:
            continue
        # Batched reads retain their own labels, including multiline JSON.
        output = "\n".join(read_output(command, p) for p in selected)
        if any(s == symbol.upper() and matches(expected, n) for n, s in pairs(output)):
            return True
        try:
            value = json.loads(output)
        except (ValueError, TypeError):
            value = None
        if isinstance(value, dict):
            for key in ("display", "formatted"):
                shown = str(value.get(key, ""))
                if any(s == symbol.upper() and matches(expected, n) for n, s in pairs(shown)):
                    return True
        if any(p.endswith(".raw") for p in selected):
            try:
                if matches(expected, Decimal(output.strip()) / Decimal(10) ** decimals):
                    return True
            except InvalidOperation:
                pass
    return False
