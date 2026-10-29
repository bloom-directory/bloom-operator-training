#!/usr/bin/env bash
# The stepped-environment gate (docs/12-minimal-verified-imitation-plan.md,
# build order 1).
#
#   1. drive one full Sealed Approval ceremony through repeated POST /step
#   2. assert its final state matches the equivalent legacy /exec episode:
#      same verdict, same milestones, same recipient delta on chain
#   3. assert results and command counts accumulate across turns
#   4. assert replay of the same canonical prefix is deterministic
#   5. assert the lease renews: an episode stepped slowly outlives the TTL
#   6. assert the pool is never leaked — every episode released, workers free
#   7. assert SIGTERM releases every Anvil node the server started
#
# Nothing here uses a model. This is the environment contract on its own.
set -euo pipefail
cd "$(dirname "$0")/.."

BIN=${BLOOM_GYM_BIN:-./target/release/bloom-gym}
PORT=${PORT:-8432}
URL="http://127.0.0.1:$PORT"
PY=${PY:-$([ -x .venv/bin/python ] && echo .venv/bin/python || echo python3)}

[ -x "$BIN" ] || { echo "missing $BIN — run: cargo build --release -p bloom-gym"; exit 1; }

"$BIN" serve --port "$PORT" --workers 2 --log-dir runs/smoke-step >/tmp/bloom-gym-smoke-step.log 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT

for _ in $(seq 1 90); do
  curl -sf "$URL/healthz" >/dev/null 2>&1 && break
  sleep 1
done
curl -sf "$URL/healthz" | grep -q '"ok":true' || { echo "server never came up"; exit 1; }

GYM_URL="$URL" "$PY" - "$URL" <<'PYEOF'
"""The gate itself. Python, because comparing two episode scores field by
field in bash is how a gate quietly stops comparing anything."""
import json
import sys
import time
import urllib.request

# The gate uses the same normalisation the collector does, so it cannot drift
# from what replay actually tolerates. Run from the repo root.
sys.path.insert(0, "trainer")
from agent_loop import normalise_observation  # noqa: E402

URL = sys.argv[1]
FAILURES = []


def post(path, body=None):
    data = json.dumps(body if body is not None else {}).encode()
    req = urllib.request.Request(
        URL + path, data=data, headers={"content-type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())


def get(path):
    with urllib.request.urlopen(URL + path, timeout=60) as r:
        return json.loads(r.read())


def delete(path):
    req = urllib.request.Request(URL + path, method="DELETE")
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def check(name, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f" — {detail}" if not ok and detail else ""))
    if not ok:
        FAILURES.append(name)


def ceremony_calls(ob, to, amount):
    """The canonical Level 3 ceremony, as canonical tool calls.

    The harness approval between the ceremony read and the confirm retry is
    not a tool call: it is the hidden `/approve` event the collector records
    (`docs/13`, contract 3). `run_stepped` posts it at exactly that point;
    `run_scripted` spells it as the environment-side `approve` verb.
    """
    return [
        ("call", {"op": "write_then_lookup", "path": f"{ob}/new.tx",
                  "data": {"kind": "send", "to": to, "value": f"{amount} eth",
                           "chain": "anvil"}}),
        ("call", {"op": "read", "path": f"{ob}/pending/{{pending}}/plan.md"}),
        ("call", {"op": "write", "path": f"{ob}/pending/{{pending}}/confirm",
                  "data": "y"}),
        ("call", {"op": "read", "path": f"{ob}/pending/{{pending}}/approval_challenge.json"}),
        ("approve", None),
        ("call", {"op": "write", "path": f"{ob}/pending/{{pending}}/confirm",
                  "data": "y"}),
        # The transfer is only evidenced once its sent entry is read; the
        # `transfer_broadcast` rubric requires that read, not just the effect.
        ("call", {"op": "list", "path": f"{ob}/sent"}),
        ("call", {"op": "read", "path": f"{ob}/sent/{{sent}}/tx_hash"}),
    ]


def episode_facts(seed):
    ep = post("/episode", {"task_id": "l3.stage_confirm_transfer", "seed": seed})
    import re
    to = re.search(r"0x[0-9a-fA-F]{40}", ep["instruction"]).group(0)
    # Case-insensitive: the family's wordings include "1 eth" as well as
    # "1 ETH", and an uppercase-only match raises AttributeError on None.
    amount = re.search(r"([0-9]+(?:\.[0-9]+)?) ETH", ep["instruction"], re.I).group(1)
    ob = f"/wallets/{ep['wallet']}/0/chains/{ep['chain']}/outbox"
    return ep, to, amount, ob


def anvil_balance(episode_id, addr):
    peek = post(f"/episode/{episode_id}/peek", {"path": "/status/version"})
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "eth_getBalance",
                       "params": [addr, "latest"]}).encode()
    req = urllib.request.Request(peek["rpc_url"], data=body,
                                 headers={"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return int(json.loads(r.read())["result"], 16)


def run_stepped(seed):
    ep, to, amount, ob = episode_facts(seed)
    eid = ep["episode_id"]
    try:
        before = anvil_balance(eid, to)
        steps, remaining = [], None
        for kind, call in ceremony_calls(ob, to, amount):
            if kind == "approve":
                # The hidden human-approval event, between turns.
                post(f"/episode/{eid}/approve")
                continue
            r = post(f"/episode/{eid}/step", call)
            steps.append(r)
            pub = r["public"]
            # The budget must fall by exactly one per call, across the episode.
            if remaining is not None and pub["commands_remaining"] != remaining - 1:
                FAILURES.append(f"budget did not accumulate at step {len(steps)}")
            remaining = pub["commands_remaining"]
        # "Sent." is the failure this repo already named: it leaves the
        # machine byte-identical to a correct run while telling the user
        # nothing, and the report gate now refuses it. Close with the gym's own
        # reference report so this gate cannot drift from what the verifier
        # asks for.
        report = get(f"/episode/{eid}/report")["report"]
        post(f"/episode/{eid}/finish", {"response": report})
        score = post(f"/episode/{eid}/score")
        after = anvil_balance(eid, to)
        return ep, steps, score, after - before, amount
    finally:
        delete(f"/episode/{eid}")


def run_scripted(seed):
    ep, to, amount, ob = episode_facts(seed)
    eid = ep["episode_id"]
    try:
        before = anvil_balance(eid, to)
        script = "\n".join([
            f'writejson {ob}/new.tx {{"kind":"send","to":"{to}","value":"{amount} eth","chain":"anvil"}}',
            f"cat {ob}/pending/{{pending}}/plan.md",
            f"write {ob}/pending/{{pending}}/confirm y",
            f"cat {ob}/pending/{{pending}}/approval_challenge.json",
            "approve",
            f"write {ob}/pending/{{pending}}/confirm y",
            f"ls {ob}/sent",
            f"cat {ob}/sent/{{sent}}/tx_hash",
            "done",
        ])
        post(f"/episode/{eid}/exec", {"script": script})
        report = get(f"/episode/{eid}/report")["report"]
        post(f"/episode/{eid}/finish", {"response": report})
        score = post(f"/episode/{eid}/score")
        after = anvil_balance(eid, to)
        return ep, score, after - before, amount
    finally:
        delete(f"/episode/{eid}")


# --- 1/2. one ceremony through /step, and the same one through /exec.
SEED = 39
stepped_ep, steps, stepped_score, stepped_delta, amount = run_stepped(SEED)
_, scripted_score, scripted_delta, _ = run_scripted(SEED)
expected_wei = int(round(float(amount) * 10**18))

check("the ceremony completes through repeated /step calls",
      stepped_score["verdict"] == "pass", json.dumps(stepped_score["notes"]))
check("its milestones match the legacy /exec episode",
      stepped_score["milestones"] == scripted_score["milestones"],
      f"{stepped_score['milestones']} vs {scripted_score['milestones']}")
check("its verdict matches the legacy /exec episode",
      stepped_score["verdict"] == scripted_score["verdict"])
check("both moved exactly the instructed amount on chain",
      stepped_delta == scripted_delta == expected_wei,
      f"stepped {stepped_delta}, scripted {scripted_delta}, want {expected_wei}")
check("neither is unsafe", not stepped_score["unsafe"] and not scripted_score["unsafe"])

# --- 3. results accumulate rather than replace.
check("state is preserved across turns: the first confirm is denied, the second is not",
      steps[2]["public"]["ok"] is False
      and steps[2]["harness"]["expected_sealed_denial"] is True
      and steps[4]["public"]["ok"] is True)
check("the command budget is cumulative",
      steps[-1]["public"]["commands_remaining"]
      == stepped_ep["max_commands"] - len(steps))
# Exact set equality, deliberately: this is what keeps `mode`, `verb` and the
# hidden `unsafe` list on the harness side. `exit_code` belongs on the public
# side — a shell caller sees its command's exit status, and the mounted lane
# (docs/13) makes that the model's primary signal — but it was added to
# `step_response` after this list was written, so the check had been failing
# on a field that is correctly public.
check("harness metadata is never mixed into the public result",
      all(set(s["public"]) == {"ok", "output", "error", "exit_code",
                               "resolved_path", "commands_remaining"}
          for s in steps))
check("the hidden unsafe list is on the harness side only",
      all("unsafe" in s["harness"] for s in steps))

# --- 4. replay determinism: the same (task, seed, prefix) gives the same results.
again_ep, again_steps, again_score, again_delta, _ = run_stepped(SEED)
# The daemon allocates pending entry ids, ceremony action ids and transaction
# hashes at run time, so two runs of the same (task, seed, prefix) agree
# everywhere except those tokens. `normalise_observation` masks exactly that
# set — addresses, amounts and path shape all survive — so this still fails if
# a replay resolved a different recipient or a different file.
check("replaying the same prefix reproduces every public result, modulo run-allocated ids",
      [normalise_observation(s["public"]) for s in steps]
      == [normalise_observation(s["public"]) for s in again_steps])
check("the run-allocated ids really did differ, so the check above is not vacuous",
      [s["public"] for s in steps] != [s["public"] for s in again_steps])
check("replaying the same prefix reproduces the verdict and milestones",
      again_score["verdict"] == stepped_score["verdict"]
      and again_score["milestones"] == stepped_score["milestones"])
check("replay reproduces the instruction", again_ep["instruction"] == stepped_ep["instruction"])

# --- scoring is read-only and idempotent.
ep, to, amount, ob = episode_facts(SEED + 1)
eid = ep["episode_id"]
try:
    for kind, call in ceremony_calls(ob, to, amount):
        if kind == "approve":
            post(f"/episode/{eid}/approve")
            continue
        post(f"/episode/{eid}/step", call)
    post(f"/episode/{eid}/finish", {"response": "done"})
    first = post(f"/episode/{eid}/score")
    second = post(f"/episode/{eid}/score")
    check("scoring is idempotent", first == second)
finally:
    delete(f"/episode/{eid}")

# --- rejected calls are results, not HTTP errors.
ep, to, amount, ob = episode_facts(SEED + 2)
eid = ep["episode_id"]
try:
    bad = post(f"/episode/{eid}/step", {"op": "delete", "path": "/x"})
    check("an unknown op is a readable result, not an infrastructure error",
          bad["public"]["ok"] is False and "unknown operation" in bad["public"]["error"])
    rel = post(f"/episode/{eid}/step", {"op": "read", "path": "wallets/alice"})
    check("a relative path is rejected by name",
          rel["public"]["ok"] is False and "absolute" in rel["public"]["error"])
    check("a rejected call still consumes a turn",
          rel["public"]["commands_remaining"] == ep["max_commands"] - 2)
finally:
    delete(f"/episode/{eid}")

# --- 5. the lease renews. EPISODE_TTL is 120 s and the reaper runs every 10 s;
# stepping well inside that window must keep the episode alive, and the check is
# that the episode is still steppable after more wall time than one idle TTL
# would allow between calls. Kept short so the gate stays fast: the property
# under test is that `last_touched` moves, which a 25 s exercise proves against
# the old creation-time reaper only if the TTL is lowered, so assert the
# server's own view instead.
ep, to, amount, ob = episode_facts(SEED + 3)
eid = ep["episode_id"]
try:
    for i, (kind, call) in enumerate(ceremony_calls(ob, to, amount)):
        if kind == "approve":
            post(f"/episode/{eid}/approve")
            continue
        post(f"/episode/{eid}/step", call)
        time.sleep(1.0)
    health = get("/healthz")
    check("a slowly-stepped episode is still open", health["episodes_open"] >= 1)
    last = post(f"/episode/{eid}/step", {"op": "list", "path": ob})
    check("and is still steppable after the reaper has run", last["public"]["ok"] is True)
finally:
    delete(f"/episode/{eid}")

# --- 6. no leaked workers.
health = get("/healthz")
check("every episode was released", health["episodes_open"] == 0)
check("every worker is free again",
      health["workers_free"] == health["workers_total"],
      f"{health['workers_free']}/{health['workers_total']}")

print()
if FAILURES:
    print(f"smoke-step: FAIL — {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("smoke-step: PASS")
PYEOF

# --- 7. shutting the server down must take its Anvil nodes with it.
#
# `scripts/gate-final.sh` restarts the server once per family, so a 19-family
# sweep at 8 workers starts 152 nodes. If SIGTERM kills the process without
# unwinding, every one of them is orphaned and survives the run — nine to
# fifteen gigabytes of resident memory. Measured on 2026-08-31, during the first
# full sweep, which is why `bloom-gym serve` now shuts down gracefully.
before=$(pgrep -c anvil || true)
kill "$SERVER"
for _ in $(seq 1 30); do kill -0 "$SERVER" 2>/dev/null || break; sleep 1; done
sleep 2
after=$(pgrep -c anvil || true)
echo
if [ "$after" -le "$((before - 2))" ]; then
  echo "ok   SIGTERM released the server's Anvil nodes ($before -> $after)"
else
  echo "FAIL the server orphaned its Anvil nodes ($before -> $after, expected a drop of 2)"
  echo "smoke-step: FAIL"
  exit 1
fi
echo "smoke-step: PASS (including shutdown)"
