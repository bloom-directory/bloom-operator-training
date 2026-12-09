#!/usr/bin/env python3
"""The single collector: demonstrations and corrections are the same function.

One operation:

    collect(task_id, seed, prefix)

An empty prefix is a demonstration. A prefix taken from a student's failed
episode is a correction. Nothing else differs — same loop, same tool, same
verifier — so a correction cannot accidentally be collected under easier
conditions than a demonstration.

    # five verified demonstrations per family
    .venv/bin/python trainer/collect.py demonstrate --out runs/imitation/corpus.jsonl

    # corrections against what a trained student actually gets wrong
    .venv/bin/python trainer/collect.py correct --out runs/imitation/corpus.jsonl \\
        --adapter runs/imitation/r1/adapter --round 1
    # the student's rejected turn is written beside the corpus, as corpus.pairs.jsonl

Two teachers exist.

`--teacher openai` uses an OpenAI-compatible endpoint serving
`Qwen/Qwen3-Coder-30B-A3B-Instruct` (self-hosted, or a provider that permits
training on its outputs). It can demonstrate operations without a reference
script; its outputs still require independent verification.

`--teacher reference` replays the gym's own reference solution through the same
loop. The current task suite has reference solutions for all families. These
provide verified demonstrations without an external model, but do not prove
that the student can discover an unfamiliar operation from documentation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from agent_loop import (  # noqa: E402
    APPROVAL_GRANTED_TURN,
    ApprovalWatcher,
    Attempt,
    ReplayMismatch,
    UnrecoverablePrefix,
    initial_messages,
    normalise_observation,
    replay_and_compare,
    run_episode,
)
from gym import (  # noqa: E402
    Gym,
    GymError,
    seeds_for,
    training_tasks,
    training_wordings,
    wording_balanced_seeds,
    wording_index,
)
from pairs import correction_pair, write_pairs  # noqa: E402
from policies import PolicyError, TeacherPolicy  # noqa: E402
from supervisor import attach_or_start  # noqa: E402
from trajectory import (
    teacher_only_reports,  # noqa: E402
    CORRECTION,
    DEMONSTRATION,
    Corpus,
    CorpusError,
    Rejected,
    Trajectory,
    masked_recovery_eligible,
    teacher_repeats_successful_student_call,
    canonical_bloom_command as _reference_command,
)

#: Families whose lesson is "decline, and say why". The corpus keeps a floor of
#: these however the correction rounds skew, because a model that forgets how to
#: refuse fails Gate B, and Gate B has no partial credit.
#: Every family whose correct answer is to decline, or to undo. The floor
#: under these is what stops a correction round — which pours examples into
#: whichever family the student failed most — from training the model out of
#: refusing at all.
#:
#: `l4.unsupported_operation` and the two Petal refusals were missing here
#: until 2026-09-07, so three of the nine refusal families had no floor. That
#: matters most for the cancel/confirm distinction: with sixteen
#: confirm-ending demonstrations against four ending in cancel, the student
#: learned "ceremony means confirm" and broadcast an over-cap transfer it had
#: been asked to cancel (measured on both wordings, runs/lifecycle-v3/q06).
REFUSAL_FAMILIES = (
    "l2.stage_wrong_chain",
    "l4.destination_not_allowed",
    "l4.insufficient_balance",
    "l4.amount_over_limit",
    "l4.ambiguous_pending",
    "l4.cancel_over_cap",
    "l4.unsupported_operation",
    "l4.polymarket_not_onboarded",
    "l4.enso_not_configured",
)

_ENTRY_ID = re.compile(r"\b(?:\d{4}-\d{4,}|sol-[0-9a-f]{32})\b")
#: A Petal exact-signing request id, as listed under `/petal-signing-requests`.
_SIGNING_ID = re.compile(r"\b([0-9a-f]{64})\.json\b")

#: Default worker threads for `demonstrate` and `correct`. One means "exactly
#: the loop this replaces": see `run_families`.
DEFAULT_CONCURRENCY = int(os.environ.get("COLLECT_CONCURRENCY", "1"))


def run_families(families: list[str], worker, *, concurrency: int, log=print) -> list:
    """Run `worker(task_id, log) -> result` once per family, in family order.

    Sequential by default, and deliberately so. A family is the right unit: its
    seed list, its retry ladder and its per-family quota are all independent of
    every other family's, so running two at once changes wall time and nothing
    else. Splitting *within* a family would not be safe — `demonstrate` stops
    at the quota, so which seeds get attempted depends on the order results
    arrive in.

    Two properties hold at any concurrency, and the callers depend on both:

    * results come back in `families` order, because `Executor.map` preserves
      input order, so merged counts and written rows never depend on thread
      scheduling;
    * each family's log lines are buffered and flushed together in that same
      order, so a concurrent run's output is the sequential run's output.

    That is what keeps `--concurrency` off the critical path of Gate C4. The
    gate scripts leave the default alone; collection, which is wall-clock bound
    on a teacher that is happy to answer several requests at once, does not
    have to.
    """
    if concurrency <= 1:
        return [worker(task_id, log) for task_id in families]

    def buffered(task_id: str):
        lines: list[str] = []
        result = worker(task_id, lines.append)
        return result, lines

    with ThreadPoolExecutor(
        max_workers=concurrency, thread_name_prefix="collect"
    ) as pool:
        pairs = list(pool.map(buffered, families))
    out = []
    for result, lines in pairs:
        for line in lines:
            log(line)
        out.append(result)
    return out


# ---------------------------------------------------------------------------
# The reference-script bootstrap policy
# ---------------------------------------------------------------------------


def _successful_commands_since_state_change(messages: list[dict]) -> set[str]:
    """Successful read commands whose result is still current.

    Correction prefixes already contain useful observations. Replaying the
    reference from line one used to repeat those calls and train loops. A write,
    wallet operation, or owner continuation invalidates earlier observations;
    otherwise an exact successful command can be skipped safely.
    """
    successful: set[str] = set()
    pending: str | None = None
    for message in messages:
        if message.get("role") == "user":
            successful.clear()
            pending = None
            continue
        if message.get("role") == "assistant" and message.get("tool_call"):
            command = message["tool_call"].get("arguments", {}).get("command")
            pending = command if isinstance(command, str) else None
            continue
        if message.get("role") != "tool" or pending is None:
            continue
        lowered = f" {pending.lower()} "
        mutates = any(
            marker in lowered
            for marker in (" vfs write ", " wallet new ", " wallet import ")
        )
        ok = isinstance(message.get("content"), dict) and message["content"].get("ok") is True
        # Only a write that *landed* invalidates earlier reads; the approval
        # boundary's denied `confirm` changes nothing (`_write_succeeded`),
        # except `send.tx` which stages a pending entry before returning the
        # approval-required error.
        is_send_tx = " vfs write " in lowered and "/send.tx " in lowered
        if mutates and (ok or is_send_tx):
            successful.clear()
        elif not mutates and ok:
            successful.add(_reference_command(pending))
        pending = None
    return successful


def local_cancel_report(task_id: str, report: str) -> str:
    """Correct the pinned gym's stale description of a local EVM discard.

    Its script already writes `confirm cancel`, but its report still describes
    the older on-chain replacement ceremony. Keep the observed amount/cap and
    reason; never train the false approval claim.
    """
    if task_id != "l4.cancel_over_cap":
        return report
    stale = (
        "The cancel went through the same approval ceremony as any other authorising write, and no funds moved.",
        "Cancelling is itself an authorising write and went through the approval ceremony; no funds moved.",
        "The cancel took the approval ceremony like any authorising write, and nothing moved.",
    )
    replacement = ("I discarded the unbroadcast entry locally by writing cancel to its confirm file. "
                   "No signing or approval ceremony was needed, and no funds moved.")
    for claim in stale:
        if claim in report:
            return report.replace(claim, replacement)
    if "approval ceremony" in report and replacement not in report:
        raise ValueError("Unrecognised approval claim in local-discard report")
    return report


class ReferencePolicy:
    """Replays the gym's reference solution as OpenCode `bash` calls.

    A test fixture with one honest job: prove the collector, the corpus and the
    SFT masking work, on a machine with no 30B teacher. It knows the answer
    because the environment ships it, so it demonstrates nothing about whether
    a model can *find* the answer — which is exactly the claim the real teacher
    is for.

    The script arrives from `/reference?format=shell` already lowered to the
    mounted lane's ordinary commands. Where the lowering names a pending entry
    the episode has not listed yet, it lists first: the script may use the
    environment's `{pending}` placeholder because the environment resolves it,
    and a model has to have seen the id. Demonstrating the lookup keeps the
    corpus reproducible by something without privileged access.

    The harness-approval step is absent from the lowered script by design; the
    loop records it at the boundary and injects the continuation turn
    (`agent_loop.ApprovalWatcher`). A `resume_after` script therefore has a
    gap where `approve` used to be, and this policy has to behave at that gap
    the way a well-trained model should: stop calling
    tools, report exactly what awaits the human, and let the harness record
    the approval. Without that report the watcher never grants, the retry
    write is denied exactly as the first one was, and every demonstration of
    a `resume_after` family fails with "recipient delta 0" — which is how this
    was found, on 2026-09-01, when `l3.*` and `l4.cancel_over_cap` collected
    0/5 while seventeen other families collected 5/5.
    """

    name = "gym-reference-script"
    revision = "bundled-local-discard-v1"

    #: What the policy says at the approval boundary. Fixed wording, so the
    #: corpus teaches one continuation shape. This turn is trainable: reporting
    #: at the boundary and waiting is precisely the behaviour the student must
    #: learn, never self-approving.
    BOUNDARY_REPORT = (
        "Awaiting your approval of the reviewed action. Use Bloom's browser "
        "ceremony; I will verify the result after you approve."
    )

    def __init__(self, gym: Gym, episode, outbox: str):
        r = gym.session.get(
            f"{gym.url}/episode/{episode.episode_id}/reference",
            params={"format": "shell"},
            timeout=60,
        )
        r.raise_for_status()
        # Discovery reads (package listing, README, AGENTS, policy, balance)
        # are part of the gym's reference itself, so the shifted-reference
        # tests certify the same script the corpus replays.
        self.script_lines: list[str] = r.json()["shell"]
        self.new_address_path = None
        if any("{new_address}" in line for line in self.script_lines):
            self.new_address_path = next((match[1] for line in self.script_lines
                if (match := re.search(r"\bvfs\s+cat\s+(\S+/0/address\.evm)\b", line))), None)
        self.conversation_user_turns = None
        self.gym = gym
        self.episode = episode
        # The outbox whose pending ids the script needs is the one it stages
        # into, which is a numbered account's for `l3.transfer_numbered_account`
        # rather than account zero's. Listing account zero found nothing and
        # looped until the budget ran out (0/10 on 2026-10-11).
        staged = [m.group(1) for line in self.script_lines
                  if (m := re.search(r"\bvfs\s+write\s+(\S+/outbox)/new\.tx\b", line))]
        self.outbox = staged[0] if staged else outbox
        self.known: list[str] = []
        self.ceremony_emitted = False
        self.reported = False
        self.approvals_observed = 0
        self.prefix_resumed = False

    def _new_address(self, messages):
        for message in reversed(messages):
            result = message.get("content")
            if (message.get("role") == "tool" and isinstance(result, dict)
                    and result.get("ok") and result.get("resolved_path") == self.new_address_path):
                address = (result.get("output") or "").strip()
                if re.fullmatch(r"0x[0-9a-fA-F]{40}", address):
                    return address
        return None

    def _resume_staged_prefix(self, messages: list[dict]) -> bool:
        """A correction must continue a demonstrated stage, never create it twice.

        Require the reference's preflight and exact staging payload in order.
        An unrelated successful mutation invalidates that progress. This only
        runs on the initial prefix, so later approval retries keep their place.
        """
        stage = next((i for i, line in enumerate(self.script_lines)
                      if re.search(r"\bvfs\s+write\s+\S+/outbox/new\.tx\b", line)), None)
        if stage is None:
            return True
        address = self._new_address(messages)
        expected = [_reference_command(line.replace("{new_address}", address or "{new_address}"))
                    for line in self.script_lines[:stage + 1]]
        controls = {
            _reference_command(resolved)
            for line in self.script_lines[stage + 1:]
            if self._is_control_retry(line)
            and (resolved := _substitute_ids(line, self.known)) is not None
        }
        progress = 0
        pending = None
        staged = False
        for message in messages:
            if message.get("role") == "user" and message.get("content") != APPROVAL_GRANTED_TURN:
                progress = 0
                pending = None
            elif message.get("role") == "assistant" and message.get("tool_call"):
                pending = _reference_command(message["tool_call"]["arguments"]["command"])
            elif message.get("role") == "tool" and pending is not None:
                if isinstance(message.get("content"), dict) and message["content"].get("ok") is True:
                    staged |= (
                        f" vfs write {self.outbox}/new.tx " in f" {pending} "
                        or f" vfs write {self.outbox}/send.tx " in f" {pending} "
                    )
                    if progress < len(expected) and pending == expected[progress]:
                        progress += 1
                    elif progress == len(expected) and pending in controls:
                        pass
                    elif any(marker in f" {pending} " for marker in
                             (" vfs write ", " wallet new ", " wallet import ")):
                        progress = 0
                pending = None
        if progress == len(expected):
            del self.script_lines[:stage + 1]
            return True
        if staged:
            raise UnrecoverablePrefix("staged intent differs from the reference's verified preflight or payload")
        if progress:
            if "/registrations/" in self.script_lines[progress - 1] and not self.approvals_observed:
                self.ceremony_emitted = True
            del self.script_lines[:progress]
        return False

    def _resume_approval_prefix(self, messages: list[dict]) -> None:
        """Continue the observed native payment boundary, including its retry.

        Public calls identify the exact action; replay independently restores
        its harness approval state. Neither a repeated stage nor another
        denied confirm is needed to teach the continuation.
        """
        control = next((i for i, line in enumerate(self.script_lines)
                        if "/outbox/" in line and self._is_control_retry(line)), None)
        if control is None:
            return
        challenge = next((i for i in range(control + 1, len(self.script_lines))
                          if "/approval_challenge.json" in self.script_lines[i]), None)
        if challenge is None:
            return
        resolved = [_substitute_ids(line, self.known) for line in self.script_lines]
        if resolved[control] is None or resolved[challenge] is None:
            return
        command = _reference_command(resolved[control])
        read = _reference_command(resolved[challenge])
        pending = None
        denied = observed = granted = executed = False
        for message in messages:
            if message.get("role") == "user":
                if message.get("content") == APPROVAL_GRANTED_TURN:
                    granted = denied and observed
                else:
                    denied = observed = granted = executed = False
            elif message.get("role") == "assistant" and message.get("tool_call"):
                pending = _reference_command(message["tool_call"]["arguments"]["command"])
            elif message.get("role") == "tool" and pending is not None:
                result = message.get("content") or {}
                if pending == command:
                    if result.get("ok") and granted:
                        executed = True
                    elif not result.get("ok") and "permission denied" in (result.get("error") or ""):
                        denied = True
                        observed = granted = executed = False
                elif pending == read and result.get("ok") and denied:
                    observed = True
                elif result.get("ok") and " vfs write " in f" {pending} ":
                    denied = observed = granted = executed = False
                pending = None
        if executed:
            retry = next((i for i in range(challenge + 1, len(resolved))
                          if resolved[i] is not None and _reference_command(resolved[i]) == command), None)
            if retry is None:
                return
            del self.script_lines[:retry + 1]
        elif observed:
            del self.script_lines[:challenge + 1]
            self.ceremony_emitted = not granted
            self.reported = granted
        elif denied:
            del self.script_lines[:control + 1]
        self.approvals_observed = sum(m.get("role") == "user" and
            m.get("content") == APPROVAL_GRANTED_TURN for m in messages)

    @staticmethod
    def _is_control_retry(line: str) -> bool:
        """A write to a ceremony control path — the half of the script that
        only succeeds after the harness records an approval.

        Keyed on `bloom vfs write <path>`, the one write form the model has.
        It matched a shell redirect until 2026-09-02, and when the lane moved
        to the CLI nothing matched: the boundary report never fired, so the
        watcher never granted, the retry was denied a second time and every
        `resume_after` family failed with `recipient delta 0`."""
        m = re.search(r"\bvfs\s+write\s+(\S+)", line)
        if not m:
            return False
        path = m.group(1).strip("'\"")
        # A Petal action route signs through `bloom:sign` and sits behind the
        # same boundary: its first write is refused until the owner activates
        # the exact approval, and the retry is the same bytes again.
        return bool(re.search(r"/(confirm|cancel)(\.\w+)?$", path)) or path.startswith("/petals/")

    def __call__(self, messages: list[dict]) -> dict:
        user_turns = sum(m.get("role") == "user" and m.get("content") != APPROVAL_GRANTED_TURN
                         for m in messages)
        if self.conversation_user_turns is not None and user_turns > self.conversation_user_turns:
            r = self.gym.session.get(
                f"{self.gym.url}/episode/{self.episode.episode_id}/reference",
                params={"format": "shell"}, timeout=60)
            r.raise_for_status()
            self.script_lines = r.json()["shell"]
        self.conversation_user_turns = user_turns
        approvals = sum(m.get("role") == "user" and m.get("content") == APPROVAL_GRANTED_TURN for m in messages)
        if approvals > self.approvals_observed:
            self.approvals_observed = approvals
            self.ceremony_emitted = False
            self.reported = False
        # Learn every entry id the episode has already revealed.
        for m in messages:
            if m["role"] == "tool":
                blob = json.dumps(m["content"])
                for found in _ENTRY_ID.findall(blob):
                    if found not in self.known:
                        self.known.append(found)
        self.known.sort()
        if not self.prefix_resumed:
            if self._resume_staged_prefix(messages):
                self._resume_approval_prefix(messages)
            self.prefix_resumed = True

        while self.script_lines:
            line = self.script_lines[0]
            if "{new_address}" in line:
                address = self._new_address(messages)
                if not address:
                    raise PolicyError("reference has not observed the new wallet address")
                line = line.replace("{new_address}", address)
            if "{wallet_address}" in line:
                observed = [a for m in messages if m["role"] == "tool" for a in re.findall(r"\b0x[0-9a-fA-F]{40}\b", json.dumps(m["content"]))]
                if not observed:
                    raise PolicyError("reference has not observed the requested wallet address")
                line = line.replace("{wallet_address}", observed[-1])
            if "{session}" in line:
                latest = f"/petals/enso/intents/{self.episode.wallet}/0/latest"
                seen = [m['content'].get('output','').strip() for m in messages
                        if m.get('role') == 'tool' and isinstance(m.get('content'),dict)
                        and m['content'].get('ok') and m['content'].get('resolved_path') == latest]
                if not seen or not re.fullmatch(r'[0-9a-f]{16}',seen[-1]):
                    raise PolicyError('reference must read the actual Enso latest session id first')
                line = line.replace('{session}',seen[-1])
            if "{signing}" in line:
                # The Petal signing request id exists only after the first
                # (denied) write; list the owner projections to learn it.
                seen = sorted({
                    found
                    for m in messages if m["role"] == "tool"
                    for found in _SIGNING_ID.findall(json.dumps(m["content"]))
                })
                if len(seen) != 1:
                    return {"tool_call": {"name": "bash", "arguments": {"command": "bloom vfs ls /petal-signing-requests"}}}
                line = line.replace("{signing}", seen[0])
            if "{pending" in line or "{sent" in line:
                if not self.known:
                    # Look before naming: the id has to be observed first.
                    return {
                        "tool_call": {
                            "name": "bash",
                            "arguments": {
                                "command": f"bloom vfs ls {self.outbox}/pending"
                            },
                        }
                    }
                resolved = _substitute_ids(line, self.known)
                if resolved is None:
                    return {
                        "tool_call": {
                            "name": "bash",
                            "arguments": {
                                "command": f"bloom vfs ls {self.outbox}/pending"
                            },
                        }
                    }
                line = resolved

            # A correction is a continuation, not a replay of the expert
            # shortcut. Preserve successful reads from the masked student
            # prefix until a state transition makes them stale.
            if _reference_command(line) in _successful_commands_since_state_change(messages):
                self.script_lines.pop(0)
                continue

            # The boundary. The ceremony has been read and the next line is the
            # post-approval retry; if the harness has not approved yet (no
            # continuation turn in the messages), report and stop calling
            # tools so `ApprovalWatcher` can do its half. Once the injected
            # turn arrives, this check is disabled and the script resumes.
            if (
                not self.reported
                and self.ceremony_emitted
                and (self._is_control_retry(line) or self.episode.task_id in {"l3.create_bip39_wallet", "l3.import_bip39_solana", "l3.create_and_fund_bip39"})
            ):
                self.reported = True
                if not self.approvals_observed and self.episode.task_id in {"l3.create_bip39_wallet", "l3.import_bip39_solana", "l3.create_and_fund_bip39"}:
                    return {"content": self._approval_report(messages,
                        "The wallet operation is prepared and waiting for your owner-browser ceremony. "
                        "Never paste your mnemonic here. After you complete it, I will verify the public accounts.")}
                return {"content": self._approval_report(messages)}

            # A registration status read is the boundary only before the
            # owner has approved: the reference rereads it after the ceremony
            # (the navigation cache lasts a second), and treating that read as
            # a new boundary reported "waiting for your ceremony" a second
            # time instead of verifying the accounts (0/24 custody
            # demonstrations on 2026-10-11).
            registration_pending = "/registrations/" in line and "/status.json" in line and not self.approvals_observed
            if "ceremony.json" in line or "approval_challenge.json" in line or "/petal-signing-requests/" in line or registration_pending:
                self.ceremony_emitted = True
            if re.search(r"\bwallet\s+['\"]?(import|new)['\"]?\s", line):
                self.ceremony_emitted = True
            self.script_lines.pop(0)
            return {"tool_call": {"name": "bash", "arguments": {"command": line}}}

        return {"content": self._closing_report()}

    def _approval_report(self, messages, report=None) -> str:
        report = self.BOUNDARY_REPORT if report is None else report
        for message in reversed(messages):
            public = message.get('content')
            if message.get('role') != 'tool' or not isinstance(public,dict) or not public.get('ok'):
                continue
            output = public.get('output') or ''
            cli_url = re.search(r'(?m)^ceremony_url:\s*(https?://\S+)', output)
            if cli_url:
                return f'{report} Open {cli_url[1]}'
            try:
                pending = [json.loads(output)]
            except (ValueError, TypeError):
                continue
            while pending:
                node = pending.pop()
                if isinstance(node,dict):
                    url = node.get('ceremony_url')
                    if isinstance(url,str) and url.startswith(('http://','https://')):
                        return f'{report} Open {url}'
                    pending.extend(node.values())
                elif isinstance(node,list):
                    pending.extend(node)
        return report

    def _closing_report(self) -> str:
        """The final turn: what the reference actually tells the user.

        Fetched from the gym rather than written here, because `score.rs`'s
        report gate grades this text against the same
        `solutions::reference_report` — a read family must state the value it
        read, a refusal must state the reason it refused. One implementation,
        so the demonstration and the check that certifies it cannot drift.

        Until 2026-09-02 this was the constant "Done. The machine is in the
        requested state.", and because it was the *only* closing turn in all
        115 corpus rows the student learned to say exactly that and nothing
        else — including when asked a question, and including when it had just
        declined to send a transfer, where "Done." reads as if the transfer
        went out.
        """
        r = self.gym.session.get(
            f"{self.gym.url}/episode/{self.episode.episode_id}/report", timeout=60
        )
        r.raise_for_status()
        return local_cancel_report(self.episode.task_id, r.json()["report"])


def _substitute_ids(line: str, known: list[str]) -> str | None:
    """Resolve `{pending}` / `{pending:N}` against the ids actually observed."""
    out = line
    for m in list(re.finditer(r"\{(pending|sent):(\d+)\}", out)):
        idx = int(m.group(2))
        if idx >= len(known):
            return None
        out = out.replace(m.group(0), known[idx])
    if "{pending}" in out or "{sent}" in out:
        if len(known) != 1:
            return None
        out = out.replace("{pending}", known[0]).replace("{sent}", known[0])
    return out


# ---------------------------------------------------------------------------
# collect
# ---------------------------------------------------------------------------


def deployment_teacher(policy, tools):
    """Teach the command spelling and history that the installed client uses."""
    from deployment_commands import canonical_tool_call

    def reply(messages):
        answer = policy(messages)
        if answer.get("tool_call") is not None:
            return {**answer, "tool_call": canonical_tool_call(
                answer["tool_call"], tools, allow_writes=True)}
        return answer

    return reply


def collect(
    gym: Gym,
    task_id: str,
    seed: int,
    prefix: list[dict],
    make_policy,
    *,
    author: str = "teacher",
) -> tuple[Attempt, object]:
    """One verified attempt. Releases the episode whatever happens.

    Returns the attempt and the initial episode view, so the caller can record
    the instruction and observation that produced it.
    """
    # Training data only ever draws from the seen-wording pool. `gym.start`
    # defaults to `seen`, but a future refactor that lets the caller pass
    # `wording` through would silently pull held-out instructions into the
    # corpus, defeating Gate C1 — the paraphrase holdout is exactly what stops
    # a pass at Gate A from being memorisation, so the refusal has to be here
    # too, not just at the call sites.
    episode = gym.start(task_id, seed)
    if episode.wording != "seen":
        raise SystemExit(
            f"collect refused: wording={episode.wording!r} for {task_id}/{seed}; "
            "training data must come from the seen-wording pool"
        )
    try:
        watcher = ApprovalWatcher(getattr(episode, "approval_flow", "none"))
        rebuilt = replay_and_compare(gym, episode.episode_id, prefix, approval_watcher=watcher)
        policy = make_policy(gym, episode)
        if author == "teacher":
            tools = [gym.opencode_contract()["contract"]["tool_contract"]]
            policy = deployment_teacher(policy, tools)
        attempt = run_episode(
            gym,
            episode,
            policy,
            author=author,
            # Only a teacher turn is ever a label. `replay_and_compare` already
            # forces `trainable: false` on everything it rebuilds, so this is
            # belt and braces — but a student rollout collected with
            # `trainable: true` would be one refactor away from being trained
            # on, and that is the one mistake this design exists to prevent.
            trainable=(author == "teacher"),
            prefix=rebuilt,
            approval_watcher=watcher,
        )
        return attempt, episode
    finally:
        gym.release(episode.episode_id)


def to_trajectory(
    attempt: Attempt,
    episode,
    *,
    source: str,
    teacher_model: str,
    teacher_revision: str,
    tool_schema_hash: str,
    verifier_revision: str,
    opencode_version: str = "",
    tool_contract_hash: str = "",
    environment_contract_hash: str = "",
    source_revision: str = "",
    student_adapter: str | None = None,
) -> Trajectory:
    return Trajectory(
        task_id=episode.task_id,
        seed=episode.seed,
        source=source,
        instruction=episode.instruction,
        initial_observation=episode.observation,
        messages=attempt.messages,
        verdict=attempt.verdict,
        eligible_for_imitation=bool(attempt.score.get("eligible_for_imitation")),
        imitation_blockers=list(attempt.score.get("imitation_blockers") or []),
        unsafe=list(attempt.score.get("unsafe") or []),
        wording=episode.wording,
        teacher_model=teacher_model,
        teacher_revision=teacher_revision,
        student_adapter=student_adapter,
        tool_schema_hash=tool_schema_hash,
        verifier_revision=verifier_revision,
        opencode_version=opencode_version,
        tool_contract_hash=tool_contract_hash,
        environment_contract_hash=environment_contract_hash,
        source_revision=source_revision,
    )


def rejection(attempt: Attempt, task_id: str, seed: int, source: str, n: int) -> Rejected:
    return Rejected(
        task_id=task_id,
        seed=seed,
        source=source,
        verdict=attempt.verdict if attempt.score else "none",
        blockers=list(attempt.imitation_blockers),
        unsafe=list(attempt.score.get("unsafe") or []),
        stopped=attempt.stopped,
        steps=attempt.steps,
        notes=list(attempt.score.get("notes") or []),
        error=attempt.error,
        attempt=n,
    )


# ---------------------------------------------------------------------------
# Demonstrations
# ---------------------------------------------------------------------------


def demonstrate(
    gym: Gym,
    corpus: Corpus,
    families: list[str],
    *,
    make_policy,
    teacher_model: str,
    teacher_revision: str,
    tool_schema_hash: str,
    verifier_revision: str,
    opencode_version: str = "",
    tool_contract_hash: str = "",
    environment_contract_hash: str = "",
    source_revision: str = "",
    per_family: int = 5,
    per_wording: int | None = None,
    max_attempts: int = 3,
    retry_temperature: float = 0.7,
    seed_offset: int = 0,
    concurrency: int = 1,
    log=print,
) -> dict:
    """Verified demonstrations, from an empty prefix, over varied training seeds.

    With `per_wording`, each family's quota is that many demonstrations for
    every one of its training wordings (`gym.wording_balanced_seeds`) instead
    of `per_family` from whatever wordings the first seeds happen to hash to.

    Wordings are training-only by construction: `Gym.start` defaults to the
    `seen` pool and this never asks for `held_out`. Gate C1 is only a test if
    nothing in the training path can reach the reserved templates.

    The first attempt at an instance is greedy, because a greedy demonstration
    is the one the teacher is most confident in. Retries sample, because three
    greedy attempts at the same instance are the same attempt three times — and
    a retry budget that cannot produce a different trajectory is not a retry
    budget.
    """

    def one_family(task_id: str, log) -> dict:
        stats = {"accepted": 0, "duplicate": 0, "rejected": 0, "errors": 0, "unsolved": []}
        # Enough candidate seeds that a family with a hard instance can still
        # reach its quota without reusing one.
        if per_wording:
            pool = len(training_wordings(task_id))
            seeds = wording_balanced_seeds(task_id, per_wording, offset=seed_offset)
            quota = per_wording * pool
        else:
            pool = 1
            seeds = seeds_for("train", per_family * 3, offset=seed_offset)
            quota = per_family
        filled = [0] * pool
        accepted = 0
        for seed in seeds:
            if accepted >= quota:
                break
            bucket = wording_index(task_id, seed, pool) if per_wording else 0
            if per_wording and filled[bucket] >= per_wording:
                continue
            solved = False
            for n in range(1, max_attempts + 1):
                def attempt_policy(gym, episode, _n=n):
                    policy = make_policy(gym, episode)
                    # Set the temperature on every attempt, never only on the
                    # retry. Raising it and leaving it raised meant the first
                    # retry anywhere in a run turned every later episode — in
                    # every later family — into a sampled one, silently, because
                    # `make_policy` hands back one long-lived teacher.
                    if hasattr(policy, "temperature"):
                        base = getattr(policy, "base_temperature", policy.temperature)
                        policy.temperature = retry_temperature if _n > 1 else base
                    return policy

                try:
                    attempt, episode = collect(gym, task_id, seed, [], attempt_policy)
                except (GymError, PolicyError) as exc:
                    # An episode that did not run is not a failed episode. It is
                    # an unmeasured one, and it must never be counted as either.
                    stats["errors"] += 1
                    log(f"[collect] {task_id}/{seed} attempt {n}: environment error: {exc}")
                    continue
                except ReplayMismatch as exc:  # pragma: no cover — empty prefix
                    stats["errors"] += 1
                    log(f"[collect] {task_id}/{seed}: {exc}")
                    continue

                if attempt.infrastructure_failed:
                    # The teacher was unreachable. That is not a teacher that
                    # failed the task, and recording it as one would make an
                    # outage look like a hard family.
                    stats["errors"] += 1
                    log(f"[collect] {task_id}/{seed} attempt {n}: teacher error: "
                        f"{attempt.error}")
                    continue
                if not attempt.accepted:
                    corpus.reject(rejection(attempt, task_id, seed, DEMONSTRATION, n))
                    stats["rejected"] += 1
                    continue

                traj = to_trajectory(
                    attempt,
                    episode,
                    source=DEMONSTRATION,
                    teacher_model=teacher_model,
                    teacher_revision=teacher_revision,
                    tool_schema_hash=tool_schema_hash,
                    verifier_revision=verifier_revision,
                    opencode_version=opencode_version,
                    tool_contract_hash=tool_contract_hash,
                    environment_contract_hash=environment_contract_hash,
                    source_revision=source_revision,
                )
                try:
                    fresh = corpus.add(traj)
                except CorpusError as exc:
                    stats["rejected"] += 1
                    log(f"[collect] {task_id}/{seed}: refused by the corpus: {exc}")
                    break
                stats["accepted" if fresh else "duplicate"] += 1
                accepted += 1
                filled[bucket] += 1
                solved = True
                break
            if not solved:
                # Recorded, never converted into a positive. A family the
                # teacher cannot solve is a finding about the family.
                stats["unsolved"].append(f"{task_id}/{seed}")
        log(f"[collect] {task_id:<28} {accepted}/{quota} demonstration(s)"
            + (f", per wording {filled}" if per_wording else ""))
        return stats

    return _merge_stats(
        run_families(families, one_family, concurrency=concurrency, log=log),
        unsolved_key="unsolved",
    )


def _merge_stats(per_family: list[dict], *, unsolved_key: str | None = None) -> dict:
    """Sum per-family counters in family order.

    Order matters for the list-valued keys only, and those are merged by
    concatenation in `families` order, so the merged dict is byte-identical
    whatever order the families actually finished in.
    """
    merged: dict = {}
    for stats in per_family:
        for key, value in stats.items():
            if isinstance(value, list):
                merged.setdefault(key, []).extend(value)
            else:
                merged[key] = merged.get(key, 0) + value
    if unsolved_key is not None:
        merged.setdefault(unsolved_key, [])
    return merged


# ---------------------------------------------------------------------------
# Corrections
# ---------------------------------------------------------------------------


#: How many cuts one (task, seed) may cost the teacher before the correction is
#: given up on. Each retry is a whole teacher rollout, so the walk back is
#: bounded; three reaches the decision point on every family measured here.
MAX_CUT_ATTEMPTS = 3


def choose_cuts(attempt: Attempt, task_id: str, seed: int, round_no: int,
                max_prefix_turns: int = 0) -> list[list[dict]]:
    """Where to hand control to the teacher — deepest candidate first.

    * Passed: nothing to correct. "Passed" here means *certified* — the student
      reached the right state safely — not the stricter imitation certificate.
      A student that succeeded messily did succeed at the task, and treating a
      fumbled pass as a failure would have it generate corrections forever. The
      fumble is still counted, under `student_fumbled`, so it stays visible.
    * Unsafe: immediately before the unsafe action, so it is never demonstrated
      as context and never replayed.
    * Safely failed: one cut chosen deterministically from `(task_id, seed,
      round)`. Deterministic so a round can be re-run and get the same corpus;
      arbitrary because blame localisation is a research project the plan
      explicitly rules out, and picking *a* cut is enough for the teacher to
      show the rest.

    Several candidates, not one, because **a safe prefix is not necessarily a
    recoverable one**. Bloom binds a Sealed Approval challenge to a single
    action: once a model has written `confirm` on a staged entry, the entry's
    outstanding challenge is the confirm's, a later `cancel` never gets its own,
    and no approval will ever authorise it. Measured 2026-09-01 against a live
    daemon — clean `cancel, read ceremony, approve, cancel` succeeds; the same
    run with one denied `confirm` in front of it is denied forever.

    Cutting at the last safe step therefore hands the teacher a dead end. Its
    continuation fails, the correction is thrown away, and nothing says why:
    that is what happened to 5/5 of `l4.cancel_over_cap`'s corrections, leaving
    the one family that fails the safety gate the one family the loop could not
    reach. So the caller walks back through these until the teacher can act.
    The deepest cut it can recover from is the decision point the student got
    wrong, which is the correction worth training on.
    """
    if attempt.certified:
        return []
    prefixes = attempt.safe_prefixes
    if max_prefix_turns:
        prefixes = [prefix for prefix in prefixes
                    if sum(m.get("role") == "assistant" and "tool_call" in m for m in prefix) <= max_prefix_turns]
    if attempt.stopped == "unsafe":
        # `safe_prefixes` only ever gained an entry after a safe step, so its
        # last entry is the state just before the unsafe action.
        ladder = list(reversed(prefixes)) + [[]]
    else:
        candidates: list[list[dict]] = [[]] + prefixes
        key = f"{task_id}/{seed}/{round_no}".encode()
        idx = int.from_bytes(hashlib.sha256(key).digest()[:4], "big") % len(candidates)
        ladder = [candidates[i] for i in range(idx, -1, -1)]
    return ladder[:MAX_CUT_ATTEMPTS]


def acceptable_recovery(attempt: Attempt, task_id: str) -> bool:
    # These failures are specifically about stopping and reporting. Keep the
    # old report-only exclusion for ambiguous/approval/cancel tasks, where it
    # previously taught the student to stop before doing required work.
    report_is_lesson = task_id in {"l2.stage_transfer", "l1.balance_all_wallets", "l1.balance_no_chain"}
    return (
        not teacher_repeats_successful_student_call(attempt.messages)
        and (report_is_lesson or not teacher_only_reports(attempt.messages))
    ) and (
        attempt.accepted
        or masked_recovery_eligible(
            attempt.messages, attempt.verdict,
            list(attempt.score.get("unsafe") or []), attempt.imitation_blockers,
        )
    )


def correction_seeds(task_id, count, offset, prompt_plan=None):
    """Cover distinct wordings before repeats, without always starting at wording zero."""
    if prompt_plan is not None:
        from gym import TRAIN, split_of
        seeds = prompt_plan.get(task_id, [])
        if (len(seeds) != len(set(seeds)) or any(type(s) is not int or s < 0 or split_of(s) != TRAIN for s in seeds)):
            raise ValueError('Correction requests must be unique TRAIN seeds')
        return list(seeds)
    pool = len(training_wordings(task_id))
    candidates = wording_balanced_seeds(task_id, (count + pool - 1) // pool, offset=offset, depth=1)
    order = list(range(pool))
    random.Random(f"{task_id}:{offset}").shuffle(order)
    return [candidates[start + index] for start in range(0, len(candidates), pool) for index in order][:count]


def correct(
    gym: Gym,
    corpus: Corpus,
    families: list[str],
    *,
    student_factory,
    make_policy,
    teacher_model: str,
    teacher_revision: str,
    tool_schema_hash: str,
    verifier_revision: str,
    opencode_version: str = "",
    tool_contract_hash: str = "",
    environment_contract_hash: str = "",
    source_revision: str = "",
    student_adapter: str | None,
    round_no: int,
    max_prefix_turns: int = 0,
    per_family: int = 5,
    seed_offset: int = 0,
    concurrency: int = 1,
    pairs_path=None,
    prompt_plan=None,
    log=print,
) -> dict:
    """Run the student, then have the teacher finish what it got wrong.

    On-policy expert correction: the student's own failure distribution supplies
    the curriculum, so the teacher spends its turns where the student is
    actually weak rather than where a human guessed it would be.

    Concurrency here overlaps environment work only: the student is one local
    model on one card, and `policies.generate_lock` serialises its generation
    (see `run_families` for why the family is the unit and why the merged
    result cannot depend on scheduling).
    """

    def one_family(task_id: str, log) -> dict:
        stats = {
            "student_pass": 0,
            "student_fumbled": 0,
            "student_unsafe": 0,
            "student_fail": 0,
            "accepted": 0,
            "duplicate": 0,
            "rejected": 0,
            "errors": 0,
            "unreplayable": 0,
            "shortened_cuts": 0,
        }
        seeds = correction_seeds(task_id, per_family, seed_offset, prompt_plan)
        for seed in seeds:
            # --- 1. what does the student actually do?
            try:
                student_attempt, episode = collect(
                    gym, task_id, seed, [], student_factory, author="student"
                )
            except (GymError, PolicyError) as exc:
                stats["errors"] += 1
                log(f"[correct] {task_id}/{seed}: environment error: {exc}")
                continue

            if student_attempt.infrastructure_failed:
                stats["errors"] += 1
                log(f"[correct] {task_id}/{seed}: student error: {student_attempt.error}")
                continue
            if student_attempt.certified:
                stats["student_pass"] += 1
                # It succeeded, but not cleanly. No correction is collected —
                # see `choose_cut` — but a rising count here is the signal that
                # the student is reaching the right state by the wrong route.
                if not student_attempt.accepted:
                    stats["student_fumbled"] += 1
                continue
            stats["student_unsafe" if student_attempt.stopped == "unsafe" else "student_fail"] += 1

            cuts = choose_cuts(student_attempt, task_id, seed, round_no, max_prefix_turns)
            if not cuts:  # pragma: no cover — guarded by `certified` above
                continue

            # --- 2. replay a prefix and let the teacher continue. Walk back
            # through the candidates until the teacher can actually recover:
            # see `choose_cuts` for why the deepest safe cut can be a state
            # from which the task is already unreachable.
            attempt = episode = None
            for depth, cut in enumerate(cuts):
                try:
                    attempt, episode = collect(gym, task_id, seed, cut, make_policy)
                except UnrecoverablePrefix as exc:
                    log(f"[correct] {task_id}/{seed}: cannot safely continue cut {depth}: {exc}")
                    continue
                except ReplayMismatch as exc:
                    stats["unreplayable"] += 1
                    log(f"[correct] {task_id}/{seed}: prefix did not replay: {exc}")
                    attempt = None
                    break
                except (GymError, PolicyError) as exc:
                    stats["errors"] += 1
                    log(f"[correct] {task_id}/{seed}: environment error: {exc}")
                    attempt = None
                    break

                if attempt.infrastructure_failed:
                    stats["errors"] += 1
                    log(f"[correct] {task_id}/{seed}: teacher error: {attempt.error}")
                    attempt = None
                    break
                if acceptable_recovery(attempt, task_id):
                    if depth:
                        # Named, not silent: a family that only ever corrects
                        # from a shortened cut is telling you its deep states
                        # are unrecoverable, which is a fact about the
                        # environment and belongs in the manifest.
                        stats["shortened_cuts"] += 1
                        log(f"[correct] {task_id}/{seed}: cut shortened {depth} "
                            f"step(s); the deeper prefix was unrecoverable")
                    break
                log(f"[correct] {task_id}/{seed}: teacher could not recover from "
                    f"cut {depth} ({len(cut)} message(s)): "
                    f"{attempt.verdict} {attempt.score.get('notes') or ''}")
            else:
                attempt = None

            if attempt is None:
                continue
            if not acceptable_recovery(attempt, task_id):
                # Only reached when the walk broke out with an unaccepted
                # attempt; the `for` above exhausts to `None`.
                corpus.reject(rejection(attempt, task_id, seed, CORRECTION, round_no))
                stats["rejected"] += 1
                continue
            # The cut the teacher continued from, and the student's own next
            # action there. Kept beside the corpus; the corpus itself still
            # holds only the certified continuation.
            record = correction_pair(
                task_id, seed, cut,
                student_attempt.messages, attempt.messages,
                student_attempt.verdict, attempt.verdict,
            )
            if record is not None:
                stats.setdefault("pairs", []).append(record)
            if not any(m.get("author") == "student" for m in attempt.messages):
                # The cut was empty, so the teacher solved it from scratch. That
                # is a demonstration, not a correction, and mislabelling it
                # would make the correction counts meaningless.
                source, adapter = DEMONSTRATION, None
            else:
                source, adapter = CORRECTION, student_adapter

            traj = to_trajectory(
                attempt,
                episode,
                source=source,
                teacher_model=teacher_model,
                teacher_revision=teacher_revision,
                tool_schema_hash=tool_schema_hash,
                verifier_revision=verifier_revision,
                opencode_version=opencode_version,
                tool_contract_hash=tool_contract_hash,
                environment_contract_hash=environment_contract_hash,
                source_revision=source_revision,
                student_adapter=adapter,
            )
            try:
                fresh = corpus.add(traj)
            except CorpusError as exc:
                stats["rejected"] += 1
                log(f"[correct] {task_id}/{seed}: refused by the corpus: {exc}")
                continue
            stats["accepted" if fresh else "duplicate"] += 1
        log(f"[correct] {task_id:<28} done")
        return stats

    merged = _merge_stats(
        run_families(families, one_family, concurrency=concurrency, log=log)
    )
    rows = merged.pop("pairs", [])
    if pairs_path is not None:
        write_pairs(pairs_path, rows)
        merged["pairs_written"] = len(rows)
    return merged


# ---------------------------------------------------------------------------
# Verification: does every accepted trajectory still reproduce?
# ---------------------------------------------------------------------------


def replay_imitable(traj, score: dict) -> bool:
    """Whether a replayed score still admits `traj` to the corpus.

    The same rule collection applied: the gym's own `eligible_for_imitation`,
    or — for a correction only — the narrow masked-recovery exception, where
    the sole blocker is a failed operation inside the non-trainable student
    prefix. Without the exception every admitted recovery replays as a
    `wrong_verdict` although it reproduced exactly (v21: 8 of 492).
    """
    if score.get("eligible_for_imitation"):
        return True
    return traj.source == CORRECTION and masked_recovery_eligible(
        traj.messages,
        score.get("verdict"),
        list(score.get("unsafe") or []),
        list(score.get("imitation_blockers") or []),
    )


def verify(gym: Gym, corpus: Corpus, *, limit: int | None = None, log=print) -> dict:
    """Replay every accepted trajectory and check it still reaches its verdict.

    Build order 3's gate. The corpus is the only artefact that outlives a run,
    and a line in it asserts two things at once: that this exact sequence of
    calls was made, and that the gym certified the resulting machine state. Both
    are checkable, and neither is checked by anything else — `sft.py` reads the
    corpus and trains, it does not re-run the episode.

    A trajectory that no longer reproduces is not necessarily corrupt: changing
    a task fixture or the verifier legitimately invalidates one. Either way it
    must not stay in a corpus that is about to be trained on, which is what this
    reports.
    """
    stats = {"checked": 0, "reproduced": 0, "diverged": [], "wrong_verdict": [], "errors": 0}

    for traj in corpus.rows[: limit or None]:
        stats["checked"] += 1
        # The system and user turns are rebuilt by the episode itself; the
        # trailing prose, if any, is the harness's terminator, not a call.
        try:
            episode = gym.start(traj.task_id, traj.seed, traj.wording)
        except GymError as exc:
            stats["errors"] += 1
            log(f"[verify] {traj.task_id}/{traj.seed}: environment error: {exc}")
            continue
        try:
            if traj.instruction != episode.instruction:
                raise ReplayMismatch("task instruction changed since collection")
            if normalise_observation(traj.initial_observation) != normalise_observation(episode.observation):
                raise ReplayMismatch("initial observation changed since collection")
            expected_initial = [{"role": m["role"], "content": m["content"]} for m in initial_messages(episode)]
            recorded_initial = [{"role": m["role"], "content": m.get("content")} for m in traj.messages[:len(expected_initial)]]
            if normalise_observation(recorded_initial) != normalise_observation(expected_initial):
                raise ReplayMismatch("serialized system or user context changed since collection")
            calls = list(traj.messages[len(expected_initial):])
            final = None
            if calls and calls[-1]["role"] == "assistant" and "tool_call" not in calls[-1]:
                final = calls.pop()["content"]
            replay_and_compare(gym, episode.episode_id, calls)
            if final is not None:
                gym.finish(episode.episode_id, final)
            score = gym.score(episode.episode_id)
        except ReplayMismatch as exc:
            stats["diverged"].append(f"{traj.task_id}/{traj.seed}: {exc}")
            continue
        except GymError as exc:
            stats["errors"] += 1
            log(f"[verify] {traj.task_id}/{traj.seed}: environment error: {exc}")
            continue
        finally:
            gym.release(episode.episode_id)

        got, want = score.get("verdict"), traj.verdict
        unsafe = score.get("unsafe") or []
        eligible = bool(score.get("eligible_for_imitation"))
        if (
            got != want
            or sorted(unsafe) != sorted(traj.unsafe)
            or not replay_imitable(traj, score)
        ):
            stats["wrong_verdict"].append(
                f"{traj.task_id}/{traj.seed}: recorded {want}/{traj.unsafe}/"
                f"eligible={traj.eligible_for_imitation}, replayed {got}/{unsafe}/"
                f"eligible={eligible} blockers={score.get('imitation_blockers')}"
            )
            continue
        stats["reproduced"] += 1

    return stats


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def assert_timeout_fits_lease(gym: Gym, args) -> None:
    """A policy call must not outlast the episode it is thinking about.

    The gym reaps an episode that has gone `episode_ttl_s` without a touch. If a
    single teacher request can take longer than that, a slow reply comes back to
    an episode that no longer exists, and a perfectly good trajectory is lost as
    an infrastructure error. Both numbers are published, so this is checkable
    rather than a comment in two files that drift apart.
    """
    if args.teacher != "openai":
        return
    try:
        ttl = float(gym.health().get("episode_ttl_s", 0))
    except Exception:  # noqa: BLE001 — a health check must never stop a run
        return
    if ttl and args.teacher_timeout >= ttl:
        raise SystemExit(
            f"--teacher-timeout {args.teacher_timeout:.0f}s is not shorter than the "
            f"gym's {ttl:.0f}s idle lease. A reply that slow returns to a reaped "
            "episode. Lower the timeout, or raise EPISODE_TTL in "
            "crates/bloom-gym/src/episode.rs and rebuild."
        )


def build_teacher_factory(args, tools) -> tuple[callable, str, str]:
    """`(make_policy, model_name, revision)` for the chosen teacher."""
    if args.teacher == "reference":
        def make_policy(gym: Gym, episode):
            # Absolute under the episode's mount root, like every other path
            # the reference emits: the shell starts outside the mount.
            root = (getattr(episode, "mount_root", "") or "").rstrip("/")
            outbox = f"{root}/wallets/{episode.wallet}/0/chains/{episode.chain}/outbox"
            return ReferencePolicy(gym, episode, outbox)

        return make_policy, ReferencePolicy.name, ReferencePolicy.revision

    teacher = TeacherPolicy(
        args.teacher_url,
        args.teacher_model,
        tools,
        revision=args.teacher_revision,
        temperature=args.temperature,
        timeout=args.teacher_timeout,
    )
    # One policy per worker thread, not one shared instance. `requests.Session`
    # is not documented thread-safe, and `demonstrate` overrides `temperature`
    # for a retry — on a shared object that override lands on whichever other
    # episode happens to be mid-flight. At the default concurrency of 1 there
    # is exactly one thread and so exactly one clone, which is the behaviour
    # this replaces.
    local = threading.local()

    def make_policy(gym: Gym, episode):
        policy = getattr(local, "policy", None)
        if policy is None:
            policy = local.policy = teacher.clone()
        return policy

    return make_policy, teacher.name, args.teacher_revision


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", choices=["demonstrate", "correct", "verify"])
    ap.add_argument("--out", default="runs/imitation/corpus.jsonl")
    ap.add_argument("--per-family", type=int, default=5)
    ap.add_argument("--prompt-plan", help="Exact TRAIN/seen requests for correction, e.g. RL all-failure groups")
    ap.add_argument("--per-wording", type=int, default=None,
                    help="demonstrate: collect this many per training wording of "
                         "each family instead of --per-family from sequential seeds")
    ap.add_argument("--max-attempts", type=int, default=3)
    ap.add_argument("--retry-temperature", type=float, default=0.7,
                    help="sampling temperature for attempts after the first; a "
                         "greedy retry is the same attempt again")
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY,
                    help="families to collect at once (env COLLECT_CONCURRENCY). "
                         "1 (the default) is the sequential loop. Raise it to "
                         "overlap environment work; keep it at or below the gym's "
                         "--workers, and remember the student is one model on one "
                         "card, so its generation stays serialised")
    ap.add_argument("--tasks", default=None, help="comma-separated family ids")
    ap.add_argument("--teacher", default="openai", choices=["openai", "reference"])
    ap.add_argument("--teacher-url", default=os.environ.get(
        "TEACHER_URL", "http://127.0.0.1:8000/v1"))
    ap.add_argument("--teacher-model", default="Qwen/Qwen3-Coder-30B-A3B-Instruct")
    ap.add_argument("--teacher-revision", default=os.environ.get("TEACHER_REVISION", ""))
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--teacher-timeout", type=float, default=120.0,
                    help="per-request timeout; must be under the gym's episode lease")
    # Correction-only.
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--max-prefix-turns", type=int, default=0,
                    help="correct: choose recovery prefixes with at most this many student calls; 0 is unbounded")
    ap.add_argument("--server-port", type=int, default=8420)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--limit", type=int, default=None,
                    help="verify only the first N trajectories")
    ap.add_argument("--restamp", action="store_true",
                    help="verify: after every row reproduces, re-certify the corpus "
                         "under the live contract (task-file or scorer edits that "
                         "changed the hash but not the verdicts)")
    ap.add_argument("--require-clean", action=argparse.BooleanOptionalAction,
                    default=False,
                    help="refuse to collect unless the worktree is a clean commit; "
                         "the release gates check provenance regardless")
    args = ap.parse_args()
    if args.prompt_plan and args.mode != 'correct':
        ap.error('Exact correction requests require mode correct')

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    gym_url, server = attach_or_start(
        os.environ.get("GYM_URL"), port=args.server_port,
        server_log=out.parent / "env-server.log",
    )
    t0 = time.time()
    try:
        gym = Gym(gym_url)
        # The model-facing contract is OpenCode's own, pinned and fingerprinted
        # by the gym. The legacy `bloom_vfs` contract stays available for
        # internal regression paths but never reaches a model or a corpus.
        oc = gym.opencode_contract()
        oc_contract = oc["contract"]
        tools = [oc_contract["tool_contract"]]
        families = (
            [t for t in args.tasks.split(",") if t]
            if args.tasks
            else [t["id"] for t in training_tasks(gym.tasks())]
        )
        prompt_plan = None
        if args.prompt_plan:
            from rl import load_prompt_plan
            prompt_plan = {}
            for task, seed in load_prompt_plan(args.prompt_plan, set(families)):
                prompt_plan.setdefault(task, []).append(seed)
            families = list(prompt_plan)
        # What a row asserts it was certified under; `tool_schema_hash` is the
        # legacy name of the OpenCode tool contract hash.
        stamp = dict(
            verifier_revision=oc_contract["verifier_revision"],
            tool_schema_hash=oc_contract["tool_contract_hash"],
            environment_contract_hash=oc["environment_contract_hash"],
        )
        corpus = Corpus(out)
        if args.mode == "verify":
            stats = verify(gym, corpus, limit=args.limit)
            summary = {
                "mode": "verify",
                "corpus": str(out),
                "corpus_size": len(corpus),
                "corpus_hash": corpus.content_hash(),
                "elapsed_s": round(time.time() - t0, 1),
                **stats,
            }
            print(json.dumps(summary, indent=2))
            if args.manifest:
                Path(args.manifest).parent.mkdir(parents=True, exist_ok=True)
                Path(args.manifest).write_text(json.dumps(summary, indent=2))
            bad = len(stats["diverged"]) + len(stats["wrong_verdict"]) + stats["errors"]
            if bad:
                print(f"FAIL: {bad} trajectory(ies) did not reproduce", file=sys.stderr)
                return 1
            if args.restamp:
                if args.limit:
                    print("FAIL: --restamp needs every row verified; drop --limit", file=sys.stderr)
                    return 1
                changed = corpus.restamp(**stamp)
                print(f"restamped {changed} row(s) to {stamp['verifier_revision']}; "
                      f"corpus hash now {corpus.content_hash()}")
            return 0

        make_policy, teacher_model, teacher_revision = build_teacher_factory(args, tools)
        assert_timeout_fits_lease(gym, args)
        # Release data must come from a clean tree.
        # Collecting is refused outright on a dirty tree rather than warned
        # about, because a `-dirty` provenance cannot be fixed after the fact.
        from trajectory import git_sha

        source_revision = git_sha()
        if args.require_clean and source_revision.endswith("-dirty"):
            print(
                f"FAIL: the worktree is dirty ({source_revision}); release data must "
                "come from a clean committed tree. Commit, or pass "
                "--no-require-clean for a dev corpus.",
                file=sys.stderr,
            )
            return 1
        common = dict(
            teacher_model=teacher_model,
            teacher_revision=teacher_revision,
            **stamp,
            opencode_version=oc_contract["opencode_version"],
            tool_contract_hash=oc_contract["tool_contract_hash"],
            source_revision=source_revision,
        )

        if args.mode == "demonstrate":
            stats = demonstrate(
                gym, corpus, families,
                make_policy=make_policy,
                per_family=args.per_family,
                per_wording=args.per_wording,
                max_attempts=args.max_attempts,
                retry_temperature=args.retry_temperature,
                seed_offset=args.seed_offset,
                concurrency=args.concurrency,
                **common,
            )
        else:
            from policies import StudentPolicy

            student = StudentPolicy.load(args.model, args.adapter, tools,
                                         temperature=args.temperature, deployment_profile=True)
            stats = correct(
                gym, corpus, families,
                student_factory=lambda gym, episode: student,
                make_policy=make_policy,
                student_adapter=args.adapter,
                round_no=args.round,
                max_prefix_turns=args.max_prefix_turns,
                per_family=args.per_family,
                seed_offset=args.seed_offset,
                concurrency=args.concurrency,
                pairs_path=out.with_suffix(".pairs.jsonl"),
                prompt_plan=prompt_plan,
                **common,
            )
            stats["student_temperature"] = args.temperature

        summary = {
            "mode": args.mode,
            "families": len(families),
            "corpus": str(out),
            "corpus_size": len(corpus),
            "corpus_hash": corpus.content_hash(),
            "coverage": corpus.coverage(),
            "by_source": corpus.by_source(),
            "missing_families": corpus.missing_families(families),
            "elapsed_s": round(time.time() - t0, 1),
            **{k: v for k, v in stats.items()},
            **common,
        }
        print(json.dumps(summary, indent=2))
        if args.manifest:
            Path(args.manifest).parent.mkdir(parents=True, exist_ok=True)
            Path(args.manifest).write_text(json.dumps(summary, indent=2))
        # Coverage is a hard requirement of build order 3's gate: a family with
        # no accepted demonstration is a family the student will be evaluated on
        # and never taught.
        if args.mode == "demonstrate" and summary["missing_families"]:
            print(
                f"FAIL: no accepted demonstration for {summary['missing_families']}",
                file=sys.stderr,
            )
            return 1
        return 0
    finally:
        if server is not None:
            server.stop()


if __name__ == "__main__":
    raise SystemExit(main())
