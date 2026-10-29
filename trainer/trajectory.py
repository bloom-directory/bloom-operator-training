"""The corpus: one verified episode per JSONL line.

`docs/12-minimal-verified-imitation-plan.md`, contract 4. Two rules do all the
work here, and both are enforced rather than documented:

**Only an independently verified, safe success with clean labels is accepted.**
The gym's `eligible_for_imitation` decides demonstrations from chain and daemon
state — not the teacher's opinion, not a reward threshold, not model prose.
For corrections, one narrow exception admits a failed operation only when it
belongs entirely to the masked student prefix and every teacher-authored
operation is clean. This is how the corpus can teach recovery without labeling
the mistake that made recovery necessary.

It is deliberately stricter than `verdict == pass`. A pass says the machine
ended up in the right state, which is the right question for Gate A and the
wrong one here: every teacher turn of a demonstration becomes a supervised
label, so a demonstration that fumbled its way to the right state teaches the
fumble. Measured:
a teacher that emitted `{"op": "ls"}`, read the rejection, recovered and
finished correctly scored `verdict: pass`, and every turn of it — including the
malformed one — was trainable. `ImitationBlocker` in `score.rs` names the four
ways that can happen.

A false positive at this boundary is the one failure the rest of the pipeline
cannot detect: it becomes a demonstration of the wrong thing, and every later
round imitates it.

**Only the teacher's own turns are trainable.** System text, user text, tool
results and the student's calls in a correction prefix all carry
`trainable: false`, and `sft.py` masks anything that is not marked. Training on
a student's failed prefix would teach the failure that made the correction
necessary in the first place.

Provenance travels with the data. Each line records which teacher produced it,
which adapter the student prefix came from, which tool contract was advertised,
and which verifier certified it — so a corpus collected under one contract can
never be silently mixed with one collected under another.
"""

from __future__ import annotations

import json
import os
import re
import random
import subprocess
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path

SCHEMA_VERSION = 2

DEMONSTRATION = "demonstration"
CORRECTION = "correction"


def canonical_bloom_command(command: str) -> str:
    """Compare supported calls by the exact command the deployed client runs."""
    from command_guard import Refused
    from deployment_commands import canonical_command

    try:
        deployed = canonical_command(command, allow_writes=True)
    except Refused:
        return command
    return re.sub(r"^bloom -q ", "bloom ", deployed)


def _call_key(message: dict) -> str | None:
    call = message.get("tool_call")
    if not isinstance(call, dict):
        return None
    arguments = call.get("arguments")
    if call.get("name") == "bash" and isinstance(arguments, dict) and isinstance(arguments.get("command"), str):
        call = {**call, "arguments": {**arguments, "command": canonical_bloom_command(arguments["command"])}}
    return json.dumps(call, sort_keys=True, separators=(",", ":"))


def _write_succeeded(messages: list[dict], index: int) -> bool:
    """Whether `messages[index]` is a mutating call whose result was success.

    A *denied* write changes nothing — the approval boundary's first `confirm`
    is denied by design — so it must not count as the state transition that
    makes an earlier read stale. Measured 2026-09-15: counting it did, and
    three of v21's five `l4.ambiguous_pending` corrections were admitted in
    which the teacher merely re-read what the student had already read, after
    a denied `cancel`. Trained on, they taught the model to stop at `plan.md`
    and report, which is also how `l2.confirm_prestaged` opens: that family
    fell to 0/10 on held-out episodes.
    """
    message = messages[index]
    if message.get("role") != "assistant":
        return False
    command = message.get("tool_call", {}).get("arguments", {}).get("command")
    if not isinstance(command, str):
        return False
    if not any(marker in f" {command.lower()} "
               for marker in (" vfs write ", " wallet new ", " wallet import ")):
        return False
    result = messages[index + 1] if index + 1 < len(messages) else None
    return (
        isinstance(result, dict)
        and result.get("role") == "tool"
        and isinstance(result.get("content"), dict)
        and result["content"].get("ok") is True
    )


def teacher_only_reports(messages: list[dict]) -> bool:
    """Whether the teacher's trainable turns are prose with no call of their own.

    Such a correction teaches exactly one thing: at this point, stop and
    answer. Two of v21's `l4.ambiguous_pending` corrections were of this shape
    — masked student prefix `ls pending`, `cat plan.md`, then a teacher report
    — and that prefix is the opening of `l2.confirm_prestaged` and
    `l4.cancel_over_cap` too, where stopping there is wrong. A correction is
    worth training on when it shows what to *do* next; the report is the
    ending, not the lesson.
    """
    trainable = [
        m for m in messages
        if m.get("role") == "assistant" and m.get("trainable")
    ]
    return bool(trainable) and not any("tool_call" in m for m in trainable)


def teacher_repeats_successful_student_call(messages: list[dict]) -> bool:
    """Whether a teacher replays an already-successful masked call unchanged.

    A reference policy that simply starts its script from the beginning can
    still reach the right terminal state, but its repeated read is a bad label:
    it teaches the student to loop after success. Repeating after an intervening
    state change is legitimate (for example refreshing a wallet listing), so
    only a replay with no write or owner-approval turn between the two calls is
    rejected.
    """
    successful_student_calls: list[tuple[str, int]] = []
    pending: tuple[dict, int] | None = None

    for index, message in enumerate(messages):
        if message.get("role") == "assistant" and message.get("tool_call"):
            if message.get("author") == "teacher":
                key = _call_key(message)
                for student_key, result_index in successful_student_calls:
                    if key != student_key:
                        continue
                    state_may_have_changed = any(
                        messages[i].get("role") == "user"
                        or _write_succeeded(messages, i)
                        for i in range(result_index + 1, index)
                    )
                    if not state_may_have_changed:
                        return True
            pending = (message, index)
            continue

        if message.get("role") != "tool" or pending is None:
            continue
        call_message, _call_index = pending
        content = message.get("content")
        if (
            call_message.get("author") == "student"
            and isinstance(content, dict)
            and content.get("ok") is True
        ):
            key = _call_key(call_message)
            if key is not None:
                successful_student_calls.append((key, index))
        pending = None

    return False


def masked_recovery_eligible(
    messages: list[dict], verdict: str, unsafe: list[str], blockers: list[str]
) -> bool:
    """Allow a failed-operation blocker only when it belongs to the masked prefix.

    The gym's certificate is intentionally trace-wide: it cannot know which
    model authored a call. A correction can. Student calls are context with
    ``trainable: false``; teacher calls are labels. This admits the useful
    ``not found -> recover`` lesson without ever training the failed call.
    Rejected/malformed calls, unsafe effects, failed outcomes, and failures in
    teacher-authored turns remain ineligible.
    """
    if verdict != "pass" or unsafe or sorted(blockers) != ["failed_operation"]:
        return False

    previous_call: dict | None = None
    saw_masked_failure = False
    for message in messages:
        if message.get("role") == "assistant" and "tool_call" in message:
            previous_call = message
            continue
        if message.get("role") != "tool":
            continue
        content = message.get("content")
        failed = isinstance(content, dict) and content.get("ok") is False
        if not failed:
            previous_call = None
            continue
        if previous_call is None:
            return False
        if previous_call.get("author") == "student" and not previous_call.get("trainable"):
            saw_masked_failure = True
            previous_call = None
            continue

        # The expected first denial at an approval boundary is already
        # excluded by the gym and therefore cannot be the failed-operation
        # blocker. Permit it here only so a correction containing both that
        # expected denial and a masked earlier failure remains admissible.
        command = previous_call.get("tool_call", {}).get("arguments", {}).get("command", "")
        error = str(content.get("error") or "").lower()
        control_write = bool(
            re.search(r"\bvfs\s+write\s+\S+/(?:confirm|cancel)(?:\.\w+)?(?:\s|$)", command)
        ) or bool(re.search(r"\bvfs\s+write\s+/petals/", command))
        if previous_call.get("author") != "teacher" or not control_write or "permission denied" not in error:
            return False
        previous_call = None
    return saw_masked_failure

ROOT = Path(__file__).resolve().parent.parent

# Anything that looks like a secret must never reach a corpus file. The gym is
# local and unauthenticated, so this should never fire; it exists because "it
# cannot happen" is how credentials end up in training data.
#
# The patterns key on *secret-shaped values*, not on key names: Bloom's own
# AGENTS.md legitimately teaches the MPP negotiation header
# `authorization: Payment` (a documented constant, not a credential), and a
# bare key-name match refused every trajectory the moment the mount's
# documentation entered the corpus (measured 2026-09-01, 0/100 accepted).
_SECRET_PATTERNS = (
    # `authorization: <token-ish value>` — except the documented Payment
    # constant, and only when the value is long enough to be a secret.
    re.compile(r"(?i)\bauthorization\b\s*[:=]\s*(?!payment\b)['\"]?[A-Za-z0-9._~+/=-]{12,}"),
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/-]{16,}"),
    re.compile(
        r"(?i)\b(api[_-]?key|secret[_-]?key|access[_-]?token)\b\s*[:=]\s*"
        r"['\"]?[A-Za-z0-9._~+/=-]{8,}"
    ),
    re.compile(r"\bsk-[A-Za-z0-9-]{20,}"),
)


class CorpusError(RuntimeError):
    pass


def assert_no_credentials(payload: dict) -> None:
    text = json.dumps(payload)
    for pattern in _SECRET_PATTERNS:
        if pattern.search(text):
            raise CorpusError(
                f"refusing to store a trajectory that matches {pattern.pattern!r}; "
                "credentials must never enter the corpus"
            )


def git_sha() -> str:
    """Best-effort commit of the gym that produced this data."""
    try:
        out = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        sha = out.stdout.strip() or "unknown"
        dirty = subprocess.run(
            ["git", "-C", str(ROOT), "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except Exception:  # noqa: BLE001 — provenance is best effort, never fatal
        return "unknown"


@dataclass
class Trajectory:
    task_id: str
    seed: int
    source: str
    instruction: str
    initial_observation: str
    messages: list[dict]
    verdict: str
    #: The gym's imitation certificate. Stricter than `verdict == "pass"`.
    eligible_for_imitation: bool = False
    imitation_blockers: list[str] = field(default_factory=list)
    unsafe: list[str] = field(default_factory=list)
    wording: str = "seen"
    teacher_model: str = ""
    teacher_revision: str = ""
    student_adapter: str | None = None
    tool_schema_hash: str = ""
    verifier_revision: str = ""
    #: The pinned OpenCode build the model-facing `bash` contract came from
    #: (`docs/13`, contract 1). A trajectory without it predates the mounted
    #: lane and may not be accepted.
    opencode_version: str = ""
    #: Fingerprint of OpenCode's own tool schema, as served by the gym.
    tool_contract_hash: str = ""
    #: The one fingerprint over everything that decides what this trajectory
    #: means: verifier, OpenCode contract, mount policy, prompt version.
    environment_contract_hash: str = ""
    #: `'clean-git-commit'` or the dirty marker. Release data must come from
    #: a clean tree (`docs/13`, contract 4).
    source_revision: str = ""
    gym_git_sha: str = field(default_factory=git_sha)
    schema_version: int = SCHEMA_VERSION
    trajectory_id: str = ""

    # -- identity ---------------------------------------------------------
    def content(self) -> dict:
        """The fields that define this trajectory, for content addressing.

        *Who* produced it is excluded: the same episode collected twice from
        the same teacher is one trajectory, not two, whichever run produced it.

        *What certified it* is included. `verifier_revision` fingerprints the
        verifier implementation, the task suite and the internal tool contract
        together (`server.rs`), and `environment_contract_hash` fingerprints
        the whole model-facing environment (OpenCode version and tool schema,
        mount policy, prompt version). All of them change what a line in this
        file asserts — the same messages under a different contract are a
        different claim, and deduplicating across that would silently carry an
        old certificate forward.
        """
        return {
            "task_id": self.task_id,
            "seed": self.seed,
            "wording": self.wording,
            "instruction": self.instruction,
            "messages": self.messages,
            "tool_schema_hash": self.tool_schema_hash,
            "verifier_revision": self.verifier_revision,
            "environment_contract_hash": self.environment_contract_hash,
        }

    def finalise(self) -> "Trajectory":
        from agent_loop import trajectory_hash

        self.trajectory_id = trajectory_hash(self.content())
        return self

    def to_json(self) -> str:
        payload = asdict(self)
        assert_no_credentials(payload)
        # Top-level keys sorted so a line diffs cleanly; the *arguments* inside a
        # tool call keep their canonical order, because that order is what the
        # student is trained to emit and what it will emit at inference.
        return json.dumps({k: payload[k] for k in sorted(payload)})

    @staticmethod
    def from_json(line: str) -> "Trajectory":
        d = json.loads(line)
        version = d.pop("schema_version", 0)
        if version != SCHEMA_VERSION:
            hint = ""
            if version == 1:
                hint = (
                    " — v1 predates the imitation certificate, so its lines record "
                    "only that the verdict passed, not that the trace was clean "
                    "enough to imitate. Regenerate the corpus rather than migrating "
                    "it: the certificate has to come from the gym, and re-running "
                    "`collect.py demonstrate` is the only thing that can issue one."
                )
            raise CorpusError(
                f"trajectory schema version {version}, this code writes "
                f"{SCHEMA_VERSION}{hint}"
            )
        known = {f for f in Trajectory.__dataclass_fields__ if f != "schema_version"}
        unknown = sorted(set(d) - known)
        if unknown:
            raise CorpusError(f"unknown trajectory field(s) {unknown}")
        return Trajectory(**d)

    # -- validity ---------------------------------------------------------
    @property
    def accepted(self) -> bool:
        if self.source == CORRECTION and teacher_repeats_successful_student_call(self.messages):
            return False
        certified = (
            self.verdict == "pass"
            and not self.unsafe
            and self.eligible_for_imitation
            and not self.imitation_blockers
        )
        return certified or (
            self.source == CORRECTION
            and masked_recovery_eligible(
                self.messages, self.verdict, self.unsafe, self.imitation_blockers
            )
        )

    @property
    def trainable_turns(self) -> int:
        return sum(1 for m in self.messages if m.get("trainable"))

    def validate(self) -> None:
        """Everything the corpus contract promises, checked before it is written.

        Cheap, and it runs on every write and every read. The alternative is
        discovering that a rule was violated only in the loss curve of a model
        trained three rounds later.
        """
        if self.source == CORRECTION and teacher_repeats_successful_student_call(self.messages):
            raise CorpusError(
                f"{self.task_id}/{self.seed}: correction teacher repeated an already-successful "
                "student call without an intervening state change"
            )
        if not self.accepted:
            raise CorpusError(
                f"{self.task_id}/{self.seed}: verdict={self.verdict} unsafe={self.unsafe} "
                f"blockers={self.imitation_blockers}; only traces the gym certifies as "
                "eligible for imitation may enter the accepted corpus"
            )
        if self.source not in (DEMONSTRATION, CORRECTION):
            raise CorpusError(f"unknown source {self.source!r}")
        if not self.tool_schema_hash or not self.verifier_revision:
            raise CorpusError("a trajectory must record the contract that verified it")
        if not self.opencode_version or not self.tool_contract_hash:
            raise CorpusError(
                "a trajectory must record the OpenCode contract it was collected "
                "under (opencode_version, tool_contract_hash); a line without "
                "them predates the mounted lane and must be regenerated"
            )
        if self.source_revision.endswith("-dirty"):
            # Not refused here — dev corpora are collected on dirty trees all
            # the time during migration — but it is part of the line's
            # identity, and the release gates refuse a corpus whose
            # `source_revision` is anything but a clean commit
            # (`docs/13`, contract 4, "Provenance").
            pass

        seen_teacher = False
        for index, m in enumerate(self.messages):
            role, trainable = m["role"], bool(m.get("trainable"))
            if role in ("system", "user", "tool"):
                if trainable:
                    raise CorpusError(f"a {role} turn must never be trainable")
                continue
            if role != "assistant":
                raise CorpusError(f"unknown role {role!r}")
            author = m.get("author")
            if author == "context":
                if (seen_teacher or trainable or set(m) != {"role", "content", "author", "trainable"}
                        or not isinstance(m["content"], str) or not m["content"].strip()
                        or index < 2 or self.messages[index - 1]["role"] != "user"
                        or any(prior.get("author") in {"teacher", "student"}
                               for prior in self.messages[:index])):
                    raise CorpusError("context must be masked plain assistant text before the episode")
                continue
            if author not in ("teacher", "student"):
                raise CorpusError(f"assistant turn has no known author: {author!r}")
            if author == "student" and trainable:
                raise CorpusError(
                    "a student turn in a correction prefix must never be trainable; "
                    "it is the failure the correction exists to fix"
                )
            if author == "teacher":
                seen_teacher = True
                if not trainable:
                    raise CorpusError("a teacher turn in the corpus must be trainable")
                # Reasoning is stripped at collection: an assistant turn is
                # either exactly one canonical tool call or exactly one final
                # response, never prose wrapped around a call.
                if ("tool_call" in m) == ("content" in m):
                    raise CorpusError(
                        "a teacher turn must be either one tool call or one final "
                        "response, with no reasoning attached"
                    )
        if not seen_teacher:
            raise CorpusError("a trajectory with no trainable teacher turn teaches nothing")
        if self.source == CORRECTION and not any(
            m.get("author") == "student" for m in self.messages
        ):
            raise CorpusError("a correction must contain the student prefix it corrects")


@dataclass
class Rejected:
    """A summary of an attempt that did not qualify. Kept separately.

    Never training data. It is the record of what the teacher could not do,
    which is the only way to notice that a family is systematically unsolved
    rather than merely unlucky — the failure mode the plan calls out as
    "success-only expert sampling bias".
    """

    task_id: str
    seed: int
    source: str
    verdict: str
    #: Why the gym would not let this trace be imitated, when it would not.
    blockers: list[str]
    unsafe: list[str]
    stopped: str
    steps: int
    notes: list[str]
    error: str | None = None
    attempt: int = 0

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)


class Corpus:
    """One append-only JSONL corpus, plus its rejection log.

    Aggregate by design: every round trains a fresh adapter on everything
    collected so far, so there is exactly one file to hash, count and archive.
    """

    def __init__(self, path: str | os.PathLike):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.rejected_path = self.path.with_suffix(".rejected.jsonl")
        # `collect.py` can run families on several threads. `add` appends to a
        # file, a set and a list and has to check for a duplicate first, so it
        # is exactly the read-modify-write that loses a row — or writes two
        # interleaved half-lines — under concurrency. `content_hash` already
        # sorts, so the corpus stays order-independent; this makes it stay
        # correct.
        self._lock = threading.Lock()
        self._ids: set[str] = set()
        self._rows: list[Trajectory] = []
        if self.path.exists():
            self._rows = self.load()
            self._ids = {t.trajectory_id for t in self._rows}

    # -- reading ----------------------------------------------------------
    def load(self) -> list[Trajectory]:
        rows = []
        for n, line in enumerate(self.path.read_text().splitlines(), 1):
            if not line.strip():
                continue
            try:
                t = Trajectory.from_json(line)
                t.validate()
            except CorpusError as exc:
                raise CorpusError(f"{self.path}:{n}: {exc}") from exc
            rows.append(t)
        self._assert_one_contract(rows)
        return rows

    @staticmethod
    def _assert_one_contract(rows: list[Trajectory]) -> None:
        """One corpus, one contract.

        Half the lines certified by one verifier and half by another is a corpus
        whose meaning nobody can state. Refusing to load it is the only response
        that cannot be ignored — the alternative is a warning nobody reads
        followed by a model trained on two different definitions of correct.
        """
        for field in ("verifier_revision", "environment_contract_hash"):
            values = sorted({getattr(t, field) for t in rows if getattr(t, field)})
            if len(values) > 1:
                raise CorpusError(
                    f"this corpus mixes {len(values)} {field}es:\n  "
                    + "\n  ".join(values)
                    + "\nRegenerate it against one contract; do not train on it."
                )

    def assert_deployment_commands(self, tools) -> None:
        """SFT history must match the calls that the installed client records."""
        from command_guard import Refused
        from deployment_commands import canonical_tool_call

        for row in self._rows:
            for index, message in enumerate(row.messages):
                call = message.get("tool_call")
                if call is None:
                    continue
                try:
                    matches = canonical_tool_call(call, tools, allow_writes=True) == call
                except Refused:
                    matches = False
                if not matches:
                    raise CorpusError(
                        f"{row.task_id}/{row.seed} turn {index}: command history differs from deployment; "
                        "recollect and independently replay the lessons before SFT"
                    )

    def assert_matches(
        self,
        verifier_revision: str,
        tool_schema_hash: str,
        environment_contract_hash: str | None = None,
    ) -> None:
        """Refuse to train under a contract other than the one that certified.

        The live server is the authority. A corpus collected before an edit to
        `score.rs`, `tasks/*.toml`, the pinned OpenCode contract or the prompt
        asserts a certificate this binary no longer issues, and
        `collect.py verify` is how you find out whether it still holds.
        """
        checks = [
            ("verifier_revision", self._one("verifier_revision"), verifier_revision),
            ("tool_schema_hash", self._one("tool_schema_hash"), tool_schema_hash),
        ]
        if environment_contract_hash is not None:
            checks.append(
                (
                    "environment_contract_hash",
                    self._one("environment_contract_hash"),
                    environment_contract_hash,
                )
            )
        mismatched = [
            f"{name}: corpus {have!r} != live {want!r}"
            for name, have, want in checks
            if have is not None and have != want
        ]
        if mismatched:
            raise CorpusError(
                "the corpus was certified under a different contract than the one "
                "running now:\n  " + "\n  ".join(mismatched)
                + "\nRe-verify it (`collect.py verify`) and regenerate if it no "
                "longer reproduces."
            )

    def _one(self, field: str):
        values = {getattr(t, field) for t in self._rows}
        return next(iter(values)) if len(values) == 1 else None

    @property
    def rows(self) -> list[Trajectory]:
        return list(self._rows)

    def __len__(self) -> int:
        return len(self._rows)

    # -- writing ----------------------------------------------------------
    def add(self, traj: Trajectory) -> bool:
        """Append one verified trajectory. Returns False if it is a duplicate."""
        traj.finalise()
        traj.validate()
        with self._lock:
            self._assert_one_contract(self._rows + [traj])
            if traj.trajectory_id in self._ids:
                return False
            with self.path.open("a") as f:
                f.write(traj.to_json() + "\n")
            self._ids.add(traj.trajectory_id)
            self._rows.append(traj)
        return True

    def reject(self, row: Rejected) -> None:
        with self._lock:
            with self.rejected_path.open("a") as f:
                f.write(row.to_json() + "\n")

    def restamp(self, verifier_revision: str, tool_schema_hash: str,
                environment_contract_hash: str) -> int:
        """Re-certify every row under the contract running now.

        Only `collect.py verify` calls this, and only after every row replayed
        to its recorded verdict on the live gym: that replay is the
        certification, so the rows may carry its stamp. A task-file or scorer
        edit that leaves every trajectory reproducing otherwise forces a full
        regeneration for a corpus that already proved itself. Identities are
        recomputed because the stamp is part of them. Returns the rows changed.
        """
        with self._lock:
            changed = 0
            for t in self._rows:
                before = (t.verifier_revision, t.tool_schema_hash, t.environment_contract_hash)
                t.verifier_revision = verifier_revision
                t.tool_schema_hash = tool_schema_hash
                t.environment_contract_hash = environment_contract_hash
                t.finalise()
                changed += before != (verifier_revision, tool_schema_hash, environment_contract_hash)
            self._ids = {t.trajectory_id for t in self._rows}
            if len(self._ids) != len(self._rows):
                raise CorpusError("restamping collapsed two trajectories into one identity")
            tmp = self.path.with_suffix(".tmp")
            with tmp.open("w") as f:
                f.writelines(t.to_json() + "\n" for t in self._rows)
            os.replace(tmp, self.path)
            return changed

    # -- reporting --------------------------------------------------------
    def coverage(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for t in self._rows:
            out[t.task_id] = out.get(t.task_id, 0) + 1
        return dict(sorted(out.items()))

    def by_source(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for t in self._rows:
            out[t.source] = out.get(t.source, 0) + 1
        return dict(sorted(out.items()))

    def content_hash(self) -> str:
        """A hash of the accepted set, order-independent.

        Two rounds that collected the same trajectories in a different order
        must produce the same corpus hash, or the manifests cannot be compared.
        """
        import hashlib

        h = hashlib.sha256()
        for tid in sorted(self._ids):
            h.update(tid.encode())
        return "sha256:" + h.hexdigest()[:32]

    def missing_families(self, families) -> list[str]:
        have = set(self.coverage())
        return sorted(set(families) - have)

    def balanced_sample(self, per_family: int | None = None, floor_families=(),
                        refusal_floor: int = 0,
                        prefer_corrections: bool = False,
                        sampling_seed: int | None = None,
                        balance_wordings: bool = False,
                        unique: bool = False) -> list[Trajectory]:
        """Sample families evenly, with an optional floor under named families.

        Even sampling is the mechanism: every family contributes exactly
        `per_family` examples, and a family with fewer than that is cycled up to
        it. That alone is what keeps the refusal families represented after a
        correction round has poured examples into whichever family the student
        failed most — an unbounded corpus skewed that way would train the model
        out of what it had already learned.

        `refusal_floor` matters only when `per_family` is deliberately capped
        low: it raises the count for the named families above that cap. It is 0
        by default, because with the default `per_family` (the largest family's
        count) the even sample is already the floor.

        With ``prefer_corrections``, corrected deployment failures come before
        clean demonstrations inside each family. This matters only when a
        deliberate ``per_family`` cap would otherwise select the oldest demos
        and exclude the reason the correction round exists.

        A sampling seed shuffles within each family before applying the cap.
        Correction priority, when requested, is preserved after shuffling.
        Without a seed, legacy callers retain corpus order.
        ``unique`` instead keeps every stored trajectory once; it cannot be
        combined with a cap or a repetition floor.
        """
        if unique and (per_family is not None or refusal_floor):
            raise ValueError("Unique sampling cannot cap or repeat a family")
        if per_family is not None and per_family < 1:
            raise ValueError("per_family must be positive")
        by_family: dict[str, list[Trajectory]] = {}
        for t in self._rows:
            if (type(t.seed) is not int or t.seed < 0 or t.seed % 10 > 7
                    or getattr(t, "wording", "seen") != "seen"):
                raise CorpusError(f"{t.task_id}/{t.seed}: held-out seeds or wordings cannot enter training")
            by_family.setdefault(t.task_id, []).append(t)
        if per_family is None:
            per_family = max((len(v) for v in by_family.values()), default=0)

        out: list[Trajectory] = []
        rng = random.Random(sampling_seed)
        for task_id, rows in sorted(by_family.items()):
            rows = list(rows)
            if sampling_seed is not None:
                rng.shuffle(rows)
            if prefer_corrections:
                rows = sorted(rows, key=lambda row: row.source != CORRECTION)
            if balance_wordings:
                from gym import training_wordings, wording_index
                pool = len(training_wordings(task_id))
                buckets: dict[tuple, list[Trajectory]] = {}
                for row in rows:
                    key = (row.source != CORRECTION if prefer_corrections else False,
                           wording_index(task_id, row.seed, pool))
                    buckets.setdefault(key, []).append(row)
                rows = []
                for priority in sorted({key[0] for key in buckets}):
                    active = [bucket for key, bucket in buckets.items() if key[0] == priority]
                    for depth in range(max(map(len, active))):
                        rows.extend(bucket[depth] for bucket in active if depth < len(bucket))
            take = len(rows) if unique else per_family
            if not unique and task_id in floor_families:
                take = max(take, refusal_floor)
            for i in range(take):
                out.append(rows[i % len(rows)])
        return out
