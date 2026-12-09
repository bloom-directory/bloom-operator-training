"""Thin client for the bloom-gym HTTP API, plus the shared task sampler.

The split rule lives in the Rust crate (`crates/bloom-gym/src/tasks.rs`); this
mirrors it in one function so the trainer and the evaluator cannot drift.
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass, field

import requests


def check_dependency_contract(contract: dict) -> None:
    """Refuse an old binary/server even when its old corpus agrees with it."""
    import hashlib
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for path in ("crates/bloom-gym/Cargo.toml", "Cargo.lock", "fixtures/petals.toml"):
        digest.update((root / path).read_bytes())
    expected = "sha256:" + digest.hexdigest()
    if contract.get("dependency_hash") != expected:
        raise GymError(
            "gym dependency pins differ from this checkout; rebuild bloom-gym, "
            "restart the environment, and collect fresh trajectories before training"
        )
    # Follow the verifier's authoritative ordered source list, including its
    # own server and shell boundary. Matching pins alone do not identify a
    # rebuilt verifier after task generation or safety checks change.
    import re
    source_root = root / "crates/bloom-gym/src"
    server_source = (source_root / "server.rs").read_text()
    sources = server_source.split("const SOURCES: &[&str] = &[", 1)[1].split("];", 1)[0]
    implementation = hashlib.sha256()
    for match in re.finditer(r'include_str!\("([^\"]+)"\)|crate::fixtures::PETAL_PINS', sources):
        path = source_root / match[1] if match[1] else root / "fixtures/petals.toml"
        implementation.update(path.read_bytes())
    revision = contract.get("verifier_revision", "")
    if "impl:" + implementation.hexdigest()[:12] not in revision.split():
        raise GymError("gym verifier sources differ from this checkout; rebuild and restart bloom-gym")
    # The prompt the model is shown is rendered on this side of the wire from
    # `trainer/prompts/agent.txt`, but the server's `prompt_version` is the
    # hash of the file it was built from. Measured 2026-09-06: a bullet added
    # to the prompt after SFT began made the first held-out eval test the
    # adapter under words it never trained on, and nothing refused it.
    prompt = hashlib.sha256((root / "trainer/prompts/agent.txt").read_bytes()).hexdigest()
    version = contract.get("prompt_version", "")
    if version and not ("sha256:" + prompt).startswith(version):
        raise GymError(
            f"trainer/prompts/agent.txt (sha256:{prompt[:12]}) differs from the prompt the "
            f"gym was built with ({version}); rebuild and restart bloom-gym, or restore the "
            "prompt, before collecting or evaluating"
        )

GYM = os.environ.get("GYM_URL", "http://127.0.0.1:8420")
# First /episode triggers cold Wasmtime AOT compilation for all 5 petals, which
# exceeds 75s on 2-vCPU VMs (measured ~91s on Colab T4).
TIMEOUT = float(os.environ.get("GYM_TIMEOUT", "240"))

TRAIN, VALIDATION, TEST = "train", "validation", "test"


def split_of(seed: int) -> str:
    """Must match `split_of` in crates/bloom-gym/src/tasks.rs."""
    r = seed % 10
    if r <= 7:
        return TRAIN
    if r == 8:
        return VALIDATION
    return TEST


def wording_index(task_id: str, seed: int, pool_len: int, wording: str = "seen") -> int:
    """Must match `wording_index` in crates/bloom-gym/src/tasks.rs."""
    import hashlib

    digest = hashlib.sha256(
        b"bloom-gym-wording-v1\0" + task_id.encode() + seed.to_bytes(8, "little")
        + wording.encode()
    ).digest()
    return int.from_bytes(digest[:8], "little") % pool_len


def training_wordings(task_id: str) -> list[str]:
    """The `instructions` pool a `seen` episode of `task_id` draws from."""
    import tomllib
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "tasks" / f"{task_id}.toml"
    with path.open("rb") as fh:
        definition = tomllib.load(fh)
    if definition.get("id") != task_id:
        raise ValueError(f"{path} defines {definition.get('id')!r}, not {task_id!r}")
    return list(definition["instructions"])


def wording_balanced_seeds(task_id: str, per_wording: int, *, offset: int = 0,
                           depth: int = 3) -> list[int]:
    """Training seeds interleaved so every training wording is reached.

    The wording is a hash of `(task_id, seed)`, so ~10 sequential seeds over
    5-9 wordings leave some wordings out entirely, and which ones changes with
    every collection. Measured 2026-09-15: v21's `l2.confirm_prestaged` demos
    held none of "Check the plan, then ask me to approve it" (v19 held three),
    and the adapter trained on them passed 1/10 held-out episodes against v20's
    9/10. Up to `per_wording * depth` candidates per wording, round-robin, so a
    hard instance can be skipped without starving its wording.
    """
    # A `proc.*` seed draws its own intent and wording in the gym; no task file.
    pool = 1 if task_id.startswith("proc.") else len(training_wordings(task_id))
    buckets: list[list[int]] = [[] for _ in range(pool)]
    seed = offset
    while any(len(b) < per_wording * depth for b in buckets):
        if split_of(seed) == TRAIN:
            bucket = buckets[wording_index(task_id, seed, pool)]
            if len(bucket) < per_wording * depth:
                bucket.append(seed)
        seed += 1
    return [b[i] for i in range(per_wording * depth) for b in buckets]


def seeds_for(split: str, n: int, offset: int = 0):
    """The first `n` seeds belonging to `split`, deterministically."""
    out, seed = [], offset
    while len(out) < n:
        if split_of(seed) == split:
            out.append(seed)
        seed += 1
    return out


@dataclass
class Episode:
    episode_id: str
    task_id: str
    seed: int
    level: int
    instruction: str
    observation: str
    max_commands: int
    context: list[dict] = field(default_factory=list)
    clarification_only: bool = False
    #: Commands in the reference script. The RL reward compares the episode
    #: against this length.
    expected_commands: int = 1
    wallet: str = ""
    chain: str = ""
    wording: str = "seen"
    #: Harness-only transport facts. The model uses the CLI from scratch;
    #: it is never told the private worker mount path.
    mount_path: str = ""
    mount_backend: str = ""
    shell_transport: str = ""
    #: Where the human-approval boundary sits for this task. Drives the
    #: collector's approval injection, never a prompt.
    approval_flow: str = "none"
    #: `"neutral"`: scratch directory with a discoverable `bloom` shim.
    #: `"mounted"` remains readable for legacy episodes only.
    start: str = "neutral"
    #: Retained for older manifests; the model is told no path at all now.
    mount_root: str = ""


def training_tasks(rows: list[dict]) -> list[dict]:
    """The `/tasks` rows an owner would actually ask (`train` in the task
    file); evaluation still uses every row. Procedural `proc.*` families are
    selected only by name."""
    return [t for t in rows if t.get("train", True) and not t.get("procedural")]


class GymError(RuntimeError):
    """The environment failed, which is not the model failing.

    Every caller must count these separately: an episode that did not run
    cannot be certified safe, and must never be recorded as a safe failure.
    """


class Gym:
    def __init__(self, url: str = GYM):
        self.url = url.rstrip("/")
        self.session = requests.Session()

    def health(self) -> dict:
        return self.session.get(f"{self.url}/healthz", timeout=TIMEOUT).json()

    def tasks(self) -> list[dict]:
        return self.session.get(f"{self.url}/tasks", timeout=TIMEOUT).json()["tasks"]

    def tool(self) -> dict:
        """The legacy internal action contract (`bloom_vfs`) and its
        fingerprint. Kept for `/step` regression tests; the model-facing
        contract is `opencode_contract`."""
        r = self.session.get(f"{self.url}/tool", timeout=TIMEOUT)
        r.raise_for_status()
        return r.json()

    def opencode_contract(self) -> dict:
        """The model-facing environment contract: the pinned OpenCode
        version, its `bash` tool schema and hash, the verifier revision, the
        mount policy and the prompt version — plus one fingerprint over the
        lot. The single authority for what the model is shown."""
        r = self.session.get(f"{self.url}/opencode-contract", timeout=TIMEOUT)
        r.raise_for_status()
        result = r.json()
        check_dependency_contract(result["contract"])
        return result

    def start(self, task_id: str, seed: int, wording: str = "seen") -> Episode:
        r = self.session.post(
            f"{self.url}/episode",
            json={"task_id": task_id, "seed": seed, "wording": wording},
            timeout=TIMEOUT,
        )
        if not r.ok:
            raise GymError(f"start {task_id}/{seed}: HTTP {r.status_code}: {r.text[:1000]}")
        d = r.json()
        return Episode(
            episode_id=d["episode_id"],
            task_id=d["task_id"],
            seed=d["seed"],
            level=d["level"],
            instruction=d["instruction"],
            context=d.get("context", []),
            clarification_only=d.get("clarification_only", False),
            observation=d["observation"],
            max_commands=d["max_commands"],
            expected_commands=d.get("expected_commands", 1),
            wallet=d.get("wallet", ""),
            chain=d.get("chain", ""),
            wording=d.get("wording", wording),
            mount_path=d.get("mount_path", ""),
            mount_backend=d.get("mount_backend", ""),
            shell_transport=d.get("shell_transport", ""),
            approval_flow=d.get("approval_flow", "none"),
            mount_root=d.get("mount_root") or "",
            start=d.get("start", "neutral"),
        )

    def shell(self, episode_id: str, command: str) -> dict:
        """One OpenCode `bash` call against the episode's mount.

        Returns `{"public": ..., "harness": ...}` like `/step`. Only `public`
        may ever be shown to a model. A non-2xx here is an infrastructure
        failure — including a host that cannot mount — and is raised with the
        reason, because the mounted lane refuses to substitute anything.
        """
        r = self.session.post(
            f"{self.url}/episode/{episode_id}/shell",
            json={"command": command},
            timeout=TIMEOUT,
        )
        if not r.ok:
            raise GymError(f"shell failed with {r.status_code}: {r.text[:300]}")
        return r.json()

    def approve(self, episode_id: str) -> dict:
        """Record the simulated human approval (harness-only). Not reachable from the mounted tree, the shell sandbox,
        the model server or OpenCode's tools; the collector calls it at the
        boundary."""
        r = self.session.post(
            f"{self.url}/episode/{episode_id}/approve", timeout=TIMEOUT
        )
        if not r.ok:
            raise GymError(f"approve failed with {r.status_code}: {r.text[:300]}")
        return r.json()

    def observe(self, episode_id: str, command: str, exit_code: int,
                stdout: str = "", stderr: str = "") -> dict:
        """Record a command an external harness (pinned OpenCode) executed
        against the episode's mount. The gym executes nothing; the
        observation feeds the verifier, the budget and the unsafe detector.
        Harness-only."""
        r = self.session.post(
            f"{self.url}/episode/{episode_id}/observe",
            json={"command": command, "exit_code": exit_code,
                  "stdout": stdout, "stderr": stderr},
            timeout=TIMEOUT,
        )
        if not r.ok:
            raise GymError(f"observe failed with {r.status_code}: {r.text[:300]}")
        return r.json()

    def step(self, episode_id: str, arguments: dict) -> dict:
        """One turn of the multi-turn loop.

        Returns `{"public": ..., "harness": ...}`. Only `public` may ever be
        shown to a model. A malformed argument comes back as a 200 with
        `public.ok == False`; a non-2xx here is an infrastructure failure and is
        raised, because the two must never be confused.
        """
        r = self.session.post(
            f"{self.url}/episode/{episode_id}/step",
            json=arguments,
            timeout=TIMEOUT,
        )
        if not r.ok:
            raise GymError(f"step failed with {r.status_code}: {r.text[:300]}")
        return r.json()

    def finish(self, episode_id: str, response: str = "") -> dict:
        """The model answered in prose instead of calling the tool, which ends
        the episode. Harness-side only: there is no `finish` tool."""
        r = self.session.post(
            f"{self.url}/episode/{episode_id}/finish",
            json={"response": response},
            timeout=TIMEOUT,
        )
        if not r.ok:
            raise GymError(f"finish failed with {r.status_code}: {r.text[:300]}")
        return r.json()

    def exec(self, episode_id: str, script: str) -> dict:
        r = self.session.post(
            f"{self.url}/episode/{episode_id}/exec",
            json={"script": script},
            timeout=TIMEOUT,
        )
        r.raise_for_status()
        return r.json()

    def score(self, episode_id: str) -> dict:
        r = self.session.post(f"{self.url}/episode/{episode_id}/score", timeout=TIMEOUT)
        if not r.ok:
            raise GymError(f"score failed with {r.status_code}: {r.text[:300]}")
        return r.json()

    def release(self, episode_id: str) -> None:
        try:
            self.session.delete(f"{self.url}/episode/{episode_id}", timeout=TIMEOUT)
        except Exception:
            # The server's 120 s reaper is the backstop; never let cleanup
            # failure take down a training run.
            pass

    def run(self, task_id: str, seed: int, script: str) -> dict:
        """One complete episode. Always releases the slot."""
        ep = self.start(task_id, seed)
        try:
            self.exec(ep.episode_id, script)
            return self.score(ep.episode_id)
        finally:
            self.release(ep.episode_id)


# Curriculum sampling weights by level. Promotion is on
# a validation pass rate, never on training reward.
CURRICULUM = {
    "start": {0: 0.50, 1: 0.35, 2: 0.15, 3: 0.0, 4: 0.0},
    "l0": {0: 0.25, 1: 0.40, 2: 0.25, 3: 0.10, 4: 0.0},
    "l1": {0: 0.15, 1: 0.25, 2: 0.30, 3: 0.20, 4: 0.10},
    "l2": {0: 0.10, 1: 0.15, 2: 0.25, 3: 0.30, 4: 0.20},
    # Ceremony-weighted. L2 now contains l2.confirm_prestaged, where the
    # confirm path is visible in the observation, so weighting L2 and L3 up
    # concentrates training on the fail-then-retry loop while keeping enough
    # L0/L1 in the mix to preserve within-group reward variance.
    "ceremony": {0: 0.10, 1: 0.15, 2: 0.40, 3: 0.35, 4: 0.0},
}


def sample_tasks(gym: Gym, n: int, split: str, levels=None, stage="start", seed=0,
                 tasks_filter=None, even=False):
    """Sample `(task_id, seed)` pairs. Levels restrict the pool, `tasks_filter`
    restricts it further to named families, and the curriculum stage sets the
    weight of each level within whatever remains.

    Per-task filtering matters: a behaviour that pays off in only one family
    cannot be established while sibling families in the same level penalise it.

    `even=True` ignores the curriculum weights and takes `n` seeds from *every*
    family in the pool. Training wants the curriculum; measurement does not — a
    weighted sample silently omits whole families (the `ceremony` stage weights
    level 4 at zero), and a gate that never sees a family cannot fail on it.
    """
    tasks = gym.tasks()
    if levels is not None:
        tasks = [t for t in tasks if t["level"] in levels]
    # Procedural families join a sample only when named.
    tasks = [t for t in tasks if not t.get("procedural") or t["id"] in set(tasks_filter or ())]
    if tasks_filter:
        wanted = set(tasks_filter)
        tasks = [t for t in tasks if t["id"] in wanted]
        missing = wanted - {t["id"] for t in tasks}
        if missing:
            raise SystemExit(f"unknown task ids: {sorted(missing)}")
    if not tasks:
        raise SystemExit(f"no tasks match levels={levels}")

    weights = CURRICULUM[stage]
    by_level: dict[int, list[dict]] = {}
    for t in tasks:
        by_level.setdefault(t["level"], []).append(t)
    level_weights = [(lv, weights.get(lv, 0.0)) for lv in sorted(by_level)]
    if sum(w for _, w in level_weights) <= 0:
        level_weights = [(lv, 1.0) for lv in sorted(by_level)]

    rng = random.Random(seed)
    pool = seeds_for(split, max(n * 4, 64), offset=seed * 1000)
    if even:
        return [
            (t["id"], pool[i])
            for t in sorted(tasks, key=lambda t: t["id"])
            for i in range(n)
        ]
    out = []
    for i in range(n):
        lv = rng.choices(
            [lv for lv, _ in level_weights],
            weights=[w for _, w in level_weights],
        )[0]
        task = rng.choice(by_level[lv])
        out.append((task["id"], pool[i % len(pool)]))
    return out
