"""Own the env-server process, and recycle it before the leak matters.

`docs/08-risks.md`: every episode builds a fresh `Daemon`, each `Daemon` spawns
a health probe-loop task per configured chain, and those tasks outlive it. The
cost is 1.36 MB and 14 tokio tasks per episode, dead linear. A long run
therefore has two problems, and the second is the one people forget:

1. Resident memory grows without bound. The run on 2026-08-29 served 3,648
   episodes from one process, reached 9.6 GB and was OOM-killed.
2. Every leaked probe keeps issuing `eth_blockNumber` against the local Anvil
   nodes every 15 s, forever. So a long run accumulates background load on the
   very nodes the episodes are timed against, and episodes get slower the
   longer you train. A machine with enough RAM to survive (1) still has (2).

The fix belongs in `bloom-rpc` and is not ours to make at a pinned rev. Until it
lands, restart the server. This class does that at the only safe moment — the
end of a training step, when the reward function has returned and every episode
has been released — so no episode is ever in flight across a restart.

Torch-free, so `scripts/soak-env.sh` can exercise it without a GPU.
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BIN = ROOT / "target" / "release" / "bloom-gym"

# Recycle well below the 4 GB the risks doc calls uncomfortable: the check only
# runs between steps, so the server has to survive one more step's worth of
# episodes (~21, ~29 MB) after the threshold is crossed.
DEFAULT_THRESHOLD_MIB = 2500


class GymServer:
    """A supervised `bloom-gym serve` process.

    Use as a context manager. `maybe_recycle()` is a no-op until the server is
    over its RSS threshold, so it is cheap to call every step.
    """

    def __init__(
        self,
        port: int = 8420,
        workers: int = 8,
        binary: str | os.PathLike | None = None,
        log_dir: str | os.PathLike | None = None,
        threshold_mib: int = DEFAULT_THRESHOLD_MIB,
        startup_timeout: float = 90.0,
        server_log: str | os.PathLike | None = None,
    ):
        self.port = port
        self.workers = workers
        self.binary = Path(binary or os.environ.get("GYM_BIN", DEFAULT_BIN))
        self.log_dir = Path(log_dir) if log_dir else None
        self.threshold_mib = threshold_mib
        self.startup_timeout = startup_timeout
        self.server_log = Path(server_log) if server_log else None
        self.proc: subprocess.Popen | None = None
        self.recycles = 0
        self.episodes_retired = 0  # episodes served by processes we have replaced

    # -- lifecycle ---------------------------------------------------------
    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self) -> "GymServer":
        if not self.binary.exists():
            raise FileNotFoundError(
                f"{self.binary} not found — build it with "
                "`cargo build --release -p bloom-gym`"
            )
        if self._healthz(timeout=1.0) is not None:
            raise RuntimeError(
                f"something is already serving {self.url}; refusing to start a "
                "second server on the same port"
            )
        cmd = [str(self.binary), "serve", "--port", str(self.port),
               "--workers", str(self.workers)]
        if self.log_dir:
            cmd += ["--log-dir", str(self.log_dir)]
        out = open(self.server_log, "ab") if self.server_log else subprocess.DEVNULL
        # Its own process group, so a Ctrl-C to the trainer does not race us to
        # the server and leave an orphan holding the port.
        self.proc = subprocess.Popen(cmd, stdout=out, stderr=out, start_new_session=True)
        self._await_health()
        return self

    def stop(self, timeout: float = 20.0) -> None:
        if self.proc is None:
            return
        h = self._healthz(timeout=2.0) or {}
        self.episodes_retired += int(h.get("episodes_started", 0))
        try:
            os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            pass
        try:
            self.proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            self.proc.wait(timeout=timeout)
        self.proc = None

    def __enter__(self) -> "GymServer":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()

    # -- the point of the class -------------------------------------------
    def rss_mib(self) -> int | None:
        h = self._healthz()
        return None if h is None else h.get("rss_mib")

    def maybe_recycle(self, *, force: bool = False) -> bool:
        """Restart the server if it is over threshold. Returns whether it did.

        Call only where no episode is open. Anvil is respawned with the daemon,
        so nothing survives the restart and every episode is self-contained
        anyway — but an episode held open across it would fail.
        """
        rss = self.rss_mib()
        if not force and (rss is None or rss < self.threshold_mib):
            return False
        served = (self._healthz() or {}).get("episodes_started", "?")
        print(
            f"[gym] recycling env server at {rss} MiB after {served} episodes "
            f"(threshold {self.threshold_mib} MiB)",
            flush=True,
        )
        self.stop()
        self.start()
        self.recycles += 1
        return True

    # -- internals ---------------------------------------------------------
    def _healthz(self, timeout: float = 5.0) -> dict | None:
        try:
            r = requests.get(f"{self.url}/healthz", timeout=timeout)
            return r.json() if r.ok else None
        except requests.RequestException:
            return None

    def _await_health(self) -> None:
        deadline = time.time() + self.startup_timeout
        while time.time() < deadline:
            if self.proc is not None and self.proc.poll() is not None:
                raise RuntimeError(
                    f"env server exited with code {self.proc.returncode} during "
                    f"startup; see {self.server_log or 'its output'}"
                )
            if self._healthz(timeout=2.0) is not None:
                return
            time.sleep(0.5)
        self.stop()
        raise TimeoutError(f"env server did not answer {self.url}/healthz in "
                           f"{self.startup_timeout:.0f}s")


def attach_or_start(gym_url: str | None, **kwargs) -> tuple[str, GymServer | None]:
    """Use a server that is already running, or start a supervised one.

    Lets `GYM_URL=... python3 trainer/train.py` keep working exactly as before,
    while an unset `GYM_URL` gets a managed server for free.
    """
    if gym_url:
        return gym_url, None
    if shutil.which("anvil") is None:
        raise RuntimeError("anvil is not on PATH; the env server needs it")
    server = GymServer(**kwargs).start()
    return server.url, server
