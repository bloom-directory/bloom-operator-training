#!/usr/bin/env python3
"""Drive N episodes through a supervised env server and watch its memory.

Rung 1 of `docs/09-definition-of-done.md` asks for a 300-step training run that
finishes with server RSS under 4 GB. This is that test with the model taken
out: what leaks is the per-episode daemon rebuild, not anything the policy does,
so a fixed script exercises the leak exactly as a trained model would — and it
runs on a laptop, in minutes, with no GPU and no torch.

    python3 trainer/soak.py --episodes 5000              # managed
    python3 trainer/soak.py --episodes 1500 --no-recycle # control

The control run is the one that establishes the slope is real. A managed run
that stays flat proves nothing unless the unmanaged one climbs.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from gym import Gym  # noqa: E402
from supervisor import GymServer  # noqa: E402

# One command, one task, every episode: the leak is per daemon rebuild, so the
# script's content is irrelevant and a trivial one keeps the measurement about
# the environment rather than about task difficulty.
SCRIPT = "ls /\ndone"
TASK = "l0.read_balance"


def anvil_count() -> int:
    """Anvil nodes alive right now.

    Each worker slot owns one, so a healthy server holds exactly `--workers`.
    Recycling kills the server's whole process group; if that ever missed, the
    count would climb and we would have swapped a memory leak for a process
    leak, which is worse — orphaned nodes hold ports and keep mining.
    """
    try:
        out = subprocess.run(["pgrep", "-c", "anvil"], capture_output=True, text=True)
        return int(out.stdout.strip() or 0)
    except (OSError, ValueError):
        return -1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=5000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--port", type=int, default=8422)
    ap.add_argument("--threshold-mib", type=int, default=2500)
    ap.add_argument("--no-recycle", action="store_true",
                    help="control run: never restart, to show the slope is real")
    ap.add_argument("--steps-between-checks", type=int, default=21,
                    help="episodes per simulated training step; the recycle "
                         "check runs once per step, as it does in the trainer")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    server = GymServer(port=args.port, workers=args.workers,
                       threshold_mib=args.threshold_mib)
    samples = []
    t0 = time.time()
    failures = 0

    with server:
        pool = ThreadPoolExecutor(max_workers=args.workers)

        def one(_i):
            g = Gym(server.url)  # requests.Session is not thread-safe
            try:
                g.run(TASK, 9, SCRIPT)
                return True
            except Exception as exc:  # noqa: BLE001
                print(f"[soak] episode failed: {exc}", file=sys.stderr)
                return False

        done = 0
        peak = 0
        while done < args.episodes:
            batch = min(args.steps_between_checks, args.episodes - done)
            failures += sum(1 for ok in pool.map(one, range(batch)) if not ok)
            done += batch

            rss = server.rss_mib() or 0
            peak = max(peak, rss)
            anvils = anvil_count()
            samples.append({"episodes": done, "rss_mib": rss,
                            "t": round(time.time() - t0, 1),
                            "recycles": server.recycles, "anvils": anvils})
            if done % (args.steps_between_checks * 10) < args.steps_between_checks:
                print(f"[soak] {done:>6} episodes  rss={rss:>5} MiB  "
                      f"anvils={anvils:<3} recycles={server.recycles}  "
                      f"{time.time() - t0:>6.0f}s", flush=True)
            if not args.no_recycle:
                server.maybe_recycle()

        pool.shutdown()
        final = server.rss_mib() or 0

    # The slope is what the risks doc measured as 1.36 MB/episode. On a managed
    # run it is meaningless (the sawtooth resets), so only report it for the
    # control.
    span = [s for s in samples if s["recycles"] == 0]
    slope_kib = None
    if len(span) >= 2:
        d_rss = (span[-1]["rss_mib"] - span[0]["rss_mib"]) * 1024
        d_eps = span[-1]["episodes"] - span[0]["episodes"]
        slope_kib = round(d_rss / d_eps, 1) if d_eps else None

    result = {
        "episodes": args.episodes,
        "recycle_enabled": not args.no_recycle,
        "threshold_mib": args.threshold_mib,
        "peak_rss_mib": peak,
        "final_rss_mib": final,
        "recycles": server.recycles,
        "episode_failures": failures,
        "anvils_at_start": samples[0]["anvils"] if samples else None,
        "anvils_at_end": samples[-1]["anvils"] if samples else None,
        "max_anvils": max((s_["anvils"] for s_ in samples), default=None),
        "kib_per_episode_before_first_recycle": slope_kib,
        "wall_seconds": round(time.time() - t0, 1),
        "samples": samples,
    }
    print(json.dumps({k: v for k, v in result.items() if k != "samples"}, indent=2))
    if args.out:
        p = pathlib.Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(result, indent=2))
        print(f"wrote {p}")

    if failures:
        print(f"FAIL: {failures} episode(s) failed during the soak")
        return 1
    max_anvils = max((s_["anvils"] for s_ in samples), default=0)
    if max_anvils > args.workers * 2:
        print(f"FAIL: {max_anvils} anvil processes alive with --workers "
              f"{args.workers}; a recycle orphaned its nodes")
        return 1
    if not args.no_recycle and peak > args.threshold_mib * 2:
        print(f"FAIL: peak {peak} MiB is more than twice the threshold; "
              "recycling is not keeping up")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
