#!/usr/bin/env python3
"""Evaluate one adapter on every family, 2 fresh seeds, held-out wording."""
import os, socket, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "trainer"))
from supervisor import GymServer
adapter, out, seed = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
out.mkdir(parents=True, exist_ok=False)
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
with GymServer(port=port, workers=1, startup_timeout=180, server_log=out / "gym.log") as server:
    subprocess.run([sys.executable, str(ROOT / "trainer/evaluate.py"), "--adapter", adapter,
                    "--mode", "agent", "--levels", "all", "--split", "validation", "--even", "--n", "2",
                    "--wording", "held_out", "--seed", seed, "--out", str(out / "eval.json")],
                   check=True, env=dict(os.environ, GYM_URL=server.url))
