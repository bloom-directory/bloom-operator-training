"""Serialize this project's GPU jobs without displacing other workloads."""
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import subprocess


@contextmanager
def gpu_lease(*, enabled=True):
    # A fixed default: TMPDIR differs between processes, and every job on one
    # host must use the same path.
    path = Path(os.environ.get("GRPO_GPU_LOCK", "/tmp/bloom-operator-gpu.lock"))
    with path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if enabled:
            # Device totals include games/graphics and multiple small jobs;
            # querying compute processes alone misses both cases.
            occupied = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                text=True,
            )
            max_used = int(os.environ.get("BLOOM_GPU_MAX_USED_MIB", "1024"))
            if not occupied.strip() or any(int(value.strip()) >= max_used for value in occupied.splitlines()):
                raise RuntimeError("GPU is busy or unavailable; leaving other workloads untouched")
        yield
