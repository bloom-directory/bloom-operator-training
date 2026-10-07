#!/usr/bin/env bash
set -euo pipefail
exec /home/user/code/bloom/repos/bloom-grpo-gym/.venv/bin/python -u \
  /home/user/code/bloom/shared/grpo-run-2026-10-07/run-local-gpu.py "$@"
