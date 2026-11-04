#!/usr/bin/env python3
"""Exit 1 unless the model server serves exactly this adapter and write mode.

Usage: check-served-adapter.py <model-url> <adapter-dir> <inspection|supervised>
Both launchers (`bloom-pi.sh`, `bloom-opencode.sh`) run it before starting
the agent, so a reused server running another adapter fails closed.
"""
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "trainer"))
from release_evidence import adapter_identity, check_server_identity, operator_identity

url, adapter, mode = sys.argv[1:]
with urllib.request.urlopen(url.rstrip("/") + "/v1/models", timeout=10) as reply:
    advertised = json.load(reply).get("data", [])
if not check_server_identity(advertised, adapter_identity(adapter), operator_identity(), mode):
    served = advertised[0] if len(advertised) == 1 else {}
    print(f"server at {url} does not serve {adapter} in {mode} mode "
          f"(allow_bloom_writes={served.get('allow_bloom_writes')}); stop it or set MODEL_URL.",
          file=sys.stderr)
    sys.exit(1)
