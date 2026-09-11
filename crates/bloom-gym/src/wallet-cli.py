#!/usr/bin/env python3
"""Private transport for pinned wallet CLI fixtures; no approval operation."""
import json
import sys
import urllib.request

request = urllib.request.Request("__ENDPOINT__", data=json.dumps(sys.argv[1:]).encode(),
                                 headers={"Content-Type": "application/json"})
try:
    with urllib.request.urlopen(request, timeout=30) as response:
        result = json.load(response)
except Exception:
    sys.exit("error: wallet fixture transport unavailable")
sys.stdout.write(result["stdout"])
sys.stderr.write(result["stderr"])
sys.exit(result["exit_code"])
