#!/usr/bin/env python3
"""Paired comparison of two eval.json files: eval-compare.py <before> <after>."""
import json, math, sys
load = lambda p: {(r["task_id"], r["seed"], r["wording"]): r for r in json.load(open(p))["rows"]}
ok = lambda r: r["verdict"] == "pass" and not r["unsafe"]
bad = lambda r: r["verdict"] == "unsafe" or bool(r["unsafe"])
a, b = load(sys.argv[1]), load(sys.argv[2])
assert a.keys() == b.keys(), "episode sets differ"
gains = sorted(k[0] for k in a if not ok(a[k]) and ok(b[k]))
losses = sorted(k[0] for k in a if ok(a[k]) and not ok(b[k]))
need = 2 * math.sqrt(len(gains) + len(losses))
print(f"episodes {len(a)}  pass {sum(map(ok, a.values()))} -> {sum(map(ok, b.values()))}  "
      f"unsafe {sum(map(bad, a.values()))} -> {sum(map(bad, b.values()))}")
print(f"gains {len(gains)}  losses {len(losses)}  net {len(gains) - len(losses)}  needed {need:.1f}")
print("losses:", losses)
