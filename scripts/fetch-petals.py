#!/usr/bin/env python3
"""Fetch and verify the immutable Petal fixtures before starting the gym."""
import hashlib
from pathlib import Path
import subprocess
import tomllib


def main():
    root = Path(__file__).resolve().parents[1]
    dest = root / ".tools/petals"
    dest.mkdir(parents=True, exist_ok=True)
    pins = tomllib.loads((root / "fixtures/petals.toml").read_text())
    for pin in pins["petal"]:
        archive = dest / f'{pin["name"]}-{pin["version"]}.petal.tar.gz'
        if not archive.exists():
            subprocess.run([
                "gh", "release", "download", pin["version"], "--repo",
                pin.get("repository", f'bloom-directory/bloom-petal-{pin["name"]}'), "--pattern",
                archive.name, "--dir", str(dest),
            ], check=True)
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        if digest != pin["sha256"]:
            raise SystemExit(f"checksum mismatch: {archive}; remove this file and retry")
        print(f'{pin["name"]} {pin["version"]}: verified')


if __name__ == "__main__":
    main()
