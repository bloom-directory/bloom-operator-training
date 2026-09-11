#!/usr/bin/env python3
"""Fetch and verify the immutable Petal fixtures before starting the gym."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tomllib


def build_source(root, pin, archive):
    """Build a pinned Petal source plus its reviewed compatibility patch."""
    # Version the checkout by the full source recipe. Reusing one mutable
    # directory made a pin bump collide with the previous patch or revision.
    source = root / ".tools/petal-sources" / f'{pin["name"]}-{pin["version"]}'
    if not source.exists():
        source.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "https://github.com/bloom-directory/bloom-petal-enso.git",
                        str(source)], check=True)
        subprocess.run(["git", "-C", str(source), "switch", "--detach", pin["source_revision"]], check=True)
    revision = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
    ).strip()
    dirty = subprocess.check_output(
        ["git", "-C", str(source), "status", "--porcelain"], text=True
    )
    if revision != pin["source_revision"]:
        raise SystemExit(f"{source} must be at {pin['source_revision']}; use a separate checkout")
    if patch_name := pin.get("patch"):
        patch = root / patch_name
        digest = hashlib.sha256(patch.read_bytes()).hexdigest()
        if digest != pin["patch_sha256"]:
            raise SystemExit(f"compatibility patch checksum mismatch: {patch}")
        if dirty:
            applied = subprocess.check_output([
                "git", "-C", str(source), "diff", "--no-ext-diff",
                "--src-prefix=a/", "--dst-prefix=b/",
            ])
            if hashlib.sha256(applied).hexdigest() != pin["patch_sha256"]:
                raise SystemExit(f"{source} contains changes other than {patch}")
        else:
            subprocess.run(["git", "-C", str(source), "apply", "--check", str(patch)], check=True)
            subprocess.run(["git", "-C", str(source), "apply", str(patch)], check=True)
    elif dirty:
        raise SystemExit(f"{source} must be clean at {pin['source_revision']}; use a separate checkout")
    for command, wanted in ((["rustc", "--version"], pin["rustc_version"]),
                            (["wasm-tools", "--version"], pin["wasm_tools_version"])):
        actual = subprocess.check_output(command, text=True).strip()
        if actual != wanted:
            raise SystemExit(f"fixture build requires {wanted}; found {actual}")
    tool_root = root / ".tools/petal"
    # Cargo's install receipt checks the exact git revision even if a tool is present.
    subprocess.run(["cargo", "install", "--git", "https://github.com/bloom-directory/petal",
                    "--rev", pin["sdk_revision"], "--locked", "--root", str(tool_root),
                    "--target-dir", str(root / "target/petal-builder"), "bloom-petal-cli"], check=True)
    workspace = source / "target/petal-routes/workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(root / "fixtures/enso-build.lock", workspace / "Cargo.lock")
    wrapper_dir = root / ".tools/fixture-bin"
    wrapper_dir.mkdir(parents=True, exist_ok=True)
    wrapper = wrapper_dir / "cargo"
    if not wrapper.exists():
        wrapper.symlink_to(root / "scripts/petal-cargo")
    if not wrapper.is_symlink() or wrapper.resolve() != root / "scripts/petal-cargo":
        raise SystemExit(f"unexpected cargo wrapper at {wrapper}")
    env = dict(os.environ)
    env.pop("ENSO_API_KEY", None)
    env.pop("PETAL_COMPILE_TIME_SECRET", None)
    env.pop("RUSTFLAGS", None)
    env["GYM_REAL_CARGO"] = shutil.which("cargo")
    env["PATH"] = str(wrapper_dir) + os.pathsep + env["PATH"]
    cargo_home = Path(env.get("CARGO_HOME", Path.home() / ".cargo")).resolve()
    sysroot = subprocess.check_output(["rustc", "--print", "sysroot"], text=True).strip()
    env["CARGO_ENCODED_RUSTFLAGS"] = "\x1f".join([
        f"--remap-path-prefix={cargo_home}=/cargo",
        f"--remap-path-prefix={sysroot}=/rust",
        f"--remap-path-prefix={source}=/enso",
    ])
    tool = str(tool_root / "bin/petal")
    for action in ("build", "check"):
        subprocess.run([tool, action, "--root", str(source)], env=env, check=True)
    subprocess.run([tool, "package", "--root", str(source), "--out", str(archive)], env=env, check=True)


def main():
    root = Path(__file__).resolve().parents[1]
    dest = root / ".tools/petals"
    dest.mkdir(parents=True, exist_ok=True)
    pins = tomllib.loads((root / "fixtures/petals.toml").read_text())
    for pin in pins["petal"]:
        archive = dest / f'{pin["name"]}-{pin["version"]}.petal.tar.gz'
        if not archive.exists():
            if "source_revision" in pin:
                build_source(root, pin, archive)
            else:
                subprocess.run([
                    "gh", "release", "download", pin["version"], "--repo",
                    f'bloom-directory/bloom-petal-{pin["name"]}', "--pattern",
                    archive.name, "--dir", str(dest),
                ], check=True)
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        if digest != pin["sha256"]:
            raise SystemExit(f"checksum mismatch: {archive}; remove this file and retry")
        print(f'{pin["name"]} {pin["version"]}: verified')


if __name__ == "__main__":
    main()
