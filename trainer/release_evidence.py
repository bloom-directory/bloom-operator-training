"""Bind served adapters to immutable adapter bytes and operator sources."""
import hashlib
import json
from pathlib import Path
from importlib.metadata import version


def operator_identity():
    root = Path(__file__).resolve().parents[1]
    names = ["trainer/prompts/agent.txt", "trainer/deployment_commands.py", "trainer/command_guard.py",
             "trainer/policies.py", "trainer/prompting.py", "trainer/agent_loop.py", "trainer/tool_calls.py",
             "trainer/quantization.py", "trainer/release_evidence.py",
             "trainer/report.py", "trainer/evaluate.py", "trainer/gym.py",
             "scripts/serve-openai.py", "scripts/bloom-pi.sh", "scripts/check-served-adapter.py",
             "Cargo.lock", "fixtures/petals.toml"]
    names += sorted(path.relative_to(root).as_posix() for path in (root / "tasks").glob("*.toml"))
    names += sorted(path.relative_to(root).as_posix()
                    for path in (root / "crates/bloom-gym/src").iterdir()
                    if path.suffix in {".rs", ".py"})
    return {"sources": {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in names},
            "packages": {name: version(name) for name in ["torch", "transformers", "peft", "bitsandbytes",
                                                         "tokenizers", "accelerate", "safetensors"]}}


def adapter_identity(adapter):
    root = Path(adapter).resolve(strict=True)
    required = {"adapter_config.json", "adapter_model.safetensors", "training-runtime.json",
                "tokenizer_config.json", "tokenizer.json"}
    optional = {"base-quantization.json", "special_tokens_map.json", "added_tokens.json",
                "vocab.json", "merges.txt", "tokenizer.model", "chat_template.jinja"}
    optional.update(path.relative_to(root).as_posix() for path in (root / "chat_templates").glob("*.jinja"))
    missing = [name for name in sorted(required) if not (root / name).is_file()]
    if missing:
        raise ValueError(f"Incomplete operator adapter: {missing}")
    files = {}
    for name in sorted(required | optional):
        path = root / name
        if path.is_file():
            digest = hashlib.sha256()
            with path.open("rb") as source:
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(chunk)
            files[name] = digest.hexdigest()
    base = json.loads((root / "adapter_config.json").read_text()).get("base_model_name_or_path")
    if not isinstance(base, str) or not base:
        raise ValueError("Adapter base model is missing")
    revision = json.loads((root / "training-runtime.json").read_text()).get("base_revision")
    if not isinstance(revision, str) or len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
        raise ValueError("Operator base revision must be a full immutable commit")
    identity = {"base_model": base, "base_revision": revision, "files": files}
    identity["sha256"] = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return identity


def check_server_identity(advertised, identity, operator):
    """Require fixed served bytes that propose ordinary Bloom commands."""
    if len(advertised) != 1:
        return False
    model = advertised[0]
    return (model.get("adapter_identity") == identity
            and model.get("operator_identity") == operator
            and model.get("command_profile") == "literal-v1"
            and model.get("decoder") == "greedy"
            and model.get("mode") == "tools"
            and model.get("watch_weights") is False
            and model.get("allow_bloom_writes") is True)
