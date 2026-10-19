"""Prepare one conservative interpolation candidate; this is not evaluation evidence."""
import json
from pathlib import Path
import shutil
import sys

import torch
from safetensors.torch import load_file, save_file

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "trainer"))
from release_evidence import adapter_identity

base = root / "runs/effectiveness1017"
parent = base / "ceremony-sft/training/checkpoints/epoch-001/adapter"
repair = base / "source-scope-sft/training/checkpoints/epoch-001/adapter"
out = base / "source-scope-half"
if out.exists():
    raise FileExistsError("Preserve the previous interpolation experiment")
identities = {"parent": adapter_identity(parent), "repair": adapter_identity(repair)}
for name, checksum in identities["parent"]["files"].items():
    if name != "adapter_model.safetensors" and identities["repair"]["files"].get(name) != checksum:
        raise ValueError(f"Adapter runtime/configuration differs: {name}")
left = load_file(str(parent / "adapter_model.safetensors"), device="cpu")
right = load_file(str(repair / "adapter_model.safetensors"), device="cpu")
if left.keys() != right.keys():
    raise ValueError("Adapter tensors differ")
mixed = {}
for name, tensor in left.items():
    other = right[name]
    if tensor.dtype != torch.float32 or tensor.dtype != other.dtype or tensor.shape != other.shape:
        raise ValueError(f"Incompatible tensor: {name}")
    value = tensor + 0.5 * (other - tensor)
    if not torch.isfinite(value).all():
        raise ValueError(f"Nonfinite tensor: {name}")
    mixed[name] = value.contiguous()
out.mkdir()
shutil.copytree(parent, out / "adapter", ignore=shutil.ignore_patterns("adapter_model.safetensors"))
save_file(mixed, str(out / "adapter/adapter_model.safetensors"), metadata={"format": "pt"})
saved = load_file(str(out / "adapter/adapter_model.safetensors"), device="cpu")
if any(not torch.equal(value, saved[name]) for name, value in mixed.items()):
    raise RuntimeError("Interpolation did not reload exactly")
result = dict(method="Each FP32 LoRA tensor: parent + 0.5 * (repair - parent)",
              purpose="Test whether a smaller repair preserves the two regressed validation behaviors",
              sources=identities, adapter_identity=adapter_identity(out / "adapter"),
              tensor_count=len(mixed), tensor_reload_exact=True, evaluated=False, selected=False)
(out / "provenance.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps({k: result[k] for k in ["method", "tensor_count", "tensor_reload_exact", "evaluated", "selected"]}))
