"""Publish complete epoch checkpoints without replacing an incomplete snapshot."""
import hashlib
import json
import os
from pathlib import Path
import random
import uuid


def training_identity(examples, settings):
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode())
    for example in examples:
        digest.update(json.dumps([example.input_ids, example.labels], separators=(",", ":")).encode())
    return digest.hexdigest()


def save_checkpoint(out, epoch, save_adapter, optimizer, scheduler, scaler, *, identity, step, losses, origin_adapter):
    import torch
    out = Path(out)
    checkpoints = out / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    destination = checkpoints / f"epoch-{epoch:03d}"
    if destination.exists():
        raise FileExistsError(f"Preserve existing checkpoint: {destination}")
    current = out / "adapter"
    if current.exists() and not current.is_symlink():
        raise FileExistsError(f"Preserve existing adapter: {current}")
    temporary = checkpoints / f".epoch-{epoch:03d}-{uuid.uuid4().hex}"
    adapter = temporary / "adapter"
    adapter.mkdir(parents=True)
    save_adapter(adapter)
    torch.save({"version": 1, "identity": identity, "epoch": epoch, "step": step,
                "losses": losses, "origin_adapter": origin_adapter,
                "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(), "python_rng": random.getstate(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []},
               temporary / "training-state.pt")
    (temporary / "complete.json").write_text(json.dumps({"epoch": epoch, "step": step, "identity": identity}) + "\n")
    temporary.rename(destination)
    link = out / f".adapter-{uuid.uuid4().hex}"
    link.symlink_to(destination.relative_to(out) / "adapter", target_is_directory=True)
    os.replace(link, current)
    return destination


def read_checkpoint(path):
    import torch
    path = Path(path).resolve()
    metadata = json.loads((path / "complete.json").read_text())
    state = torch.load(path / "training-state.pt", map_location="cpu", weights_only=True)
    if state["version"] != 1 or any(state[k] != metadata[k] for k in ("identity", "epoch", "step")):
        raise ValueError("Incomplete or inconsistent training checkpoint")
    return state


def restore_checkpoint(state, identity, optimizer, scheduler, scaler):
    import torch
    if state["identity"] != identity:
        raise ValueError("Checkpoint training data, configuration or runtime changed")
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    scaler.load_state_dict(state["scaler"])
    random.setstate(state["python_rng"])
    torch.set_rng_state(state["torch_rng"])
    if state["cuda_rng"]:
        if not torch.cuda.is_available():
            raise ValueError("CUDA checkpoint requires CUDA")
        torch.cuda.set_rng_state_all(state["cuda_rng"])
