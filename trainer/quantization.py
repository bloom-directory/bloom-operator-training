"""Persist the frozen-base format so training, evaluation and serving agree."""
import json
from pathlib import Path

FILENAME = "base-quantization.json"
NF4 = {"format": "nf4", "double_quant": True, "compute_dtype": "bfloat16"}


def adapter_uses_nf4(adapter):
    path = Path(adapter) / FILENAME if adapter else None
    if path is None or not path.exists():
        return False
    config = json.loads(path.read_text())
    if config != NF4:
        raise ValueError(f"Unsupported base quantization in {path}: {config}")
    return True


def nf4_load_kwargs():
    import torch
    from transformers import BitsAndBytesConfig

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("NF4 training and inference require a CUDA GPU with bf16 support")
    return dict(
        dtype=torch.bfloat16,
        device_map={"": torch.cuda.current_device()},
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
        ),
    )


def save_nf4_config(adapter):
    (Path(adapter) / FILENAME).write_text(json.dumps(NF4, indent=2) + "\n")
