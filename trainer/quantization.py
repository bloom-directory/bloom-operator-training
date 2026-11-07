"""Persist the frozen-base format so training, evaluation and serving agree."""
import json
from pathlib import Path

FILENAME = "base-quantization.json"
NF4 = {"format": "nf4", "double_quant": True, "compute_dtype": "bfloat16"}


def inference_base(model_id, adapter):
    """Never evaluate a saved adapter against an unrelated default base."""
    if adapter:
        path = Path(adapter) / "adapter_config.json"
        declared = json.loads(path.read_text()).get("base_model_name_or_path")
        if not isinstance(declared, str) or not declared:
            raise ValueError(f"Adapter does not declare its base model: {path}")
        if model_id is not None and model_id != declared:
            raise ValueError(f"Model {model_id!r} disagrees with adapter base {declared!r}")
        return declared
    return model_id or "Qwen/Qwen2.5-Coder-3B-Instruct"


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


RUNTIME_FILENAME = "training-runtime.json"


def save_runtime(adapter, *, dtype, quantized, autocast, base_revision=None):
    config = {"version": 1, "base_dtype": str(dtype).removeprefix("torch."),
              "prepare_kbit": bool(quantized),
              "autocast_dtype": str(dtype).removeprefix("torch.") if autocast else None,
              "adapter_dtype": "float32", "base_revision": base_revision}
    (Path(adapter) / RUNTIME_FILENAME).write_text(json.dumps(config, indent=2) + "\n")


def load_runtime(adapter):
    path = Path(adapter) / RUNTIME_FILENAME if adapter else None
    if path is None or not path.exists():
        return None
    config = json.loads(path.read_text())
    if (config.get("version") != 1 or config.get("adapter_dtype") != "float32"
            or config.get("base_dtype") not in {"float32", "float16", "bfloat16"}
            or config.get("autocast_dtype") not in {None, "float16", "bfloat16"}
            or type(config.get("prepare_kbit")) is not bool):
        raise ValueError(f"Unsupported training runtime in {path}: {config}")
    if config["prepare_kbit"] != adapter_uses_nf4(adapter):
        raise ValueError(f"Training runtime disagrees with base quantization in {path}")
    return config


def load_inference_model(model_id, adapter):
    """Reconstruct saved training precision for evaluation and serving."""
    model_id = inference_base(model_id, adapter)
    import torch
    from transformers import AutoModelForCausalLM
    from peft import PeftModel, prepare_model_for_kbit_training

    runtime = load_runtime(adapter)
    quantized = adapter_uses_nf4(adapter)
    dtype = getattr(torch, runtime["base_dtype"]) if runtime else (
        torch.float16 if torch.cuda.is_available() else torch.float32)
    loading = nf4_load_kwargs() if quantized else {"dtype": dtype}
    if runtime and runtime.get("base_revision"):
        loading["revision"] = runtime["base_revision"]
    model = AutoModelForCausalLM.from_pretrained(model_id, attn_implementation="sdpa", **loading)
    # The base ships repetition_penalty 1.05, which also counts prompt tokens:
    # it penalizes copying paths the model just discovered. Training has none.
    model.generation_config.repetition_penalty = 1.0
    if runtime and runtime["prepare_kbit"]:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    if adapter:
        model = PeftModel.from_pretrained(model, adapter, autocast_adapter_dtype=bool(runtime))
    if not quantized:
        model = model.to("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    model._training_autocast_dtype = runtime["autocast_dtype"] if runtime else None
    return model


def inference_context(model):
    import torch
    from contextlib import nullcontext

    dtype = getattr(model, "_training_autocast_dtype", None)
    return (torch.autocast(model.device.type, dtype=getattr(torch, dtype))
            if dtype else nullcontext())


def verify_reload(model_id, run):
    import gc
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    run = Path(run)
    model = load_inference_model(model_id, run / "adapter")
    rows = []
    for reference in torch.load(run / "reload-reference.pt", weights_only=True):
        ids = reference["input_ids"].to(model.device)
        with torch.no_grad(), inference_context(model):
            actual = model(input_ids=ids, logits_to_keep=1).logits.float().cpu()
        expected = reference["logits"]
        torch.testing.assert_close(actual, expected, rtol=0, atol=1e-5)
        rows.append({"context_tokens": ids.shape[-1],
                     "max_logit_difference": float((actual - expected).abs().max())})
    return {"passed": True, "absolute_tolerance": 1e-5, "rows": rows}
