"""Install deps and start detached BF16 Qwen3-14B v7 LoRA training on Colab G4/A100."""
import os
import subprocess
import sys

subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "peft>=0.14.0", "accelerate>=1.0.0", "transformers>=4.49.0", "vllm"],
    check=True,
)
cmd = [
    sys.executable, "-u", "/content/train_qwen3_bf16.py",
    "--model", "Qwen/Qwen3-14B",
    "--data", "/content/train_v7.jsonl",
    "--out", "/content/runs/qwen3-14b-syn-v7",
    "--epochs", "3", "--lr", "1e-4", "--grad-accum", "16",
    "--lora-r", "32", "--lora-alpha", "64", "--max-len", "9216",
]
wrapper = f"""
import subprocess
from pathlib import Path
try:
    subprocess.run({cmd!r}, check=True)
    subprocess.run(["tar", "-czf", "/content/adapter.tar.gz", "-C", "/content/runs/qwen3-14b-syn-v7", "adapter", "train.json"], check=True)
    subprocess.run(["split", "-b", "8M", "/content/adapter.tar.gz", "/content/part_"], check=True)
    Path("/content/TRAIN_DONE").touch()
except BaseException as e:
    Path("/content/TRAIN_FAILED").write_text(repr(e))
    raise
"""
open("/content/run_train.py", "w").write(wrapper)
env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", PYTHONUNBUFFERED="1")
log = open("/content/train.log", "w")
subprocess.Popen([sys.executable, "-u", "/content/run_train.py"], env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
print("TRAIN_LAUNCHED", flush=True)
