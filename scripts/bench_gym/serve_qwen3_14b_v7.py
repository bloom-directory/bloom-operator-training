"""Launch vLLM serving Qwen/Qwen3-14B in pure bfloat16 + qwen3-14b-syn-v7 LoRA at 32k context."""

import subprocess
import time
import urllib.request

log = open("/content/vllm.log", "w")
cmd = [
    "vllm", "serve", "Qwen/Qwen3-14B",
    "--dtype", "bfloat16",
    "--served-model-name", "qwen3-14b-base",
    "--enable-lora", "--max-lora-rank", "32",
    "--lora-modules", "bloom-student=/content/runs/qwen3-14b-syn-v7/adapter",
    "--host", "127.0.0.1", "--port", "8000",
    "--kv-cache-dtype", "fp8",
    "--max-model-len", "32768",
    "--max-num-seqs", "1",
    "--gpu-memory-utilization", "0.94",
    "--enable-auto-tool-choice",
    "--tool-call-parser", "hermes",
    "--reasoning-parser", "qwen3",
]
p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
for i in range(400):
    if p.poll() is not None:
        print("VLLM_DIED", open("/content/vllm.log").read()[-2500:], flush=True)
        break
    try:
        urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=2)
        print("VLLM_READY", i * 3, flush=True)
        break
    except Exception:
        time.sleep(3)
else:
    print("VLLM_TIMEOUT", open("/content/vllm.log").read()[-1500:], flush=True)
