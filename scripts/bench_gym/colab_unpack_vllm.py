"""Install vllm and unpack uploaded adapter parts on Colab."""
import glob
import os
import subprocess
import sys

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm"], check=True)
os.makedirs("/content/runs/qwen3-14b-syn-v1", exist_ok=True)
parts = sorted(glob.glob("/content/part_*"))
with open("/content/adapter.tar.gz", "wb") as out:
    for p in parts:
        out.write(open(p, "rb").read())
subprocess.run(["tar", "-xzf", "/content/adapter.tar.gz", "-C", "/content/runs/qwen3-14b-syn-v1"], check=True)
print("UNPACK_OK", os.listdir("/content/runs/qwen3-14b-syn-v1/adapter"), flush=True)
