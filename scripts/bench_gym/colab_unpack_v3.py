"""Install vllm and unpack qwen3-14b-syn-v3 adapter parts on Colab."""
import glob
import os
import subprocess
import sys

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm"], check=True)
os.makedirs("/content/runs/qwen3-14b-syn-v3", exist_ok=True)
parts = sorted(glob.glob("/content/part_*"))
with open("/content/adapter.tar.gz", "wb") as out:
    for p in parts:
        out.write(open(p, "rb").read())
subprocess.run(["tar", "-xzf", "/content/adapter.tar.gz", "-C", "/content/runs/qwen3-14b-syn-v3"], check=True)
print("UNPACK_OK", os.listdir("/content/runs/qwen3-14b-syn-v3/adapter"), flush=True)
