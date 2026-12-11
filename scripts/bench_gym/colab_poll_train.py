"""Poll detached training status on Colab."""
from pathlib import Path

if Path("/content/TRAIN_DONE").exists():
    print("STATUS:DONE", flush=True)
elif Path("/content/TRAIN_FAILED").exists():
    print("STATUS:FAILED", Path("/content/TRAIN_FAILED").read_text(), flush=True)
    if Path("/content/train.log").exists():
        print(Path("/content/train.log").read_text()[-2500:], flush=True)
else:
    txt = Path("/content/train.log").read_text() if Path("/content/train.log").exists() else ""
    lines = [l for l in txt.splitlines() if l.strip()]
    print("STATUS:RUNNING", lines[-1] if lines else "starting", flush=True)
