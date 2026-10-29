"""Repair observed approval reports, then measure retention in a matched runtime."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

root = Path(__file__).resolve().parents[2]
os.chdir(root)
sys.path.insert(0, str(root / 'trainer'))
from trajectory import Corpus
from release_evidence import adapter_identity

base = root / 'runs/effectiveness1017'
bank = base / 'ceremony-lessons-fixed'
out = base / 'ceremony-sft'
source = base / 'corrected-long-grpo/checkpoints/epoch-001/adapter'
parent = base / 'ceremony-parent-bf16'
if out.exists() or parent.exists():
    raise FileExistsError('Preserve the existing repair run')
while not (bank / 'status.json').exists():
    active = subprocess.check_output(['systemctl', '--user', 'show', 'bloom-ceremony-data-fixed1017',
                                     '-p', 'ActiveState', '--value'], text=True).strip()
    if active not in {'active', 'activating'}:
        raise RuntimeError('The data collection did not complete with independent verification')
    time.sleep(5)
corpus = Corpus(bank / 'corpus.jsonl')
ready = json.loads((bank / 'status.json').read_text())
verified = json.loads((bank / 'verify.json').read_text())
if (ready['corpus_hash'] != corpus.content_hash() or verified['corpus_hash'] != corpus.content_hash()
        or verified['reproduced'] != len(corpus)
        or any(verified[k] for k in ['errors', 'diverged', 'wrong_verdict'])):
    raise RuntimeError('Lesson evidence does not match the corpus')

# SFT uses BF16 autocast with this saved NF4 base. Compare against the same
# weights in that exact runtime, explicitly recording the FP32-to-BF16 change.
before = adapter_identity(source)
shutil.copytree(source, parent)
runtime_path = parent / 'training-runtime.json'
runtime = json.loads(runtime_path.read_text())
original_runtime = dict(runtime)
runtime['autocast_dtype'] = 'bfloat16'
runtime_path.write_text(json.dumps(runtime, indent=2) + '\n')
after = adapter_identity(parent)
assert before['files']['adapter_model.safetensors'] == after['files']['adapter_model.safetensors']
(base / 'ceremony-parent-runtime.json').write_text(json.dumps(dict(
    source=str(source), parent=str(parent), source_identity=before, parent_identity=after,
    source_runtime=original_runtime, comparison_runtime=runtime,
    purpose='Unchanged GRPO weights; matched BF16 reference for the SFT repair comparison'), indent=2) + '\n')

command = [sys.executable, '-u', 'scripts/run-operator-training.py', '--adapter', str(parent),
    '--corpus', str(bank / 'corpus.jsonl'), '--out', str(out),
    '--bloom-bin', '/data/codex-scratch/grpo1017-release040/bloom-triad/bin/bloom',
    '--epochs', '1', '--minutes', '120', '--rl-updates', '0', '--validation-seeds', '1',
    '--development-tasks', 'all', '--one-pass-per-trajectory', '--max-len-cap', '9216',
    '--lr', '0.00001', '--head-lr', '0.00005']
(base / 'ceremony-training-command.json').write_text(json.dumps(command, indent=2) + '\n')
while True:
    occupied = subprocess.check_output(['nvidia-smi', '--query-compute-apps=used_memory',
                                       '--format=csv,noheader,nounits'], text=True)
    if not any(int(v.strip()) >= 1024 for v in occupied.splitlines() if v.strip()):
        break
    time.sleep(5)
os.environ.update(HF_HUB_OFFLINE='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                  PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
subprocess.run(command, check=True)
print('Focused SFT and full paired comparison complete', flush=True)
