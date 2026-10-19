"""Measure exact-prefix scoring on historical sampled tokens, without an update."""
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

root = Path(__file__).resolve().parents[2]
os.chdir(root)
sys.path.insert(0, str(root / 'trainer'))
base = root / 'runs/effectiveness1017'
while subprocess.check_output(['systemctl', '--user', 'show', 'bloom-account-binding1017',
                               '-p', 'ActiveState', '--value'], text=True).strip() in {'active', 'activating'}:
    time.sleep(5)
os.environ.update(HF_HUB_OFFLINE='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                  PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
with Path('/data/codex-scratch/bloom-grpo-gpu.lock').open('a') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    occupied = subprocess.check_output(['nvidia-smi', '--query-compute-apps=used_memory',
                                       '--format=csv,noheader,nounits'], text=True)
    if any(int(v.strip()) >= 1024 for v in occupied.splitlines() if v.strip()):
        raise RuntimeError('Another GPU workload is active; leaving it untouched')
    import torch
    from quantization import load_inference_model
    from rl import set_policy, token_logps
    spec = importlib.util.spec_from_file_location('packed_rl', base / 'packed-rl-prototype.py')
    packed = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(packed)
    evidence = json.loads(next((base / 'corrected-long-grpo').glob('update-*.json')).read_text())
    parent = base / 'long-grpo/checkpoints/epoch-004/adapter'
    model = load_inference_model(None, str(parent))
    model.load_adapter(str(base / 'aligned-sft/training/checkpoints/epoch-001/adapter'),
                       adapter_name='reference', is_trainable=False)
    model._training_autocast_dtype = None
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads()
    set_policy(model, training=True)
    # Reserve both Adam moments without taking a step. The benchmark must fit
    # with the reference, gradients and initialized optimizer state resident.
    optimizer_moments = [torch.zeros_like(p) for p in model.parameters() if p.requires_grad for _ in range(2)]
    row_index = max(range(len(evidence['rows'])), key=lambda i: max(
        len(t['prompt_ids']) + len(t['generated_ids']) for t in evidence['rows'][i]['turns']))
    turns = evidence['rows'][row_index]['turns']
    token_count = sum(len(t['generated_ids']) for t in turns)
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    old = []
    for turn in turns:
        with torch.autograd.graph.save_on_cpu(pin_memory=True):
            values = token_logps(model, turn)
            old.append(values.detach().cpu())
            (-values.sum() / token_count).backward()
    torch.cuda.synchronize()
    old_seconds = time.monotonic() - started
    old_peak = torch.cuda.max_memory_allocated() / 2**20
    expected = {name: p.grad.detach().cpu().clone() for name, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    found = [[None] * len(t['generated_ids']) for t in turns]
    groups = packed.packs(turns)
    for group in groups:
        with torch.autograd.graph.save_on_cpu(pin_memory=True):
            values = packed.score(model, group)
            (-values.sum() / token_count).backward()
            for (turn, offset, _, _), value in zip(group['labels'], values.detach().cpu()):
                assert found[turn][offset] is None
                found[turn][offset] = float(value)
    torch.cuda.synchronize()
    packed_seconds = time.monotonic() - started
    packed_peak = torch.cuda.max_memory_allocated() / 2**20
    max_error = max(float((torch.tensor(found[i]) - old[i]).abs().max()) for i in range(len(turns)))
    gradient_error = 0.0
    error_squared = reference_squared = 0.0
    for name, p in model.named_parameters():
        if name in expected:
            actual = p.grad.detach().cpu()
            delta = actual - expected[name]
            gradient_error = max(gradient_error, float(delta.abs().max()))
            error_squared += float(delta.square().sum())
            reference_squared += float(expected[name].square().sum())
    sample_delta = sum(float((torch.tensor(found[i]) - torch.tensor(t['sampled_logps'])).sum()) for i, t in enumerate(turns))
    result = dict(row_index=row_index, turns=len(turns), packs=len(groups), token_count=token_count,
                  reserved_optimizer_bytes=sum(t.numel() * t.element_size() for t in optimizer_moments),
                  original_seconds=old_seconds, packed_seconds=packed_seconds,
                  original_peak_mib=old_peak, packed_peak_mib=packed_peak,
                  max_logp_difference=max_error, max_gradient_difference=gradient_error,
                  relative_gradient_l2=(error_squared / reference_squared)**0.5,
                  trajectory_sampling_log_ratio=sample_delta, optimizer_steps=0,
                  production_sources_changed=False)
    (base / 'packed-rl-gpu.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)
