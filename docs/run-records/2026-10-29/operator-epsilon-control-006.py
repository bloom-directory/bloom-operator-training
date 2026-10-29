"""Replay the exact first on-policy batch, changing only Adam epsilon."""
import gc
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

root = Path('/home/user/code/bloom/worktrees/improve-1029/bloom-grpo-gym/repair-training-regressions')
os.chdir(root)
sys.path.insert(0, str(root / 'trainer'))
os.environ.update(HF_HUB_OFFLINE='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                  PATH='/home/user/.config/.foundry/bin:' + os.environ['PATH'],
                  GYM_BLOOM_BIN='/data/codex-scratch/grpo1017-release040/bloom-triad/bin/bloom', GYM_TIMEOUT='600')
from gpu import gpu_lease

out = root / 'runs/repair1029/rl-006'
out.mkdir(exist_ok=False)
while not (root / 'runs/repair1029/rl-005-deployment-check/status.json').exists():
    time.sleep(30)
while json.loads((root / 'runs/repair1029/rl-005-deployment-check/status.json').read_text())['phase'] != 'development_evaluated':
    time.sleep(30)
while True:
    try:
        with gpu_lease():
            import torch
            from transformers import AutoTokenizer
            from quantization import load_inference_model
            from rl import adapter_hash, set_policy, update_policy
            from sft import unique_trainable_parameters
            initial = root / 'runs/repair1029/rl-003/deployment-adapter'
            parent = Path('/home/user/code/bloom/worktrees/codex-effectiveness1017/bloom-grpo-gym/improve-training-effectiveness/runs/effectiveness1017/semantic-context-grpo-bf16')
            data = json.loads((root / 'runs/repair1029/rl-005/update-001-2228b85e.json').read_text())
            assert all(row.get('replay_verified') for row in data['rows'])
            model = load_inference_model(None, str(initial))
            model.load_adapter(str(parent), adapter_name='reference', is_trainable=False)
            model._training_autocast_dtype = None
            set_policy(model)
            assert adapter_hash(model, 'default') == data['metrics']['policy_before_sha256'], 'Batch is no longer on-policy'
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
            model.enable_input_require_grads()
            optimizer = torch.optim.AdamW(unique_trainable_parameters(model), lr=3e-6, eps=1e-10, weight_decay=0)
            metrics = update_policy(model, data['rows'], optimizer, optimize_efficiency=True)
            (out / 'metrics.json').write_text(json.dumps(dict(metrics=metrics, adam_eps=1e-10,
                source_batch='rl-005/update-001-2228b85e.json', changed_variable='adam_epsilon',
                source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()), indent=2) + '\n')
            model.save_pretrained(out / 'adapter', selected_adapters=['default'], save_embedding_layers=False)
            AutoTokenizer.from_pretrained(initial).save_pretrained(out / 'adapter')
            for name in ['base-quantization.json', 'training-runtime.json']:
                shutil.copyfile(initial / name, out / 'adapter' / name)
            del optimizer, model
            gc.collect()
            torch.cuda.empty_cache()
        break
    except (BlockingIOError, RuntimeError) as exc:
        # Admission failures may wait; training errors must remain visible.
        if 'GPU is busy' not in str(exc) and not isinstance(exc, BlockingIOError):
            raise
        time.sleep(30)
command = [sys.executable, '-u', 'trainer/rl.py', '--adapter', str(initial), '--policy-adapter', str(out / 'adapter'),
           '--updates', '0', '--out', str(out / 'comparison'), '--development-seeds', '2',
           '--development-tasks', 'l0.stat_writable,l1.checksum_address,l1.balance_no_chain,l4.polymarket_not_onboarded,l4.ambiguous_pending,l3.transfer_numbered_account,l3.ens_amount_followup']
(out / 'comparison-command.json').write_text(json.dumps(command, indent=2) + '\n')
subprocess.run(command, check=True)
