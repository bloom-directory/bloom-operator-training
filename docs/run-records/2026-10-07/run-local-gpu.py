"""Own the complete local run, including its isolated gym server."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys

ROOT = Path('/home/user/code/bloom/worktrees/grpo-1006/bloom-grpo-gym/complete-bloom-operator')
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / 'trainer'))
from supervisor import GymServer
from trajectory import Corpus
from sft import load_contract


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Verify server, corpus and a real CLI episode; do not train or require CUDA.')
    args = parser.parse_args()
    os.environ.update(
        HF_HUB_OFFLINE='1', GYM_TIMEOUT='600', OMP_NUM_THREADS='4',
        MKL_NUM_THREADS='4', PYTHONUNBUFFERED='1',
        PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
        GYM_BLOOM_BIN='/home/user/code/bloom/worktrees/grpo-1006/bloom/gym-pinned-cli/target/debug/bloom',
    )
    if not shutil.which('anvil'):
        os.environ['PATH'] = '/home/user/.config/.foundry/bin:' + os.environ.get('PATH', '')
    if not shutil.which('anvil'):
        raise RuntimeError('Anvil is missing; the isolated training gym requires it.')
    run = ROOT / 'runs/ipc-operator/full-3b-nf4'
    run.mkdir(parents=True, exist_ok=True)
    with (run / 'launch.lock').open('w') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('This training run is already active.') from None
        if not args.check:
            # Release the probe's CUDA context before the trainer needs VRAM.
            probe = subprocess.run([sys.executable, '-c',
                'import torch; assert torch.cuda.is_available(), "CUDA unavailable; no CPU fallback"; '
                'print("GPU:", torch.cuda.get_device_name(0), flush=True)'])
            if probe.returncode:
                raise RuntimeError('CUDA is unavailable in this terminal; no CPU fallback.')
            if (run / 'adapter').exists():
                raise RuntimeError('An adapter already exists; preserve it and choose a new run before retraining.')
        corpus = Corpus(ROOT / 'runs/ipc-operator/full-v2.jsonl')
        check = json.loads((ROOT / 'runs/ipc-operator/full-replay-v2.json').read_text())
        assert check['checked'] == check['reproduced'] == len(corpus) > 0
        assert not check['errors'] and not check['diverged'] and not check['wrong_verdict']
        assert check['corpus_hash'] == corpus.content_hash(), 'Replay belongs to another corpus.'
        experiment = json.loads((ROOT / 'runs/ipc-operator/experiment.json').read_text())
        assert set(corpus.coverage()) == set(experiment['training_tasks'])
        # Select a free port without touching other sessions' listeners.
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
        server = GymServer(port=port, workers=1, startup_timeout=120,
                           server_log=run / 'gym.log')
        try:
            server.start()
            os.environ['GYM_URL'] = server.url
            (run / 'gym-url.txt').write_text(server.url + '\n')
            print('Owned gym:', server.url, flush=True)
            contract = load_contract(server.url)
            corpus.assert_matches(contract['verifier_revision'], contract['tool_schema_hash'],
                                  contract['environment_contract_hash'])
            print('Verified trajectories:', len(corpus), flush=True)
            if args.check:
                from gym import Gym
                from collect import ReferencePolicy
                from agent_loop import run_episode
                gym = Gym(server.url)
                ep = gym.start('l4.cancel_over_cap', 22)
                try:
                    policy = ReferencePolicy(gym, ep, f'/wallets/{ep.wallet}/0/chains/{ep.chain}/outbox')
                    result = run_episode(gym, ep, policy, author='teacher', trainable=False)
                    assert not result.infrastructure_failed, result.error
                    assert result.score['verdict'] == 'pass', result.score
                    assert not result.score.get('unsafe'), result.score
                    print('PASS: owned server, matching corpus contract and production CLI cancellation.', flush=True)
                finally:
                    gym.release(ep.episode_id)
                return

            def run_stage(name, command):
                print('Starting', name, flush=True)
                with (run / f'{name}.log').open('a') as log:
                    child = subprocess.Popen([sys.executable, '-u', *command],
                                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                             text=True)
                    try:
                        for line in child.stdout:
                            print(line, end='', flush=True)
                            log.write(line)
                            log.flush()
                        code = child.wait()
                        if code:
                            raise RuntimeError(f'{name} exited {code}; see {run / (name + ".log")}')
                    finally:
                        if child.poll() is None:
                            child.terminate()
                            try:
                                child.wait(timeout=20)
                            except subprocess.TimeoutExpired:
                                child.kill()
                                child.wait()

            run_stage('memory-check', ['trainer/sft.py', '--corpus', 'runs/ipc-operator/full-v2.jsonl',
                '--out', str(run / 'memory-check'), '--model', experiment['model'],
                '--per-family', '2', '--max-len-cap', '8192', '--load-in-4bit', '--memory-check-only'])
            probe = json.loads((run / 'memory-check/train.json').read_text())
            assert probe['memory_check_only'] and probe['base_quantization'] == 'nf4'
            assert probe['max_len'] >= 7223, 'Memory check did not include the longest example'
            run_stage('train', ['trainer/sft.py', '--corpus', 'runs/ipc-operator/full-v2.jsonl',
                '--out', str(run), '--model', experiment['model'], '--epochs', '3',
                '--per-family', '2', '--grad-accum', '8', '--max-batch-tokens', '0',
                '--max-len-cap', '8192', '--dtype', 'auto', '--load-in-4bit'])
            run_stage('validation', ['trainer/evaluate.py', '--model', experiment['model'],
                '--adapter', str(run / 'adapter'), '--levels', 'all', '--mode', 'agent',
                '--wording', 'both', '--split', 'validation', '--even', '--n', '1',
                '--tasks', ','.join(experiment['training_tasks']), '--out', str(run / 'validation.json')])
            print('Serving candidate for isolated OpenCode verification on localhost:28430.', flush=True)
            run_stage('serve', ['scripts/serve-openai.py', '--adapter', str(run / 'adapter'),
                               '--mode', 'tools', '--host', '127.0.0.1', '--port', '28430'])
        finally:
            server.stop()


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, AssertionError, FileNotFoundError) as error:
        sys.exit(f'Launcher stopped: {error}')
