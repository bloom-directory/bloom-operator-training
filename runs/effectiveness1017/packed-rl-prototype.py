"""Private prefix-packing experiment; never changes active training sources."""
import copy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'trainer'))


def packs(turns, limit=512):
    if limit < 1:
        raise ValueError('Positive target-token limit required')
    groups = []
    for index in sorted(range(len(turns)), key=lambda i: len(turns[i]['prompt_ids']) + len(turns[i]['generated_ids']), reverse=True):
        turn = turns[index]
        prompt, generated = turn['prompt_ids'], turn['generated_ids']
        if not prompt or not generated:
            raise ValueError('Empty prompt or completion')
        sequence = prompt + generated
        group = next((g for g in groups if g['ids'][:len(sequence)] == sequence), None)
        if group is None:
            group = dict(ids=sequence, labels=[])
            groups.append(group)
        group['labels'].extend((index, offset, len(prompt) + offset - 1, token)
                               for offset, token in enumerate(generated))
    result = []
    for group in groups:
        labels = sorted(group['labels'], key=lambda item: item[2])
        for start in range(0, len(labels), limit):
            selected = labels[start:start + limit]
            result.append(dict(ids=group['ids'][:max(v[2] for v in selected) + 2], labels=selected))
    return result


def score(model, pack):
    import torch
    from quantization import inference_context
    ids = torch.tensor([pack['ids']], device=model.device)
    positions = torch.tensor([v[2] for v in pack['labels']], device=model.device)
    targets = torch.tensor([v[3] for v in pack['labels']], device=model.device)
    with inference_context(model):
        logits = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                       logits_to_keep=positions, use_cache=False).logits[0].float()
    return -torch.nn.functional.cross_entropy(logits, targets, reduction='none')


def cpu_proof():
    import torch
    from rl import token_logps
    from test_rl import tiny_model
    torch.set_num_threads(1)
    turns = [dict(prompt_ids=[1, 3], generated_ids=[4, 5]),
             dict(prompt_ids=[1, 3, 4, 5, 6], generated_ids=[7, 8]),
             dict(prompt_ids=[1, 3, 4, 5, 6, 7, 8, 9], generated_ids=[10, 11]),
             dict(prompt_ids=[1, 3, 12], generated_ids=[4, 5]),
             dict(prompt_ids=[1, 3], generated_ids=[4, 5])]
    results = []
    for limit in [1, 3, 512]:
        model = tiny_model()
        original = copy.deepcopy(model.state_dict())
        old = [token_logps(model, turn) for turn in turns]
        # Different per-token coefficients expose missing, duplicated or reordered labels.
        weights = [torch.tensor([i + 0.25, -i - 0.75]) for i in range(len(turns))]
        sum((p * w).sum() for p, w in zip(old, weights)).backward()
        expected = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
        model.load_state_dict(original)
        model.zero_grad(set_to_none=True)
        found = [[None] * len(t['generated_ids']) for t in turns]
        for pack in packs(turns, limit):
            logps = score(model, pack)
            coefficients = torch.stack([weights[t][j] for t, j, _, _ in pack['labels']])
            (logps * coefficients).sum().backward()
            for (t, j, _, _), value in zip(pack['labels'], logps.detach()):
                assert found[t][j] is None
                found[t][j] = float(value)
        probability_error = max(float((torch.tensor(found[i]) - old[i].detach()).abs().max()) for i in range(len(turns)))
        gradient_error = max(float((p.grad - expected[n]).abs().max()) for n, p in model.named_parameters() if n in expected)
        assert probability_error < 1e-6 and gradient_error < 1e-6
        results.append(dict(limit=limit, forwards=len(packs(turns, limit)),
                            probability_error=probability_error, gradient_error=gradient_error))
    stored = json.loads(next((ROOT / 'runs/effectiveness1017/corrected-long-grpo').glob('update-*.json')).read_text())
    result = dict(cpu=results, historical_turns=sum(len(r['turns']) for r in stored['rows']),
                  historical_packs=sum(len(packs(r['turns'])) for r in stored['rows']),
                  trained_or_promoted=False)
    print(json.dumps(result, indent=2))
    (ROOT / 'runs/effectiveness1017/packed-rl-cpu.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    cpu_proof()
