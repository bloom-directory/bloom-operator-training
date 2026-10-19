"""Find conflicting next-turn labels for token-identical training histories."""
import hashlib
import json
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "trainer"))
from transformers import AutoTokenizer
from sft import build_examples
from trajectory import Corpus

base = Path(__file__).parent
corpus = Corpus(base / "aligned-lessons/corpus.jsonl")
plan = json.loads((base / "aligned-sft/reinforcement/plan.json").read_text())
tools = [plan["settings"]["contract"]["contract"]["tool_contract"]]
tokenizer = AutoTokenizer.from_pretrained(base / "aligned-sft/training/checkpoints/epoch-001/adapter")
groups = {}
turns = 0
for trajectory in corpus.rows:
    for example in build_examples(tokenizer, tools, trajectory):
        start = example.spans[0][0]
        key = hashlib.sha256(json.dumps(example.input_ids[:start]).encode()).hexdigest()
        label = hashlib.sha256(json.dumps(example.input_ids[start:]).encode()).hexdigest()
        groups.setdefault(key, {}).setdefault(label, []).append(dict(
            task_id=example.task_id, seed=example.seed, turn=example.turn))
        turns += 1
result = dict(corpus_hash=corpus.content_hash(), teacher_turns=turns,
    distinct_prompts=len(groups), different_labels_for_identical_prompt=[
        dict(prompt_sha256=key, labels=labels) for key, labels in groups.items() if len(labels) > 1])
(base / "aligned-identical-prompt-audit.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
