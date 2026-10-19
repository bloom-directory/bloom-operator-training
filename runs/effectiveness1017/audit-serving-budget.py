"""Measure every teacher turn against the actual serving budgets, without a GPU."""
import argparse
import json
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "trainer"))
from transformers import AutoTokenizer
from sft import build_examples
from trajectory import Corpus

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--corpus", required=True)
parser.add_argument("--adapter", required=True)
parser.add_argument("--out", required=True)
args = parser.parse_args()
corpus = Corpus(args.corpus)
contract = json.loads((root / "runs/effectiveness1017/final-test/selected/summary.json").read_text())["contract"]["contract"]
if any(row.tool_contract_hash != contract["tool_contract_hash"] for row in corpus.rows):
    raise ValueError("The stored tool schema does not match this bank")
tokenizer = AutoTokenizer.from_pretrained(args.adapter, local_files_only=True)
rows = []
for trajectory in corpus.rows:
    for example in build_examples(tokenizer, [contract["tool_contract"]], trajectory):
        rows.append(dict(task=example.task_id, seed=example.seed, turn=example.turn,
                         reply_tokens=example.n_label_tokens,
                         prompt_tokens=len(example.input_ids) - example.n_label_tokens))
result = dict(corpus_hash=corpus.content_hash(), turns=len(rows),
              max_reply_tokens=max(r["reply_tokens"] for r in rows),
              max_prompt_tokens=max(r["prompt_tokens"] for r in rows),
              over_reply=[r for r in rows if r["reply_tokens"] > 1024],
              over_context=[r for r in rows if r["prompt_tokens"] + 1024 > 9216])
Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result))
if result["over_reply"] or result["over_context"]:
    raise RuntimeError("Some lessons cannot execute within the serving budgets")
