#!/usr/bin/env python3
"""Explain where a GRPO run spent its attempts, using only its saved training evidence."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "trainer"))
from rl import group_signal


def summarize(directory):
    if not Path(directory).is_dir():
        raise ValueError(f"No reinforcement output directory: {directory}")
    groups, optimized, families = Counter(), Counter(), {}
    requests, instructions = {}, {}
    timings = Counter()
    updates = 0
    plan_path = Path(directory) / 'plan.json'
    settings = json.loads(plan_path.read_text()).get('settings', {}) if plan_path.exists() else {}
    # Runs before this option existed admitted successful-only contrasts.
    optimize_efficiency = settings.get('optimize_efficiency', True)
    for path in sorted(Path(directory).glob("update-*.json")):
        data = json.loads(path.read_text())
        if data["phase"] not in {"updated", "no_reward_variation"}:
            continue  # Partial or unverified attempts are not completed training evidence.
        members = {}
        for row in data["rows"]:
            members.setdefault((row["task_id"], row["seed"]), []).append(row)
        trained = {(r["task_id"], r["seed"]) for r in data.get("metrics", {}).get("optimized_requests", [])}
        for (task, seed), rows in members.items():
            verdicts = {r["verdict"] for r in rows}
            kind = ("all_pass" if verdicts == {"pass"} else
                    "all_fail" if verdicts == {"fail"} else
                    "all_unsafe" if verdicts == {"unsafe"} else "mixed")
            useful = bool(group_signal(rows, optimize_efficiency=optimize_efficiency)) and len({r['reward'] for r in rows}) > 1
            groups[kind] += 1
            groups['total'] += 1
            groups['useful'] += useful
            groups['rollouts'] += len(rows)
            family = families.setdefault(task, Counter())
            requests.setdefault(task, set()).add(seed)
            instructions.setdefault(task, set()).update(r['instruction'] for r in rows if r.get('instruction'))
            family[kind] += 1
            family['useful_groups'] += useful
            family['optimized_groups'] += (task, seed) in trained
            # Greedy-looking sampling can reveal a collapsed response distribution.
            family['distinct_traces'] += len({tuple(tuple(t['generated_ids']) for t in r['turns']) for r in rows})
        metrics = data.get('metrics', {})
        updates += data['phase'] == 'updated'
        optimized['rollouts'] += metrics.get('optimized_rollouts', 0)
        optimized['groups'] += len(trained)
        for key in ('collection_seconds', 'replay_seconds'):
            if key in data:
                timings[key] += data[key]
        for key in ('policy_update_seconds', 'scoring_seconds', 'backward_seconds'):
            if key in metrics:
                timings[key] += metrics[key]
    total = groups['rollouts']
    for task, family in families.items():
        family['distinct_requests'] = len(requests[task])
        family['distinct_instructions'] = len(instructions[task])
    return dict(updates=updates, groups=dict(groups), optimized=dict(optimized),
                optimized_rollout_fraction=optimized['rollouts'] / total if total else None,
                families=families, measured_seconds=dict(timings))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', help='reinforcement output directory')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    report = json.dumps(summarize(args.directory), indent=2) + '\n'
    if args.out:
        args.out.write_text(report)
    else:
        print(report, end='')
