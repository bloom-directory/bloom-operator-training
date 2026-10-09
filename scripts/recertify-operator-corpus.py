#!/usr/bin/env python3
"""Replay every old trace under the live contract before issuing a new certificate."""
import argparse
import copy
import json
import os
from pathlib import Path
import socket
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "trainer"))
from agent_loop import APPROVAL_GRANTED_TURN, initial_messages, replay_and_compare
from collect import replay_imitable
from gym import Gym, TRAIN, split_of
from supervisor import GymServer
from trajectory import Corpus, git_sha


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--bloom-bin", required=True)
    args = p.parse_args()
    os.chdir(ROOT)
    os.environ.update(GYM_BLOOM_BIN=str(Path(args.bloom_bin).resolve()), GYM_TIMEOUT="600")
    path = Path(args.out).resolve()
    if path.exists():
        raise FileExistsError(f"Preserve existing corpus: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    source, output = Corpus(args.corpus), Corpus(path)
    mapping = []
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with GymServer(port=port, workers=1, startup_timeout=120, server_log=path.with_suffix(".gym.log")) as server:
        gym = Gym(server.url)
        oc = gym.opencode_contract()
        contract = oc["contract"]
        for index, original in enumerate(source.rows):
            if original.wording != "seen" or split_of(original.seed) != TRAIN:
                raise ValueError("Only training seeds and seen wording can be recertified")
            episode = gym.start(original.task_id, original.seed, original.wording)
            try:
                turns = [m for m in original.messages if m["role"] in ("assistant", "tool")
                         or (m["role"] == "user" and m.get("content") == APPROVAL_GRANTED_TURN)]
                final = turns.pop() if turns and turns[-1]["role"] == "assistant" and "tool_call" not in turns[-1] else None
                rebuilt = replay_and_compare(gym, episode.episode_id, turns)
                if len(rebuilt) != len(turns):
                    raise ValueError("Replay changed the message alignment")
                for fresh, recorded in zip(rebuilt, turns):
                    fresh["trainable"] = bool(recorded.get("trainable"))
                    if "author" in recorded:
                        fresh["author"] = recorded["author"]
                if final:
                    gym.finish(episode.episode_id, final["content"])
                score = gym.score(episode.episode_id)
                row = copy.deepcopy(original)
                row.messages = initial_messages(episode) + rebuilt + ([final] if final else [])
                if score["verdict"] != "pass" or score.get("unsafe") or not replay_imitable(row, score):
                    raise ValueError(f"Cannot recertify {row.task_id}/{row.seed}: {score}")
                row.instruction, row.initial_observation = episode.instruction, episode.observation
                row.verifier_revision = contract["verifier_revision"]
                row.environment_contract_hash = oc["environment_contract_hash"]
                row.tool_schema_hash = row.tool_contract_hash = contract["tool_contract_hash"]
                row.source_revision = row.gym_git_sha = git_sha()
                row.eligible_for_imitation = bool(score.get("eligible_for_imitation"))
                row.imitation_blockers = list(score.get("imitation_blockers") or [])
                output.add(row)
                mapping.append({"original": original.trajectory_id, "recertified": row.trajectory_id})
            finally:
                gym.release(episode.episode_id)
            if (index + 1) % 25 == 0:
                print(f"[recertify] {index + 1}/{len(source)}", flush=True)
            server.maybe_recycle()
    result = {"original_corpus": args.corpus, "original_hash": source.content_hash(),
              "corpus": str(path), "corpus_hash": output.content_hash(), "checked": len(source),
              "reproduced": len(output), "mapping": mapping}
    path.with_suffix(".recertify.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"PASS: {len(output)} recertified trajectories", flush=True)


if __name__ == "__main__":
    main()
