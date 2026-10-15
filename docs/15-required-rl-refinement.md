# Required reinforcement-learning refinement

User direction, 2026-10-15: on-policy reinforcement learning is a required
refinement step after supervised fine-tuning. This supersedes older guidance
that restricted GRPO to portfolio decisions or required an SFT plateau, a DPO
gate, or historical reward-variance thresholds before implementation.

## Work required

1. Preserve the current SFT run and its immutable source and evidence. Its
   coordinator performs SFT, evaluation and OpenCode launch; it does not run RL.
2. Implement and verify multi-turn agent-lane GRPO. The existing single-turn
   `trainer/train.py` and grouped rollout collector do not fulfill this step.
3. Sample fresh grouped trajectories from the completed SFT checkpoint using
   train seeds and training wording only. Independently verify outcome rewards,
   unsafe penalties and command-efficiency rewards. Reward correct episodes
   more for fewer commands; correctness must dominate efficiency. Do not block
   repeated commands in a wrapper to manufacture improvement.
4. Measure reward variance. Uniform groups require revised sampling or reward
   discrimination and another attempt, not cancellation of the RL requirement.
   DPO is optional and does not block this work.
5. Perform actual reward-based optimizer updates. Record checkpoint identity,
   verifier identity, rollout provenance, reward/advantage statistics, update
   counts and training duration. Collection, SFT and evaluation are not RL time.
6. Compare the RL adapter with its SFT baseline on held-out wording, correctness,
   unsafe attempts, command efficiency and recovery. Report regressions and
   repair them; RL is not guaranteed to improve every metric.
7. Start the resulting adapter with `scripts/bloom-opencode.sh` against the
   real Bloom triad. The model server must become healthy and OpenCode must
   open on that adapter. Gym scores alone do not complete the run.

Bloom retains the human signature boundary before funds move. Do not add a
read-only mode, release sweep or extra version gate as a condition of using the
adapter. Training duration and completed RL do not prove production readiness.
