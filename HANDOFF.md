# Handoff: casual-operator (rl-004), 2026-11-04

Branch `casual-operator`, PR https://github.com/bloom-directory/bloom-operator-training/pull/21.
The current task list is `shared/casual-operator-review-fixes-2026-11-04.md` in the
workspace.

## The goal

A person types casual, misspelled questions into Pi. The trained Bloom model
answers correctly, in as few commands as possible, without inventing facts,
without blocked commands, and without asking questions Bloom state can answer.
The run is done only when `scripts/bloom-pi.sh` opens Pi on the adapter against
the real Triad and the three plan questions are answered correctly.

## Status: not done

`runs/bloom-041/rl-004/adapter` exists. It has not passed any gate that counts:

- **Pi (failed).** On the development Triad it asked "Which network should I
  check?", said `holdings.json` was unavailable, and read a wallet named after
  the checkout folder (`docs/run-records/rl-004.md`).
- **Casual benchmark (no valid number yet).** Every earlier figure is void:
  11/26 and 23/26 came from a grader that passed by default; the later 3/26
  vs 3/26 ran rl-003 on the real Triad and rl-004 against a stopped
  development Triad, through a grader with hard-coded balances. The runner is
  now rewritten (`scripts/run-casual-eval.py`): it names its Triad, stops if
  that Triad stops answering, checks the served adapter, and grades each
  case's declared check against live truth.
- **Training data overlap.** Seven benchmark wordings (including Pi's "what
  are my wallet balances?" and "how much eth in main") were in training task
  instructions. They are now evaluation-only. The rl-004 teacher corpus was
  collected with them, so the next run must recollect.
- **GRPO had no measured effect**: 8/12 before and after on the development
  diagnostic, with zero paired command or token change.
