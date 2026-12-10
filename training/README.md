# training/

Documentation for the lens-design RL project. Written 2026-12-10.

## Files

- `TLDR.md` - two-minute summary for the owner.
- `PLAN.md` - full plan: data, tasks, rounds, scoring, budget, hardware, roles.
- `DECISIONS.md` - decision log with source of each decision.
- `STATUS.md` - what is built, tested, not built, open questions, blockers.
- `CODE_MAP.md` - one line per module in `gym/` and `trainer/`, env contract, config defaults.
- `runs/<date>-<name>/` - run logs. Written by the training session, not by this folder's authors.

## Summary

Teach a local 27B Qwen model (served by vLLM) lens-design knowledge that transfers to Zemax and CODE V through MCP tools. The model writes a tool-neutral prescription table, never optiland code. optiland is only the scorer.

## Links

- Design page: https://claude.ai/artifact/WaFW3RsiwbGhJXhMybRfHi
- Gym README: `../gym/README.md`
- Trainer module docstrings:
  - `../trainer/src/optivibe_trainer/episode.py`
  - `../trainer/src/optivibe_trainer/env_pool.py`
  - `../trainer/src/optivibe_trainer/rollout.py`
  - `../trainer/src/optivibe_trainer/gym_factory.py`
