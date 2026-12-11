# Build brief: trainer --edge-limits flag for run 5 (small-fix lane, 2026-12-11)

## Why
Owner 2026-12-11 ~17:45: runs 4 and 5 are a smoke test of model and optimizer behaviour; run 5 differs from run 4
ONLY by the gym's edge-thickness limits being ON (`ScoreConfig.edge_limits=True`). Today `gym_factory.make_gym_env`
builds `ScoreConfig.smoke()` with no way to set it, so the default (False) always applies.
Run 5 builds gym/optiland from the run-4 commit b9f5d68f and trainer/ from this change, so the trainer must work
against the b9f5d68f gym (it has `ScoreConfig.edge_limits`; it does NOT have the later glass-map kwargs).

## Change (locked)
1. `trainer/src/optivibe_trainer/gym_factory.py`: `make_gym_env(..., edge_limits=False)` (keyword, appended last).
   Build the config as today (`ScoreConfig.smoke()` or `ScoreConfig()`), then if `edge_limits` is True return
   `dataclasses.replace(cfg, edge_limits=True)`; if the installed ScoreConfig has no `edge_limits` field, raise
   TypeError with a clear message (never silently run without it). False = byte-for-byte today's config.
2. `trainer/scripts/smoke_grpo.py`: `--edge-limits` (store_true, default off), passed into the `functools.partial(
   make_gym_env, ...)` call; print one startup line `score: edge_limits=<bool> track_frac=<value>` read from a
   constructed config (so the run log proves which scoring ran).
3. Nothing else. `eval_stock.py` untouched.

## Scope
Edit only those two files plus a NEW `trainer/tests/test_edge_limits_flag.py`. Another session edits gym/: touch
nothing there. No git write commands. No GPU.

## Tests (CPU, mutation-proven)
- `make_gym_env(..., edge_limits=True)` yields an Env whose score config has `edge_limits=True` and every other field
  equal to `ScoreConfig.smoke()`; `edge_limits=False` (and omitted) equals `ScoreConfig.smoke()` exactly.
  Use a tiny dataset dir if the factory needs one (the repo has test fixtures; or monkeypatch `load_dataset` /
  `Env` to capture `score_config`). Keep it fast.
- A ScoreConfig without the field -> TypeError (monkeypatch a fake dataclass).
- `smoke_grpo.py` parses `--edge-limits` and passes it to the factory partial (inspect the partial's keywords via a
  small refactor-free check, e.g. monkeypatch `make_gym_env` and run the parser path, or test the parser alone if the
  run path is too heavy; say which).
Mutations to show RED: flag ignored (always False); replace() dropped; TypeError guard removed.
Run in `optivibe-rl:rl4-b9f5d68f` (CPU, no --gpus) so the gym under test is the run-4 gym:
`docker run --rm -v /media/linuxmachine/SSDVolume1/optivibe-gym/trainer:/t -w /t -e PYTHONPATH=/t/src optivibe-rl:rl4-b9f5d68f python3 -m pytest tests/test_edge_limits_flag.py tests/test_pool_deadline.py -q -p no:cacheprovider`
(PYTHONPATH=/t/src puts the edited trainer ahead of the installed one; the gym comes from the image = b9f5d68f).

Consult the advisor before the approach and before done. Report diff summary, exact pytest output, mutation table.
