# Task starts (run 6)

Canonical definition. Last updated 2026-12-15.

**Status:** built from `briefs/2026-12-15-run6-task-starts-brief.md`, with its amendments 1, 2 and 3. Code: `gym/src/optivibe_gym/task_start.py`, `perturb.py`, `env.py`. Tests: `gym/tests/test_run6_perturb.py`, `test_task_start.py`, `test_task_start_env.py`.

## What it is

A fix task's start is built offline, once, and cached by the trainer:

1. break the reference (the first breakage is a structural kind forced for the task);
2. polish the broken lens to its local minimum with the stop held;
3. redraw (up to 8 times) if the result does not trace;
4. store the polished lens, with the entry fields below.

The env then starts a fix episode from that entry instead of perturbing at reset.

## perturb.py

- `perturb(design, rng, n_changes=2, first_kind=None)`. With `first_kind=None` the output (design and log) is byte-identical to before for the same seed (pinned by `tests/data/perturb_pin.json`, captured from HEAD before the change). With `first_kind` set (one of `STRUCTURAL`, exact strings) that kind is applied first and is the log's first record; the second change and every amount stay random from `rng`.
- `NotApplicable(kind)`, a `ValueError` subclass, is raised when the forced kind does not apply. A non-structural `first_kind` raises a plain `ValueError`.
- `applicable_structural_kinds(design) -> list[str]`, in `STRUCTURAL` order. Each kind is tried on a deep copy with a throwaway `random.Random(0)`; no caller design or rng is touched.

## task_start.py

```python
build_task_start(reference, task_id, seed, first_kind, *, max_redraws=8,
                 score_config=None, reference_measurement=None, reference_id=None,
                 n_changes=2, rings=6, vignetting=0.7, max_rounds=8,
                 converge_tol=1e-4, polish_iters=None) -> TaskStart
```

- **Attempts** `a = 0..max_redraws`. Attempt 0 draws from `rng_for(task_id, seed)` (the env's own generator); attempt `a >= 1` from `rng_for(f"{task_id}#redraw{a}", seed)`. Deterministic in `(task_id, seed, a)`.
- **`NotApplicable` propagates at once**: no redraw can make a kind apply.
- **Polish with the stop held** (`polish_held_stop`). Same optimizer and buildable test as the reference's stabilise (`scoring.optimize` with the stabilise `PolishConfig`, `_candidate`, `_pick_buildable`; EFL target of the reference, `rings`, `vignetting` 0.7, round cap 8). The stop is never re-chosen, rescaled or re-read: it stays on the surface the breakage left it on (a moved stop stays moved; a stop plane may float in its own gap as for the reference). The track and glass limits are taken once from the reference; the conic set once from the broken lens (surface indices shift after a structural breakage).
- **Convergence.** Rounds continue until a round changes the score total by less than `converge_tol` (default `1e-4`), relative: `(new - prev) / max(|prev|, 1e-6)` (signed, so a worsening round also stops it), and only once a buildable round exists; or until the round cap. The total is on the env's scale (`score(measure(design))` under `score_config`). A start that hits the cap is still returned, `converged: False`. The kept round is the buildable round with the lowest wavefront error (`_pick_buildable`); when no round is buildable the last round is kept and `buildable` is False.
- **Accepted** when the polished lens, rebuilt from its own table, has every chief ray aimable and a finite measured total. Otherwise the attempt is redrawn.
- **`TaskStartFailed(attempts)`** when no attempt traces; each attempt has `attempt`, `reason` and `perturbation` (its log). A lens that does not trace is never returned.
- **`TaskStart`** holds `design` (the model's start, rebuilt from its table), `perturbation`, `redraws`, `start_total`, `measurement`, `buildable`, `by_round` (each round's `_round_detail` plus `total`; index 0 is the unpolished breakage), `broken_unpolished` and `broken_unpolished_total` (the middle panel of the seed sheets; measured the way the env measures any start), `converged`, `last_rel_change`, `chosen_round`, `first_kind`, `task_id`, `seed`, `reference_id`, `reference_sha256`.
- `TaskStart.to_entry(gym_git_sha=None)` gives the JSON entry.

### The entry

Strict JSON (`json.dumps(entry, allow_nan=False)` works). Fields: `schema_version` (1), `task_id`, `seed`, `first_kind`, `redraws`, `perturbation`, `reference_id`, `reference_sha256`, `gym_git_sha`, `broken_unpolished` (a table) and `broken_unpolished_total`, `design` (a table), `design_sha256`, `start_total`, `measurement` (a summary), `buildable`, `by_round`, `converged`, `last_rel_change`, `chosen_round`.

- `design_sha256(design)`: sha256 of the design's table as sorted-key JSON. The table rounds radii and thicknesses to 6 decimals, so the start is the polished lens rebuilt from its own table; the sha and the env's rebuild then agree exactly.
- `reference_sha256(reference)`: sha256 of `repr(reference)` at full precision, spec and media included (the table would miss both). A re-stabilised reference changes it.
- `design_from_table(table, reference)`: the rebuild the env uses.

## Env (env.py)

- `Env(..., task_starts=None)`: `{"{task_id}:{seed}": entry}`. The key is `"task_id:seed"`; the trainer splits its own `"id|fix|seed"` key.
- A fix `reset()` whose key is in the mapping starts from the entry's design, calls no perturbation, and takes `perturbation` and `start_total` from the entry. `info["task_start"]` adds `first_kind`, `redraws`, `converged`, `buildable`. `reset()` raises `ValueError` when `schema_version` is unknown, when `reference_sha256` is not the env's own reference's, or when the rebuilt design does not match `design_sha256`.
- The start is measured at reset like any start, so the no-edit baseline chain begins at it (`_fix_baseline` at one optimization equals `start_total`).
- **Baseline, rule B** (owner, 2026-12-15): for a precomputed start, `baseline = max(start_total, _fix_baseline)`. The step breakdown logs `baseline_total` (the floored value), `start_total` and `fix_baseline_total`. The floor and the cement bonus use the same floored baseline.
- **Gain threshold** (owner, 2026-12-15): `EnvConfig.reward_min_gain = 0.01`, on the fraction of the gap closed (`_closed`), not divided by the baseline total. A gain counts only when `closed > reward_min_gain`; a smaller gain gives an improvement term of 0. Losses are not thresholded. Per try the breakdown logs `closed_raw`, `reward_min_gain` and `gain_counted` (1.0 or 0.0). The trainer's only further step is its clip to [-1.0, 1.2].
- **Scope of the floor and threshold.** They apply only to an episode that starts from a `task_starts` entry. With the mapping unset (or the key absent) the env is byte-identical to before (pinned by `tests/data/env_pin.json`, captured from HEAD before the change, including a fix episode whose gain is 0 < closed <= 0.01 and is still paid).

## Known gap

`Env.converged_score_for(task_id, seed, ...)` rebuilds the start through `_fix_start`, the seed's own breakage. With a mapping it grades against a different start than the episode used. Not changed here.

## Example

```python
from optivibe_gym.task_start import build_task_start

cfg = ...  # the ScoreConfig the trainer gives Env (its gym_factory); pass the SAME object to both
start = build_task_start(row.design, row.id, seed=3, first_kind="move_stop", score_config=cfg)
entry = start.to_entry()            # strict JSON; the trainer caches it
env = Env(tasks=[row], score_config=cfg, task_starts={f"{row.id}:3": entry})
env.reset(row.id, mode="fix", seed=3)
```

`start_total` is on the scale of `score_config` (its weights and polish settings). Building with another config than the Env's puts the floor on a different scale: the entry carries no check for it.
