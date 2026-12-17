# Task starts (run 6)

Canonical definition. Last updated 2026-12-16 (settle/scale/de-dup: `briefs/2026-12-16-stabilise-settle-scale-dedup-brief.md`; polish fixes: `briefs/2026-12-15-task-start-polish-fixes-brief.md`, with its amendments 1 and 2).

**Status:** built from `briefs/2026-12-15-run6-task-starts-brief.md`, with its amendments 1, 2 and 3. Code: `gym/src/optivibe_gym/task_start.py`, `perturb.py`, `env.py`. Tests: `gym/tests/test_run6_perturb.py`, `test_task_start.py`, `test_task_start_env.py`, `test_task_start_polish_fixes.py`.

## What it is

A fix task's start is built offline, once, and cached by the trainer:

1. break the reference (the first breakage is a structural kind forced for the task);
2. polish the broken lens to its local minimum with the stop held;
3. redraw (up to 8 times, the same kind) while the result is not an acceptable start (see Attempts);
4. store the polished lens, with the entry fields below.

The env then starts a fix episode from that entry instead of perturbing at reset.

## perturb.py

- `perturb(design, rng, n_changes=2, first_kind=None)`. With `first_kind=None` the output (design and log) was byte-identical to the pre-run-6 code for the same seed; since 2026-12-16 the unforced structural draw shuffles 4 kinds (`insert_element` left `STRUCTURAL`), so 10 of the 15 pins in `tests/data/perturb_pin.json` were regenerated (replaying them with the old 5-kind tuple still matches the old pins byte for byte). With `first_kind` set (one of `STRUCTURAL`, exact strings) that kind is applied first and is the log's first record; the second change and every amount stay random from `rng`.
- `NotApplicable(kind)`, a `ValueError` subclass, is raised when the forced kind does not apply. A non-structural `first_kind` raises a plain `ValueError`.
- `applicable_structural_kinds(design) -> list[str]`, in `STRUCTURAL` order. `insert_element` is no longer in `STRUCTURAL` (owner 2026-12-15; trainer commit 0160d728): the function and its registry entry stay, so it can still be a second breakage, but it is not a forced first kind (`first_kind="insert_element"` raises `ValueError`). Each kind is tried on a deep copy with a throwaway `random.Random(0)`; no caller design or rng is touched.

## task_start.py

```python
build_task_start(reference, task_id, seed, first_kind, *, max_redraws=8,
                 score_config=None, reference_measurement=None, reference_id=None,
                 n_changes=2, rings=6, vignetting=0.7, max_cycles=500,
                 round_cycles=10, converge_tol=1e-3, limit_scale=1.0) -> TaskStart
```

- **A reference that does not measure raises at once**: `ReferenceMeasureFailed(task_id, issue)` (`.task_id`, `.issue`; `issue="hang"` when `MeasureHang` fired) before any draw, no redraws. The reference is measured once: a cache builder passes the one `Env.warm_reference(task_id)` returned as `reference_measurement` (that call also fills the env's disk cache, so every later `Env.reset` on the same `cache_dir` reads it instead of measuring).
- **Attempts** `a = 0..max_redraws`. Attempt 0 draws from `rng_for(task_id, seed)` (the env's own generator); attempt `a >= 1` from `rng_for(f"{task_id}#redraw{a}", seed)`. Deterministic in `(task_id, seed, a)`. The kind never changes in the gym (the trainer tries other seeds, same kind). An attempt is REJECTED, its reason recorded in `attempts`, and the next redraw tried, when: it does not trace (`does not trace` / `chief ray cannot be aimed`); no polished round is buildable (`no buildable round`); the polish did not converge within the cycle cap (`not converged within N cycles`); the kept round's total is `<= -1` (the floor) or not finite (`... at the floor`, `measurement failed`, `total not finite`); a measurement hung (`hang`); or the polish lowered the total (`polish lowered the total`); or its broken lens equals that of an earlier rejected attempt whose reason was not `hang` (`same breakage as attempt k`, rejected before any polish or measurement; the key is the sha256 of the full-precision `repr` of the broken design, NOT the log: `split_cemented` logs only its surface and rounds the factors it keeps, so two different draws can share a log; a hang is exempt because it depends on the load). Redrawing the identical breakage cost the vibe-check macro US20080247058 (merge_doublet, one doublet) 9 attempts, 3.2 h.
- **`NotApplicable` propagates at once**: no redraw can make a kind apply.
- **Polish with the stop held** (`polish_held_stop`). Same optimizer and buildable test as the reference's stabilise (`scoring.optimize` with the stabilise `PolishConfig`, `_candidate`; EFL target of the reference, `rings`, `vignetting` 0.7). The stop is never re-chosen, rescaled or re-read: it stays on the surface the breakage left it on (a moved stop stays moved; a stop plane may float in its own gap as for the reference). The track and glass limits are taken once from the reference; the conic set once from the broken lens (surface indices shift after a structural breakage).
- **Limit scale (owner 2026-12-16, "only relax").** `polish_held_stop`, `_polish_cfg` and `build_task_start` take `limit_scale: float = 1.0` and divide the edge glass (0.5 mm), edge air and centre air (0.1 mm) minimums, and the 1e-3 mm tolerance, by it (`stabilise.table_limits`); below 1 raises `ValueError`. It is the reference's `stabilised.limit_scale` (1.0 when absent): camera tables printed at about focal length 1 could not meet 0.5 mm and failed every redraw (US3994576, JP3397447). `Env` reads it with `env.row_limit_scale(row)` and divides the `ScoreConfig` minimums by it in `_measure`; the measurement's cache key gets `|limit_scale=...` appended ONLY when it is not 1.0, so existing keys stay valid. The entry records `limit_scale`. `Env._precomputed_start` treats an entry whose `limit_scale` (1.0 when missing) differs from the row's as stale and raises `ValueError`, like a stale reference. `Env.converged_score_for` selects its start exactly as `reset` does (`Env._select_start`: the saved entry when valid, else `_fix_start`), and the live `converged_score` parses its final design through the same 6-decimal table round trip as the offline path (amendment 1, fixes 5, 6, 8).
- **Convergence by a cycle cap, not time.** A cycle is one optimizer iteration (one `LeastSquares` callback in `scoring.optimize`, as `opt_iters` counts). `polish_held_stop` runs rounds of `POLISH_ROUND_CYCLES = 10` cycles, at most `POLISH_MAX_CYCLES = 500` in total (50 rounds; keywords `round_cycles`, `max_cycles`), and reads the score total after every round. Converged = a buildable polished round exists and two consecutive checkpoints differ by less than `converge_tol` (default `CONVERGE_TOL = 1e-3`, 0.1 percent): `abs(t_k - t_{k-1}) / max(abs(t_{k-1}), REL_FLOOR)`, `REL_FLOOR = 0.05` (a total near 0 would otherwise make any step look large). The `abs` matters: a round that lowers the total is not converged. `scoring.optimize` runs with `tol=1e-12`, so the optimizer almost never stops on its own before its budget; the checkpoint rule decides. Not converged at the cap: the attempt is rejected. (`max_rounds` and `polish_iters` remain as deprecated aliases: `round_cycles = polish_iters`, `max_cycles = max_rounds * round_cycles`.)
- **The kept round** is the buildable POLISHED round (index >= 1) with the HIGHEST score total (ties: lower index), not the lowest wavefront error. If the unpolished breakage traces with a finite total and the kept round scores below it, the attempt is rejected (`polish lowered the total`): a returned start is always a polished, converged local minimum, so `buildable` and `converged` in the entry are always True.
- **Accepted** when, besides the checks above, the polished lens rebuilt from its own table has every chief ray aimable and a finite measured total above the floor.
- **`TaskStartFailed(attempts)`** when no attempt is accepted; each attempt has `attempt`, `reason` and `perturbation` (its log). A lens that does not trace, or scores at the floor, is never returned.
- **`TaskStart`** holds `design` (the model's start, rebuilt from its table), `perturbation`, `redraws`, `start_total`, `measurement`, `buildable`, `by_round` (each round's `_round_detail` plus `total`; index 0 is the unpolished breakage), `broken_unpolished` and `broken_unpolished_total` (the middle panel of the seed sheets; measured the way the env measures any start), `converged`, `last_rel_change`, `chosen_round`, `first_kind`, `task_id`, `seed`, `reference_id`, `reference_sha256`, `limit_scale`.
- `TaskStart.to_entry(gym_git_sha=None)` gives the JSON entry.

### The entry

Strict JSON (`json.dumps(entry, allow_nan=False)` works). Fields: `schema_version` (1), `task_id`, `seed`, `first_kind`, `redraws`, `perturbation`, `reference_id`, `reference_sha256`, `gym_git_sha`, `broken_unpolished` (a table) and `broken_unpolished_total`, `design` (a table), `design_sha256`, `start_total`, `measurement` (a summary), `buildable`, `by_round`, `converged`, `last_rel_change`, `chosen_round`, `limit_scale`.

- `design_sha256(design)`: sha256 of the design's table as sorted-key JSON. The table rounds radii and thicknesses to 6 decimals, so the start is the polished lens rebuilt from its own table; the sha and the env's rebuild then agree exactly.
- `reference_sha256(reference)`: sha256 of `repr(reference)` at full precision, spec and media included (the table would miss both). A re-stabilised reference changes it.
- `design_from_table(table, reference)`: the rebuild the env uses.

## The hang guard (scoring.py)

`scoring.measure` raises `scoring.MeasureHang` (a `RuntimeError`; also importable from `optivibe_gym.env`) when `time_limit(cfg.opt_timeout_s)` fires, instead of returning `ok=False, issue="timeout"`. `ScoreConfig.opt_timeout_s` is 900 s (15 minutes), a hang guard only: measured with no limit, one thread, nice 19 (CPU time = wall time), the four slow references took 41 s, 124 s, 471 s and 722 s. A hang is never a score and never cached. `opt_timeout_s` is not part of the measurement's cache key (`measure_key` writes the old default 120.0 for it whatever the value, so keys built before the change stay valid and a time limit never invalidates a finished measurement). `build_task_start`: a hang on the reference is `ReferenceMeasureFailed(..., "hang")`, on a candidate the attempt is rejected with reason `hang`. `Env.reset` / `Env.step` let `MeasureHang` propagate unchanged (the trainer drops that rollout).

## Env (env.py)

- `Env.reset` raises `ReferenceMeasureFailed` (importable from `optivibe_gym.env`) when the reference measurement is not ok, in both modes, instead of running an episode that scores -1.
- `Env.warm_reference(task_id) -> Measurement`: measures the task's reference through `_measure` (filling `cache_dir`), raises `ReferenceMeasureFailed` if it is not ok. The disk key holds the design, the EFL, the limits and `measure_key` (every non-score `ScoreConfig` field except `opt_timeout_s`); it does not hold the gym code version (the trainer ties a warmed cache to the gym git sha). The cycle constants are task-start polish settings, not `measure` settings, so they are outside the key.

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
