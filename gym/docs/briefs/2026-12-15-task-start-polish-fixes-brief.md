# Brief: task-start polish fixes, 50-cycle cap, hang guard (2026-12-15)

Owner rulings 12-15 (first-hand to the gym session, plus llmtrainer relays the owner confirmed):
one breakage per lens for run 6 (trainer passes `n_changes=1`); the items below.

## Why (measured, demo on 7e3b0093, 3 rl45 lenses, seed 1, n_changes=2)

| lens | start | cause |
|---|---|---|
| US3994576-ex1 triplet, move_stop | total 0.51 (unpolished 0.77), buildable False, 8/8 rounds, not converged | polish picks by WFE; score fell every round; rims went negative |
| US4062630-ex1 telephoto, remove_element | total -1.0, buildable True | the REFERENCE `measure` timed out (`issue="timeout"`, 120 s, load ~10), so `score` gave every candidate -1 (`ref_failed`) |
| US8305692-ex1 macro, insert_element | total -1.0, buildable False, 2.5 h | same reference timeout; the -1 start was still accepted |

Run 5 had the same reference failure: `ref_failed=1` in 41 round breakdowns, on US11703666-ex1 (29) and
US3728011-ex1 (12), the groups where all 6 tries tied (llmtrainer, from episodes.jsonl). 1e-4 vs 1e-3 made
no difference on any of the three.

## Changes

Files: `gym/src/optivibe_gym/task_start.py`, `scoring.py`, `env.py`, their docs (`gym/docs/task-starts.md`),
tests. Nothing else. The public optiland API is not touched.

**A. Redraw on any bad start, same kind (owner: "we pick a breakage type then try different values or
places until it settles").** In `build_task_start`, an attempt is rejected, and the next redraw
(`rng_for(f"{task_id}#redraw{a}", seed)`, same `first_kind`) tried, when any holds:
- it does not trace (as now);
- no buildable round (`picked is None`). Today it is accepted with `buildable=False`: stop that;
- the polish did not converge within the cycle cap (C);
- the kept round's total is `<= -1` (the floor) or not finite;
- a measurement hung (F);
- the polish lowered the total (B).
Each rejection records its reason in `attempts`. After `max_redraws` (8): `TaskStartFailed(attempts)`.
The kind never changes in the gym (the trainer tries other seeds, same kind).
`TaskStart.buildable` and `converged` stay in the entry and are always True on a returned start.

**B. Never keep a round worse than the unpolished input.** Pick the kept round as the buildable POLISHED
round (index >= 1) with the HIGHEST score total (not lowest WFE); ties: lower round index. If the unpolished
breakage (round 0) traces with a finite total and every buildable polished round scores below it, the attempt
is REJECTED and redrawn (reason `"polish lowered the total"`), so a returned start is always a polished,
converged local minimum. Tests: a fixture whose polish lowers the total is redrawn; one whose polish raises
it keeps the best polished round.

**C. Convergence by a cycle cap, not time (owner: "50 cycles is a better call to say if local minimum is
reached").** A cycle = one optimizer iteration (one `LeastSquares` callback in `scoring.optimize`, as
`opt_iters` already counts). `polish_held_stop` runs rounds of `POLISH_ROUND_CYCLES = 10` cycles, at most
`POLISH_MAX_CYCLES = 50` cycles in total (5 rounds), the total checked after every round. Converged = a
buildable round exists and `abs(rel change of the total between consecutive checkpoints) < converge_tol`.
(`scoring.optimize` runs with `tol=1e-12`, so the optimizer almost never stops on its own before its budget:
"stopped early" cannot be the test; the checkpoint rule is. Exact rule pending the owner's confirmation:
"50 cycles total, checked every 10; settled when two checkpoints in a row differ by under 0.1%".) Note the `abs`: today a round that
lowers the total counts as converged. Not converged at the cap -> attempt rejected (A). Constants exported,
each a keyword argument of `build_task_start` and `polish_held_stop` (`max_cycles`, `round_cycles`), replacing
`max_rounds`/`polish_iters` there (keep those two as deprecated aliases only if a caller outside the gym
uses them; grep `trainer/` and report).

**D. `converge_tol` default 1e-3** (`CONVERGE_TOL`). Docs and the task-start brief amendment updated.

**E. A reference that does not measure raises at once.** `build_task_start`: if `ref_m.ok` is False,
raise `ReferenceMeasureFailed(task_id, ref_m.issue)` (new, exported) before any draw; no redraws.
`Env.reset`: if the reference measurement is not ok, raise the same exception instead of running an
episode that scores -1 (both modes). Today `_measure` returns a timeout uncached and the episode scores -1.

**F. The 120 s limit stays only as a hang guard (owner: "keep it 2mins"), never a score.** `scoring.measure`
raises `MeasureHang` (new, exported, subclass of RuntimeError) when `time_limit(cfg.opt_timeout_s)` fires,
instead of returning `ok=False, issue="timeout"`. The time limit value is unchanged (120 s).
(Pending: a CPU-time measurement of the four references that timed out. If they need over 120 s of CPU
on their own, this guard drops them; the owner re-decides with that number before the coder starts.)
- `build_task_start`: a hang on the reference -> `ReferenceMeasureFailed(..., "hang")`; on a candidate ->
  that attempt is rejected with reason `"hang"` (A). It never becomes a -1 total.
- `Env`: `MeasureHang` propagates out of `reset`/`step` unchanged; the trainer drops that rollout (llmtrainer
  owns the catch). Remove `_measure`'s timeout branches (a hang is never cached since it never returns).
- ENUMERATE every caller of `measure` / `Env._measure` (gym/src, trainer/, scripts) by grep and list each in
  the report with what a raise now does there. Do not edit trainer/; list its callers for llmtrainer.

**G. Reference measured once, offline.** No new mechanism: `Env._measure` already caches to `cache_dir` by
design hash (`m-<key>.pkl`). Add `Env.warm_reference(task_id) -> Measurement` (public, documented): measures
the task's reference through `_measure` (so the disk cache is filled) and raises `ReferenceMeasureFailed` if
not ok. `build_task_start` keeps taking `reference_measurement`; document that the cache builder passes the
warmed one. Test: after `warm_reference`, a second Env on the same `cache_dir` resets without calling
`measure` for the reference (monkeypatch `measure` to raise).

## Tests (every new guard mutation-proven by the orchestrator)

- A: one test per rejection reason (no buildable round; not converged; total at -1; hang), each with a
  monkeypatched perturb/polish, asserting `redraws >= 1` and the reason in `TaskStartFailed.attempts` when all
  fail.
- B: as above.
- C: cycle count is enforced (a counting fake optimizer sees <= 50 iterations total); a decreasing total is
  not "converged"; `abs` is load-bearing.
- E: reference not ok -> `ReferenceMeasureFailed` from `build_task_start` with zero perturb calls; and from
  `Env.reset`.
- F: `measure` raises `MeasureHang` on the alarm (use a tiny `opt_timeout_s` and a slow fake); env reset with
  a hanging measurement raises it; no -1 total anywhere.
- G: as above.
- Update `tests/data/env_pin.json` / `perturb_pin.json` only if a pinned value changes, and say which and why.
  Byte-identical behaviour for env episodes WITHOUT task starts is required except E and F (state it).

## Report

Diff summary, test output (`-n 6`, nice 19, `CUDA_VISIBLE_DEVICES=`), the caller enumeration (F), the
trainer callers (`max_rounds`/`polish_iters`/`measure`), anything in this brief that turned out wrong.

## Amendment 1 (llmtrainer review, 12-15)

- C: the relative change uses a floored denominator: `abs(t_k - t_{k-1}) / max(abs(t_{k-1}), REL_FLOOR)`,
  `REL_FLOOR = 0.05` (replaces `_rel_change`'s 1e-6 floor for the convergence test). Test matrix: a total
  sitting near 0 (e.g. 0.001 -> 0.002) is converged under the floor and would not be without it; mutate the
  floor back to 1e-6 and watch that test go red.
- Exact import paths (the trainer catches these): `optivibe_gym.scoring.MeasureHang` and
  `optivibe_gym.task_start.ReferenceMeasureFailed`; both also re-exported from `optivibe_gym.env`.
  `ReferenceMeasureFailed` carries `.task_id` and `.issue`.
- G: `Env._measure`'s disk key already includes `scoring.measure_key(cfg)` (every non-score `ScoreConfig`
  field), the EFL and the limits. It does not include the gym code version; the trainer ties the warmed cache
  to the gym git sha (cache builder side). The cycle constants are task-start polish settings, not `measure`
  settings, so they are rightly outside the key. Add a test: a warmed measurement is not reused under a
  `ScoreConfig` with a different `opt_iters`.
- Trainer callers (llmtrainer): `task_cache._build_one` passes `converge_tol`, `score_config`,
  `reference_id`, `n_changes=1`; no `max_rounds`/`polish_iters`, so no deprecated aliases are needed.

## Amendment 2 (owner, 12-15, first-hand)

- C confirmed as written (blocks of 10 cycles, at most 50, settled when two consecutive checkpoints differ by
  under 0.1% with the `max(|t|, 0.05)` floor).
- F: the hang guard is 15 minutes: `ScoreConfig.opt_timeout_s` default 120.0 -> 900.0. Measured (no limit,
  nice 19, one thread; CPU time = wall time, so not load): US11703666-ex1 41 s, US4062630-ex1 124 s,
  US8305692-ex1 471 s, US3728011-ex1 722 s. A 2-minute guard would have dropped three of them.
- `opt_timeout_s` must NOT be part of `measure_key` (a time limit does not change what a finished
  measurement returns): add it to `SCORE_ONLY_FIELDS` or exclude it explicitly, so existing cached
  measurements stay valid; test that changing only `opt_timeout_s` keeps the key.

## Amendment 3 (Codex audit of 08dd35b3; owner approved fixes 1-4, 12-15)

1. Floor on the kept round too: reject (`total at the floor`) when `totals[chosen] <= FLOOR_TOTAL` as well as
   when the rebuilt total is. Test: totals `[-1.0, -1.0]`, rebuilt -0.9999 -> redrawn.
2. Rule B on the delivered lens: after the table rebuild and its measurement, reject (`polish lowered the
   total`) when the rebuilt `total < totals[0]` (finite round 0), in addition to the raw-round check. Test:
   round 0 0.5, kept round 0.5001, rebuilt 0.4999 -> redrawn.
3. A `TableError` (or any exception) from either table rebuild (`design_from_table(design_to_table(...))` for
   the kept design and for `broken_unpolished`) rejects the attempt with reason `table rebuild failed: <type>`
   and redraws; it never escapes. Test with a monkeypatched rebuild that raises.
4. `first_kind=None`: draw the kind once (from attempt 0's rng, the same choice `perturb` makes today) and pass
   it as `first_kind` to every redraw, so the kind never changes; record it in `TaskStart.first_kind`? No: keep
   `first_kind` = the caller's value (None) in the entry, and add nothing. Test: seed/task where attempt 0 and
   redraw 1 used different kinds before; now both use attempt 0's kind.
Not changed (accepted residual): cycles count requested iterations, not completed ones; this can only stop
the polish early, never exceed 50.
