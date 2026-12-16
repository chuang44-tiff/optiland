# Build brief: trainer side of the gym polish fixes (hang drop, reference failures, warmed references)

Date: 2026-12-15. This brief WAITS for the gym commit that implements
`gym/docs/briefs/2026-12-15-task-start-polish-fixes-brief.md` and its amendment 1 (b1f67703). Read that brief and
the landed gym code first. Owner decisions: one breakage per lens; a 50-cycle convergence rule; 120 s kept only as a
hang guard, never a score. The trainer's job is to keep a hang from ever becoming a reward.

Imports: `optivibe_gym.scoring.MeasureHang` and `optivibe_gym.task_start.ReferenceMeasureFailed`
(`.task_id`, `.issue`). Both are re-exported from `optivibe_gym.env`.

## Scope

Touch only `trainer/src/optivibe_trainer/` (`env_pool.py`, `episode.py`, `rollout.py`, `task_cache.py`,
`gym_factory.py`), `trainer/scripts/smoke_grpo.py`, `trainer/scripts/build_task_cache.py` and `trainer/tests/`.
Never touch `gym/`. Stage files by name. No GPU. Commit, but do not push.

## 1. A hang carries no gradient (`env_pool.py`, `episode.py`, `rollout.py`)

- **In the pool workers:** catch `MeasureHang` BEFORE the generic `except Exception`, in reset, step and final.
  Return a marker (e.g. `{"dropped": "hang"}`) and do not score it as a failed round.
- **An episode that saw a hang is `dropped`:** it stops (no more rounds) and its log line records
  `dropped: "hang"` and where it happened.
- **Rewards:**
  - a dropped try's reward = the mean reward of the non-dropped tries in its group, so its advantage is 0;
  - if every try in a group is dropped, all of them get the same value (0), so the whole group has zero advantage;
  - a hang in `reset` drops every try of that task.
- **Logging:** log per step the count of dropped tries and groups. TRL must still receive exactly
  `num_generations` items per group: never remove items.
- **`ReferenceMeasureFailed` in `reset` at training time:** with a precomputed, warmed cache this should never
  happen. Treat it as a hard error that stops the run with a clear message naming the task. Do not drop it
  silently: it means the cache is wrong.

## 2. The cache builder (`task_cache.py`, `build_task_cache.py`)

- **(a)** `ReferenceMeasureFailed` from `build_task_start` is FINAL for its slot: no replacement seeds. Record it in
  `failures.json` with the issue, and mark the slot failed. A `MeasureHang` escaping `build_task_start` (it
  should not) counts as a failed try: move on to a replacement seed.
- **(b)** Resume refuses when the stored `gym_git_sha` differs from the current one, or when either is None.
- **(c)** Before any start is built, warm every plan reference with `Env.warm_reference(task_id)`. Use an Env built
  by `gym_factory` with the SAME score config, and `cache_dir = <out>/gym-cache`. Pass the warmed measurement to
  `build_task_start(reference_measurement=...)`. A reference that fails to warm marks all of its slots failed (a).
  Every file under `<out>/gym-cache` goes into SHA256SUMS.
- Default `converge_tol` stays 1e-3. Drop the old `max_rounds`/`polish_iters` if the builder passes them anywhere
  (it does not today).

## 3. Training reads the warmed references (`smoke_grpo.py`)

- With `--task-cache DIR`: verify the sums (they now include `gym-cache/`), then copy `DIR/gym-cache` into
  `<out>/gym-cache` before the pool starts, so the env never re-measures a reference.
- Refuse when the cache's `gym_git_sha` differs from the training code's gym sha. In docker, the sha may be
  unavailable: then require an explicit `--allow-gym-sha <sha>` that must equal the cache's. Never skip the check
  silently.

## Tests

- **Hang in step:** the try is dropped, its reward equals the group mean of the others, and the advantage is 0.
- **All-dropped group:** every try gets an equal reward. **Hang in reset:** the whole group is dropped.
- A normal exception is still scored as a failed round, as today (pin it).
- `ReferenceMeasureFailed` in `reset` stops the run.
- **Builder:** a reference failure is final for its slots (no replacement calls); a gym sha mismatch on resume
  refuses; warming happens before any build, with a spy; `gym-cache` files are in SHA256SUMS; a tampered gym-cache
  file fails verification.
- **smoke_grpo:** the cache's gym-cache is copied; a sha mismatch refuses.
- Mutation-prove each new guard and list the mutations.
- Run `trainer/tests` as in the last report (same PYTHONPATH and `.venv`) and report the exact output.

## Amendment 1 (2026-12-15, from the gym coder's caller sweep)

1. **`env_pool` reset.** Today the worker's outer `except Exception` sends `("err", traceback)`, and the parent raises
   `RuntimeError` for the whole batch, so the exception's type is lost. Catch per item inside reset:
   - `MeasureHang` drops that item's task (section 1);
   - `ReferenceMeasureFailed` must reach the parent as itself. The gym is making it picklable, so send the exception
     object, not a traceback string.
2. **`env_pool` step.** The per-item `except` must catch `MeasureHang` first and return the drop marker (as above).
3. **`env_pool` final.** `final_reward` can call `_measure` through `_fix_baseline` and `_baseline_total`. Today the
   worker's `except` returns -1.0 on any error, which is exactly the -1 we are removing.
   - Catch `MeasureHang` there and mark the try dropped.
   - Any other exception in `final` must be logged, with its type, in the episode line, and counted per step.
   - `episode_lenses` returning None stays as it is: it is used only for renders.
4. **Pickling.** `ReferenceMeasureFailed` now pickles (gym fix). Add a trainer test that sends it across a real
   spawned pool worker and receives it typed.
5. **`trainer/tests/test_task_cache.py` (the slow real build, around line 383).** It passes
   `builder_kw={"rings": 3, "max_rounds": 1, "polish_iters": 2}`. Those names are now deprecated aliases, and that
   tiny budget gives "no buildable round" under the new accept rules. Switch to the gym fixtures' fast values:
   `max_cycles=6, round_cycles=3, converge_tol=0.05` (check the names against the landed `build_task_start` signature).
6. **`opt_timeout_s`** defaults to 900 through `ScoreConfig()`. `measure_key` still writes the legacy 120, so old keys
   stay valid. Nothing to do; do not "fix" it in the trainer.
