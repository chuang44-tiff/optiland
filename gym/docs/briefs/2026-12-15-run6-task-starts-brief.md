# Brief: run-6 task starts -- a forced first breakage, a polished broken lens, redraws, precomputed starts (2026-12-15)

Owner decisions, 2026-12-15. Each was made first-hand with llmtrainer, and the owner confirmed them to this session ("yes"):
- a balanced breakage schedule: the structural kind is forced per task;
- untraceable breakages are redrawn;
- every broken lens is optimized before the model sees it ("run the optimizer before hand off");
- that polished broken lens is the model's start.

Lane: small fix (brief -> td-coder -> orchestrator reruns tests + one mutation per new guard). Scope:
- `gym/src/optivibe_gym/perturb.py`;
- `gym/src/optivibe_gym/env.py`;
- a new `gym/src/optivibe_gym/task_start.py`;
- `gym/docs/`;
- `gym/tests/`.

Call stabilise helpers; do not change `stabilise.py`.

## 1. Forced first breakage (perturb.py)

- `perturb(design, rng, n_changes=2, first_kind=None)`.
  - When `first_kind` is set it must be in `STRUCTURAL`. That kind is tried first as the structural change.
  - If it does not apply, raise `NotApplicable(first_kind)`, a new `ValueError` subclass.
  - The second change and every amount stay random from `rng`.
- `first_kind=None` must give byte-identical output to today: the same design and the same log for the same seed.
  - Test: pin today's output for 3 fixture rows x 5 seeds (captured from HEAD before editing, stored as test data).
- `applicable_structural_kinds(design) -> list[str]`, in `STRUCTURAL` order.
  - It tries each kind on a deep copy with a throwaway `random.Random(0)`.
  - It never touches a caller's rng or design.

## 2. One task's start, offline (task_start.py)

`build_task_start(reference: Design, task_id: str, seed: int, first_kind: str | None, *, max_redraws: int = 8, ...) -> TaskStart`

1. For attempt `a = 0..max_redraws`:
   1. `rng = rng_for(task_id, seed)` for `a = 0`. Redraws use a deterministic rng over `(task_id, seed, a)`, documented as such.
   2. Run `perturb(reference, rng, first_kind=first_kind)`. A `NotApplicable` propagates at once; there are no redraws for it.
   3. **Polish the broken lens with the stop held.** Use the same optimizer and buildable limits as the reference's stabilise (`_optimize_to_buildable` / `_pick_buildable`, with the reference's EFL target, rings, vignetting and round cap).
      - Do not re-choose the stop, rescale or re-read the patent: the breakage (moved stop, removed element) must survive.
      - The stop stays on the surface the breakage left it on. A stop plane may float inside its own gap, as for the reference.
      - Prove it with a test: a `move_stop` breakage's stop surface index is unchanged after the polish.
   4. If the polished lens traces (finite score; the chief ray can be aimed at every field), accept it.
2. Return a `TaskStart` dataclass with:
   - the polished broken design;
   - the perturbation log;
   - `redraws` (the attempt index);
   - the start score total and its measurement;
   - `buildable` (bool);
   - the polish's `by_round`.
3. When every attempt fails to trace, raise `TaskStartFailed` with the per-attempt reasons. Never return a lens that does not trace.

## 3. Precomputed starts in the env (env.py)

- The env gets an optional mapping `{task_key: TaskStart-like dict}` (config or constructor; keep the public API compatible, defaulting to None). The key is `"{task_id}:{seed}"`, documented.
- When `reset()` finds the key:
  - it uses that design as the broken start and does no perturbation at reset;
  - the episode's `perturbation` and `start_total` come from the entry.
- The no-edit baseline stays the existing `_fix_baseline`: the start polished as many times as the model's design was. Because the start is already polished, that is close to the start itself. Do not special-case it.
- Without the mapping, behaviour is byte-identical to today (test).
- The entry carries a schema version and a sha256 of the design table. `reset()` raises when the entry's sha does not match its design. The trainer's cache must not drift silently.

## Tests and proof

- **perturb:**
  - byte-identical with `None`;
  - a forced kind is the log's first record;
  - `NotApplicable` is raised;
  - the applicable list matches hand-checked fixtures, e.g. no `split_cemented` on a lens without cemented pairs.
- **build_task_start:**
  - deterministic: the same input gives the same output twice;
  - the stop is held;
  - a fixture whose first draw cannot trace gets `redraws >= 1` (build it from a monkeypatched perturb that returns an untraceable lens first);
  - `TaskStartFailed` when nothing traces.
- **env:** a precomputed start is used, with no perturb call (spy); a sha mismatch raises; behaviour without the mapping is unchanged.
- **Mutations** (orchestrator):
  - ignore `first_kind`;
  - let the polish re-choose the stop;
  - drop the redraw loop;
  - skip the sha check.
- Full gym suite green; the baseline is the count after the stop-fix commit. No tolerance is loosened.

## Deliverable to llmtrainer

The API (signatures above), the commit sha, and one example call. llmtrainer builds the frozen task cache. The owner's seed PNG sheets (GT | broken | polished broken) are drawn from that cache.

## Amendment 1: llmtrainer's alignment review (2026-12-15; the owner asked for the review)

llmtrainer agreed, with these changes. They override the sections above where the two differ.
- **Kinds.** Forced kinds use the exact `perturb.STRUCTURAL` strings. Store `first_kind` in the entry, for the record. The env key stays `"task_id:seed"` (the trainer splits its own `"id|fix|seed"` key).
- **`TaskStartFailed`** carries, for each attempt, the reason and the perturbation log.
- **`TaskStart`** also returns the unpolished broken design and its score total. They are for the middle panel of the seed sheets.
- **The env entry** has these fields: `schema_version`, `task_id`, `seed`, `first_kind`, `redraws`, `perturbation`, `reference_id`, `reference_sha256`, `gym_git_sha`, `broken_unpolished` + `broken_unpolished_total`, `design` + `design_sha256` + `start_total`, a measurement summary, `buildable` and `by_round`. `reset()` checks both `design_sha256` and `reference_sha256` against the env's own reference, and raises on a mismatch. A re-stabilised reference therefore invalidates old entries.
- **Baseline floor (PENDING THE OWNER: a reward-rule change; do not build until the owner says yes).** For a precomputed start, the baseline becomes `max(start_total, _fix_baseline(ep))`, and both values are logged. This stops optimizer drift from paying a no-edit try. The report must state whether the polish is monotonic, meaning never worse than its input, in which case the floor never changes anything.

## Amendment 2: owner rulings on the baseline (2026-12-15)

- **Rule B adopted.** For a precomputed start, baseline = `max(start_total, _fix_baseline(ep))`, and both values are logged. This replaces "PENDING THE OWNER" in amendment 1.
- **The seed sits at its local minimum** (owner: "this will base on the fact we hit the local minimum for the seed").
  - `build_task_start` polishes the broken lens to convergence: rounds continue until a round improves the total by less than `converge_tol` (relative), or the round cap is hit.
  - The entry records `converged` (bool) and the last round's relative change.
  - A start that hits the cap without converging is still returned, flagged `converged: false`, so the trainer can decide what to do with it.
- **Reward threshold** (owner: "a threshold for reward to reduce chances of accidentally get better like 0.0001%").
  - An improvement over the baseline counts only when it exceeds `reward_min_gain`, relative to the baseline total. Below that, the improvement term is 0. A loss below the threshold is not forgiven; only gains are thresholded.
  - The setting is an env config field, default to be set by the owner. Until then the code default is the value the owner names. All three are logged per try: the raw gain, the threshold, and whether the gain counted.

## Amendment 3: threshold values (owner, 2026-12-15; this replaces the "relative to the baseline total" wording of amendment 2)

- **`reward_min_gain = 0.01`, applied to the fraction of the gap closed** (`_closed`: from the baseline toward the reference). It is not divided by the baseline total, which can be 0 or negative. A gain counts only when `closed > 0.01`; below that, the improvement term is 0. Losses are not thresholded. Owner: "if llm does it right the gain should be very obvious". The scale is the same for every lens. Per try, log `closed` (raw), the threshold, and whether the gain counted.
- **`converge_tol = 1e-4`**, the relative per-round gain below which the seed's polish stops.
- **The trainer is unchanged.** Its only reward step is the clip to [-1.0, 1.2].
