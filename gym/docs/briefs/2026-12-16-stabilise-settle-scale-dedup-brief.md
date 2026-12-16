# Brief: stabilise settle rule, camera-scale edge limits, in-gap stop scan, redraw de-dup (2026-12-16)

Lean lane: td-coder implements this brief; the orchestrator reruns the tests, runs a mutation per new guard,
then an external Codex audit. Every rule below was approved by the owner first-hand (dates given).

## Why

- Camera re-stabilise of the 112 rows (12-15) kept 77 and dropped 35. Two causes are fixed here:
  - **Edge limits in mm on an unscaled table.** Tables printed at focal length about 1 (US3994576, radii 0.39)
    can never meet a 0.5 mm glass edge. The same applies to the gym task-start polish: vibe-check triplet
    US3994576 and retrofocus JP3397447 (EFL 3.8) failed every redraw with "no buildable round".
  - **The 1% stop rule.** The polish loop ends at the first round that improves by less than 1%, a worse round
    included. JP7690997 polished one round, got worse (0.060 -> 0.074 waves), kept round 0, and its stop never
    left the gap midpoint.
- Vibe-check macro US20080247058 (merge_doublet, one doublet) redrew the identical breakage 9 times (3.2 h).
  JP3397447 drew remove_element at surface 15 three times, and 13, 8 and 3 twice each (~25 min each).
- Stop position inside a drawn gap (measured 12-16 by moving the plane, refocus, WFE at v=0.7):
  - JP7690997, 19.4 mm gap: 0.053-0.119 waves across the gap.
  - CN118302707 and WO2023120104, 4 mm gaps: under 1.5% spread (noise).

## Owner rulings this brief implements

- 12-15: bring the gym's settle rule and 15-min hang guard into patent stabilise; keep pick-by-lowest-WFE there.
- 12-16, cycle cap: "Settle rule, keep 160 cap". Checkpoints every 10 cycles, but up to 160 cycles, which is
  today's 8 rounds x 20 iterations.
- 12-16, limits: "Only relax, never stricter". Limits are divided by the camera scale only when the table is
  smaller than real size (scale > 1). Lenses printed at or above real size keep today's limits.
- 12-16: in-gap stop scan, floating stop, and the stop position reported as % of the gap.
- 12-16: a failed attempt whose breakage cannot change must not be retried as the identical breakage.
- 12-15: insert_element is no longer a breakage kind (trainer commit 0160d728).

## Changes

### 1. Stabilise settle rule and hang guard (`stabilise.py`, `_optimize_to_buildable` and callers)

- One polish round = one `scoring.optimize` call with `opt_iters = STAB_ROUND_CYCLES = 10`.
- Cap: `STAB_MAX_CYCLES = 160`, i.e. at most 16 rounds.
- **Settled:** a buildable candidate exists AND `abs(new - prev) / max(prev, STAB_REL_FLOOR) < STAB_SETTLE_TOL`,
  where prev and new are the WFE of two consecutive rounds, `STAB_SETTLE_TOL = 1e-3` and
  `STAB_REL_FLOOR = 0.05` (waves).
  - A worse round no longer ends the loop by itself.
  - While no candidate is buildable, the loop keeps going until the cap, as it does today.
- The pick is unchanged: the lowest-WFE buildable candidate (`_pick_buildable`).
- An unsettled row is NOT dropped. It is flagged `"polish: not settled within 160 cycles"`, and the optimize
  info carries `settled: bool` and `cycles: int`, counting cycles as requested.
- **Hang guard:** each round runs under `scoring.time_limit(STAB_HANG_S = 900)`.
  - On `scoring.MeasureHang`, or the time_limit's own timeout exception (use whatever `scoring.optimize`
    surfaces; read `scoring.time_limit` / `MeasureHang`), the loop stops.
  - Earlier candidates are kept, the row is flagged `"polish: hang in round k"`, and `hang: true` goes in
    the optimize info.
  - A hang is never scored. It only ends the loop.
- **Compatibility:**
  - `max_rounds` stays accepted: `stabilise_row`, `stabilise_file` and `--max-rounds` map it to
    `max_cycles = 20 * max_rounds` (its old meaning) with a deprecation note in the docstring.
  - Add `max_cycles` (default 160) and `--max-cycles`.
  - Delete `OPT_MIN_IMPROVEMENT` only if nothing else reads it (grep first).

### 2. Camera-scale limits, "only relax" (stabilise and gym)

- **The scale.** `limit_scale = max(1.0, s)`:
  - Camera classes: `s = sensor_half_diagonal(lens_class, own) / own`, where `own = image_height(design)` of
    the design being stabilised. This is the same quantity the MTF gate calls `scale`; reuse its code path,
    do not re-derive it.
  - `OBJECTIVE_CLASSES`: `s = 1`, so their limits are unchanged.
  - If `own` cannot be computed, use 1.0 and flag it.
- **Limits in table units:** `EDGE_MIN_GLASS_MM / limit_scale`, `EDGE_MIN_AIR_MM / limit_scale`,
  `CENTER_MIN_AIR_MM / limit_scale` and `EDGE_TOLERANCE_MM / limit_scale`.
  - This applies everywhere stabilise uses these constants on this row: the polish config, the buildable
    check, and the stop-plane clearance in `insert_stop_plane` / `insert_external_stop` / the gap-fit checks
    (`2 * CENTER_MIN_AIR_MM`).
  - Thread `limit_scale` (or the scaled limits) through as an argument. Do not mutate module constants.
- **Report:** write `limit_scale` into the stabilised block (`row["stabilised"]["limit_scale"]`) and into the
  report row.
- **Gym:**
  - `task_start._polish_cfg`, `polish_held_stop` and `build_task_start` take a keyword
    `limit_scale: float = 1.0` and divide the same three limits by it. `limit_scale < 1` raises ValueError.
  - `env.py` reads the reference row's `stabilised.limit_scale` (1.0 when absent) and passes it.
  - Grep every other place the gym applies `EDGE_MIN_*` / `CENTER_MIN_AIR_MM` to a lens derived from a
    reference, and list each in your report with whether it now uses the scale.
  - The task-start entry records `limit_scale`.
  - The cache key must change when `limit_scale != 1`. Add it to the key only when it is not 1.0, so existing
    keys and pins of objectives stay valid.

### 3. In-gap stop scan (`stabilise.py`)

- **When it runs:** only when the stop is a floating plane inside an internal air gap AND its position came from
  the gap-midpoint default. That means a placement with no printed distance: patent drawing (stop), patent
  drawing (chief ray), class rule, or plane scan.
- **When it does not run:** table-plane stops, stops with a stated distance (text or reread), and external stops
  (behind the last lens, or the first surface).
- **The scan:**
  - Run it on the traced design right before the existing `refocus(with_stop(base, stop), ...)`, so it also
    covers objectives after the flip.
  - Redistribute the two thicknesses around the stop plane to put it at fractions (0.1, 0.3, 0.5, 0.7, 0.9) of
    the gap. Clamp each part to at least the scaled center min air.
  - At each fraction, refocus and evaluate `_wfe_total(..., rings, vignetting)`.
- **Start position:** the midpoint wins unless another fraction beats it by more than 1% (relative WFE). Ties go
  to the fraction nearer 0.5. A fraction that fails to trace is skipped and recorded.
- **Report:** `stop_scan: [{"fraction": f, "wfe": w | null}]`, `stop_fraction_start`, and after the polish
  `stop_fraction_final`. The fraction is the plane's distance from the surface before it, divided by the gap
  total, in the shipped (traced) order.
  - Add `stop_fraction_final` to `_round_detail` per round as well.

### 4. Redraw de-dup (`task_start.build_task_start`)

- Before polishing an attempt, compare its perturbation log with the logs of earlier REJECTED attempts. Compare
  canonical JSON with sorted keys; floats compare exactly.
  - If it equals one whose reason was not `"hang"`, reject at once with
    `f"same breakage as attempt {k}"`. Do not polish or measure it.
  - Hang rejections are exempt, because they depend on load.
- Nothing else in the loop changes. All attempts rejected -> `TaskStartFailed`, as today.
- Update the module docstring and `gym/docs/task-starts.md`.

### 5. insert_element out of `perturb.STRUCTURAL`

- Remove `"insert_element"` from `STRUCTURAL` only. The function and its registry entry stay. Then
  `applicable_structural_kinds` and the `first_kind` validation follow automatically.
- Flip any test that asserts the old `STRUCTURAL` contents, and list each flip in your report.

## Tests (each must fail when its rule is removed; the orchestrator mutates each)

1. **Settle rule:**
   - The loop continues after a worse round.
   - The loop stops at the first consecutive pair under 1e-3 relative once buildable.
   - The floor of 0.05 is applied.
   - The loop never stops on settling while nothing is buildable.
   - The cap is 160 cycles = 16 rounds.
   - `max_rounds` maps to `20 * max_rounds` cycles.
   - Use a fake `scoring.optimize` with scripted WFEs and buildability; no real optics are needed.
2. **Hang guard:** a fake optimize raising the hang on round 3 keeps rounds 0-2, flags the hang and picks among
   rounds 0-2.
3. **Limit scale, stabilise:**
   - A table at focal length about 1 (camera class) gets limits divided by s > 1.
   - A table printed larger than real size (s < 1) keeps today's limits (`limit_scale == 1`).
   - An objective keeps `limit_scale == 1`.
   - The stop-plane clearance uses the scaled minimum.
   - `limit_scale` is written to the stabilised block.
4. **Limit scale, gym:**
   - `_polish_cfg(limit_scale=4)` gives limits / 4, and the default gives today's values.
   - `limit_scale < 1` raises.
   - env passes `stabilised.limit_scale`.
   - The cache key is unchanged at 1.0 and changes at 4.0.
5. **In-gap scan:**
   - The scan runs only for midpoint-default placements, and not for table-plane, stated-distance or external
     stops.
   - The midpoint is kept within 1%, and a clearly better fraction is chosen.
   - The clamp respects the scaled center min air.
   - The fractions are reported.
6. **De-dup:**
   - An identical log after a non-hang rejection is rejected without calling polish (count the calls on a fake).
   - An identical log after a hang IS polished.
   - A different log is polished.
7. **STRUCTURAL:** `"insert_element" not in STRUCTURAL`, and `perturb(..., first_kind="insert_element")` raises
   ValueError.

Fixtures may use small cycle counts and loose settle tolerances for speed. That is a fixture parameter, not an
assertion tolerance. Never loosen an assertion (AGENTS.md).

## Out of scope

- No change to the 0.5 / 0.1 / 0.1 mm values themselves, and no tolerance for near-misses. That decision
  waits for the demo.
- No change to the phone-lens rim model (their rims are negative at round 0 even at scale 1).
- No change to optiland (`optiland/`); the public optiland API is frozen.
- trainer/ is not touched.

## Run

```sh
cd /media/linuxmachine/SSDVolume1/optivibe-gym
CUDA_VISIBLE_DEVICES= QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg nice -n 19 \
  .venv/bin/python -m pytest gym/tests -n 6 -q
.venv/bin/ruff check gym && .venv/bin/ruff format --check gym
```

Commit only your own paths (no `git add -A`, never trainer/). Report the hashes, the full pytest summary line,
the list of flipped tests, and the grep list from change 2.
