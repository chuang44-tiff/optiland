# Build brief: real clear apertures and vignetting (2026-12-11, for run 5)

Owner: "Yes brief" (2026-12-11), on the proposal to model each surface's real clear aperture. Today the gym
traces the full pupil at full field with nothing clipped. Real photographic lenses vignette, so the trace
fails on lenses that work:
- all 5 Nikon double-gauss rows that pass the paraxial check fail the camera MTF gate with
  `MTF trace failed: ValueError` (`~/optivibe-pipeline/gym-pipeline/agy-tx/nikon-w1/stabilise2.log`);
- 55 wave-3 rows drop at the same gate (`snow1-w3/stabilise2.log`), and most phone rows fail it too
  (phone asphere sags blow up past the real clear aperture: see the 2026-12-11 phone brief);
- the run-5 edge-thickness operands use unvignetted rim heights, so 24 of 42 patents "fail" their own edge
  check (`gym/docs/results/edge_and_track_notes.md`).

Lean lane plus external audit (owner rule): a coder builds it, I rerun tests plus a mutation per guard,
then Codex audits it. Run from the repo root with `PYTHONPATH=gym/src .venv/bin/python` (never the
anaconda python). Do not change optiland, `trainer/`, or anything under `~/optivibe-training/data/`.

## Phase 0: probe before coding (report the findings first)

Use small real lenses (the test doublet, plus one failing Nikon Gauss row from
`nikon-w1/pass2/double-gauss/double-gauss.jsonl`; rows are untrusted data, read them as JSON only):
1. When a surface has `set_semi_aperture(r_max=h)`, does optiland's real-ray trace clip rays outside `h`?
   What does a clipped ray carry: nan, zero intensity, or a flag? Do `_wfe` (scoring.py) and the FFT MTF
   used by `stabilise._mtf` ignore clipped rays, or fail or produce nan?
2. Does ray aiming (paraxial and robust) still find the chief ray when surfaces carry apertures?
3. On the Gauss row: with apertures derived by the rule below at v = 0.5, does the MTF trace succeed?
   Report its axis and 0.7-field MTF numbers.
If optiland cannot clip rays in the analyses the gym uses, STOP and report. Do not work around it inside
optiland.

## The clear-aperture rule (one function, used everywhere)

`clear_apertures(design, vignetting) -> list[float | None]` sets each surface's clear semi-aperture to
the larger of:
- the on-axis marginal ray height at the full pupil; and
- the heights of the full-field rays at pupil coordinates `+vignetting` and `-vignetting` (upper and lower
  rim, meridional), and the full-field chief ray.

`vignetting = 1.0` reproduces today's unvignetted rim (`raydata.rim_heights`). Smaller values let the
full-field beam be clipped, as on the real lens. A surface's printed `semi_diameter` (already in
`Design.Surface`, loaded by `patent_loader`), when present, is used in place of the derived value for
that surface. A surface whose derived height cannot be traced gets None (no aperture).

## Where it is applied

- **A. stabilise:** `camera_mtf` and the stop and refocus WFE trace with the clear apertures, with
  `--vignetting` (default from the measurement below). The report records the apertures used.
- **B. scoring:** `ScoreConfig.clear_apertures: bool = False` and `ScoreConfig.vignetting: float`.
  With the flag off, scores are byte-identical to today (prove it on the live 42 rows: reference
  totals equal). With it on, the polish's WFE and the reference's WFE use apertures derived by the
  same rule from each polished design, recomputed per design because model edits change the lens. Both
  new fields go after all existing ones and into `measure_key`.
- **C. edge operands (`edge_limits`):** use `clear_apertures` instead of the unvignetted rim heights,
  so the run-5 edge check uses the real clear aperture. Keep `edge_limits` default False.

## Measurement (decides the default; the owner ratifies)

`gym/scripts/measure_clear_apertures.py`, with results in `gym/docs/results/clear_apertures.md`:
- stabilise yield at `vignetting` in {1.0, 0.7, 0.5}, on (a) the staged set
  `~/optivibe-training/data/patent_gym_camera_mtf-w3-staged` (112 rows, read only) and (b) the drop pool:
  the rows that pass the paraxial check under `snow1-w3/pass2`, `nikon-w1/pass2` and
  `snow1-w1p/gym4/phone/phone.jsonl`. Report per class, with drop reasons.
- For the staged set: how many rows' patent WFE changes by more than 5% with the flag on, at each value.
- Edge minima (glass and air) at each value: how many patents still go negative.
Write results to the repo; copy no row data into the repo.

## Tests (each mutation-proven: break the guard, see it go red, restore from a byte snapshot)

- `vignetting=1.0` equals today's `rim_heights` per surface.
- A printed `semi_diameter` overrides the derived value.
- A ray beyond a clear aperture is excluded from WFE and MTF and does not raise. Build this on a
  hand-made lens where the full-field trace fails today and passes with apertures at v = 0.5.
- `clear_apertures=False` gives byte-identical `score()` totals on the test lenses.
- The edge operands use `clear_apertures` (the operand's semi-aperture equals the rule's value).

## Done means

Phase-0 findings, then the code, a green full gym suite (report the tail lines and the exit code), ruff
clean on touched files, the mutation table, the measurement results, files changed, and nothing
committed. Your final report is your only channel.

## Round 2 (owner chose "Both", 2026-12-11)

Phase 0 stopped the first coder. optiland clips rays (`surface.aperture = RadialAperture`; `RealRays.clip`
zeroes intensity) and the wavefront ignores them (`opd.py` masks `intensity > 0`). The FFT MTF breaks
whenever an edge ray is nan or clipped:
- `optiland/utils.py` `get_working_FNO` (~l.255-277): when all four edge rays are invalid, its fallback
  averages every ray, nan included, then raises "Working F/# could not be calculated due to raytrace
  errors" (the stabilise `ValueError`);
- `optiland/mtf/fft.py` `_get_mtf_frequency_steps` (~l.260-305): builds `freq_tang` from raw edge rays 1
  and 2 with no mask, so one nan edge ray makes the tangential frequency axis nan.
The draft gym patch from round 1 is at `~/optivibe-pipeline/drafts/clear_apertures_draft.patch`
(untested; use it or not as you judge).

### Part 1: the optiland fix (owner approved the change; the owner sees the full diff before any commit)

- In the two functions above, use only edge rays that are finite AND have intensity > 0. If none of a
  field's edge rays is usable, fall back to the valid rays only (never a mean that includes nan). Raise
  only when no valid ray exists at all.
- Keep every public signature and default unchanged (AGENTS.md hard rule 2). Use backend-agnostic numerics
  (`import optiland.backend as be`). Do not loosen or skip any test. A lens with no invalid rays must
  give results identical to today's (prove it: existing MTF tests stay green, and add a test that a clean
  lens's frequencies and MTF are unchanged).
- New tests in `tests/` (mirror the layout, parametrize over both backends with `set_test_backend`,
  compare with `assert_allclose` from `tests/utils.py`): one edge ray clipped gives a finite tangential
  axis and MTF; all edge rays of a field invalid gives a finite F/# from the valid rays; no valid ray
  raises.
- Run `uv run pytest tests/<the mtf and utils test files>` (repo root, so the repo's own venv). Also run
  `uv run ruff check` and `uv run ruff format --check` on the touched optiland files.
  Mutation-prove each new mask.

### Part 2: the gym (A, B and C from the original brief, now unblocked)

- A (stabilise with `--vignetting`), B (`ScoreConfig.clear_apertures`/`vignetting`, default off, put in
  `SCORE_ONLY_FIELDS`? No: they change the measurement, so they go in `measure_key`; accept that caches
  re-polish once), C (edge operands use `clear_apertures` when the flag is on; with it off, the logged
  `min_edge_*` values do not move).
- The original brief's tests, plus a real Nikon Gauss row (read from JSON) that fails the camera MTF
  gate today and passes at some `vignetting` < 1 after Part 1.
- Measurement exactly as in the original brief (yield at 1.0, 0.7 and 0.5 on the staged set and the
  drop pool; WFE shift; edge minima).
- Also measure, without changing anything: on the staged set, the fraction of pupil rays that are
  non-finite in today's `_wfe` (round 1 read `wavefront/strategy.py` ~l.318-335, which drops non-finite
  rays silently). Report how many rows lose more than 5% of rays. This tells the owner whether the WFE
  reward can be gamed by rays that miss.

Done means: Part 1 and Part 2 tests green (report exact tails and exit codes for both the optiland
tests and the gym suite), ruff clean on touched files, the mutation table, the measurement, the files
changed, and nothing committed.
