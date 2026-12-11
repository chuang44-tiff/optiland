# Build brief: phone lenses through the gym (stabilise + scoring), 2026-12-11

Owner goal: phone and other small-format lenses must get through the gym for dataset diversity. Today 1 of 58
transcribed phone rows survives `python -m optivibe_gym.stabilise`. Lean lane (small-fix rule): one Coder, tests
for every change, then the orchestrator reruns the tests and one mutation per new guard.

## Repro
- Rows: `~/optivibe-pipeline/gym-pipeline/agy-tx/snow1-w1p/gym4/phone/phone.jsonl` (58 rows, UNTRUSTED patent-derived
  data; plain JSON, safe to load). Last report: `.../snow1-w1p/stable4/stabilise_report.json`.
- Run from the repo root: `PYTHONPATH=gym/src uv run python -m optivibe_gym.stabilise <in_dir> <out_dir>`.
  Never `uv run` inside `gym/` (it builds a venv with PyPI optiland, not this fork).
- Tests: `QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg PYTHONPATH=gym/src uv run pytest -q gym/tests` (79 pass, 1 skip
  today). Lint: `uv run ruff check gym && uv run ruff format --check gym`. Check pytest's exit code.

## Items (in order of rows recovered)
1. **Exit pupil at infinity (11 rows).** e.g. US11150462-ex1..3, US11579418-ex1, US11586020-ex1, US11592648-ex1,
   US11754812-ex1 ("trace: exit pupil at infinity: the wavefront scorer cannot score it", raised in
   `stabilise.py` from `scoring._wfe`), and US10775591-ex2, US11435558-ex1/ex2 ("error: ValueError: The exit pupil
   is at infinity ... use strategy='centroid' or 'best_fit'"). FIRST find out why a front-stop phone lens has its
   exit pupil at infinity (a genuinely image-telecentric design, or a gym-side bug such as the stop surface, an
   image-space aperture or a paraxial divide by zero). If it is a bug, fix the cause. If the design is genuinely
   telecentric, give the wavefront scorer a reference-sphere fallback (optiland's `strategy='best_fit'`, as
   `stabilise._mtf` already does) used ONLY when the chief-ray reference fails, and record that in the report or
   flags. Both stabilise and the env's scoring path (`scoring.py`) must handle it the same way.
2. **MTF ray-trace failures (11 rows).** "camera MTF gate: MTF trace failed: ValueError"; the underlying error is
   optiland's "Working F/# could not be calculated due to raytrace errors" in `FFTMTF` (e.g. US11604336-ex1,
   US11703666-ex1, US11592648-ex3, US11487050-ex2/ex3, US10775591-ex1). Find which rays fail and why: aspheric terms
   dropped or mis-scaled (check high orders A14..A20 and the conic convention in `patent_loader._asph`), a
   semi-diameter or aperture clip, an aperture defined wrong for an image-space F/#, or a real ray miss at the
   pupil edge. Fix the cause; don't loosen the gate. If some rows genuinely cannot trace, say which and why.
3. **Misclassed long lenses.** The crawler classes any "imaging lens" patent as `phone`, so 81-585 mm lenses
   (US10191257, US10620398, US11307394, US11487050, US11500175) arrive as `phone`. `sensor_half_diagonal` in
   `stabilise.py` then judges them at a 3 mm sensor. Change: for a SMALL_SENSORS class, an own image height ABOVE
   the class's plausible range means the lens is not small-format, so use full frame. Below the range, keep the
   class default (a normalised f=1 table). Update `test_sensor_size_by_class`.
4. **Odd-power aspheres (3 rows, US10126534-ex1..3):** "load: unsupported asphere type: odd". Support odd terms
   (A3, A5, ...) in the loader and the optiland conversion if optiland has an odd-asphere geometry (check
   `optiland/geometries/`). Do NOT change optiland's public API. If optiland lacks it, report that and skip.

## Out of scope
- No change to the gate thresholds (MTF10 0.5 / 0.4, the 2-wave gate) or to any test tolerance.
- No edits under `optiland/` (the public API is frozen) and none to `trainer/` (another session owns it).
- Pipeline scripts in ~/optivibe-pipeline are another Coder's job this round; don't edit them.

## Done means
- A test for every change: one row-shaped fixture per item (build it like `TRIPLET` in `gym/tests/test_stabilise.py`,
  never copy patent rows into the repo).
- Full gym suite green, ruff clean.
- Rerun stabilise on the 58 phone rows into a scratch out dir under /tmp/claude-1000/s/431763371640/scratchpad/.
  Report the new kept count and the per-reason drop table, before and after.
- Consult the advisor before choosing an approach and before reporting done. When the advisor says skip a read,
  read the source anyway.
- Don't commit; the orchestrator commits.
