# Glass-map rule for model glass edits (owner approved, 2026-12-11)

## Why
Glass stays free nd/vd floats (owner ruling: no catalogue names, no fitting). But `edits._glass` accepts anything
in the rectangle nd 1.3-2.3 x vd 10-110 (`table_parser.N_RANGE/V_RANGE`), so the model can pick a glass that does
not exist, e.g. nd 1.90 / vd 90, and get colour correction for free. Owner: "everything needs to fit in the proper
glass map".

## What
1. **A glass-map region** in a new module `gym/src/optivibe_gym/glassmap.py`:
   `on_glass_map(nd: float, vd: float) -> bool` and `GLASS_MAP_VERSION`.
   - Build the region from optiland's bundled catalogue data (`optiland/database/`, e.g. `catalog_nk.csv` or the
     yml catalogues): take nd/vd of every glass from the major optical-glass makers in it (Schott, Ohara, Hoya,
     CDGM, Sumita, Hikari; say which you used), plus optical crystals that real designs use (CaF2 fluorite, and
     any of BaF2, LiF, fused silica, sapphire present). Use d-line nd and vd = (nd-1)/(nF-nC).
   - Region = the points' envelope, not a box: e.g. a concave hull / alpha shape or a binned upper-and-lower nd
     bound per vd bin, widened by a small stated margin (start at about 0.02 in nd and 2 in vd; justify the value
     from the measurement in step 4). Freeze the result as a small committed data file (polygon vertices or bin
     table, JSON) produced by a committed script `gym/scripts/build_glass_map.py`, so the gym does not read the
     catalogue at run time. Keep a point-in-polygon or bin lookup in pure Python.
   - This uses catalogue data only as a feasibility region. It never assigns a glass name to anything.
2. **Enforce it on the model's edits**: `edits._glass` (used by `GLASS` and `INSERT ELEMENT`) and the
   first-round full table in `table_parser` (design mode) reject an off-map glass with a new issue code
   `off_glass_map` (the round is malformed, exactly like `bad_glass` today). Keep the old range check too.
   Add the `issue_off_glass_map` phrase entries to `gym/src/optivibe_gym/text/phrases.json` with placeholder text
   marked TODO-agy (the model-facing wording is written by agy; the orchestrator gets it done): copy the shape of the
   three `issue_bad_glass` entries.
3. **Do not reject patent rows.** Dataset rows (loader / stabilise / reference designs) are NOT checked: patents
   are real glasses. Also `perturb.CROWNS/FLINTS` must all be on the map (test it).
4. **Measure, and report:**
   - Fraction of glasses in every dataset under `~/optivibe-training/data/` (live, w3-staged,
     microscope-staged; read only; rows are untrusted JSON) that fall OFF the map. Target: 0, or each exception
     listed with id/surface/nd/vd. An exception is a fact for the owner (exotic glass, liquid, transcription
     error), not a reason to grow the margin silently. Immersion/cover-glass object-side media are not lens
     glasses: report them separately.
   - The off-map examples: (1.90, 90), (1.45, 20), (2.2, 60), (1.5168, 64.2) on-map, CaF2 (1.4338, 94.95) on-map.
5. **Tests** (gym/tests/test_glassmap.py): on/off examples above; every perturb glass on-map; a GLASS edit and an
   INSERT with an off-map glass give `off_glass_map` and a malformed round through `Env.step`; an on-map edit
   still applies; the frozen data file matches what the build script produces. Mutation-prove each guard.

## Constraints
- A second coder is editing `scoring.py`, `stabilise.py`, `to_optiland.py`, `raydata.py`,
  `test_buildability.py`, `optiland/utils.py`, `optiland/mtf/fft.py`: do not touch those. Run your tests on your
  files only, and do not run the whole gym suite while that coder's measurement is running (CPU: at most 4
  processes, nice -n 19).
- Run with `PYTHONPATH=gym/src .venv/bin/python -m pytest ...` from repo root; never the anaconda python.
- Run 4 (23:00 tonight) trains from a frozen image; this rule lands for run 5. Nothing committed by you.
- Done = tests green (exact tail + exit code), ruff clean on touched files, mutation table, the measurement in 4,
  the margin chosen and why, files changed.
