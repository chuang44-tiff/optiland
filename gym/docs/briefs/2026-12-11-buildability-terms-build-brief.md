# Build brief: buildability terms (AOI load + tolerance sensitivity), measured before weighted, 2026-12-11

Owner, direct, 2026-12-11: students optimize to unbuildable lenses. Today's reward catches only form (agreement with
the patent) plus the limits. Add two terms, both scored RELATIVE TO THE PATENT (as performance is), so no per-class
tolerance spec is needed:
1. **AOI load** (owner: "we have the real-ray tracing for model context, just reward low AOI").
2. **Sensitivity**: a deterministic one-at-a-time nudge with a back-focus compensator. Owner agreed; it is NOT a Monte
   Carlo yield (MC yield is kept out of the reward because of noise and CPU; it may become an eval-only metric later).

Both ship with weight 0 (off). Weights are set by the owner after the measurement in item 4.

## Grounding (read first)
- `gym/src/optivibe_gym/raydata.py`: real-ray surface rows (y_mar, aoi_mar, y_chf, aoi_chf), used for the model's
  context block. Reuse it; don't write a second tracer.
- `gym/src/optivibe_gym/scoring.py`: `ScoreConfig`, `score()`, the performance term's log mapping (1 at the patent,
  0 at 100x worse, cap 1.2), `SCORE_ONLY_FIELDS` and `measure_key` (the cache split: score-only fields don't re-polish).
  `_wfe` is the wavefront measure.
- `gym/src/optivibe_gym/env.py`: `final_reward`, `_measure` cache, `episode_lenses()`. Terms are scored on the
  POLISHED lens (owner ruling).
- `gym/src/optivibe_gym/stabilise.py`: `refocus()` (last air space to best focus), `scale_design()`.
- `training/DECISIONS.md`: add one row for this decision when done.

## Items
0. **Track limit 1.05x -> 1.1x** (owner, direct, 2026-12-11: "limiting the track in optimizer is a bit risky to me;
   say less than 1.1x"). Change the `ScoreConfig.track_frac` default to 1.10. Update the test that pins 1.05
   (`gym/tests/test_scoring.py`: assert against `ScoreConfig().track_frac`, not a literal). `limits` is part of the
   `_measure` cache key, so polished lenses re-polish once; that is intended. Update the Limits row in
   `training/DECISIONS.md`, and anything model-facing that states the limit (the optimizer_settings block reads
   `limits.track_max`, so it follows automatically; confirm that).
   DECISIONS.md reason (owner's words, paraphrased): the cap forces the model to make the intended design decision to
   recover performance; without it, the model can simply grow the lens to buy performance. Do this item first and run the measurement (item 4) with it.
0b. **"No cap" must work** (owner decided 2026-12-11: run 4 keeps the 1.10 cap; None stays available as an option).
   Today `track_frac=None` raises (`None * track` in `limits_for`), and `inf` would add an operand with infinite
   max_val and zero weight. Make `track_frac=None` mean no track operand and `track_max=None`. The
   optimizer_settings block must then not state a track limit: check how its slot renders None, and say so in the
   report; agy owns that phrase text, so don't rewrite it, just report if it needs a new phrase. Test: with
   None, polishing runs, no track operand is added, and the block has no track number.
0d. **Edge thickness and edge air gap >= 0** (owner, direct, 2026-12-11: "keeping them non-negative (center
   thickness, edge thickness, air gap, edge air gap) is good enough"). Today the optimizer bounds center glass
   thickness (>= glass_t_min) and center air gaps (>= 0), and edits refuse a negative T. Nothing checks the edge, so
   steep surfaces can cross at the rim. Add:
   - Clear semi-apertures for the polished design from real rays: the on-axis marginal ray plus the full-field
     upper and lower rim rays, max |y| per surface. Set them on the optic so optiland's existing `edge_thickness`
     operand (`optiland/optimization/operand/lens.py`) works; don't change that operand or optiland's API.
   - Optimizer operands: edge thickness >= 0 for every glass element and every internal air gap (min_val=0.0),
     weighted like the track and BFD operands.
   - Score breakdown: log `min_edge_glass` and `min_edge_air` (mm, polished design) every turn. No reward penalty
     this round; the owner decides after seeing the logs how often the polished lens still violates them. Say in
     the report whether the soft operands leave residual violations.
   - **All four must hold and be tested** (owner, 2026-12-11): glass center >= 0 (today's variable bound, >=
     glass_t_min), glass edge >= 0 (new), air center >= 0 (today's variable bound), and air edge >= 0 (new). Also log
     `min_center_glass` and `min_center_air`, and add a test per constraint: break the bound or the operand, and the
     test goes red.
   - Tests: a design with two surfaces crossing at the rim gets min_edge < 0 logged, and the polish with the new
     operands moves it toward >= 0. Mutation-proof the operand (drop it, and the test goes red).
0c. **Log the track ratio every turn** (owner, via llmtrainer). In each turn's score breakdown (the `terms`/detail
   dict that `score()` and the env's per-turn info return), add `track_ratio` = polished design's total track /
   reference lens's total track. In fix mode, also add `baseline_track_ratio` for the polished unedited start,
   when the env has it (`episode_lenses()` and the baseline chain). Use `_track` for both, so the ratio uses the same
   definition as the cap. Test both keys are present and equal 1.0 for the reference lens itself.
1. **AOI load metric.** Per surface s, the rim angle a_s = |aoi_mar| + |aoi_chf| in degrees, from the real-ray block
   (marginal ray on axis, chief ray at full field). This is a first-order stand-in for the upper rim ray at full
   field. The metric is RMS over the refracting surfaces of a_s; also report max a_s. The term compares the model's
   RMS with the patent's, mapped like performance but with a narrower span: 1.0 when equal, 0 at 2x the patent's
   RMS, linear in log2 between, capped at 1.2 (better than the patent). Expose the span as a ScoreConfig field. Any
   ray failure scores 0 for this term (never crash the episode).
2. **Sensitivity metric.** A generic tolerance set, scaled per lens:
   - radius: ΔR such that the sag change at the surface's clear semi-diameter is 1 µm × (track/100 mm);
   - thickness and air gap: ±0.02 mm × (track/100 mm);
   - index: ±0.0005 per glass.
   Use the semi-diameter from the real marginal or chief ray height if the surface has none. Nudge each parameter
   + and −, then refocus with the last air space as the only compensator (reuse `refocus`, or a cheaper
   one-dimensional solve if that is too slow, and say which). Take ΔWFE (RMS over the existing field and wavelength
   set, `_wfe`) as the mean of the + and − changes, and the sensitivity as the RSS over all parameters. The term
   compares the model's RSS with the patent's under the identical set: 1.0 when equal, 0 at 4x the patent's RSS,
   capped at 1.2 (span exposed in ScoreConfig). Symmetric errors only. No tilt or decenter this round; note them as
   the next step.
3. **Wiring.**
   - Add `w_aoi` and `w_sensitivity` to ScoreConfig, both defaulting to 0.0. Add both to SCORE_ONLY_FIELDS only if
     changing them does not change what `_measure` computes. Otherwise compute both terms inside the cached
     measurement, so a weight change never re-polishes. Decide which, and say why.
   - When a weight is 0, the term's computation must not run (zero CPU cost when off).
   - Emit `terms["aoi"]` and `terms["sensitivity"]`, plus raw values (`aoi_rms_deg`, `aoi_max_deg`,
     `sens_rss_waves`), in the score detail.
   - Don't change the existing weights (0.35/0.15/0.50) or any existing term.
4. **Measurement script** `gym/scripts/measure_build_terms.py`. It is the deliverable that decides the weights.
   - Over every row in a dataset dir (default `~/optivibe-training/data/patent_gym_camera_mtf`, 42 rows), report per
     lens the CPU seconds per term and the raw metric for:
     (a) the patent lens (the reference, term 1.0 by definition);
     (b) each fix-mode breakage start the env would draw (seed 0..2);
     (c) the polished no-edit baseline of each start.
   - Report whether the patent ranks better than the polished baseline, on each term, and the fraction of starts
     where it does. A term that can't separate them is useless.
   - Also report the Spearman correlation between the two terms over all lenses (if they are redundant, the owner
     may keep only AOI).
   - Report each lens's track ratio (polished track / patent track) and agreement score beside its AOI load, plus the
     correlation between AOI load and track ratio. Owner, 2026-12-11: pushing AOI too low lengthens the track. The
     1.05x track limit, the agreement term and the 1.2 cap should counter that; the numbers must show it.
   - Write CSV plus a markdown summary to `trainer/docs/`? NO. Write to `gym/docs/results/` (create it).

## Tests (each must be proven load-bearing: break the code, watch it go red)
- AOI load: a lens's own term is 1.0. A design with one surface's curvature doubled (higher AOI) scores < 1. A
  forced ray failure gives 0 without raising.
- Sensitivity: the patent's own term is 1.0. A design whose correction is moved onto one steep surface scores below
  the original. Build it from the TRIPLET fixture in `gym/tests/test_stabilise.py`; never copy patent rows into the
  repo.
- Weight 0: neither computation runs (patch the metric function to raise; the score must still succeed).
- Cache: changing `w_aoi` or `w_sensitivity` does not re-polish (mirror the existing cache-split test in
  `test_env.py`).

## Out of scope
optiland/ (public API frozen), trainer/ (another session), existing weights and tolerances, Monte Carlo yield.

## Done means
- Full gym suite green, with the exit code checked, and ruff clean.
- The measurement script run on the 42-row dir, with its summary table pasted in the report: per-term CPU, patent
  vs baseline separation, and the correlation.
- Consult the advisor before choosing an approach and before reporting done. When the advisor says skip a read,
  read the source anyway.
- Don't commit; the orchestrator commits.
