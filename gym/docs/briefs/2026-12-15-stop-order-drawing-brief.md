# Brief: stop source order with the patent drawing; objective fallback at the back focal point (2026-12-15)

Owner rulings this builds on (2026-12-15):
- "for clear stop locations with objective we put them at the stop location base on patent"
- "always let the stop float again only exception is singlet"
- "agy need to ID the chief ray in drawing to id the stop location"
- After reviewing the PNGs of current vs drawn stops: "all the chief-ray based location are better"

Lane: small-fix lane (brief → td-coder → orchestrator reruns the tests and one mutation per new guard → audit).
It builds on the uncommitted objective-flip work, which is committed first as its own commit.

## Evidence (measured 2026-12-15)

The agy vision pass (`.agents/skills/patent-stop-finder`) read the drawing for all 113 rows that had no agreed stop.
Two blind agy reads, then an agy mapping onto table surface numbers (two blind reads), then 3 qwen votes on each
positive. 15 rows are settled, and they are listed in
`~/optivibe-pipeline/gym-pipeline/agy-tx/stop-vision/stop-vision-agreed-2026-12-15.json`. That file uses the
`stop_reread.py` format (`{id: {"agreed": true, "A": {"stop_kind": "between", "between": [a, b]}, "source": ...}}`);
`b` may be `"image"`, meaning behind the last lens. `source` is `"drawn stop"` (9 rows) or `"chief ray"` (6 rows).
On these 15 rows, the old plane scan put the stop in the wrong gap on 7.

## Changes

1. **Drawing as a stop source.** `stabilise_row` / the CLI take an optional `stop_vision` dict/path in the same
   format as `stop_reread`. Two new source labels: `SRC_DRAWN = "patent drawing (stop)"` and
   `SRC_CHIEF = "patent drawing (chief ray)"`, picked by the entry's `source`. `choose_stop` order becomes:
   table plane > agy text re-read > patent text > drawn stop > drawn chief-ray crossing > class rule > plane scan.
   Reuse `reread_reading` / `resolve_stop_reading` for the placement; do not write a second resolver.
   The plane starts at the midpoint of the gap. Like every stop plane, it floats; the singlet/no-gap exception stays.
2. **Objective fallback at the back focal point.** For `EXTERNAL_STOP_CLASSES` rows with no stated, drawn or chief-ray
   stop, replace "external, behind the last lens" with the paraxial focal point on the tube side: in patent order,
   the point where a chief ray that is parallel to the axis at the specimen first crosses the axis.
   (Reference probe: scratch `track/bfp.py`, which uses the same y-nu trace.)
   - If the point is in an air gap that holds a plane, put the plane there, clamped.
   - If it falls in glass or in a gap too thin for a plane, use the nearest air gap that holds one (by axial
     distance to the point).
   - If it is behind the last lens, use the current external stop, with the distance set to the focal point's.
   New label: `SRC_BFP = "class rule (back focal point)"`. The flip then works as now: an external stop becomes the
   floating first surface.
3. **Initial plane clear of the lens rims.** When a plane is inserted, its start position keeps at least
   `CENTER_MIN_AIR_MM` from each neighbouring surface's sag at that surface's clear rim, not only from the vertex.
   (US5798869-ex1: concave first surface R -11.23, rim 5; the rim pokes 1.07 mm past a plane 0.1 mm from the
   vertex.) If the gap cannot clear both rims, keep the plane where the vertex rule puts it and add a flag; never
   drop the row for this.

## Tests (gym/tests)

- `choose_stop`:
  - order: a drawn entry loses to text and to the re-read;
  - a chief-ray entry loses to a drawn entry;
  - each new source label appears in the report.
- `"image"` in a drawn entry gives the behind-the-last-lens placement (US4213674-shaped fixture).
- BFP fallback, each case on a small synthetic objective with a hand-computed focal point:
  - point in air;
  - point in glass, so the nearest gap is used (test that it is the nearest one, not merely another);
  - point behind the last lens.
- Rim clearance: a concave neighbour whose rim crosses the vertex-rule position starts the plane clear of it;
  a gap too thin to clear both rims gets the flag and is not dropped.
- Mutation proof (orchestrator reruns), one per new guard:
  - swap drawn and chief order;
  - nearest gap replaced by the first gap;
  - rim clearance check removed.
- Full gym suite green (the baseline after the flip commit: 329 passed, 1 skipped). No tolerance is loosened.

## Out of scope

- The front-lens stray-ray rim issue on immersion objectives (separate probe, not approved).
- Suspect field data (image_height 0.55 etc.).
- The full objective pass table (run after this lands).
- Anything in `trainer/` or upstream optiland.

## Deliverable

The diff, the test output and a PNG per changed row kind (orchestrator draws: US3728011-ex1, US4213674-ex1,
US6128139-ex2, one BFP-fallback objective). The owner reviews the PNGs before the full objective pass.
