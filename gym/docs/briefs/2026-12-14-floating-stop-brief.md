# Build brief: the stop is always a floating plane (an iris); clear rims from every scored field

Date: 2026-12-14. Owner rulings (verbatim):
- "ah i know stop location is wrong it should be at the center!!!" (Nikon double-Gauss)
- "yeah that scan is basd make sure stop is a flaoting surface by itself just like a real lense"
- "objective is the same" (microscope objectives follow the same rule)
- Iris clearance: "riris gets clearance becuase this is mechncial" (>= 0.1 mm, already the
  centre-air minimum).

Base: HEAD plus the UNCOMMITTED real-ray-aiming work in the tree
(`2026-12-14-real-ray-aiming-brief.md`; `APERTURE_MARGIN` is currently 5e-3 from
`2026-12-14-aperture-margin-brief.md`, which this brief reverts). Build on it; do not revert
the ray-aiming work.

## Evidence (measured, real aiming, v = 0.7)

US4234242-ex1 (Nikon double-Gauss, f=100 normalised, f/2, half-field 23 deg; patent states
no stop). The scan put the stop on lens surface 8 inside the rear cemented doublet
(3.70 waves) and the camera MTF gate failed ("MTF frequency steps could not be calculated":
the lower half of the 0.7-field pupil is clipped, so optiland's FFT MTF has no symmetric
unclipped pair). A plane stop in the 15.70 mm central air gap: at 1/4 7.69 waves, at 1/2
5.77, at 3/4 6.47, and the MTF gate PASSES at all three (axis MTF10 0.66, 0.7 field
0.61/0.58 at the midpoint).

Second cause, same row: `clear_apertures` sizes rims only from full-field rays; under real
aiming the full-field lower rim ray (pupil -0.7) cannot be aimed at fields 0.8-1.0, so
the rims come out too small (front 25.0 mm) for the 0.7-field beam, which needs up to
30.1 mm. The 5e-3 margin does not help (the Nikon tests fail identically at 5e-3 and 1e-6).

## 1. Stop = its own flat surface in air (optimize mode)

- A stop surface is ALWAYS radius inf with air on both sides, `is_stop=True`. It is never a
  lens surface. Add `insert_stop_plane(design, gap, distance)`: split internal air gap `gap`
  (the air after lens surface `gap`) at `distance` from its front surface; the total track,
  EFL and every other surface are unchanged. Clamp so both parts are >= CENTER_MIN_AIR_MM
  (0.1); a gap too thin for that cannot hold the stop (fall through to the next source).
- Where the stop goes, first source that gives a usable gap wins:
  1. The table already has a flat air-air stop row: keep it.
  2. The agy stop re-read (new input, see 3) agreed for this row:
     `table_row` / `at_surface k` -> the plane goes into the air gap adjacent to surface k
     (the gap after k if it is air, else the gap before k), at CENTER_MIN_AIR_MM from k;
     a `table_row` that is already a flat air-air row is case 1;
     `between a and b` (+ optional `distance_mm` from a named surface) -> the air gap
     between a and b (if more than one air gap lies between them, the source is ambiguous:
     skip it), at the printed distance (clamped) or at the gap's midpoint.
  3. The patent text hint (`parse_stop_hint` / `stop_as_printed`), read the same way:
     a printed distance or "between" gives a gap; a bare surface number k means "at
     surface k" (if row k is itself a flat air-air row, it is case 1).
  4. Class rule: `double-gauss` -> midpoint of the largest internal air gap.
  5. Last resort: a scan over a plane at the midpoint of each internal air gap that can hold
     it (>= 2 * CENTER_MIN_AIR_MM); best WFE at the stabilise vignetting. Flag
     `stop: uncertain (plane scan)` and record `stop_source: "plane scan"`.
  Never place the stop on an existing lens surface again in optimize mode.
- Record `stabilised.stop_source` (table plane / stop reread / patent text / class rule /
  plane scan), the gap (as patent labels) and the distance, so a reader can audit it.
- The two air parts either side of the plane are ordinary air-gap variables in the polish
  (with the 0.1 mm floor), so the iris may slide within its gap; that is intended.
- Default (non-optimize) stabilise keeps its current stop logic (legacy path).

## 2. Clear rims from every scored field

`raydata.clear_apertures`: per surface, the max |y| over the on-axis marginal rays (pupil
+-1), and at EVERY field point the gym scores (FIELD_POINTS, e.g. 0.7 and 1.0) the rim rays
at pupil +-vignetting and the chief ray; rays that cannot be aimed are skipped (as now).
A printed semi_diameter still wins. Revert `APERTURE_MARGIN` to 1e-6 with its old comment.

## 3. Stop re-read input

`stabilise_row(..., stop_reread=None)` and CLI `--stop-reread PATH`: PATH is the JSON written
by `~/optivibe-pipeline/gym-pipeline/agy-tx/stop_reread.py` (`{id: {"A": {...}, "B": {...},
"agreed": bool, ...}}`, fields `stop_kind`, `surface`, `between`, `distance_mm`,
`distance_from_surface`). Only `agreed: true` entries are used (take reading A). Surface
numbers are patent labels (`label_in_patent`). Read it as JSON only; never open patent pages.

## Tests (each guard mutation-proven; restore by sha256 snapshot)

- `insert_stop_plane`: EFL and total track unchanged to 1e-9; both parts >= 0.1; a thin gap
  is refused.
- Each source in order (1-5) on small synthetic rows, including: re-read wins over the text
  hint; ambiguous "between" falls through; bare number on a flat air row is case 1.
- Property: in optimize mode, for every fixture row, the stop surface has radius inf and air
  on both sides.
- Double-Gauss class rule lands in the largest internal air gap.
- Plane scan sets the flag and `stop_source`.
- `clear_apertures` uses the 0.7-field rim rays (a synthetic lens where the full-field
  lower rim ray cannot be aimed gets a rim from the 0.7-field ray, larger than before).
- The two Nikon tests (`test_real_nikon_gauss_row_passes_the_camera_mtf_gate[0.5|0.7]`) pass
  with the margin back at 1e-6; if they still fail, report why (they use default mode with
  the legacy scan stop) and do not re-pin them.
- Full gym suite green (headless, `nice -n 19`, `CUDA_VISIBLE_DEVICES=` empty, at most 8
  workers; it takes about 7-10 minutes with real aiming). List any pinned number that moves
  (old/new/why); never change a tolerance. Update `gym/docs/stabilise.md` with the owner
  quotes.

## Amendment (owner, 2026-12-14, after the agy stop re-read)

agy stop re-read results (`~/optivibe-pipeline/gym-pipeline/agy-tx/stop-reread/stop-reread-2026-12-14.json`,
167 rows): 54 agreed (38 point at a stop row already in the table, e.g. "15絞 ∞", "13(St) ∞";
16 give a gap), 105 both NOT STATED (all 82 microscope objectives, 11 telephoto, 9 macro,
2 singlet-doublet, 1 retrofocus), 4 disagree, 4 pages not cached. In 10 rows the legacy scan
overrode a stop row that IS in the table (its label was not recognised as the stop).

Owner rulings (verbatim):
- "put a a stop at the back not on the glass. the diea is that external stop (input hole of
  objective body). lEt it floow to be like stop s1 s2 etc...."
- "correct but i also clearifty that if the patent or drawing having stop inside put it inside"

Changes to section 1:
- A STATED stop always wins, wherever it is (inside the lens or behind it): table row, agy
  re-read, patent text. The rules below apply only when nothing is stated.
- New class rule for `microscope-dry` and `microscope-immersion` with no stated stop (replaces
  the plane scan for them): an EXTERNAL stop plane behind the last lens surface, in the
  image-side space, at CENTER_MIN_AIR_MM (0.1 mm) from the last lens vertex (never on the
  glass). It is a surface of its own in the prescription, like any S1, S2, ... The gap
  between the last lens surface and the stop plane is a polish variable (it floats, floor
  0.1 mm). For an infinity-corrected objective the space after the stop keeps the
  infinity / ideal-focusing-surface handling exactly as today (the null last thickness stays
  null on write-back).
- A stated stop behind the last lens (e.g. agy "between 7 and image plane") uses the same
  mechanism: a plane in the image-side space at the printed distance, or at 0.1 mm if none.
- An agy re-read `table_row` k whose row is a flat air-air surface is THE stop (case 1),
  even if the row was not marked `is_stop` (the 10 rows above).
- Record `stop_source: "class rule (external, behind last lens)"` for the new rule.

Tests to add: microscope row with no stated stop -> stop plane after the last lens, 0.1 mm
clear, write-back keeps the null last thickness, the gap is an installed variable; a
microscope row WITH a stated inside stop keeps it inside; a stated "between k and image
plane" lands behind the lens; an unmarked flat table row named by the re-read becomes the
stop.

## Amendment 2 (owner, 2026-12-14, after the first build)

Build result: 277 passed, 24 failed. 23 are optimize-mode tests on a singlet fixture (no
internal air gap, no stated stop: the literal brief dropped the row); 1 is
`test_real_nikon_gauss_row_passes_the_camera_mtf_gate[0.5]` in DEFAULT mode, where the legacy
scan still puts the stop on lens surface 10. Real data: 3 rows have no gap that can hold the
plane (US4213674-ex1, whose agreed re-read puts the stop behind the lens; US3958865-ex1;
US4190324-ex1).

Owner rulings (verbatim), answering "external floating stop as the first surface for a lens
with nothing stated and no gap?" and "default mode uses the same placement, scan retired?":
- "1: put it there and optimizer will stablized it."
- "2: yes replace"

Changes:
1. No stated stop and no internal air gap able to hold the plane (and not a microscope,
   which keeps its external stop behind the last lens until the reversal brief makes it the
   first surface): an EXTERNAL floating stop plane as the FIRST surface, in front of the first
   lens, at CENTER_MIN_AIR_MM (0.1 mm) from its vertex. Its gap is a polish variable with the
   0.1 mm floor (it floats; the optimizer places it). Object distance and spec unchanged
   (the plane sits in the object-side space). `stop_source: "external front (no gap)"`.
   A stated stop still always wins (US4213674-ex1 stays behind the lens).
2. DEFAULT (non-optimize) stabilise uses the same stop placement as optimize mode (table
   plane / re-read / text / class rule / external / plane scan). The legacy stop-on-a-lens-
   surface scan is removed. Default mode is not byte-identical any more (owner-approved, as
   with real aiming). Re-pin any moved number (old/new/why), never a tolerance.
3. The 23 singlet tests must pass through rule 1, not by editing their fixtures. The Nikon
   test at 0.5 must pass through rule 2; if it still fails, report why and do not re-pin.

## Amendment 3 (owner, 2026-12-15, after the second build)

Build result: 301 passed, 5 failed, 1 skipped. The 5 are optimize-mode singlet tests: with
amendment 2's external front plane the polish freezes after round 1 (measured on the f/1.5
test singlet, real aiming: 15 rounds x 100 iterations stay at WFE 31.8, EFL +0.165 %, glass
edge 0.41 mm, not buildable; the plane's gap moves only 0.10 -> 0.12 mm; a 1.00x / 1.02x /
1.10x track cap and gap starts of 0.5 / 2 / 5 mm all fail the same way; the same lens with
the gap held at 0.1 mm is buildable in round 1, WFE 22.2 by round 3, R1 24.5 / R2 -105.2,
centre 7.35 mm, edge 2.83 mm). Scripts and PNG:
/tmp/claude-1000/s/431763371640/scratchpad/track/ (singlet-long.png).

Owner ruling (verbatim), answering "singlets and cemented lenses with no air gap: stop on
the first lens surface, not a separate floating plane?":
- "yeah you are right ... For signle lens we dont need to do this."

Changes (replace amendment 2 change 1; changes 2 and 3 otherwise stand):
1. No stated stop and no internal air gap able to hold the plane, and not a microscope: the
   stop is ON THE FIRST LENS SURFACE (the lens rim is the aperture). No stop plane is
   inserted, no stop gap exists, nothing about the stop is varied.
   `stop_source: "first lens surface (no gap)"`. `insert_external_front` and
   `_row_with_front_plane` are removed if nothing else uses them (grep first; the objective
   reversal brief will bring its own front-stop code).
2. A stated stop still always wins (US4213674-ex1 keeps its plane behind the lens).
3. The 5 failing singlet tests must pass through change 1, not by editing their fixtures or
   loosening a number. Tests this cycle wrote for the external front plane (and any index
   shift made for it) flip to change 1: list each as old/new/why.
4. PNG gate: redraw the singlet (before / after, real aiming) with the stop on the first
   surface; the orchestrator looks at it before the commit.

Note for the objective reversal (brief 3f75adf0), not built here: a floating FRONT gap froze
the solver on this singlet. When the reversal runs, measure every objective's polish with the
front gap free AND held, and report both before anything is decided.
