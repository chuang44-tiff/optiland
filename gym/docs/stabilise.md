# Stabilise

Canonical definition. Last updated 2026-12-14.

**Status:** the rules below were ruled by the owner on 2026-12-14. The implementation is in progress. The default mode of `gym/src/optivibe_gym/stabilise.py` is the old setup-only behaviour; the optimize mode is being built. Build brief: `briefs/2026-12-14-stabilise-optimize-build-brief.md`.

## Definition

Stabilise is the process that turns a patent prescription (lens 1) into the lens the gym uses (lens 3). It converts the patent table, places the stop, refocuses, and then optimizes until the lens is physically buildable. It varies curvatures, air gaps and glass thicknesses. For any lens with aspheric surfaces (phone or not) it also varies the aspheric coefficients the surfaces already have. A conic printed as 0 is never varied. On a surface with a non-zero printed conic, k is varied together with A6 and higher, and A4 is held, because k and A4 both set the r^4 term.

The owner's words: "lens 3 is what we need to put in the gym. And the process of 1 to 3 is called stabilize."

And: "to stablize a lens you need to vary airgap, thickness and curbature of the patent lens. Then optimize. bascially the gym optimizer but with the patent input."

And: "For phone lens we need to very the aspherical variables (do not vary the conic!!!!) to stablize it." Then: "the rules for phone asphere surface apply to all patent with asphere surface". Then: "if there are k not zero we just vary the k", with "k + A6 and up" chosen (A4 held).

## Why

- Patent writers detune lenses on purpose. A patent prescription is a description of a design, not a tuned optical model. As printed, it often does not trace well.
- A real lens never has a negative edge thickness. A prescription with a negative edge cannot be built.
- A real lens has a mechanical stop (an iris). Its diameter sets the F-number. The outer elements vignette the edge of the field.
- So the lens is limited by vignetting and the F-number, not by a hard physical diameter. Owner, 2026-12-12: set the vignetting; do not limit the lens by a hard physical diameter; set the F-number or NA.

## Order of steps

Convert, place the stop (a plane in an air gap), refocus, optimize to buildable, gate, write.

## Real ray aiming

Every lens is traced with real (robust) ray aiming, never paraxial aiming (`to_optic` sets it, no fallback). Paraxial aiming misses the real stop on a wide-field lens even when the chief ray traces (US8000035-ex3 at full field: the chief ray crossed the stop at -1.64 mm instead of 0). A pupil ray the aimer cannot place does not exist in the real lens: it is vignetted (NaN heights; surface heights and clear apertures come from the rays that trace). A field whose chief ray cannot be aimed fails the lens: stabilise drops the row with the reason "chief ray cannot be aimed at field <hy>" (`<hy>` the field as a fraction of the maximum), and scoring treats the design as not traceable. Every gym score moves to the real beam, and tracing is about 5x slower. Owner, 2026-12-14: "no use ray aiming for all this is the only proper way"; "that Ex3 lens is the reason why. We need to do ray raiming first then optimize/stablize".

## Rules

1. **The stop is always a floating plane in air (an iris), never a lens surface (both modes).** Owner, 2026-12-14: "ah i know stop location is wrong it should be at the center!!!" (Nikon double-Gauss US4234242-ex1); "yeah that scan is basd make sure stop is a flaoting surface by itself just like a real lense"; "objective is the same" (microscope objectives follow the same rule); on clearance: "riris gets clearance becuase this is mechncial" (at least `CENTER_MIN_AIR_MM` = 0.1 mm on each side). The stop surface is radius inf with air on both sides, `is_stop=True`. `insert_stop_plane(design, gap, distance)` splits the internal air gap after lens surface `gap` at `distance` from its front surface; the track, the EFL and every other surface are unchanged. Both parts are clamped to >= 0.1 mm; a gap under 0.2 mm cannot hold the stop and the next source is tried. The first source that gives a usable gap wins:

   1. **table plane:** the table already has a flat air-air stop row (marked or labelled stop/diaphragm): kept. A stop the table marks on a lens surface is not used.
   2. **stop reread:** the agy re-read (`--stop-reread PATH`, the JSON of `agy-tx/stop_reread.py`; only `agreed: true` entries, reading A). `table_row` / `at_surface k`: the plane goes into the air gap next to surface k (the gap after k if it is air, else the gap before k), 0.1 mm from k; a surface that is itself a flat air-air row is source 1. `between a and b` (+ optional `distance_mm` from a named surface): the one air gap between a and b (several: ambiguous, skipped) at that distance (clamped) or at its midpoint. Surface names are patent labels (`label_in_patent`); a printed distance is multiplied by the row's scale factor.
   3. **patent text:** `stop_as_printed`, read the same way: a printed distance or "between" gives a gap, a bare surface number means at that surface.
   4. **class rule:** `double-gauss`: the midpoint of the largest internal air gap.
   5. **plane scan** (last resort): a plane at the midpoint of each air gap that fits it; the best RMS wavefront error at the vignetting wins. Flagged `stop: uncertain (plane scan)`.

   **No gap (amendment 3):** a lens with no stated stop and no air gap that can hold the plane (a singlet, a cemented lens) and not an objective keeps the stop ON ITS FIRST LENS SURFACE; the lens rim is the aperture. No plane is inserted, no stop gap exists, nothing about the stop is varied. `stop_source` is `first lens surface (no gap)`; `stop_gap` and `stop_distance_mm` are null. Owner, 2026-12-15: "yeah you are right ... For signle lens we dont need to do this." This replaces amendment 2's external front plane: on the f/1.5 test singlet a floating front gap froze the polish after round 1 (WFE 31.8, EFL +0.165 %, glass edge 0.41 mm, not buildable, over 15 rounds x 100 iterations), while the same lens with the gap held was buildable in round 1. The objective reversal brief must measure every objective's polish with the front gap free and held before deciding.

   **Default mode (amendment 2):** the default (non-optimize) mode uses the same stop placement; the legacy scan over lens surfaces is removed and `HINT_TOLERANCE` with it. Owner: "2: yes replace". The default mode no longer reproduces the run 4 and run 5 datasets (owner-approved, as with real aiming); it still never re-optimizes the lens. Table labels recognised as the stop: `diaphragm`, `stop`, `St`, `絞`, `iris`.

   **A stated stop always wins**, wherever it is, inside the lens or behind it (owner, 2026-12-14: "correct but i also clearifty that if the patent or drawing having stop inside put it inside"). Sources 1 to 3 are the stated ones; 4 and 5 apply only when nothing is stated. A re-read `table_row` (or a text bare number) that names a flat air-air row makes that row the stop even if the table did not mark it. A stop marked on a lens surface is not a plane stop and is ignored. In the 166 loadable re-read rows 61 carry such a mark; all 61 come from an earlier stabilise run (`stabilised.stop_source` is `scan` in 50 and `patent text` in 11, never `patent table`), and the text is read again from `stop_as_printed`.

   **Stated behind the last lens:** `between k and image plane` (re-read or text) puts the plane in the image-side space, at the printed distance (scaled, floored at 0.1 mm, no rear limit) or at 0.1 mm if none printed.

   **External stop for objectives:** `microscope-dry` and `microscope-immersion` rows with no stated stop get an external stop plane behind the last lens, 0.1 mm from its vertex, never on the glass (owner: "put a a stop at the back not on the glass. the diea is that external stop (input hole of objective body). lEt it floow to be like stop s1 s2 etc...."). It is a surface of its own; the gap between the last lens and the plane is an ordinary air-gap variable of the polish (0.1 mm floor, edge operand). For an infinity-corrected objective the null last thickness moves to the plane row untouched, so the row still reloads with its tube lens. `stop_source` is `class rule (external, behind last lens)`; `stop_gap` is `[<last label>, "image"]`. This replaces the plane scan for objectives; it needs no internal air gap.

   The row, the report and `out["stabilised"]` record `stop_source` (`table plane`, `stop reread`, `patent text`, `class rule`, `plane scan`), `stop_gap` (the patent labels either side of the plane) and `stop_distance_mm` (from the front surface). The inserted row is labelled `stop` and the neighbouring air parts are ordinary air-gap variables in the polish (0.1 mm floor), so the iris may slide in its gap. A lens with no air gap that can hold the plane is dropped with `stop: no internal air gap can hold the stop plane`. Evidence (real aiming, v = 0.7): the scan put the Nikon stop inside the rear cemented doublet (3.70 waves) and the camera MTF gate failed; a plane in the 15.70 mm central gap gives 5.77 waves at the midpoint and passes the MTF gate. 

2. **Rims are sized at vignetting 0.7.** Every rim, in the edge-thickness operand and in the checks, is the clear aperture at `vignetting` (default 0.7, a CLI flag). This uses `raydata.clear_apertures`: per surface, the largest |y| over the on-axis marginal rays (pupil +-1) and, at every scored field point (0.7 and 1.0), the rim rays at pupil +-vignetting and the chief ray; a ray that cannot be aimed is skipped. Under real aiming the full-field lower rim ray often cannot be aimed, so the rims came out too small for the 0.7-field beam (Nikon front rim 25.0 mm against the 30.1 mm that beam needs). The clipping margin `APERTURE_MARGIN` is back at 1e-6. A printed `semi_diameter` wins for its surface. The unvignetted rim is never used in this mode. The F-number is set through the row's aperture spec. No hard physical diameter is set.

3. **Buildable.** A candidate lens is buildable when all of these hold:
   - it traces with finite WFE;
   - |EFL / target - 1| <= 1e-3;
   - every glass edge is >= 0.5 mm and every internal air edge is >= 0.1 mm at the vignetted rims (each with a 1e-3 mm tolerance), and none is NaN (rule 9);
   - every glass centre is >= `limits.glass_t_min`;
   - every internal air gap centre is >= 0.1 mm (rule 9).

4. **Keep-best selection.** A candidate is the lens after the stop and refocus step, or after any optimize round. Keep the buildable candidate with the lowest WFE. Never take the last round blindly: optiland's least-squares can return a worse result than an earlier round. If no candidate is buildable, drop the row with the reason `not buildable after stabilise`, and record the closest candidate's numbers.

   Rounds run until the RMS WFE improves by less than 1% between rounds, or until `max_rounds` (default 8, a CLI flag).

5. **The gate.** The existing camera MTF gate (or the wave gate for non-camera rows) runs on the chosen lens, with the same vignetting, and with no focus search in optimize mode (rule 10). The row is dropped if it fails.

6. **What is stored.**
   - The row's surfaces hold the chosen radii, thicknesses and aspheric coefficients. `row_to_design(out).design` must reproduce the chosen design.
   - `out["as_printed"]` holds the input row's `surfaces` verbatim (every surface, strings and all), copied before the object row is marked, contact pairs are merged and the row is scaled to its headline EFL.
   - For an image-at-infinity design (a microscope objective whose last thickness is null) the last lens surface's thickness is never written: the row keeps its null, so it reloads with its tube lens.
   - A surface whose printed conic is not 0 always has its conic written, even if a round brought it to 0, and it keeps varying k in every round. The printed conic, not each round's current one, decides which surfaces vary k. On those surfaces every existing term below r^6 (A3, A4, A5) is held; A6 and up vary.
   - No MTF focus shift is written (rule 10). `wfe_chosen` is the selected candidate's WFE; `wfe_after` is the WFE of the lens actually written, re-traced from the reloaded row (it equals `wfe_chosen` up to the 6-decimal rounding of the written thicknesses); `max_rel_*` and `max_thickness_change` describe the written lens.
   - `out["stabilised"]["optimize"]` holds `rounds`, `chosen_round`, `vignetting`, `varied` (the variable kinds actually installed in the polish problem: `radius`, `thickness`, `asphere`, `conic`; empty when no round ran), `wfe_before`, `wfe_chosen`, `wfe_after`, `efl_before`, `efl_after`, `edges_before`, `edges_after`, `wfe_by_round`, `max_rel_radius_change`, `max_thickness_change` (mm), `max_rel_asph_change` when asphere variables were installed and `max_rel_conic_change` when the conic was varied.
   - An edge that is NaN or infinite counts as unknown: the candidate is not buildable.

7. **Output goes to a new dataset.** The CLI is `python -m optivibe_gym.stabilise IN OUT --optimize [--vignetting 0.7] [--max-rounds 8] [--stop-reread PATH] [--jobs N]`. Output goes to a new directory only. The default mode, without `--optimize`, places the stop the same way (rule 1) and never re-optimizes the patent lens; it is not reproducible against the run 4 and run 5 datasets (rule 1, amendment 2). The new `ScoreConfig` field `vary_asphere` (default `False`) must not change `measure_key` for any config that leaves it at the default.

8. **Rim thickness with each face at its own rim.** In optimize mode the polish, the buildable check and `edges_before` / `edges_after` use `ScoreConfig.edge_own_rim`: the edge of a gap is `t - sag_k(h_k) + sag_k+1(h_k+1)`, each face at its own clear rim, because a real lens has a flat land outside each face's clear aperture. optiland's `edge_thickness` evaluates both faces at the larger rim, and a smaller face that cannot reach it (a sphere with |R| below that height) gives a NaN sag, so the lens was dropped as not buildable. Probe: US10126534-ex2 surface 1 (R = 3.435, rim 3.237) was evaluated at r = 4.983 > R. A face with no sag at its own rim still gives NaN. The default mode is unchanged.

9. **Edge and centre minimums (optimize mode only).** Owner, 2026-12-14: "2: yes we can do that this is a good choice". At the clear rim, a glass edge must be >= 0.5 mm, an internal air edge >= 0.1 mm, and an internal air gap centre >= 0.1 mm (constants `EDGE_MIN_GLASS_MM`, `EDGE_MIN_AIR_MM`, `CENTER_MIN_AIR_MM` in `stabilise.py`; lens units). New `ScoreConfig` fields `edge_min_glass`, `edge_min_air`, `center_min_air` (default 0.0, appended last, left out of `measure_key` at 0.0) carry them. The polish uses them as the `min_val` of the edge operands and as the floor `min(center_min_air, start)` of each internal air thickness variable (a gap that starts below the minimum may stay but not shrink). The buildable check applies the same limits, each with the 1e-3 mm tolerance; the drop reason stays `not buildable after stabilise` and `closest` lists `failed_limits` and the `limits`. Centre glass keeps its `glass_t_min` rule. The last thickness (the image distance) is not an internal gap and is not limited. The default mode and the default `ScoreConfig` are unchanged.

10. **No MTF refocus (optimize mode only).** Owner, 2026-12-14: "yeah MTF refocusing is not really need." The written lens is the chosen candidate at its own focus (its last gap from the WFE refocus). The camera MTF gate measures that lens at shift 0 (`camera_mtf(..., refocus=False)`); the report's `focus_shift` is 0.0 and no shift is added to the last thickness. Evidence for the change: the old shift made the written lens worse than the chosen one (retrofocus US8000035-ex3 6.54 -> 13.05 waves; double-Gauss US5139342-ex1 2.854 -> 3.131; telephoto US20020048092-ex1 1.381 -> 1.547). The default mode still searches and writes the shift.

## Worked example: US11500175-ex1

US11500175-ex1 is a 131 mm F/1.85 telephoto. It sits in the `phone` folder of the staged data. That is a class label to fix: this is not a phone lens. The patent's stop is surface 16, a plane air surface (`radius: "inf"`) in the 39.6 mm gap between the two groups. This is a floating stop.

### Three stages (old stop on surface 15)

![Three stages: converted, stop placed and refocused, one polish with edge limits](results/stabilise/US11500175-ex1-stages.png)

This drawing has a flaw. Its stage 3 used the wrong stop. The old scan put the stop on surface 15, the back of a lens, instead of on the patent's stop at 16. So the drawing shows the idea, not the final lens. Do not read it as a result of the new mode.

Numbers from `~/optivibe-pipeline/monday-optiland/stages/US11500175-ex1-stages.json`. Edges are measured at the unvignetted rim. EFL is 131.00 mm at stages 1 and 2, and 131.002 mm at stage 3.

| Stage | WFE (waves) | Min glass edge (mm) | Min air edge (mm) |
|---|---|---|---|
| 1 converted | 10.41 | -10.02 | -4.14 |
| 2 stop placed and refocused (stop 15) | 2.70 | -4.86 | +0.32 |
| 3 one polish, edge limits on (stop 15) | 13.11 | +0.14 | -0.44 |

Stage 3 fixes the glass edge but the WFE rises from 2.70 to 13.11 waves, and an air edge goes negative. A single polish at the unvignetted rim with the wrong stop does not give a buildable lens.

### Stop 15 against stop 16

![The scan's stop on 15 against the patent's floating stop on plane surface 16](results/stabilise/US11500175-ex1-stop15-vs-16.png)

The scan chose surface 15. It scored 3.75 waves against 7.52 waves for the patent's stop at 16, which is more than `HINT_TOLERANCE`. The scan wins only because nothing is vignetted. At the unvignetted rim:

| Stop | WFE (waves) | Min glass edge (mm) | Min air edge (mm) |
|---|---|---|---|
| 15, the scan's choice | 3.75 | -4.86 | +0.32 |
| 16, the patent's floating stop | 7.52 | -17.26 | -0.44 |

The 2.70 waves in the stage table and the 3.75 waves here describe the same stop-15 lens. They differ only in how the per-field, per-wavelength RMS values are combined. The stage drawing takes their plain mean. Stabilise (`_wfe_total`) takes their root-mean-square, which weights the worst field more. Every other WFE in the stage table is a plain mean as well.

The owner ruled that 16 is correct. Under the new rules the stop stays on 16. The rims are sized at vignetting 0.7, not at the unvignetted rim, so the large unvignetted edge numbers for stop 16 do not apply to the new mode.

The final stabilised lens for this row is not shown here. It comes from the batch run.

## Glossary

- **Lens 1.** The converted patent row. The table is read as printed. The stop and focus are not yet set.
- **Lens 2.** Lens 1 with its stop placed and its focus set (refocused). Not yet optimized.
- **Lens 3.** Lens 2 optimized until it is physically buildable. This is what the gym uses.
- **Floating stop.** A stop on a plane air surface of its own in an air gap, not on a lens surface. It stands for a real mechanical iris.
- **Vignetting factor.** The fraction of the field-edge ray bundle that gets through the lens. Here 0.7. It sets the clear aperture of each surface. Outer elements may block part of the edge bundle.
- **Rim.** The outer edge of a surface, sized as its clear aperture at the vignetting factor. A printed `semi_diameter` wins for its surface.
- **Edge thickness.** The distance along the axis between two neighbouring surfaces at their rims. For glass it is the glass edge. For air it is the internal air edge. It must not be negative.
- **Buildable.** The lens meets all of rule 3: it traces, the EFL is held, no edge is negative, and every glass centre is thick enough.

## Batch results

To be added after the batch run.
