# Stabilise

Canonical definition. Last updated 2026-12-15.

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
   3. **patent text:** `stop_as_printed`, read the same way: a printed distance or "between" gives a gap, a bare surface number means at that surface. "X mm behind surface N" for the LAST surface N reads as `between N and image` with that distance (an external plane, `behind`) and so beats a drawn stop (2026-12-15 audit fix). The mirror case, "X mm in front of surface 1", is still unread: there is no front-external placement kind (noted gap; no row in the 98 scanned states one).
   4. **patent drawing, stop** (`--stop-vision PATH`, `stop_reread.py` format, entry `source: "drawn stop"`): the stop the agy vision pass read off the patent figure (`.agents/skills/patent-stop-finder`). Placed by the same `reread_reading` / `resolve_stop_reading` as source 2: the plane starts at the midpoint of the gap it names (`b` may be `"image"`: behind the last lens). A distance in a vision entry (`distance_mm` / `distance_from_surface`) is dropped where the entry is read: a patent drawing is not to scale, so a drawn-stop or chief-ray plane always starts at the midpoint (behind the last lens: the 0.1 mm start). A distance in the text re-read (source 2) is kept. `stop_source` is `patent drawing (stop)`.
   5. **patent drawing, chief ray** (same file, `source: "chief ray"`): the axis crossing of the drawn chief ray, placed the same way. `stop_source` is `patent drawing (chief ray)`. A drawn stop (4) beats a chief-ray crossing (5); an entry that is not `agreed: true`, or has another `source`, is ignored. Owner, 2026-12-15: "agy need to ID the chief ray in drawing to id the stop location"; "all the chief-ray based location are better". Like every stop plane it floats afterwards; only the singlet / no-gap exception stays.
   6. **class rule:** `double-gauss`: the midpoint of the largest internal air gap. Objectives: the back focal point (below).
   7. **plane scan** (last resort): a plane at the midpoint of each air gap that fits it; the best RMS wavefront error at the vignetting wins. Flagged `stop: uncertain (plane scan)`.

   **No gap (amendment 3):** a lens with no stated stop and no air gap that can hold the plane (a singlet, a cemented lens) and not an objective keeps the stop ON ITS FIRST LENS SURFACE; the lens rim is the aperture. No plane is inserted, no stop gap exists, nothing about the stop is varied. `stop_source` is `first lens surface (no gap)`; `stop_gap` and `stop_distance_mm` are null. Owner, 2026-12-15: "yeah you are right ... For signle lens we dont need to do this." This replaces amendment 2's external front plane: on the f/1.5 test singlet a floating front gap froze the polish after round 1 (WFE 31.8, EFL +0.165 %, glass edge 0.41 mm, not buildable, over 15 rounds x 100 iterations), while the same lens with the gap held was buildable in round 1. The objective reversal brief must measure every objective's polish with the front gap free and held before deciding.

   **Default mode (amendment 2):** the default (non-optimize) mode uses the same stop placement; the legacy scan over lens surfaces is removed and `HINT_TOLERANCE` with it. Owner: "2: yes replace". The default mode no longer reproduces the run 4 and run 5 datasets (owner-approved, as with real aiming); it still never re-optimizes the lens. Table labels recognised as the stop: `diaphragm`, `stop`, `St`, `絞`, `iris`.

   **A stated stop always wins**, wherever it is, inside the lens or behind it (owner, 2026-12-14: "correct but i also clearifty that if the patent or drawing having stop inside put it inside"). Sources 1 to 5 are the stated ones (the last two from the drawing); 6 and 7 apply only when nothing is stated. A re-read `table_row` (or a text bare number) that names a flat air-air row makes that row the stop even if the table did not mark it. A stop marked on a lens surface is not a plane stop and is ignored. In the 166 loadable re-read rows 61 carry such a mark; all 61 come from an earlier stabilise run (`stabilised.stop_source` is `scan` in 50 and `patent text` in 11, never `patent table`), and the text is read again from `stop_as_printed`.

   **Stated behind the last lens:** `between k and image plane` (re-read or text) puts the plane in the image-side space, at the printed distance (scaled, floored at 0.1 mm, no rear limit) or at 0.1 mm if none printed.

   **Back focal point for objectives (replaces the external stop behind the last lens):** a `microscope-dry` / `microscope-immersion` row in patent order (specimen first) with no stated, drawn or chief-ray stop gets its plane at the paraxial focal point on the tube side: where a chief ray that is parallel to the axis at the specimen first crosses the axis (y-nu trace, `back_focal_placement`). In an air gap that holds a plane (at least 0.2 mm): the plane starts there (clamped). In glass, or in a gap too thin for a plane: the nearest air gap that holds one, by axial distance from the point (ties: the front-most gap). Behind the last lens: the external stop at the focal point's distance from the last vertex. Surface power is `1/R + 2*A2` (the quadratic aspheric term counts, as in `_sag` and the optiland even asphere); a surface with an r^1 term has no paraxial power and the trace gives up (old external stop). If the ray never crosses the axis, or crosses more than 10 lens lengths behind the last vertex (`abs(u) * L < 0.1 * abs(y)`, L = first to last lens vertex; afocal), or the row is not specimen first, the old external stop applies; the afocal case adds the flag `stop: back focal point at infinity (afocal)`. Report only (no placement change): `stop_bfp_offset_mm` (axial distance from the plane to the paraxial focal point) and `stop_telecentric_deg` (paraxial chief-ray angle at the specimen with the plane where it is, from two paraxial rays; the ray starts at the specimen, behind the flat object media, and the angle is the slope in the medium that touches the first lens surface; for the field `object_height` or, for an infinity-output objective in air, `half_angle_deg`; null for another field kind) are written to the report and `stabilised`; over 2 degrees the row gets the flag `stop: back focal point not reachable (N.N deg off telecentric)`. The owner rules on these at the PNG review. `stop_source` is `class rule (back focal point)` (also after the flip: an external stop becomes the floating first surface as before). Older text below describes the external stop used then.

   **Initial plane clear of the lens rims:** when a plane is inserted, its start position keeps at least `CENTER_MIN_AIR_MM / limit_scale` (0.1 mm at scale 1) from each neighbouring surface's sag at that surface's clear rim (a printed `semi_diameter`, else the clear aperture at the vignetting, 0.7 by default), not only from the vertex: a concave neighbour's rim can poke past a plane that is clear of the vertex (US5798869-ex1: R -11.23, rim 5, the rim is 1.07 mm past a plane 0.1 mm from the vertex). If the gap cannot clear both rims (or a rim is unknown) the plane stays where the vertex rule puts it and the row gets the flag `stop: plane cannot clear the lens rims`; the row is never dropped for this. A rim that is traced (no printed `semi_diameter`) depends on where the plane is, so after the plane has moved the rims are traced again at the new place, at most 2 more times, until a move is under 1e-3 mm; if it has not settled the last position is kept and the same flag is added. A printed rim needs no second pass. When the move changes a distance the patent STATED (agy re-read or text), `stop_distance_printed_mm` records the stated start distance next to `stop_distance_mm`. A spherical rim that equals the radius (a hemisphere) no longer fails by round-off.

   **External stop for objectives:** `microscope-dry` and `microscope-immersion` rows with no stated stop get an external stop plane behind the last lens, 0.1 mm from its vertex, never on the glass (owner: "put a a stop at the back not on the glass. the diea is that external stop (input hole of objective body). lEt it floow to be like stop s1 s2 etc...."). It is a surface of its own; the gap between the last lens and the plane is an ordinary air-gap variable of the polish (0.1 mm floor, edge operand). For an infinity-corrected objective the null last thickness moves to the plane row untouched, so the row still reloads with its tube lens. `stop_source` is `class rule (external, behind last lens)`; `stop_gap` is `[<last label>, "image"]`. This replaces the plane scan for objectives; it needs no internal air gap. Since the reversal (rule 11) this plane is the objective's FIRST surface, `stop_source` is `class rule (external, first surface)`, and the null last thickness no longer exists (the specimen is the image).

   The row, the report and `out["stabilised"]` record `stop_source` (`table plane`, `stop reread`, `patent text`, `patent drawing (stop)`, `patent drawing (chief ray)`, `class rule`, `class rule (back focal point)`, `plane scan`), `stop_gap` (the patent labels either side of the plane) and `stop_distance_mm` (from the front surface). The inserted row is labelled `stop` and the neighbouring air parts are ordinary air-gap variables in the polish (0.1 mm floor), so the iris may slide in its gap. A lens with no air gap that can hold the plane is dropped with `stop: no internal air gap can hold the stop plane`. Evidence (real aiming, v = 0.7): the scan put the Nikon stop inside the rear cemented doublet (3.70 waves) and the camera MTF gate failed; a plane in the 15.70 mm central gap gives 5.77 waves at the midpoint and passes the MTF gate. 

2. **Rims are sized at vignetting 0.7.** Every rim, in the edge-thickness operand and in the checks, is the clear aperture at `vignetting` (default 0.7, a CLI flag). This uses `raydata.clear_apertures`: per surface, the largest |y| over the on-axis marginal rays (pupil +-1) and, at every scored field point (0.7 and 1.0), the rim rays at pupil +-vignetting and the chief ray; a ray that cannot be aimed is skipped. Under real aiming the full-field lower rim ray often cannot be aimed, so the rims came out too small for the 0.7-field beam (Nikon front rim 25.0 mm against the 30.1 mm that beam needs). The clipping margin `APERTURE_MARGIN` is back at 1e-6. A printed `semi_diameter` wins for its surface. The unvignetted rim is never used in this mode. The F-number is set through the row's aperture spec. No hard physical diameter is set.

3. **Buildable.** A candidate lens is buildable when all of these hold:
   - it traces with finite WFE;
   - |EFL / target - 1| <= 1e-3;
   - every glass edge is >= 0.5 mm and every internal air edge is >= 0.1 mm at the vignetted rims (each with a 1e-3 mm tolerance), and none is NaN (rule 9);
   - every glass centre is >= `limits.glass_t_min`;
   - every internal air gap centre is >= 0.1 mm (rule 9).

4. **Keep-best selection.** A candidate is the lens after the stop and refocus step, or after any optimize round. Keep the buildable candidate with the lowest WFE. Never take the last round blindly: optiland's least-squares can return a worse result than an earlier round. If no candidate is buildable, drop the row with the reason `not buildable after stabilise`, and record the closest candidate's numbers.

   **Settle rule and hang guard (owner 2026-12-16, "Settle rule, keep 160 cap").** One polish round is one `scoring.optimize` call of `STAB_ROUND_CYCLES = 10` cycles; at most `STAB_MAX_CYCLES = 160` cycles (16 rounds, today's 8 x 20) run. The loop ends when it has *settled*: a buildable candidate exists AND `abs(new - prev) / max(prev, STAB_REL_FLOOR) < STAB_SETTLE_TOL`, with prev and new the WFE of two consecutive candidates (round 0 is the start), `STAB_SETTLE_TOL = 1e-3`, `STAB_REL_FLOOR = 0.05` waves. A worse round no longer ends the loop by itself (JP7690997 got worse once, 0.060 -> 0.074 waves, and used to stop there). While nothing is buildable the loop runs to the cap. The pick is unchanged: the buildable candidate with the lowest WFE. An unsettled row is NOT dropped: it is flagged `polish: not settled within N cycles`. Each round runs under `scoring.time_limit(STAB_HANG_S = 900)`; on `scoring.MeasureHang` or the time limit's own timeout the loop stops, the earlier candidates are kept, the row is flagged `polish: hang in round k` (k = the index the hung round would have had) and the hang is never scored. `optimize` carries `settled`, `cycles` (counted as requested) and `hang`. `--max-cycles` (default 160) sets the cap; `max_rounds` / `--max-rounds N` stay as deprecated aliases for `max_cycles = 20 * N` (their old meaning). `OPT_MIN_IMPROVEMENT` (the old 1% stop) is gone.

   **Camera-scale limits, "only relax" (owner 2026-12-16).** Tables printed at a focal length near 1 (US3994576, radii 0.39) can never meet 0.5 mm in the table's units. `limit_scale = max(1, s)` with `s = sensor_half_diagonal(lens_class, own) / own`, `own = image_height(design)` (the MTF gate's `scale`, one code path `camera_scale`); `s = 1` for the camera-gate's exclusions (objectives, eyepieces, non-camera specs) and when `own` cannot be computed (flag `limit_scale: image height unknown, limits not scaled`). `EDGE_MIN_GLASS_MM`, `EDGE_MIN_AIR_MM`, `CENTER_MIN_AIR_MM` and `EDGE_TOLERANCE_MM` are divided by it everywhere stabilise uses them on the row (`table_limits`): the polish config, the buildable check (`_violation`, `failed_limits`, `_candidate`) and the stop-plane clearance and gap-fit checks (`insert_stop_plane`, `insert_external_stop`, `resolve_stop_reading`, `choose_stop`, `clear_of_rims`, the plane scan, the back focal point). It is threaded as an argument, no module constant changes. A table at or above real size keeps today's limits. `limit_scale` is computed in setup-only mode too (the stop minimum uses it) and written to `stabilised.limit_scale`, the report row and, in optimize mode, `stabilised.optimize.limit_scale` (amendment 1, fix 4).

   **In-gap stop scan (owner 2026-12-16).** A stop that is a floating plane inside an internal air gap AND started at the gap midpoint by default (source `patent drawing (stop)`, `patent drawing (chief ray)`, `class rule` or `plane scan`, with no printed distance) is scanned before the refocus (after the objective flip): the two thicknesses around the plane are redistributed to fractions 0.1, 0.3, 0.5, 0.7, 0.9 of the gap (each part at least the scaled centre minimum), every trial (the midpoint too) goes through the same rim clearance as the first placement (`clear_of_rims` on the design without the plane, in traced order); a trial that cannot clear the rims, whose chief rays cannot be aimed, or that does not trace is a failed fraction; the lens is refocused and `_wfe_total` read at each. The scan returns exactly the design it evaluated (the input only when every trial fails). The chief-ray aim check of a scan-eligible row runs once, after the scan, at the chosen place; the row is dropped only when no fraction aims (amendment 1, fixes 2 and 3). The midpoint wins (and the plane keeps its rim-clearance place) unless another fraction beats it by more than 1% relative; ties go to the fraction nearer 0.5; a fraction that does not trace is recorded with `wfe: null`. Table-plane stops, stops with a stated distance (text or re-read), a drawn "at surface" reading and external stops (behind the last lens, the first surface, the back focal point) are not scanned. Optimize mode only. The report and `stabilised` carry `stop_scan` (`[{"fraction", "requested", "wfe"}]`: `fraction` is the measured place, `requested` the asked one; also present, with `stop_fraction_final` null, in the not-buildable drop report), `stop_fraction_start` and `stop_fraction_final` (the plane's distance from the surface before it over the gap total, in the shipped order); every `by_round` entry carries `stop_fraction_final` (null unless the stop is a flat plane between two air gaps).

5. **The gate.** The existing camera MTF gate (or the wave gate for non-camera rows) runs on the chosen lens, with the same vignetting, and with no focus search in optimize mode (rule 10). The row is dropped if it fails.

6. **What is stored.**
   - The row's surfaces hold the chosen radii, thicknesses and aspheric coefficients. `row_to_design(out).design` must reproduce the chosen design.
   - `out["as_printed"]` holds the input row's `surfaces` verbatim (every surface, strings and all), copied before the object row is marked, contact pairs are merged and the row is scaled to its headline EFL.
   - For an image-at-infinity design (a microscope objective whose last thickness is null) the last lens surface's thickness is never written: the row keeps its null, so it reloads with its tube lens.
   - A surface whose printed conic is not 0 always has its conic written, even if a round brought it to 0, and it keeps varying k in every round. The printed conic, not each round's current one, decides which surfaces vary k. On those surfaces every existing term below r^6 (A3, A4, A5) is held; A6 and up vary.
   - No MTF focus shift is written (rule 10). `wfe_chosen` is the selected candidate's WFE; `wfe_after` is the WFE of the lens actually written, re-traced from the reloaded row (it equals `wfe_chosen` up to the 6-decimal rounding of the written thicknesses); `max_rel_*` and `max_thickness_change` describe the written lens.
   - `out["stabilised"]["optimize"]` holds `rounds`, `settled`, `cycles`, `hang`, `limit_scale`, `chosen_round`, `vignetting`, `varied` (the variable kinds actually installed in the polish problem: `radius`, `thickness`, `asphere`, `conic`; empty when no round ran), `wfe_before`, `wfe_chosen`, `wfe_after`, `efl_before`, `efl_after`, `edges_before`, `edges_after`, `wfe_by_round`, `max_rel_radius_change`, `max_thickness_change` (mm), `max_rel_asph_change` when asphere variables were installed and `max_rel_conic_change` when the conic was varied.
   - An edge that is NaN or infinite counts as unknown: the candidate is not buildable.

7. **Output goes to a new dataset.** The CLI is `python -m optivibe_gym.stabilise IN OUT --optimize [--vignetting 0.7] [--max-cycles 160] [--stop-reread PATH] [--stop-vision PATH] [--jobs N]`. Output goes to a new directory only. The default mode, without `--optimize`, places the stop the same way (rule 1) and never re-optimizes the patent lens; it is not reproducible against the run 4 and run 5 datasets (rule 1, amendment 2). The new `ScoreConfig` field `vary_asphere` (default `False`) must not change `measure_key` for any config that leaves it at the default.

8. **Rim thickness with each face at its own rim.** In optimize mode the polish, the buildable check and `edges_before` / `edges_after` use `ScoreConfig.edge_own_rim`: the edge of a gap is `t - sag_k(h_k) + sag_k+1(h_k+1)`, each face at its own clear rim, because a real lens has a flat land outside each face's clear aperture. optiland's `edge_thickness` evaluates both faces at the larger rim, and a smaller face that cannot reach it (a sphere with |R| below that height) gives a NaN sag, so the lens was dropped as not buildable. Probe: US10126534-ex2 surface 1 (R = 3.435, rim 3.237) was evaluated at r = 4.983 > R. A face with no sag at its own rim still gives NaN. The default mode is unchanged.

9. **Edge and centre minimums (optimize mode only).** Owner, 2026-12-14: "2: yes we can do that this is a good choice". At the clear rim, a glass edge must be >= 0.5 mm, an internal air edge >= 0.1 mm, and an internal air gap centre >= 0.1 mm (constants `EDGE_MIN_GLASS_MM`, `EDGE_MIN_AIR_MM`, `CENTER_MIN_AIR_MM` in `stabilise.py`; lens units). New `ScoreConfig` fields `edge_min_glass`, `edge_min_air`, `center_min_air` (default 0.0, appended last, left out of `measure_key` at 0.0) carry them. The polish uses them as the `min_val` of the edge operands and as the floor `min(center_min_air, start)` of each internal air thickness variable (a gap that starts below the minimum may stay but not shrink). The buildable check applies the same limits, each with the 1e-3 mm tolerance; the drop reason stays `not buildable after stabilise` and `closest` lists `failed_limits` and the `limits`. Centre glass keeps its `glass_t_min` rule. The last thickness (the image distance) is not an internal gap and is not limited. The default mode and the default `ScoreConfig` are unchanged.

10. **No MTF refocus (optimize mode only).** Owner, 2026-12-14: "yeah MTF refocusing is not really need." The written lens is the chosen candidate at its own focus (its last gap from the WFE refocus). The camera MTF gate measures that lens at shift 0 (`camera_mtf(..., refocus=False)`); the report's `focus_shift` is 0.0 and no shift is added to the last thickness. Evidence for the change: the old shift made the written lens worse than the chosen one (retrofocus US8000035-ex3 6.54 -> 13.05 waves; double-Gauss US5139342-ex1 2.854 -> 3.131; telephoto US20020048092-ex1 1.381 -> 1.547). The default mode still searches and writes the shift.

11. **Objectives are traced from the infinity side (specimen last).** Owner, 2026-12-14: "ahhhh making specimen last."; "yes run it. this so we can have angle for field and collindated light in". `microscope-dry` and `microscope-immersion` rows that are infinity-corrected and marked `orientation: "object side first"` are reversed at load (`patent_loader.flip_objective_row`, `row_to_design(..., reverse=True)`). A row with no `orientation`, a finite-conjugate row (flagged `objective not reversed: finite-conjugate row, left as printed`) and every other class are left as they are. Build brief: `briefs/2026-12-14-objective-reverse-brief.md` with its Amendment 1.

    - **The reversal.** Surface order reversed; each radius and each aspheric coefficient negated (a printed string stays a string, so flipping twice is byte-exact; the conic is unchanged); the medium and thickness after each surface are those that were before it. The specimen-side rows (cover glass, immersion liquid, working distance) become the last gaps: the working distance is the last lens surface's own thickness, the flat interfaces behind it are `image_space` rows (`Design.image_medium`, fixed, never varied, outside the edge and rim checks), and the specimen plane is the image. No ideal tube surface. The row is written `orientation: "infinity side first"` with an `objective_reversal` record (the original spec, the specimen row and the patent's last gap), so flipping again restores the patent order exactly; the loader keys on `orientation`, so a reversed row loads as it is.
    - **Spec.** `EPD = 2 * EFL * NA` (Abbe sine condition; the printed NA already includes the immersion index; EFL is the paraxial focal length 1/phi, identical in both directions, to 1e-9). Field: half-angle `atan((FN / 2) / f_tube)` (FN default 22, f_tube printed or 180) for a field printed as an image height or not printed; `atan(h / EFL)` for a field printed as a specimen (object) height. The rule used is written in `spec.field.rule` and `stabilised.field_rule`. Check (all 62 reversed rows, stop 0.1 mm in front): the paraxial marginal ray at the specimen has the printed NA to 1e-3 in all 62; the real marginal ray (pupil edge, field 0) has it to 1e-3 in 23, within 0.5 percent in 29 more, at 0.73 percent low in JP5993250-ex4, and 4 to 11 percent low in 7 rows (US11402619-ex1, JP2019191273-ex5, US11454796-ex1, US20060203354-ex1, JP7107525-ex1, -ex3, -ex4); 2 rows with NA 1.6 (US9323036-ex3, JP2013235246-ex3) do not trace at the pupil edge.
    - **Polish.** The last lens gap (working distance) and every lens gap vary as before; the stack behind it is held. `f2_range` of the lens range scales with the index of the medium after the last lens, so its target is `EFL * n` (immersion). The camera MTF gate is not used for objectives (the wave gate stays), `refocus` sets the working distance (the last lens gap) from its printed value and holds the stack behind it.
    - **The stop** (Amendment 1; owner, 2026-12-15: "for clear stop locations with objective we put them at the stop location base on patent"; "yes the stop gaps can float. always let the stop float agian only exception is singlet"). The stop is chosen in the patent order, where printed distances and labels mean what the patent says, and the reversal carries the plane along. A stated stop (table plane, agreed agy re-read, patent text) is placed at the patent's location (a stated distance keeps its distance) and then floats in its gap with the 0.1 mm floor. With no stated, drawn or chief-ray stop (all 82 microscope rows in the 12-14 re-read), the stop is a floating plane at the back focal point (rule 1, Back focal point for objectives): inside the lens in the nearest air gap, or, when the point is behind the last lens, as the FIRST surface after the flip at the focal point's distance from the first lens vertex (it was 0.1 mm). `stop_source: "class rule (back focal point)"`; the old `"class rule (external, first surface)"` remains only when the focal point cannot be traced or the row is not specimen first. `stop_gap` is `[null, <first lens label>]` and `stop_distance_mm` the gap to the first lens vertex; for an inside stop the gap is the labels either side in written order and the distance is from the surface before it.
    - **Free against held front gap.** `stabilise_row(..., hold_front_gap=True)` (a comparison run, via `PolishConfig.held_gaps`) keeps the front stop gap at its start. The shipped lens always floats. Every round's WFE, EFL error, least glass / air edge, buildable flag and stop gap are written to `optimize.by_round` (and to the drop report). Measured numbers are below.

### Objectives: free against held front gap (measured 2026-12-15)

Real aiming, vignetting 0.7, optimize mode, at most 8 rounds of 20 iterations (the build then: a run stopped earlier when a buildable lens improved by under 1 percent; the settle rule above replaced that). Round 0 is the lens after the stop is placed and the working distance (the last lens gap, the specimen-side stack held) is refocused, before any polish. The rows were picked by measuring round 0 of all 64 loadable rows with `max_rounds=0`: 17 of 64 are buildable as printed (that count includes JP2010224477-ex2, a finite-conjugate row left unreversed; of the immersion rows only US7889433-ex5 and ex6 are buildable as printed, the others miss the 0.5 mm glass edge at the vignetted rim). Picked: the first dry row; a mid-NA immersion row that fails two limits (US5798869-ex1); a high-NA immersion row (US7486445-ex1, NA 1.4, glass edge -0.19 mm as printed); and the hand-flip reference US6128139-ex2 (EFL 19.9523 as hand-flipped, EPD 9.976, half-angle 3.148 deg here against 3.156 by hand: this build uses atan((FN/2)/f_tube) with the default FN 22 and f_tube 200, the hand flip used the object height 1.1 mm over the paraxial EFL; WFE round 0 0.093 against 0.096).

Neither choice wins everywhere. The free gap fails the high-NA row US7486445-ex1 (the glass rim runs to -11 mm and the lens flares at the front; WFE 6.9 waves at round 8) while the held gap reaches one buildable round (7, WFE 1.51; the other rounds fail the glass edge, 8 is back at 0.49 mm). On US5798869-ex1 it is the other way round: the free gap is buildable from round 3 (stop gap opens to 1.1 mm, WFE 1.10) and the held gap is never buildable (air edge stays below 0, WFE 3.4). On the two dry rows both behave alike and the stop gap stays at its 0.1 mm floor. The shipped lens floats (owner rule), so US7486445-ex1 is dropped at 8 rounds; the held numbers are reported beside it for the owner's decision.

Patent-order WFE (the drawing's first panel) is not comparable with round 0 of the reversed lens when the working distance is off: the patent order keeps the printed object distance and has no refocus. On US6128139-ex2 the printed distance 6.503 mm gives 0.883 waves; 6.553 mm gives 0.142; the reversed round 0 refocuses to 6.561 mm and gives 0.093 (printed distance held: 0.787 at 6.511 mm). A defocus of 0.05 mm at NA 0.25 is about 0.8 waves RMS.

**US11067782-ex1** (dry, NA 0.4, EFL 18, buildable as printed)

FREE front gap, row kept:

| round | WFE (waves) | EFL error | min glass edge (mm) | min air edge (mm) | buildable | stop gap (mm) |
|---|---|---|---|---|---|---|
| 0 | 0.065 | +0.0e+00 | 1.61 | 1.12 | yes | 0.1000 |
| 1 | 0.065 | +3.2e-09 | 1.61 | 1.12 | yes | 0.1000 |

HELD front gap, row kept:

| round | WFE (waves) | EFL error | min glass edge (mm) | min air edge (mm) | buildable | stop gap (mm) |
|---|---|---|---|---|---|---|
| 0 | 0.065 | +0.0e+00 | 1.61 | 1.12 | yes | 0.1000 |
| 1 | 0.060 | +1.1e-09 | 1.62 | 1.12 | yes | 0.1000 |
| 2 | 0.057 | +1.4e-09 | 1.62 | 1.12 | yes | 0.1000 |
| 3 | 0.055 | +5.0e-10 | 1.63 | 1.12 | yes | 0.1000 |
| 4 | 0.054 | +6.9e-10 | 1.63 | 1.12 | yes | 0.1000 |
| 5 | 0.054 | +6.8e-10 | 1.63 | 1.12 | yes | 0.1000 |


**US5798869-ex1** (immersion, NA 1.0, EFL 5.0, NOT buildable as printed (edge glass, edge air))

FREE front gap, row kept:

| round | WFE (waves) | EFL error | min glass edge (mm) | min air edge (mm) | buildable | stop gap (mm) |
|---|---|---|---|---|---|---|
| 0 | 0.195 | +0.0e+00 | 0.34 | -1.07 | no: edge_glass, edge_air | 0.1000 |
| 1 | 1.188 | -2.4e-06 | 0.49 | 0.10 | no: edge_glass, edge_air | 1.1011 |
| 2 | 1.114 | -4.1e-07 | 0.50 | 0.10 | no: edge_glass, edge_air | 1.1042 |
| 3 | 1.102 | +3.1e-07 | 0.50 | 0.10 | yes | 1.1047 |
| 4 | 1.102 | +7.4e-07 | 0.50 | 0.10 | yes | 1.1077 |

HELD front gap, row DROPPED (not buildable after stabilise):

| round | WFE (waves) | EFL error | min glass edge (mm) | min air edge (mm) | buildable | stop gap (mm) |
|---|---|---|---|---|---|---|
| 0 | 0.195 | +0.0e+00 | 0.34 | -1.07 | no: edge_glass, edge_air | 0.1000 |
| 1 | 9.357 | -1.8e-04 | 0.51 | -0.72 | no: edge_air | 0.1000 |
| 2 | 4.816 | +2.1e-05 | 0.51 | -0.50 | no: edge_air | 0.1000 |
| 3 | 4.975 | +1.9e-04 | 0.49 | -0.43 | no: edge_glass, edge_air | 0.1000 |
| 4 | 2.930 | -1.5e-05 | 0.47 | -0.29 | no: edge_glass, edge_air | 0.1000 |
| 5 | 3.149 | -2.0e-05 | 0.48 | -0.26 | no: edge_glass, edge_air | 0.1000 |
| 6 | 3.329 | +9.0e-06 | 0.49 | -0.23 | no: edge_glass, edge_air | 0.1000 |
| 7 | 3.342 | +1.3e-05 | 0.49 | -0.22 | no: edge_glass, edge_air | 0.1000 |
| 8 | 3.360 | +6.2e-06 | 0.50 | -0.21 | no: edge_glass, edge_air | 0.1000 |


**US7486445-ex1** (immersion, NA 1.4, EFL 3.0, high NA, NOT buildable as printed (edge glass))

FREE front gap, row DROPPED (not buildable after stabilise):

| round | WFE (waves) | EFL error | min glass edge (mm) | min air edge (mm) | buildable | stop gap (mm) |
|---|---|---|---|---|---|---|
| 0 | 0.122 | +0.0e+00 | -0.19 | 0.55 | no: edge_glass | 0.1000 |
| 1 | 0.609 | +2.3e-07 | 0.24 | 0.61 | no: edge_glass | 0.1000 |
| 2 | 1.034 | +4.2e-07 | -0.05 | 0.65 | no: edge_glass | 0.1000 |
| 3 | 1.605 | +1.1e-06 | 0.23 | 0.59 | no: edge_glass | 0.1000 |
| 4 | 1.122 | +5.0e-07 | -5.89 | 0.50 | no: edge_glass | 0.1001 |
| 5 | 4.214 | +6.8e-06 | -11.44 | 0.31 | no: edge_glass | 0.1001 |
| 6 | 6.520 | -4.4e-05 | -2.22 | 0.32 | no: edge_glass | 0.1001 |
| 7 | 5.391 | +8.1e-06 | -10.04 | 0.29 | no: edge_glass | 0.1001 |
| 8 | 6.852 | +9.4e-07 | -11.06 | 0.29 | no: edge_glass | 0.1001 |

HELD front gap, row kept:

| round | WFE (waves) | EFL error | min glass edge (mm) | min air edge (mm) | buildable | stop gap (mm) |
|---|---|---|---|---|---|---|
| 0 | 0.122 | +0.0e+00 | -0.19 | 0.55 | no: edge_glass | 0.1000 |
| 1 | 0.261 | +2.2e-06 | -0.20 | 0.63 | no: edge_glass | 0.1000 |
| 2 | 0.392 | +5.5e-08 | -0.97 | 0.44 | no: edge_glass | 0.1000 |
| 3 | 0.330 | +6.8e-08 | 0.11 | 0.47 | no: edge_glass | 0.1000 |
| 4 | 0.590 | +1.3e-07 | -1.20 | 0.40 | no: edge_glass | 0.1000 |
| 5 | 0.577 | +2.1e-07 | -2.14 | 0.40 | no: edge_glass | 0.1000 |
| 6 | 1.780 | +1.2e-06 | 0.43 | 0.49 | no: edge_glass | 0.1000 |
| 7 | 1.513 | +9.6e-07 | 0.55 | 0.46 | yes | 0.1000 |
| 8 | 1.299 | +6.8e-07 | 0.49 | 0.42 | no: edge_glass | 0.1000 |


**US6128139-ex2** (dry, NA 0.25, EFL 19.95, the hand-flip reference, buildable as printed)

FREE front gap, row kept:

| round | WFE (waves) | EFL error | min glass edge (mm) | min air edge (mm) | buildable | stop gap (mm) |
|---|---|---|---|---|---|---|
| 0 | 0.093 | +0.0e+00 | 1.93 | 0.63 | yes | 0.1000 |
| 1 | 0.090 | +5.0e-07 | 1.92 | 0.63 | yes | 0.1000 |
| 2 | 0.089 | +5.2e-08 | 1.92 | 0.63 | yes | 0.1000 |
| 3 | 0.089 | -3.7e-08 | 1.93 | 0.63 | yes | 0.1000 |

HELD front gap, row kept:

| round | WFE (waves) | EFL error | min glass edge (mm) | min air edge (mm) | buildable | stop gap (mm) |
|---|---|---|---|---|---|---|
| 0 | 0.093 | +0.0e+00 | 1.93 | 0.63 | yes | 0.1000 |
| 1 | 0.090 | +4.2e-09 | 1.92 | 0.63 | yes | 0.1000 |
| 2 | 0.089 | +1.7e-09 | 1.92 | 0.63 | yes | 0.1000 |
| 3 | 0.089 | +1.8e-08 | 1.92 | 0.63 | yes | 0.1000 |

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
