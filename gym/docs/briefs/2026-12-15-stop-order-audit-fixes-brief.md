# Brief: fixes for the stop-order audit (commit 9000893d), as the optical engineer agreed them (2026-12-15)

Owner, 2026-12-15: "fix them. But make sure the fable otpical engineers agrees". Sources:
- the Codex audit, `scratchpad/audit-9000893d.md`;
- the Fable optics-auditor review, `scratchpad/optics-review-9000893d.md`. It agreed with all 7 findings, changing 1, 2, 3 and 6, and added M1 to M3.

Lane: small fix. Brief, then td-coder, then the orchestrator reruns the tests and one mutation per fix. Scope:
`gym/src/optivibe_gym/stabilise.py` (plus `table_parser.py` only if the stop-text parser lives there),
`gym/docs/stabilise.md`, and `gym/tests/`. Change no placement rule beyond what is written here.

## Fixes

1. **"X mm behind surface N" for the last surface N.**
   - Parse it to a reading `between [N, "image"]` that carries the distance, so the existing behind-the-last-lens branch of `resolve_stop_reading` places it.
   - The text must then win over a drawn stop. (Codex's failing input: four surfaces, text "1.5 mm behind surface 4", a drawn stop between 2 and 3. The result must be `('behind', 3, 1.5)`.)
   - Leave the mirror case ("in front of surface 1") alone, and note it in `stabilise.md`.
2. **Afocal back focal point.** In `back_focal_placement`, treat `abs(u) * L < 0.1 * abs(y)` as "never crosses", where `L` is the first-to-last lens vertex length. That means a focal point more than 10 lens lengths behind.
   - It falls back to the old external stop and adds the flag `stop: back focal point at infinity (afocal)`.
   - Test it with Codex's input: R +10, t 3, n 1.5, R +9.
3. **Rim clearance after the move.** In `clear_of_rims` (or its caller), after moving the plane, re-derive the rims with the plane at its new place and re-check.
   - Allow at most 2 extra passes, stopping when a move is under 1e-3 mm.
   - If it has not settled, keep the last position and add the flag `stop: plane cannot clear the lens rims`. Never drop the row.
   - Test with a position-dependent aperture provider, as Codex did.
4. **Quadratic asphere in the focal trace.** Use `c_eff = 1/R + 2*A2` (with `1/R = 0` for a flat surface). This matches `_sag` and the even asphere in `to_optiland`.
   - If a surface has an r^1 term, return None: there is no paraxial power, so it falls back.
   - Test: R inf, `asph={2: 0.05}`, t 1, n 1.5, flat exit. Expect 19.333333 mm.
5. **Sag roundoff.** In `_sag`, clamp a radicand in [-1e-12, 0) to 0.
   - Test: R +5, k 0, semi-diameter 5, external stop. Expect a placement of 5.1 mm, not the flag.
6. **No distances from drawings.** Patent drawings are not to scale. Where the `stop_vision` entry is read (not inside `reread_reading`), drop `distance_mm` / `distance_from_surface`, so drawn and chief-ray planes always start at the midpoint.
   - Text re-read distances must keep working; test both.
7. **Test oracle.** In `test_objective_reverse.py`, the expected focal distance becomes the hand-computed `14.74491070` mm (approx 1e-6), not `back_focal_placement(...)`.

## Report-only additions (the engineer's findings the audit missed; no placement change)

- **M1.** When the source is `class rule (back focal point)`:
  - record `stop_bfp_offset_mm`, the axial distance from the plane to the paraxial focal point;
  - record `stop_telecentric_deg`, the paraxial chief-ray angle at the specimen with the plane where it is;
  - flag rows over 2 deg with `stop: back focal point not reachable (N.N deg off telecentric)`.

  The owner rules on these at the PNG review.
- **M3.** When rim clearance moves a STATED distance, record `stop_distance_printed_mm` next to the start value.

## Tests and proof

- One test per fix above. Each must use an independent expected value, never one produced by the code under test.
- One mutation per fix, run by the orchestrator:
  - drop the "behind" parse;
  - remove the afocal guard;
  - remove the re-check pass;
  - drop the `2*A2` term;
  - remove the clamp;
  - keep the vision distance;
  - (M1) remove the flag threshold.
- The full gym suite stays green (baseline: 345 passed, 1 skipped). No tolerance is loosened.
