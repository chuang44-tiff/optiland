# Build brief: microscope objectives traced from the infinity side (specimen last)

Date: 2026-12-14. Owner rulings (verbatim):
- "ahhhh making specimen last."
- "yes run it. this so we can have angle for field and collindated light in"
- Stop, objectives: "only 2 options 1: inside as the drawing suggests 2: if outside make it
  first surfae and float"; earlier: "put a a stop at the back not on the glass. the diea is
  that external stop (input hole of objective body)"; "no tube lens needed here we assume
  infinity corrected".

Base: HEAD after the floating-stop brief (`2026-12-14-floating-stop-brief.md` + amendment)
is committed. Start only from that tree.

## Why

Objective rows are stored and loaded specimen first (all 85 rows: `orientation: "object
side first"`); the specimen is the object, the output is collimated, and an ideal paraxial
focusing surface (f = tube_lens_efl) is added only so the lens can be scored. Reversed, an
infinity-corrected objective is a lens that takes collimated light in and focuses it on the
specimen, exactly like a camera lens: object at infinity, field as an ANGLE, no ideal
focusing surface. The external stop (the objective body's opening, tube side) becomes the
FIRST surface.

## Changes (gym/src/optivibe_gym)

1. Reverse at load, for classes `microscope-dry` and `microscope-immersion` whose row is
   infinity-corrected (today's `image_at_infinity`; a finite-conjugate objective row, if any,
   is left as is and flagged):
   - surface order reversed; each radius negated; each aspheric coefficient negated (the sag
     changes sign; the conic is unchanged); the medium after each surface becomes the medium
     that was before it; thicknesses re-paired accordingly;
   - the specimen-side media (rows with role `object` / `object_space`: cover glass, immersion
     liquid, working distance) become the LAST gaps before the image; the specimen plane is
     the image surface;
   - object at infinity, `image_at_infinity` false, no `tube_lens_efl` / ideal surface.
2. Spec on the new side:
   - Aperture: entrance-pupil diameter `EPD = 2 * EFL * NA` (Abbe sine condition; NA as
     printed, which already includes the immersion index).
   - Field: half-angle on the infinity side `atan((FN / 2) / f_tube)`, FN the field number
     (default 22) and f_tube the printed tube-lens focal length (default 180). A row whose
     field is printed as a specimen (object) height h uses `atan(h / EFL)`. Record which.
   - Wavelengths as today.
3. Stop (with the floating-stop code): a stated stop inside stays inside (mapped through the
   reversal); otherwise the external stop is a floating plane as the FIRST surface, at least
   CENTER_MIN_AIR_MM (0.1 mm) from the first lens vertex, its gap a polish variable.
4. Write-back: stabilised objective rows are written in the reversed order with
   `orientation: "infinity side first"`; `as_printed` keeps the patent's own order verbatim.
   A reversed row must load as is (no second reversal): the loader keys on `orientation`.
5. Nothing else changes for other classes.

## Checks (oracles independent of the code under test)

- Reversal twice returns the original row exactly (surfaces, radii, asph, media).
- EFL of the reversed lens equals the EFL of the original lens (paraxial, to 1e-9 relative):
  the focal length does not depend on trace direction.
- The reversed lens's image-space NA (marginal ray at the specimen) equals the printed NA to
  1e-3 relative, for a dry and an immersion row.
- The field angle equals `atan(FN / 2 / f_tube)` for a row with no printed field.
- No ideal focusing surface is present in the built optic.
- Mutation-prove each guard (radius sign, asph sign, media shift, EPD formula, stop as first
  surface); restore by sha256 byte snapshot.
- Full gym suite green (headless, `nice -n 19`, `CUDA_VISIBLE_DEVICES=` empty, at most 8
  workers). List every pinned number that moves (old/new/why); tolerances never change.

## PNG gate (owner's golden rule)

Before reporting done, draw 3 objectives (one dry, one immersion, one high-NA) in both
orientations (patent order with today's ideal surface, and reversed) with EFL, NA, field and
WFE in the titles, and the stop marked. Save the PNGs and list their paths; the orchestrator
looks at them and shows the owner before any commit.

## Amendment 1 (owner, 2026-12-15, before the build)

Base is now 636db742 (real aiming + floating stop + amendment 3 committed; 304 passed,
1 skipped).

Owner ruling (verbatim): "for clear stop locations with objective we put them at the stop
location base on patent".

1. Stop source order for objectives (unchanged precedence of the floating-stop code): a stop
   the patent states clearly (table stop row, agreed agy stop re-read, patent text) is placed
   AT THAT LOCATION, mapped through the reversal (a stated distance from a surface keeps its
   distance; "between surfaces i and i+1" maps to the reversed pair). It is treated exactly
   like a stated stop in any other class. Only with no stated stop does the external stop
   become the floating FIRST surface. Record `stop_source` as today. Note: the 12-14 agy
   re-read found no stated stop for any of the 82 microscope rows, so most objectives take the
   first-surface rule; a test with a synthetic stated stop must pin rule 1.
2. Free vs held front gap (from floating-stop amendment 3: a floating front gap froze the
   polish on the f/1.5 singlet; the hand-flipped US6128139-ex2 did not freeze). For every
   objective in the PNG gate, run optimize-mode stabilise twice, front gap free and front gap
   held at its start, and report per round: WFE, EFL error, min glass/air edge, buildable,
   stop gap. Ship the free version (owner rule) and report the held numbers beside it.
3. PNG gate objectives: one dry, one immersion, one high-NA, and at least one of them NOT
   buildable as printed (pick from the data by measuring; say how it was picked). Hand-flip
   reference for checking: US6128139-ex2 flipped gives EFL 19.9523 (same as unflipped),
   EPD 9.976, half-angle 3.156 deg (object height 1.1 mm), WFE 0.096 waves at v = 0.7.
