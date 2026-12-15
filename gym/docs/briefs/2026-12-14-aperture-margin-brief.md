# Build brief: clipping-aperture margin 0.5 % for real ray aiming

Date: 2026-12-14. Owner ruling: "yes add." (to: add a 0.5 % margin to the clear rims
when they are used as clipping apertures).

Base: HEAD plus the UNCOMMITTED real-ray-aiming work in the tree
(brief 2026-12-14-real-ray-aiming-brief.md). Build on it; do not revert it.

## Problem (measured)

With robust aiming, `test_real_nikon_gauss_row_passes_the_camera_mtf_gate[0.5]` and
`[0.7]` fail ("camera MTF gate: MTF trace failed: ValueError", US4234242-ex1). The clear
rims are derived from rays traced on the unclipped lens; re-traced on the clipped lens the
same on-axis rim ray lands 0.005-0.017 mm (0.05-0.15 %) beyond them on surfaces 1, 2,
4-8, 10, 11 and is clipped by its own aperture.

## Change

`gym/src/optivibe_gym/to_optiland.py`: `APERTURE_MARGIN = 1e-6` -> `5e-3`, and its comment
says why (aimer re-trace lands up to 0.15 % past the derived rim; 0.5 % is about 3x that).
It only widens the clipping `RadialAperture`; `set_semi_aperture` (what edge thickness
reads) stays at the exact clear rim. Nothing else changes.

## Done when

- The two Nikon tests pass; mutation: margin back to 1e-6 -> they go red (restore by sha256).
- The full gym suite is green and no test pinning edge thickness moves (if any pinned
  number moves, list it with old/new and why; tolerances never change).
- Headless, `nice -n 19`, `CUDA_VISIBLE_DEVICES=` empty, at most 8 workers. Do not commit.
