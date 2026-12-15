# Build brief: real (robust) ray aiming for every lens

Date: 2026-12-14. Owner rulings (verbatim):
- "no use ray aiming for all this is the only proper way"
- "that Ex3 lens is the reason why. We need to do ray raiming first then optimize/stablize"

Approved plan (owner "yes" to the 6-point plan, 2026-12-14): robust aiming on every lens,
no paraxial fallback; a pupil ray that cannot be aimed is vignetted; a field whose chief
ray cannot be aimed fails the lens; every gym score changes, and the re-pinned tests are
listed for the owner before any commit. Tolerances are never loosened.

Base: the gym code after the no-refocus / edge-minimum brief
(`2026-12-14-stabilise-no-refocus-edge-min-brief.md`) lands. Start only from that tree.

## Why (measured)

`to_optic` (to_optiland.py:191-195) uses optiland's paraxial aiming and switches to
robust only when a chief ray fails to trace at all. On wide-field lenses the chief ray
traces, so paraxial aiming stays on and the traced beam misses the real stop:

- US8000035-ex3 (retrofocus, half-field 41.2 deg), full field: chief ray crosses the stop
  at -1.64 mm instead of 0; rim rays at +9.3 / -12.1 mm instead of +-16.62. Robust: 0 and
  +-16.62 exactly.
- US7663816-ex3 (half-field 31.6 deg): robust aims the chief and upper rim rays at every
  field; the lower rim ray (pupil -1) fails to converge from field 0.9 up, with robust and
  with iterative aiming (60 iterations): that ray does not exist in the real lens.
- WFE (waves, clear rims v=0.7) paraxial -> robust: US7663816-ex3 3.15 -> 4.45;
  US8000035-ex3 2.30 -> 3.60 (unclipped full field: 2.8 -> 145-364).
- Probe of the gym code under robust aiming: `_wfe`, `clear_apertures` at v=0.7 and
  `camera_mtf` return finite values (unaimable rays are dropped); `rim_heights` raises
  `ValueError: RobustRayAimer: every ray failed to converge` on US7663816-ex3.
- Cost: one stabilise-style measurement went from 3-4 s to 15-25 s.

## Changes (gym/src/optivibe_gym)

1. `to_optic` always sets robust aiming (`lens.ray_tracer.set_aiming("robust")`) before
   clear apertures are set, exactly where the fallback is today. Remove the
   paraxial-first path and `_chief_rays_trace`'s role as the switch (keep the function
   only if something else uses it).
2. Unaimable rays are vignetted, never fatal, wherever the gym traces single rays
   (`raydata._ray`, `rim_heights`, `clear_apertures`, AOI/ray-table helpers): a
   ValueError from the aimer (or a non-finite ray) gives NaN heights for that ray, and the
   surface heights come from the rays that trace. `rim_heights` must not raise for a lens
   whose chief rays aim.
3. A field whose CHIEF ray cannot be aimed fails the lens: one shared check (e.g.
   `chief_rays_aim(optic) -> bool` over the field points the gym uses). Stabilise drops
   the row with reason "chief ray cannot be aimed at field <hy>"; scoring/measure treats
   the design as not traceable (the existing failure path for an untraceable lens).
4. No other behaviour changes. Optimizer, operands, gates and thresholds stay as they are.

## Tests

- New: the US8000035-ex3-style check on a small synthetic wide-field lens built in the
  test (not a patent row): with the change, the full-field chief ray crosses the stop at 0
  (|y| < 1e-6) and the rim rays at +-the axial stop height; on the parent code they do not.
  Mutation: set paraxial aiming in `to_optic` -> red.
- New: a lens whose lower rim ray cannot be aimed at full field: `rim_heights` and
  `clear_apertures` return finite heights (that ray vignetted); mutation: re-raise -> red.
- New: a lens whose chief ray cannot be aimed is dropped by stabilise with the reason
  above; mutation: skip the check -> red.
- Existing tests whose pinned numbers move because the beam is now the real one: update
  the expected values (never the tolerance), and list each one in the report with old and
  new value and why it moved. `test_wide_field_chief_ray_falls_back_to_robust_aiming`
  becomes "robust aiming is always on".

Full gym suite green, headless, `nice -n 19`, `CUDA_VISIBLE_DEVICES=` empty, at most 6
workers. Default stabilise is NOT expected to be byte-identical any more (owner-approved);
instead report default-mode output before/after on two real rows (WFE and stop), so the
size of the change is visible. Update `gym/docs/stabilise.md` (one paragraph, with the
owner quotes) and the docstrings that say "paraxial".
