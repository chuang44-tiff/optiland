# Build brief: edge thickness with each face at its own rim (gym side)

Date: 2026-12-14. Owner ruling (verbatim): "yes do the gym side fix then rerun the survey."
Lane: lean (brief -> td-coder -> orchestrator reruns tests + one mutation per guard -> Codex audit).
optiland is NOT changed by this brief.

## Problem (measured)

optiland's `LensOperand.edge_thickness(optic, k)` evaluates BOTH faces of a gap at
`H = max(h_k, h_k+1)`, the larger of the two semi-apertures. When the smaller face
cannot reach `H` (a sphere with |R| < H, or a conic with (1+k)c^2H^2 > 1) its sag is
`sqrt(negative)` = NaN, the minimum edge of that kind becomes NaN, and stabilise drops
the lens as "not buildable".

Probe, US10126534-ex2 (stop at lens surface 17, clear apertures at vignetting 0.7):
lens surface 0 is glass, R = 8.228, rim 4.983; surface 1 is R = 3.435, rim 3.237.
optiland evaluates surface 1 at r = 4.983 > 3.435 -> NaN. Every other edge of the lens is
finite and positive, and its stabilised WFE is 0.088 waves. 10 of the 39 lenses in the
conic survey are dropped this way.

A real lens has a flat land outside each face's clear aperture, so the sag of a face
beyond its own rim is not the glass surface.

## Rule

For a gap between lens surfaces k and k+1 with clear rims h_k and h_k+1:

    edge_k = t_k - sag_k(h_k) + sag_k+1(h_k+1)

That is, each face is evaluated at its OWN rim (the flat land carries it outward). Where
the two rims are equal this equals optiland's value. If a face's sag is NaN at its own
rim, the edge stays NaN (a genuine failure, still not buildable).

## Changes (gym/src/optivibe_gym only)

1. `ScoreConfig.edge_own_rim: bool = False`, appended as the LAST field. `measure_key`
   omits it when False, exactly as `vary_asphere` does, so every default key is
   byte-identical.
2. `edge_thicknesses(design, cfg)`: when `cfg.edge_own_rim`, compute each edge with the
   rule above, using the semi-apertures `_set_rim_apertures` already set and the surface
   geometry's own `sag`. Otherwise unchanged (optiland's operand).
3. `_build_problem`: when `cfg.edge_own_rim`, the edge operands are a gym-registered
   operand (e.g. `optivibe_edge_own_rim`, registered the way `optivibe_track` is) with the
   same `min_val=0.0`, weight and surface numbers; otherwise unchanged `"edge_thickness"`.
   Numerics through `optiland.backend as be`, like the track operand.
4. `stabilise.py`, optimize mode only: the polish config, the buildable check and
   `edges_before` / `edges_after` all use `edge_own_rim=True`. Default (non-optimize)
   stabilise is unchanged, byte for byte.
5. `gym/docs/stabilise.md`: one short paragraph stating the rule and why (the probe above).

## Tests (new, in gym/tests/; each guard mutation-proven)

- Synthetic meniscus with the probe's numbers (front R 8.228 rim 4.983, back R 3.435 rim
  3.237, centre t chosen): flag on gives a finite edge equal to
  `t - (R1 - sqrt(R1^2 - h1^2)) + (R2 - sqrt(R2^2 - h2^2))`, computed in the test from the
  sphere-sag formula (independent oracle, not optiland's sag). Flag off is still NaN (pins
  the default).
- Equal rims: flag on equals optiland's `edge_thickness` to 1e-12.
- A face NaN at its own rim stays NaN with the flag on.
- `_build_problem` with the flag on installs the gym operand and not `"edge_thickness"`;
  with it off, the reverse.
- `measure_key` is unchanged at default; it differs when the flag is on.
- stabilise optimize passes `edge_own_rim=True` to the polish and to the buildable check.

The two field-list pins, `gym/tests/test_buildability.py:373` and
`gym/tests/test_clear_apertures.py:158`, list ScoreConfig's fields. Extend them with
`vary_asphere` and `edge_own_rim` (extending the pinned set, not loosening it). If that
edit is denied, stop and report; do not work around it.

## Done when

`PYTHONPATH=gym/src .venv/bin/python -m pytest gym/tests -q` is fully green (headless env),
default-mode byte identity is shown with a cmp against a HEAD-built output as before, and
the report lists every mutation (file:line, change, test that went red).
CPU: `nice -n 19`, `CUDA_VISIBLE_DEVICES=` empty; a conic survey is using most cores.
