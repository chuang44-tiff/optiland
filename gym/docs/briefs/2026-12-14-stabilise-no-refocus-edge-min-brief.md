# Build brief: stabilise optimize mode -- no MTF refocus, real edge minimums

Date: 2026-12-14. Base: commit adf1f33e. Owner rulings (verbatim):
- "yeah MTF refocusing is not really need."
- Edge minimums (glass edge >= 0.5 mm, air edge >= 0.1 mm, centre air gap >= 0.1 mm,
  at the clear rim): "2: yes we can do that this is a good choice".

Both changes are OPTIMIZE MODE ONLY. Default (non-optimize) stabilise stays
byte-identical, and default `ScoreConfig` scoring and `measure_key` stay unchanged.

## Evidence (five-class demo, gym code as committed in adf1f33e)

`camera_mtf` searches a focus shift for its MTF merit, and stabilise writes that shift
into the last gap. The written lens is then worse than the chosen candidate:
retrofocus US8000035-ex3 wfe_chosen 6.54 -> wfe_after 13.05 waves (shift -0.483 mm);
double-Gauss US5139342-ex1 2.854 -> 3.131; telephoto US20020048092-ex1 1.381 -> 1.547.
Edges that pass today: phone US10761296-ex1 min air edge 0.013 mm; US8000035-ex3 min
glass edge 0.093 mm; US7663816-ex3 centre air gap 0.027 mm.

## 1. No MTF refocus (optimize mode)

- The written lens is the keep-best candidate at its own focus (its refocused last gap
  from the WFE refocus, as chosen). No MTF focus shift is added.
- The camera MTF gate is evaluated ON THAT LENS without a focus search: add a way for
  `camera_mtf` to measure at shift 0 only (e.g. `refocus: bool = True` keyword; the
  default keeps today's behaviour for default mode). Report `focus_shift` as 0.0 or
  omit it; the report must not suggest a shift was applied.
- `wfe_after` then equals the written lens's WFE (it should equal `wfe_chosen`; keep the
  re-trace from the audit fix as the check).

## 2. Edge and centre minimums (optimize mode)

New `ScoreConfig` fields, appended last, defaults that keep today's behaviour, omitted
from `measure_key` at their defaults (as `vary_asphere`/`edge_own_rim` are):
`edge_min_glass: float = 0.0`, `edge_min_air: float = 0.0`, `center_min_air: float = 0.0`.
Optimize-mode stabilise sets them to 0.5, 0.1, 0.1 (mm, lens units; constants at the
top of stabilise.py).

- Polish: the edge operands use `min_val = edge_min_glass` for glass pairs and
  `edge_min_air` for air pairs (today both 0.0). Air thickness variables get
  `min_val = min(center_min_air, s.thickness)` (the same pattern glass uses with
  `glass_t_min`), so a gap already below the minimum may stay but not shrink.
- Buildable (`_violation`): glass edge >= edge_min_glass, air edge >= edge_min_air,
  internal centre air gap >= center_min_air, each with the existing EDGE_TOLERANCE_MM.
  Centre glass keeps its `glass_t_min` rule. The drop reason stays "not buildable after
  stabilise"; `closest` reports which limit failed.
- The last thickness (image distance) is not an internal gap and is not limited.

## Tests (each guard mutation-proven; restore by sha256 snapshot)

- Optimize mode writes no MTF focus shift: a stub `camera_mtf` that would return a
  nonzero shift does not change the written last thickness; `wfe_after == wfe_chosen`.
- The MTF gate in optimize mode is called with no refocus.
- A candidate with glass edge 0.3 mm (> 0) is NOT buildable; 0.6 mm is. Same for air
  edge 0.05 / 0.15 and centre air 0.05 / 0.15.
- The polish installs edge operands with min_val 0.5 (glass) / 0.1 (air) and air
  thickness min_val 0.1 in optimize mode, and 0.0 at the defaults.
- `measure_key` unchanged at defaults; field-order pins extended (not loosened).
- Default stabilise byte-identical on two real rows (cmp), as before.

Full gym suite green: `PYTHONPATH=gym/src .venv/bin/python -m pytest gym/tests -q`
(headless, `nice -n 19`, `CUDA_VISIBLE_DEVICES=` empty, at most 6 workers).
Update `gym/docs/stabilise.md` for both rules with the owner quotes above.
