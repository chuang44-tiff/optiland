# Side measurements for the 0-0d items (2026-12-11, 42-row camera_mtf set)

Taken with `edge_thicknesses()` (optiland's `edge_thickness` operand at the clear
semi-apertures of the unvignetted rim rays: on-axis marginal plus full-field upper and
lower rim rays) and the measurement cache of `measure_build_terms.py`.

## Raw patent lenses (before any polish)

- 5 of 42 have no rim data (a rim ray fails to trace): no edge operands for them.
- Glass rim thickness < 0: 24 of 42 lenses (worst -12.6 mm).
- Internal air-gap rim thickness < 0: 14 of the 37 lenses that have an internal air gap
  (worst -4.7 mm).
- Reading: unvignetted rim rays over-state the clear aperture of patent lenses, which are
  designed with vignetting, so "edge >= 0" as defined is violated by the reference
  lenses themselves.

## After the short polish (cache, all polished lenses of the run)

- 200 polished lenses, 124 with rim data: glass rim < 0 in 60 (worst -16.7 mm), air rim
  < 0 in 45 (worst -10.9 mm). The soft operands leave large residual violations.

## Effect of the edge operands on the polished reference (14 patents, with vs without)

Polished RMS wavefront of the reference lens, waves (with operands / without):
US5139342-ex1 7.90 / 4.51, US8305692-ex3 1.58 / 0.66, US4770516-ex1 1.38 / 1.56,
US10754169-ex2 4.18 / 1.31, US9164261-ex2 0.118 / 0.051, US4241983-ex1 30.7 / 0.057,
US6580568-ex3 1.14 / 0.45, US4213674-ex1 0.046 / 0.096, US20140334020-ex2 = US9164261-ex2 (same lens), four others equal (no rim data or
no violation). US6384987-ex2 did not trace at all with the operands (and ex1 likewise);
`measure()` now retries without them.

## Track

Polished patent track over raw patent track (`_track`, the cap's denominator is the raw
patent): min 0.998, median 1.001, max 1.100 (the cap).

## Cost of the sensitivity term (CPU s per lens, mean / max)

Patent 42 / 181, unpolished start 50 / 1176, polished baseline 48 / 639. A 25-surface
retrofocus lens takes 10+ minutes per evaluation; too slow for the training reward as it
stands.
