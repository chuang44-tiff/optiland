# Clear apertures and vignetting: measurements (2026-12-11)

Made with `gym/scripts/measure_clear_apertures.py`. Rows were read as JSON from the
staged set and the pipeline `pass2` folders; no row data is copied here. `none` is
the new optiland with nothing clipped (no apertures); `1.0`, `0.7`, `0.5` are
`vignetting` values.

Staged set: 112 rows. Drop pool: 215 paraxial-pass rows (103 of them also in the staged set).

**Subset.** The run was stopped at a deadline (CPU limit). Only rows with all four values
measured are in the yield tables: 112 of 112 staged rows and 172 of 215 pool rows; the other pool rows (all pool-only; the run did not reach them before the deadline) are unmeasured.

## 1a. Stabilise yield, staged set

Rows dropped for unstructured aspheres (from `notes.jsonl`) are counted as dropped at every value.

| class | rows | kept v=none | kept v=1 | kept v=0.7 | kept v=0.5 |
|---|---|---|---|---|---|
| double-gauss | 1 | 1 | 1 | 1 | 1 |
| macro | 29 | 29 | 29 | 29 | 29 |
| phone | 6 | 6 | 6 | 6 | 6 |
| retrofocus | 30 | 30 | 30 | 30 | 30 |
| singlet-doublet | 2 | 2 | 2 | 2 | 2 |
| telephoto | 41 | 41 | 41 | 41 | 41 |
| tessar | 2 | 2 | 2 | 2 | 2 |
| triplet | 1 | 1 | 1 | 1 | 1 |
| ALL | 112 | 112 | 112 | 112 | 112 |

Drop reasons (rows dropped, by reason):

| reason | v=none | v=1 | v=0.7 | v=0.5 |
|---|---|---|---|---|

## 1b. Stabilise yield, drop pool

| class | rows | kept v=none | kept v=1 | kept v=0.7 | kept v=0.5 |
|---|---|---|---|---|---|
| double-gauss | 5 | 2 | 2 | 2 | 2 |
| macro | 49 | 31 | 32 | 32 | 32 |
| phone | 50 | 8 | 8 | 12 | 12 |
| retrofocus | 29 | 29 | 29 | 29 | 29 |
| singlet-doublet | 1 | 1 | 1 | 1 | 1 |
| telephoto | 38 | 38 | 38 | 38 | 38 |
| ALL | 172 | 109 | 110 | 114 | 114 |

Drop reasons (rows dropped, by reason):

| reason | v=none | v=1 | v=0.7 | v=0.5 |
|---|---|---|---|---|
| camera MTF gate: MTF below threshold | 19 | 23 | 19 | 18 |
| load: field not stated | 17 | 17 | 17 | 17 |
| camera MTF gate: trace failed (ValueError) | 8 | 6 | 6 | 7 |
| load: glass off the glass line (surface: nd/vd) ['#: #/#'] | 4 | 4 | 4 | 4 |
| trace: no stop position traces (non-finite) | 0 | 5 | 5 | 5 |
| load: aperture not stated | 3 | 3 | 3 | 3 |
| load: unsupported index line 'other' | 3 | 3 | 3 | 3 |
| trace: exit pupil at infinity: the wavefront scorer cannot s | 5 | 0 | 0 | 0 |
| load: s#: glass without an index: {'name': 'Object', 'nd': N | 1 | 1 | 1 | 1 |
| error: ValueError | 3 | 0 | 0 | 0 |

Notes on the reasons. (i) Five rows drop as `trace: exit pupil at infinity` at `none`
and as `trace: no stop position traces (non-finite)` at 1.0, 0.7 and 0.5: the same rows
relabelled, because `_wfe_total` turns a ValueError into inf when apertures are on.
(ii) Three rows end as `error: ValueError` at `none` (an unhandled exception in the
stop scan); with apertures they reach the MTF gate and fail or pass there. (iii) The
Nikon double-Gauss and the 25 degree test lens fail the MTF gate at HEAD and pass at
`none` with the optiland fix alone: the optiland bug, not the missing apertures.

**Gap in the rule: even 1.0 clips.** At 1.0 the stabilise wavefront of 10 of 110 staged
rows moves by more than 5%, so the apertures are not today's unclipped trace. Checked on
three of those rows: the zero-intensity pupil samples are almost all skew rays (px != 0)
at full field and 0.7 field. The rule only uses meridional rays at axis and full field,
and `RadialAperture` clips on radius, so skew rays (and the 0.7 field) exceed the derived
heights on surfaces far from the stop. Left as the brief states it.

## 1c. Surfaces left without an aperture (a rule ray failed to trace)

| value | kept rows | kept rows with at least one surface without aperture | surfaces without aperture |
|---|---|---|---|
| 1 | 119 | 13 | 167 |
| 0.7 | 123 | 7 | 73 |
| 0.5 | 123 | 3 | 26 |

## 2. Patent wavefront change with the apertures on (staged set)

Rows whose RMS wavefront moves by more than 5% against the unclipped value.

| value | stabilise WFE (rows compared / changed >5%) | unpolished scoring WFE (rows compared / changed >5%) |
|---|---|---|
| 1 | 110 / 10 | 110 / 11 |
| 0.7 | 108 / 104 | 108 / 104 |
| 0.5 | 108 / 105 | 108 / 105 |

## 3. Edge minima of the raw patent lenses, staged set

| value | patents | glass rim < 0 | air rim < 0 | no rim data (glass) |
|---|---|---|---|---|
| flag off (today) | 112 | 53 | 41 | 41 |
| 1 | 112 | 53 | 41 | 41 |
| 0.7 | 112 | 26 | 26 | 22 |
| 0.5 | 112 | 6 | 14 | 17 |

## 3b. Same, on the live camera_mtf set

| value | patents | glass rim < 0 | air rim < 0 | no rim data (glass) |
|---|---|---|---|---|
| flag off (today) | 42 | 21 | 13 | 16 |
| 1 | 42 | 21 | 13 | 16 |
| 0.7 | 42 | 8 | 8 | 9 |
| 0.5 | 42 | 2 | 5 | 9 |

The flag-off row (21 / 13 / 16) is byte-identical between the HEAD code and this
change. It differs from `edge_and_track_notes.md` (24 / 14 / 5), so that difference
predates this change and is unexplained here.

## 4. Pupil rays that today's `_wfe` drops silently (staged set, nothing clipped)

112 designs traced (gaussian-quadrature pupil, 6 rings, 3 fields x wavelengths).

| share of rays lost | rows with the worst (field, wavelength) above it | rows with the mean over (field, wavelength) above it |
|---|---|---|
| > 0% | 8 | 8 |
| > 1% | 8 | 4 |
| > 5% | 4 | 2 |
| > 10% | 3 | 0 |
| > 25% | 1 | 0 |

Weighted by the quadrature weights: worst point above 5%: 3, mean above 5%: 2.

