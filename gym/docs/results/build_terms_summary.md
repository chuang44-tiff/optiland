# Buildability terms: measurement

Lenses: 42 patents, 120 breakage starts (seeds drawn per lens), 120 polished baselines; 2 lens(es) failed.

## CPU seconds per lens and term

| set | n | AOI mean s | AOI max s | sensitivity mean s | sensitivity max s |
|---|---|---|---|---|---|
| patent | 42 | 0.032 | 0.176 | 42.18 | 180.76 |
| start (unpolished) | 120 | 0.055 | 1.727 | 50.34 | 1175.76 |
| polished baseline | 120 | 0.093 | 3.193 | 48.36 | 639.28 |

## Does the patent rank better than the baseline?

The patent's term is 1.0 by definition. It ranks better on a term when the other lens's term is below 1 (strictly, with a 1e-6 tolerance). Raw: the patent's raw metric is lower than the other lens's.

| term | compared with | n | patent better (term) | patent better (raw) | mean term | median term |
|---|---|---|---|---|---|---|
| aoi | unpolished start | 117 | 74 (63%) | 55 (47%) | 0.714 | 0.830 |
| aoi | polished baseline | 117 | 63 (54%) | 55 (47%) | 0.815 | 0.980 |
| sens | unpolished start | 117 | 90 (77%) | 68 (58%) | 0.192 | 0.000 |
| sens | polished baseline | 117 | 89 (76%) | 64 (55%) | 0.221 | 0.000 |

## Saturation of the terms on the polished baselines

| term | n | at 0 | at the 1.2 cap | median |
|---|---|---|---|---|
| aoi | 120 | 12% | 29% | 0.980 |
| sens | 120 | 73% | 6% | 0.000 |

## Correlation of the two terms (Spearman)

- AOI term vs sensitivity term, starts and baselines (patents excluded): rho = 0.463 (n = 240)
- same, polished baselines only: rho = 0.357 (n = 120)

## AOI load against track ratio and agreement

Track ratio = polished track / patent track (the 1.10 cap and the agreement term are meant to stop low AOI being bought with a longer lens).

| set | AOI rms vs track ratio (rho) | AOI rms vs agreement (rho) | n | mean AOI rms deg | mean track ratio | mean agreement |
|---|---|---|---|---|---|---|
| baseline | -0.270 | 0.238 | 111 | 39.97 | 1.012 | 0.673 |
| start | 0.168 | -0.013 | 100 | 35.61 | 0.995 | 0.734 |

Patent mean AOI rms: 29.73 deg.

## Failed lenses

- US6384987-ex1: ValueError('math domain error')
- US6384987-ex2: ValueError('math domain error')
