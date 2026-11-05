# Provenance: `optiland/tolerancing/analytic.py`

## Lineage — public literature

This module implements the classical second-moment / root-sum-square family of
tolerance analysis and its response-surface fitting companion:

- Second-moment tolerance propagation: E. A. Koch, "Statistical tolerancing"
  line of work (1978).
- Tolerance synthesis by response-surface fitting: L. W. Adams (1986).
- Quantile reporting as nominal ± k·sigma: standard normal-quantile practice.
- The yield estimate uses the central limit theorem, Φ((L − M)/S); the model
  defines the S = 0 branch exactly (a provably-passing criterion yields exactly
  1.0; a provably-failing one exactly 0.0 — derived and pinned here).

Every algorithm above is published mathematics. The implementation is native to
this repository: written against a test-pinned specification, with all numeric
constants traceable to that specification.

## Dated derivation chain (this repository)

- 2026-11-02 — Specification frozen (66 requirements covering the model class,
  refusal taxonomy, numerical conventions, and the paired-validation design).
- 2026-11-02 — Test-first contract committed (every acceptance test named 1:1
  against a requirement-matrix row, before the engine existed).
- 2026-11-02/04 — Engine implemented against the frozen tests; one panel-window
  re-pick executed as a documented change-request with attached measurements
  (validation-panel acceptance is governed by band gates, never by moving
  thresholds).
- 2026-11-04 — Increment audits passed; backend-portability leg added
  (numpy and torch).
- 2026-11-05 — Documentation and gallery notebook authored.

## Validation posture

All acceptance numbers are produced inside this repository against this
repository's own code and samples: `Edmund_49_847` and `ReverseTelephoto` from
`optiland/samples/`, a seeded `MonteCarlo` from this repository's own tolerancing
lane as the paired reference estimator; hand-computable worked examples live in
the module docstrings and their float pins in the test suite. Shared per-term random
streams make the comparison measure model bias rather than sampling luck. No third-party
output tables are vendored anywhere in these commits.

## Negatives list

- No machine-code inspection and no debugger instrumentation were used in
  producing this module.
- No proprietary text or code was copied into this module or its tests.
- Validation is only against this repository's own outputs and samples.
- The module adds no new dependencies and touches no existing behavior.
