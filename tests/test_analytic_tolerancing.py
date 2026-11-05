"""I2 contract tests for AnalyticTolerancing (RED until analytic.py lands).

Unit / guardrail / refusal leg of the REQ-055 matrix (AT:: rows); test names match the
SPEC-FROZEN REQ-055 matrix ids so the gate can find rows by name.

The module under test does not exist yet: every test that needs it imports it INSIDE
the test body (or via the _analytic helper below), so each test goes red on its own with
ModuleNotFoundError while the module-free rows (REQ-032 comparator, REQ-040 ring count,
REQ-062(c) stability bound) stay green.
"""

from __future__ import annotations

import math
from fractions import Fraction

import pytest

import optiland._instrument as instrument
from optiland.distribution import HexagonalDistribution
from optiland.optic import Optic
from optiland.optimization.variable import Variable
from optiland.tolerancing import Tolerancing
from optiland.tolerancing.perturbation import (
    BaseSampler,
    DistributionSampler,
    RangeSampler,
    ScalarSampler,
)

# ---------------------------------------------------------------------------
# REQ-032 fixture comparator (rel=1e-9, abs=1e-15); REQ-057 literal pins.
# ---------------------------------------------------------------------------
REL_TOL = 1e-9
ABS_TOL = 1e-15


def _close(actual, expected):
    """REQ-032 comparator for the hand-derived Appendix A fixtures."""
    return math.isclose(actual, expected, rel_tol=REL_TOL, abs_tol=ABS_TOL)


def _assert_close(actual, expected):
    assert _close(actual, expected), f"expected {expected!r}, got {actual!r}"


def _analytic():
    """Import the module under test; ModuleNotFoundError until the code lane lands."""
    from optiland.tolerancing import AnalyticTolerancing, AnalyticTolerancingError

    return AnalyticTolerancing, AnalyticTolerancingError


GOLDEN = 1  # REQ-051 rev3 golden seed S; per-term rule S_i = S + i (REQ-016 rev3)


def _criterion(at, optic, hy=0.0):
    """REQ-033 criterion registration: explicit target, distribution OBJECT at 6
    rings (127 rays), single numeric wavelength, nan_policy propagate."""
    dist = HexagonalDistribution()
    dist.generate_points(6)
    at.add_operand(
        "rms_spot_size",
        input_data={
            "optic": optic,
            "surface_number": -1,
            "Hx": 0.0,
            "Hy": hy,
            "num_rays": 6,
            "wavelength": 0.5876,
            "distribution": dist,
            "nan_policy": "propagate",
        },
        target=0.0,
    )


def _edmund_panel(AnalyticTolerancing, terms, hy=0.0):
    """AnalyticTolerancing on Edmund_49_847 with uniform terms; terms are
    (variable_type, variable kwargs, window half-width) tuples."""
    from optiland.samples.simple import Edmund_49_847

    optic = Edmund_49_847()
    at = AnalyticTolerancing(optic)
    for variable_type, kwargs, half_width in terms:
        nominal = float(Variable(optic, variable_type, **kwargs).variable.get_value())
        sampler = DistributionSampler(
            "uniform", low=nominal - half_width, high=nominal + half_width
        )
        at.add_perturbation(variable_type, sampler, **kwargs)
    _criterion(at, optic, hy=hy)
    return at


class _FakeEvaluate:
    """Synthetic criterion evaluator driving the fit algebra with ZERO traces.

    REQ-001/REQ-034 pin Tolerancing.evaluate() (optiland/tolerancing/core.py:164)
    as the criterion seam; assigning this object to the instance attribute shadows
    that method. The response is keyed on the current offsets of the registered
    terms: all-zero offsets (nominal, echo re-read) return 0.0; exactly one term
    offset (REQ-030 single-term stencil) delegates to the sign-based response.
    """

    def __init__(self, at, response):
        self.perturbations = at.perturbations
        self.nominals = [
            float(p.variable.variable.get_value()) for p in at.perturbations
        ]
        self.response = response

    def __call__(self):
        offsets = []
        for perturbation, nominal in zip(
            self.perturbations, self.nominals, strict=True
        ):
            current = float(perturbation.variable.variable.get_value())
            offsets.append(current - nominal)
        if not any(offsets):
            return [0.0]
        assert sum(1 for off in offsets if off != 0.0) == 1, (
            f"REQ-030: expected a single-term stencil offset, got {offsets}"
        )
        return [self.response(offsets)]


def _fake(at, response):
    """Install a _FakeEvaluate on the instance; returns the fake (trace-free)."""
    fake = _FakeEvaluate(at, response)
    at.evaluate = fake
    return fake


def _w4_panel(AnalyticTolerancing):
    """W4 panel [REQ-022]: two identical W1 symmetric terms (conic surfaces 1 and
    2, x0 = 0.0 exact, uniform ±0.1), d- = 0.004, d+ = 0.006, C_nom = 0.0."""
    at = _edmund_panel(
        AnalyticTolerancing,
        [("conic", {"surface_number": 1}, 0.1), ("conic", {"surface_number": 2}, 0.1)],
    )
    _fake(
        at,
        lambda offs: 0.004 if next(off for off in offs if off != 0.0) < 0 else 0.006,
    )
    return at


def _tir_singlet():
    """TIR NaN-optic pattern from tests/test_operand.py:330-346 (issue #396):
    rms_spot_size propagates NaN through the stencil (REQ-044 G3)."""
    lens = Optic()
    lens.surfaces.add(index=0, thickness=10)
    lens.surfaces.add(
        index=1, thickness=7, radius=20.0, is_stop=True, material="N-SF11"
    )
    lens.surfaces.add(index=2, thickness=23.0)
    lens.surfaces.add(index=3)
    lens.set_aperture(aperture_type="EPD", value=20)
    lens.fields.set_type(field_type="angle")
    lens.fields.add(y=0)
    lens.wavelengths.add(value=0.55, is_primary=True)
    return lens


def _v1_offset_mv(n1, n2, n3, n4, a2, b1, x0, c0=0.0):
    """REQ-021 FORBIDDEN v1 absolute-x re-expansion, implemented harness-side for
    the asserted contrast: p1 = B1 - 2*A2*x0, p0 = A2*x0^2 - B1*x0 + C0 fed with
    raw-about-0 moments. Never a library path (REQ-062(a))."""
    p1 = b1 - 2.0 * a2 * x0
    p0 = a2 * x0**2 - b1 * x0 + c0
    m_v1 = a2 * n2 + p1 * n1 + p0
    v_v1 = (
        a2 * a2 * (n4 - n2 * n2)
        + p1 * p1 * (n2 - n1 * n1)
        + 2.0 * a2 * p1 * (n3 - n1 * n2)
    )
    return m_v1, v_v1


# ---------------------------------------------------------------------------
# Module-free rows (green now): comparator constants, 127-ray fixture,
# REQ-062(c) offset-space stability bound.
# ---------------------------------------------------------------------------
def test_fixture_comparator_constants():
    """REQ-032 [AT]: the fixture comparator is isclose(rel=1e-9, abs=1e-15)."""
    assert (REL_TOL, ABS_TOL) == (1e-9, 1e-15)
    # relative branch: 1e-10 relative deviation accepted, 1e-7 rejected
    assert _close(1.0, 1.0 + 1e-10)
    assert not _close(1.0, 1.0 + 1e-7)
    # absolute branch: near-zero values compared against 1e-15
    assert _close(0.0, 1e-16)
    assert not _close(0.0, 1e-14)


def test_fixture_ring_ray_count_127():
    """REQ-040 [AT]: 6 hexagonal rings generate 1 + 3*6*7 = 127 points."""
    dist = HexagonalDistribution()
    dist.generate_points(6)
    assert len(dist.x) == 127
    assert len(dist.y) == 127
    assert 1 + 3 * 6 * (6 + 1) == 127


def test_stability_bound_vs_fraction_ground_truth():
    """REQ-062(c) [AT]: offset-space float algebra vs the float-parameter Fraction
    ground truth over the pinned grid; the v1 absolute-x contrast must fail."""

    # -- paths implemented INSIDE the test per REQ-062(c) -------------------
    def sampler_offset_moments(kind, x0, hw):
        """Float offset moments of the actual sampler path (shipped closed forms)."""
        if kind == "uniform":
            sampler = DistributionSampler("uniform", low=x0 - hw, high=x0 + hw)
        else:
            sampler = DistributionSampler(
                "normal",
                loc=x0,
                scale=hw / 3.0,  # window half-width = 3*sigma
            )
        return sampler.moments(center=x0)

    def ground_truth_moments(kind, x0, hw):
        """REQ-062(c) rev3 ground truth: exact moments of the FLOAT-represented
        sampler parameters (Fraction(float) lifts, exact offsets, exact algebra)."""
        fx0 = Fraction(float(x0))
        if kind == "uniform":
            low = float(x0 - hw)
            high = float(x0 + hw)
            lo = Fraction(low) - fx0
            hi = Fraction(high) - fx0
            width = Fraction(high) - Fraction(low)
            moments = []
            for k in range(1, 5):
                moments.append(
                    (hi ** (k + 1) - lo ** (k + 1)) / (Fraction(k + 1) * width)
                )
            return moments
        sigma = Fraction(float(hw / 3.0))
        delta = Fraction(float(x0)) - fx0  # loc == x0 -> exact zero
        var = sigma * sigma
        return [
            delta,
            delta * delta + var,
            delta**3 + 3 * delta * var,
            delta**4 + 6 * delta * delta * var + 3 * var * var,
        ]

    def offset_mv(mu1, mu2, mu3, mu4, a2, b1, c0=0.0):
        """REQ-021 offset-space combine (float path)."""
        m = a2 * mu2 + b1 * mu1 + c0
        v = (
            a2 * a2 * (mu4 - mu2 * mu2)
            + b1 * b1 * (mu2 - mu1 * mu1)
            + 2.0 * a2 * b1 * (mu3 - mu1 * mu2)
        )
        return m, v

    def relative_error(actual, truth):
        truth_f = float(truth)
        return abs(actual - truth_f) / abs(truth_f)

    # -- the pinned sweep grid ----------------------------------------------
    grid = [
        (kind, x0, a2, b1)
        for kind in ("uniform", "normal")
        for x0 in (10.0, 50.0, 100.0, 500.0, 1000.0)
        for (a2, b1) in ((1.0, 0.0), (0.1, 0.01))
    ]
    hw = 0.05
    worst_m = 0.0
    worst_v = 0.0
    v1_worst = 0.0
    negative_v_at_1000 = False
    for kind, x0, a2, b1 in grid:
        mu = sampler_offset_moments(kind, x0, hw)
        gt = ground_truth_moments(kind, x0, hw)
        m_f, v_f = offset_mv(mu[0], mu[1], mu[2], mu[3], a2, b1)
        m_t, v_t = offset_mv(gt[0], gt[1], gt[2], gt[3], Fraction(a2), Fraction(b1))
        worst_m = max(worst_m, relative_error(m_f, m_t))
        worst_v = max(worst_v, relative_error(v_f, v_t))
        # v1 contrast: same grid, raw-about-0 moments on the forbidden path
        if kind == "uniform":
            sampler = DistributionSampler("uniform", low=x0 - hw, high=x0 + hw)
        else:
            sampler = DistributionSampler("normal", loc=x0, scale=hw / 3.0)
        n = sampler.moments()  # raw-about-0: public introspection only
        _, v_v1 = _v1_offset_mv(n[0], n[1], n[2], n[3], a2, b1, x0)
        err = abs(v_v1 - float(v_t)) / abs(float(v_t))
        v1_worst = max(v1_worst, err)
        if x0 == 1000.0 and v_v1 < 0.0:
            negative_v_at_1000 = True

    # -- asserted [REQ-062(c)] -------------------------------------------------
    assert worst_m <= 1e-12, f"offset-space m bound broken: {worst_m}"
    assert worst_v <= 1e-12, f"offset-space v bound broken: {worst_v}"
    assert v1_worst >= 1e0, f"v1 contrast unexpectedly benign: {v1_worst}"
    assert negative_v_at_1000, "v1 re-expansion must produce a negative v at x0=1000"


# ---------------------------------------------------------------------------
# Math fixtures (Appendix A pins via the public fit surface; C_nom = 0.0 so the
# change-space d values handed to the fit are the pinned literals bit-exactly).
# ---------------------------------------------------------------------------
def _single_conic_panel(AnalyticTolerancing, lo, hi):
    """One conic-s1 term (x0 = 0.0 exact) with window [lo, hi]; C_nom = 0."""
    at = _edmund_panel(AnalyticTolerancing, [("conic", {"surface_number": 1}, 0.0)])
    at.perturbations[0].sampler.params.update({"low": lo, "high": hi})
    return at


def test_symmetric_fit_w1_order_of_record():
    """REQ-018 [AT] W1: symmetric t = 0.1, d- = 0.004, d+ = 0.006 fit pins."""
    analytic, _ = _analytic()
    at = _single_conic_panel(analytic, -0.1, 0.1)
    _fake(at, lambda offs: 0.004 if offs[0] < 0.0 else 0.006)
    at.run()
    row = at.coefficients()[0]
    _assert_close(row["A2"], 0.5)
    _assert_close(row["B1"], 0.01)
    _assert_close(row["C0"], -8.673617379884035e-19)


def test_general_fit_w2_order_of_record():
    """REQ-019 [AT] W2: asymmetric window (-0.2, 0.1), d- = 0.003, d+ = 0.008."""
    analytic, _ = _analytic()
    at = _single_conic_panel(analytic, -0.2, 0.1)
    _fake(at, lambda offs: 0.003 if offs[0] < 0.0 else 0.008)
    at.run()
    row = at.coefficients()[0]
    _assert_close(row["A2"], 0.3166666666666666)
    _assert_close(row["B1"], 0.048333333333333325)
    _assert_close(row["C0"], -1.734723475976807e-18)


def test_w7_offsets():
    """REQ-021 [AT] W7: offset-space moments and combine at x0 = 0 (offsets ==
    raw), window (-0.2, 0.1), W2 fit coefficients."""
    analytic, _ = _analytic()
    # sampler-side pins (shipped moments(), x0 = 0 so centered == raw):
    mu = DistributionSampler("uniform", low=-0.2, high=0.1).moments()
    _assert_close(mu[0], -0.05)
    _assert_close(mu[1], 0.010000000000000002)
    _assert_close(mu[2], -0.00125)
    _assert_close(mu[3], 0.00022000000000000003)
    # algebra pins through the public surface:
    at = _single_conic_panel(analytic, -0.2, 0.1)
    _fake(at, lambda offs: 0.003 if offs[0] < 0.0 else 0.008)
    at.run()
    row = at.coefficients()[0]
    _assert_close(row["m"], 0.0007499999999999985)
    _assert_close(row["v"], 6.595833333333332e-06)


def _thick_100_optic():
    """Synthetic optic whose surface-1 thickness is exactly 100.0 (W8 legs)."""
    lens = Optic()
    lens.surfaces.add(index=0, thickness=50.0)
    lens.surfaces.add(index=1, thickness=100.0, radius=50.0, material="N-SF11")
    lens.surfaces.add(index=2, thickness=0.0)
    lens.surfaces.add(index=3)
    lens.set_aperture(aperture_type="EPD", value=5)
    lens.fields.set_type(field_type="angle")
    lens.fields.add(y=0)
    lens.wavelengths.add(value=0.5876, is_primary=True)
    return lens


def test_w8a_uniform_far_nominal():
    """REQ-021 [AT] W8a [rev4]: uniform(low=99.95, high=100.05), x0 = 100,
    A2 = 1.0, B1 = 0.1, C0 = 0 on moments(center=100)."""
    analytic, _ = _analytic()

    lens = _thick_100_optic()
    at = analytic(lens)
    at.add_perturbation(
        "thickness",
        DistributionSampler("uniform", low=99.95, high=100.05),
        surface_number=1,
    )
    _criterion(at, lens)
    # sampler-side asserted float moments (shipped moments(), actual sampler path):
    mu = DistributionSampler("uniform", low=99.95, high=100.05).moments(center=100.0)
    _assert_close(mu[0], 0.0)
    _assert_close(mu[1], 0.0008333333333332385)
    _assert_close(mu[2], 0.0)
    _assert_close(mu[3], 1.249999999999716e-06)

    # asserted contrast: v1 absolute-x algebra on this single configuration
    # (A2 = 1.0, B1 = 0.1, x0 = 100) has relative error 0.9156907244524216.
    raw = DistributionSampler("uniform", low=99.95, high=100.05).moments()
    _, v_v1 = _v1_offset_mv(raw[0], raw[1], raw[2], raw[3], 1.0, 0.1, 100.0)
    v_true = 8.888888888887816e-06
    _assert_close(abs(v_v1 - v_true) / v_true, 0.9156907244524216)

    # algebra through the public surface: fit d(u) = u^2 + 0.1*u on the window
    def response(offs):
        u = offs[0]
        return u * u + 0.1 * u

    _fake(at, response)
    at.run()
    row = at.coefficients()[0]
    _assert_close(row["m"], 0.0008333333333332385)
    _assert_close(row["v"], 8.888888888887816e-06)


def test_w8b_normal_far_nominal():
    """REQ-021 [AT] W8b [rev4]: normal(loc=100, scale=0.05/3), A2 = 1, B1 = 0,
    centered at 100; asserted v pin plus the forbidden-path contrast ladder."""
    analytic, _ = _analytic()

    lens = _thick_100_optic()
    at = analytic(lens)
    at.add_perturbation(
        "thickness",
        DistributionSampler("normal", loc=100.0, scale=0.05 / 3),
        surface_number=1,
    )
    _criterion(at, lens)
    sigma = 0.05 / 3
    mu = DistributionSampler("normal", loc=100.0, scale=sigma).moments(center=100.0)
    _assert_close(mu[0], 0.0)
    _assert_close(mu[1], 0.0002777777777777778)
    _assert_close(mu[2], 0.0)
    _assert_close(mu[3], 2.3148148148148148e-07)

    # asserted contrast ladder (A2 = 1, B1 = 0 audit-round-1 configuration),
    # figures quoted by the spec at three significant digits:
    for x0, want in (
        (10.0, 2.374892937956341e-05),
        (50.0, 1.17e-03),
        (100.0, 1.94e-01),
        (500.0, 2.01e01),
    ):
        raw = DistributionSampler("normal", loc=x0, scale=sigma).moments()
        _, v_v1 = _v1_offset_mv(raw[0], raw[1], raw[2], raw[3], 1.0, 0.0, x0)
        v_true = 2.0 * sigma**4
        err = abs(v_v1 - v_true) / v_true
        assert math.isclose(err, want, rel_tol=2e-2), (x0, err, want)
    raw = DistributionSampler("normal", loc=1000.0, scale=sigma).moments()
    _, v_v1 = _v1_offset_mv(raw[0], raw[1], raw[2], raw[3], 1.0, 0.0, 1000.0)
    assert v_v1 < 0.0, f"expected negative v at x0=1000, got {v_v1}"

    # algebra through the public surface: fit W8b's own configuration
    # d(u) = u^2 + 0.1u (A2 = 1, B1 = 0.1, C0 = 0, per Appendix A W8b) on the window
    _fake(at, lambda offs: offs[0] * offs[0] + 0.1 * offs[0])
    at.run()
    row = at.coefficients()[0]
    _assert_close(row["m"], 0.0002777777777777778)
    _assert_close(row["v"], 2.9320987654320994e-06)


def test_combine_w4():
    """REQ-022 [AT] W4: diagonal combine of two identical W1/W3 terms."""
    analytic, _ = _analytic()
    at = _w4_panel(analytic)
    at.run()
    rows = at.coefficients()
    assert len(rows) == 2
    for row in rows:  # W3 per-term pins
        _assert_close(row["m"], 0.001666666666666666)
        _assert_close(row["v"], 2.555555555555556e-06)
    summary = at.summary()
    (report,) = list(summary.values()) if isinstance(summary, dict) else [summary]
    _assert_close(report["M"], 0.003333333333333332)
    _assert_close(report["V"], 5.111111111111112e-06)
    _assert_close(report["S"], 0.0022607766610417564)
    _assert_close(report["C_nom"], 0.0)
    _assert_close(rows[0]["share"], 0.5)
    _assert_close(rows[1]["share"], 0.5)


def test_shares_and_zero_V():
    """REQ-022 [AT]: per-term share = v_i / V; if V = 0 ALL shares are None."""
    analytic, _ = _analytic()
    at = _edmund_panel(
        analytic,
        [("conic", {"surface_number": 1}, 0.1), ("conic", {"surface_number": 2}, 0.1)],
    )
    _fake(at, lambda offs: 0.0)  # flat criterion: A2 = B1 = C0 = 0 -> V = 0
    at.run()
    rows = at.coefficients()
    assert rows[0]["v"] == 0.0 and rows[1]["v"] == 0.0
    assert rows[0]["share"] is None and rows[1]["share"] is None
    summary = at.summary()
    (report,) = list(summary.values()) if isinstance(summary, dict) else [summary]
    assert report["M"] == 0.0
    assert report["S"] == 0.0 and report["V"] == 0.0


def test_ladder_w5():
    """REQ-023 [AT] W5: ladder rows of the W4 combine (order-of-record floats)."""
    analytic, _ = _analytic()
    at = _w4_panel(analytic)
    at.run()
    ladder = at.ladder()
    rows = ladder.get("rows", ladder)
    _assert_close(rows["50.0"], 0.003333333333333332)
    _assert_close(rows["84.1"], 0.005594109994375088)
    _assert_close(rows["97.7"], 0.007854886655416844)
    _assert_close(rows["99.9"], 0.010115663316458601)


def test_ladder_keys_and_gating_rows():
    """REQ-006 [AT]: rows keyed '50.0'/'84.1'/'97.7'/'99.9' equal M, M+S, M+2S,
    M+3S; gated {50.0, 84.1, 97.7}, 99.9 exploratory."""
    analytic, _ = _analytic()
    at = _w4_panel(analytic)
    at.run()
    report = list(at.summary().values())[0]
    m, s = report["M"], report["S"]
    ladder = at.ladder()
    rows = ladder.get("rows", ladder)
    assert set(rows) == {"50.0", "84.1", "97.7", "99.9"}
    _assert_close(rows["50.0"], m)
    _assert_close(rows["84.1"], m + s)
    _assert_close(rows["97.7"], m + 2.0 * s)
    _assert_close(rows["99.9"], m + 3.0 * s)
    metadata = ladder.get("metadata", ladder)
    assert metadata["gated"] == ["50.0", "84.1", "97.7"]
    assert metadata["exploratory"] == ["99.9"]


def test_yield_w6():
    """REQ-024 [AT] W6: CLT yield, L = 0.008 on the W4 moments; W5 cross-read."""
    analytic, _ = _analytic()
    at = _w4_panel(analytic)
    at.run()
    y = at.yield_at(0.008)  # C_nom = 0.0 so L = C_max - C_nom = 0.008
    _assert_close(y, 0.9805000234937773)
    rows = at.ladder()
    rows = rows.get("rows", rows)
    assert rows["97.7"] < 0.008 <= rows["99.9"]  # y in (0.977, 0.999)


def test_yield_degenerate_matrix():
    """REQ-025 [AT]: at S = 0, y = 1.0 if M <= L else 0.0; M == L meets."""
    analytic, error = _analytic()
    from optiland.tolerancing import analytic as analytic_mod

    yield_fn = analytic_mod.yield_clt
    assert yield_fn(0.009, 0.0, 0.008) == 0.0  # exact degenerate branch per the model definition
    assert yield_fn(0.0033, 0.0, 0.008) == 1.0
    assert yield_fn(0.008, 0.0, 0.008) == 1.0  # M == L counts as meeting
    # public-surface M == L edge: flat panel (M = 0, S = 0), limit L = 0
    at = _edmund_panel(
        analytic,
        [("conic", {"surface_number": 1}, 0.1), ("conic", {"surface_number": 2}, 0.1)],
    )
    _fake(at, lambda offs: 0.0)
    at.run()
    assert at.yield_at(0.0) == 1.0  # C_nom = 0 -> L = 0, M = 0 -> M == L meets


def test_appendix_A_all_pins():
    """REQ-057 [AT]: committed literals (rationals + floats) under the REQ-032
    comparator, driven through the public fit/moment surface."""
    analytic, _ = _analytic()
    # W1 fit + W3 moments (single conic s1, x0 = 0):
    at = _single_conic_panel(analytic, -0.1, 0.1)
    _fake(at, lambda offs: 0.004 if offs[0] < 0.0 else 0.006)
    at.run()
    row = at.coefficients()[0]
    _assert_close(row["A2"], 0.5)
    _assert_close(row["B1"], 0.01)
    _assert_close(row["C0"], -8.673617379884035e-19)
    _assert_close(row["m"], 0.001666666666666666)
    _assert_close(row["v"], 2.555555555555556e-06)
    _assert_close(math.sqrt(row["v"]), 0.0015986105077709068)
    # W2 fit (fresh instance, asymmetric window):
    at2 = _single_conic_panel(analytic, -0.2, 0.1)
    _fake(at2, lambda offs: 0.003 if offs[0] < 0.0 else 0.008)
    at2.run()
    row2 = at2.coefficients()[0]
    _assert_close(row2["A2"], 0.3166666666666666)
    _assert_close(row2["B1"], 0.048333333333333325)
    _assert_close(row2["C0"], -1.734723475976807e-18)
    # W7 m/v, W4/W5 combine and ladder, W6 yield:
    _assert_close(row2["m"], 0.0007499999999999985)
    _assert_close(row2["v"], 6.595833333333332e-06)
    at3 = _w4_panel(analytic)  # fake response already installed
    at3.run()
    ladder_rows = at3.ladder()
    ladder_rows = ladder_rows.get("rows", ladder_rows)
    _assert_close(ladder_rows["50.0"], 0.003333333333333332)
    _assert_close(ladder_rows["99.9"], 0.010115663316458601)
    _assert_close(at3.yield_at(0.008), 0.9805000234937773)
    # rationals via Fraction(float) sanity: W1 exact a = 1/200 reproduces a = A2*t^2
    a_exact = Fraction(1, 200)
    _assert_close(row["A2"] * 0.1 * 0.1, float(a_exact))
    b_exact = Fraction(1, 1000)
    _assert_close(row["B1"] * 0.1, float(b_exact))


# ---------------------------------------------------------------------------
# REQ-042 refusals (one test per refusal code, REQ-055 matrix row 753).
# Refusals may fire at construction, at registration or at run(); each test
# wraps the whole attempt so any refusal point satisfies the contract.
# ---------------------------------------------------------------------------
def _refusal(fn, error, code, term_id_contains=None):
    """Call fn(); assert it raised AnalyticTolerancingError with this code."""
    with pytest.raises(error) as excinfo:
        fn()
    exc = excinfo.value
    assert exc.code == code, f"expected code {code!r}, got {exc.code!r}: {exc}"
    if term_id_contains is not None:
        assert term_id_contains in str(exc.term_id), (term_id_contains, exc.term_id)
    return exc


def _manual_panel(AnalyticTolerancing, sampler, variable_type="conic", **kwargs):
    """Single-term Edmund panel with an arbitrary sampler (refusal probes)."""
    from optiland.samples.simple import Edmund_49_847

    optic = Edmund_49_847()
    at = AnalyticTolerancing(optic)
    at.add_perturbation(variable_type, sampler, **kwargs)
    _criterion(at, optic)
    _fake(at, lambda offs: 0.0)
    return at


def _edmund_optic():
    from optiland.samples.simple import Edmund_49_847

    return Edmund_49_847()


def test_operand_type_and_count():
    """REQ-001 [AT]: exactly one rms_spot_size criterion is accepted; zero or
    two criteria refuse with criterion-count (REQ-042 c)."""
    analytic, error = _analytic()
    ok = _edmund_panel(analytic, [("conic", {"surface_number": 1}, 0.1)])
    _fake(ok, lambda offs: 0.01 if offs[0] < 0 else 0.02)
    ok.run()  # must NOT refuse: one valid criterion
    assert len(ok.coefficients()) == 1

    bare = analytic(_edmund_optic())
    bare.add_perturbation(
        "conic", DistributionSampler("uniform", low=-0.1, high=0.1), surface_number=1
    )
    _refusal(lambda: bare.run(), error, "criterion-count")

    double = _edmund_panel(analytic, [("conic", {"surface_number": 1}, 0.1)])
    _criterion(double, double.optic)  # second criterion -> count violation
    _refusal(lambda: double.run(), error, "criterion-count")


def test_refuse_no_terms():
    """REQ-003/REQ-042 a [AT]: K = 0 refuses with no-terms, term_id None."""
    analytic, error = _analytic()
    optic = _edmund_optic()
    at = analytic(optic)
    _criterion(at, optic)
    exc = _refusal(lambda: at.run(), error, "no-terms")
    assert exc.term_id is None


def test_refuse_criterion_count():
    """REQ-042 c [AT]: operands != 1 in number refuses with criterion-count."""
    analytic, error = _analytic()
    zero = analytic(_edmund_optic())
    zero.add_perturbation(
        "conic", DistributionSampler("uniform", low=-0.1, high=0.1), surface_number=1
    )
    _refusal(lambda: zero.run(), error, "criterion-count")

    two = _edmund_panel(analytic, [("conic", {"surface_number": 1}, 0.1)])
    _criterion(two, two.optic)
    _refusal(lambda: two.run(), error, "criterion-count")


def _criterion_variant(at, optic, operand="rms_spot_size", drop=(), **overrides):
    """Register a criterion with REQ-033-violating input_data (variant probes)."""
    dist = HexagonalDistribution()
    dist.generate_points(6)
    input_data = {
        "optic": optic,
        "surface_number": -1,
        "Hx": 0.0,
        "Hy": 0.0,
        "num_rays": 6,
        "wavelength": 0.5876,
        "distribution": dist,
        "nan_policy": "propagate",
    }
    input_data.update(overrides)
    for key in drop:
        input_data.pop(key)
    at.add_operand(operand, input_data=input_data, target=0.0)


def test_refuse_criterion_setup_all_variants():
    """REQ-033/REQ-042 d/REQ-045 [AT]: every setup violation refuses with
    criterion-setup: string distribution, nan_policy != propagate (raise and
    omit), wavelength == 'all', non-rms_spot_size operand type."""
    analytic, error = _analytic()

    def attempt(**variant):
        def go():
            from optiland.samples.simple import Edmund_49_847

            optic = Edmund_49_847()
            at = analytic(optic)
            at.add_perturbation(
                "conic",
                DistributionSampler("uniform", low=-0.1, high=0.1),
                surface_number=1,
            )
            _fake(at, lambda offs: 0.0)
            operand = variant.pop("operand", "rms_spot_size")
            _criterion_variant(at, optic, operand=operand, **variant)
            at.run()

        _refusal(go, error, "criterion-setup")

    attempt(distribution="hexapolar")
    attempt(nan_policy="raise")
    attempt(nan_policy="omit")
    attempt(wavelength="all")
    attempt(operand="f1", drop=("distribution",))


def test_refuse_duplicate_term():
    """REQ-013/REQ-042 b [AT]: a repeated term-id refuses with duplicate-term."""
    analytic, error = _analytic()
    terms = [("radius", {"surface_number": 1}, 0.05)] * 2

    def attempt():
        at = _edmund_panel(analytic, terms)
        _fake(at, lambda offs: 0.0)
        at.run()

    exc = _refusal(attempt, error, "duplicate-term")
    assert "Surface 1" in str(exc.term_id)


def test_refuse_cross_unsupported():
    """REQ-029/REQ-042 e [AT]: a non-empty cross refuses with cross-unsupported."""
    analytic, error = _analytic()

    def attempt():
        obj = analytic(
            _edmund_optic(),
            cross=[("Radius of Curvature, Surface 1", "Conic, Surface 1", 0.1)],
        )
        obj.run()

    _refusal(attempt, error, "cross-unsupported")


def test_positional_key_typeerror():
    """REQ-029 [AT]: a non-str cross key raises TypeError at construction."""
    analytic, _ = _analytic()
    with pytest.raises(TypeError, match="positional term keys"):
        analytic(_edmund_optic(), cross=[(1, 2, 0.1)])


def test_refuse_zero_window():
    """REQ-017/REQ-042 f [AT]: ScalarSampler terms and one-point RangeSampler
    grids refuse with zero-window, before any moments() call."""
    analytic, error = _analytic()
    # (a) ScalarSampler term
    at_a = _manual_panel(analytic, ScalarSampler(0.01), "thickness", surface_number=1)
    _refusal(lambda: at_a.run(), error, "zero-window")
    # (b) one-point RangeSampler grid
    at_b = _manual_panel(analytic, RangeSampler(0.0, 0.1, 1), "conic", surface_number=1)
    _refusal(lambda: at_b.run(), error, "zero-window")
    # (c) degenerate uniform window (high == low)
    at_c = _manual_panel(
        analytic,
        DistributionSampler("uniform", low=5.0, high=5.0),
        "thickness",
        surface_number=1,
    )
    _refusal(lambda: at_c.run(), error, "zero-window")
    # (d) upstream shape pin (green, module-free): the shipped sampler refuses a
    # one-point grid with ValueError naming zero-window, NOT ZeroDivisionError.
    with pytest.raises(ValueError, match="zero-window"):
        RangeSampler(0.0, 1.0, 1).moments()


class _CustomSampler(BaseSampler):
    """Third-party sampler without moments(); base default raises
    NotImplementedError (perturbation.py:96)."""

    def sample(self):
        return 0.0


class _BadCenterSampler(BaseSampler):
    """Third-party sampler whose moments() refuses a non-finite centre."""

    def sample(self):
        return 0.0

    def moments(self, center=None):
        raise ValueError("centre is not finite")


def test_refuse_distribution():
    """REQ-042 l [AT]: any moments() failure refuses the run with code
    distribution — unknown kind, missing required params, non-finite centre
    complaint, NotImplementedError from a custom sampler."""
    analytic, error = _analytic()
    # (a) unknown distribution kind
    at_a = _manual_panel(
        analytic,
        DistributionSampler("exponential", loc=100.0, scale=1.0),
        "thickness",
        surface_number=1,
    )
    _refusal(lambda: at_a.run(), error, "distribution")
    # (b) normal without required scale
    at_b = _manual_panel(
        analytic,
        DistributionSampler("normal", loc=100.0),
        "thickness",
        surface_number=1,
    )
    _refusal(lambda: at_b.run(), error, "distribution")
    # (c) custom sampler: NotImplementedError from the base moments()
    at_c = _manual_panel(analytic, _CustomSampler(), "conic", surface_number=1)
    _refusal(lambda: at_c.run(), error, "distribution")
    # (d) custom sampler refusing a non-finite centre
    at_d = _manual_panel(analytic, _BadCenterSampler(), "conic", surface_number=1)
    _refusal(lambda: at_d.run(), error, "distribution")


def test_driven_predicates_four_shapes():
    """REQ-042 g/REQ-043 [AT]: the four G2 shapes — radius vs curvature solve,
    ANY thickness solve vs a thickness term, pickup naming the term parameter,
    and an unresolvable pickup attr path (conservative refusal)."""
    analytic, error = _analytic()

    def panel(variable_type, low, high, **kwargs):
        return _manual_panel(
            analytic,
            DistributionSampler("uniform", low=low, high=high),
            variable_type,
            **kwargs,
        )

    # (a) radius term, curvature solve on the same surface
    at_a = panel("radius", 19.88, 19.98, surface_number=1)
    at_a.optic.solves.add("marginal_ray_angle_curvature", surface_idx=1, angle=0.01)
    exc = _refusal(lambda: at_a.run(), error, "driven")
    assert "Surface 1" in str(exc.term_id)

    # (b) thickness term on s1 vs a thickness solve ANYWHERE (s2)
    at_b = panel("thickness", 6.95, 7.05, surface_number=1)
    at_b.optic.solves.add("marginal_ray_height", surface_idx=2, height=3.0)
    _refusal(lambda: at_b.run(), error, "driven")

    # (c) pickup whose attr_type names the term parameter, targeting its surface
    at_c = panel("thickness", 6.95, 7.05, surface_number=1)
    at_c.optic.pickups.add(2, "thickness", 1)
    _refusal(lambda: at_c.run(), error, "driven")

    # (d) pickup with an unresolvable attr path -> conservative refusal for
    # every parameter family (checked here with a tilt term). The manager
    # applies eagerly, so register a valid pickup and corrupt its attr_type
    # afterwards: run() must refuse on the unresolvable path (REQ-043).
    at_d = panel("tilt", -0.001, 0.001, surface_number=1, axis="x")
    at_d.optic.pickups.add(2, "thickness", 1)
    at_d.optic.pickups.pickups[-1].attr_type = "surfaces.surfaces[i].nonsense"
    _refusal(lambda: at_d.run(), error, "driven")


def test_refuse_driven_compensator():
    """REQ-002/REQ-042 h [AT]: compensator variables at run() refuse with
    driven-compensator."""
    analytic, error = _analytic()
    at = _edmund_panel(analytic, [("conic", {"surface_number": 1}, 0.1)])
    _fake(at, lambda offs: 0.0)
    at.add_compensator("radius", surface_number=2)
    assert at.compensator.has_variables  # precondition (core.py:150 consumes it)
    _refusal(lambda: at.run(), error, "driven-compensator")


def test_refuse_echo_injected_jitter():
    """REQ-039/REQ-042 j [AT]: nominal echo re-read disagreeing beyond 1e-12
    with the first nominal read refuses with code echo."""
    analytic, error = _analytic()
    at = _edmund_panel(analytic, [("conic", {"surface_number": 1}, 0.1)])
    calls = {"n": 0}

    def jittery():
        calls["n"] += 1
        return [1e-11] if calls["n"] == 2 else [0.0]

    at.evaluate = jittery
    _refusal(lambda: at.run(), error, "echo")


def test_guardrail_wcg_refusal():
    """REQ-020/REQ-042 k [AT] W-CG: stencil spacing 2e-13 < the points_distinct
    floor refuses the panel with unfit, naming the term."""
    analytic, error = _analytic()
    at = _single_conic_panel(analytic, -1e-13, 1e-13)
    _fake(at, lambda offs: 0.004 if offs[0] < 0 else 0.006)
    exc = _refusal(lambda: at.run(), error, "unfit")
    assert "Conic" in str(exc.term_id)


def test_guardrail_flags_reported():
    """REQ-020/REQ-059 [AT]: every guardrail gate is reported as a bool in the
    row's flags; a healthy W1 panel has all five flags True."""
    analytic, _ = _analytic()
    at = _edmund_panel(analytic, [("conic", {"surface_number": 1}, 0.1)])
    _fake(at, lambda offs: 0.004 if offs[0] < 0 else 0.006)
    at.run()
    flags = at.coefficients()[0]["flags"]
    assert flags["finite_ok"] is True
    assert flags["points_distinct"] is True
    assert flags["residual_ok"] is True
    assert flags["symmetric"] is True  # W1 window is symmetric
    assert len(flags) == 5  # 4 gates + symmetric; the 4th gate key is free-named
    assert all(v is True for v in flags.values())


def test_refuse_unfit_downstream():
    """REQ-042 k [AT]: once a term is unfit, ALL five accessors refuse with
    unfit naming that term — no numeric readout reachable (REQ-015)."""
    analytic, error = _analytic()
    at = _single_conic_panel(analytic, -1e-13, 1e-13)
    _fake(at, lambda offs: 0.004 if offs[0] < 0 else 0.006)
    _refusal(lambda: at.run(), error, "unfit")
    accessors = (
        lambda: at.coefficients(),
        lambda: at.summary(),
        lambda: at.ladder(),
        lambda: at.yield_at(0.008),
        lambda: at.simulate(n=10, seed=GOLDEN),
    )
    for accessor in accessors:
        exc = _refusal(accessor, error, "unfit")
        assert "Conic" in str(exc.term_id)


def test_refuse_nonfinite_three_sites():
    """REQ-042 i/REQ-044 [AT]: non-finite criterion at the nominal site (real
    TIR optics, NaN at nominal), at a stencil site (injected NaN offset value),
    and non-finite sampler-window parameters all refuse with nonfinite."""
    analytic, error = _analytic()
    # site 1: real NaN at nominal — TIR singlet pattern (tests/test_operand.py)
    lens = _tir_singlet()
    at = analytic(lens)
    at.add_perturbation(
        "radius", DistributionSampler("uniform", low=19.9, high=20.1), surface_number=1
    )
    _criterion_variant(at, lens, wavelength=0.55)
    exc = _refusal(lambda: at.run(), error, "nonfinite")
    assert "Surface 1" in str(exc.term_id)

    # site 2: NaN at a stencil point (nominal clean), harness-injected
    at_b = _edmund_panel(analytic, [("conic", {"surface_number": 1}, 0.1)])
    _fake(at_b, lambda offs: float("nan"))
    _refusal(lambda: at_b.run(), error, "nonfinite")

    # site 3: non-finite sampler-window parameter
    at_c = _edmund_panel(analytic, [("conic", {"surface_number": 1}, 0.0)])
    at_c.perturbations[0].sampler.params.update({"low": float("nan"), "high": 0.1})
    _refusal(lambda: at_c.run(), error, "nonfinite")


def test_refuse_nonfinite_nominal_plano():
    """REQ-017 rev2/REQ-042 i [AT]: a radius term on a plano surface has a
    non-finite nominal x0; refusal message points at reciprocal_radius."""
    analytic, error = _analytic()
    optic = _edmund_optic()
    nominal = Variable(optic, "radius", surface_number=2).variable.get_value()
    assert math.isinf(nominal)  # Edmund surface 2 is plano (radius = inf)
    at = analytic(optic)
    at.add_perturbation(
        "radius", DistributionSampler("uniform", low=10.0, high=20.0), surface_number=2
    )
    _criterion(at, optic)
    _fake(at, lambda offs: 0.0)
    exc = _refusal(lambda: at.run(), error, "nonfinite")
    assert "reciprocal_radius" in str(exc)


# ---------------------------------------------------------------------------
# Sweep discipline (REQ-030/034..039): exact evaluator budget, zero-trace
# simulate, G1 snapshot/restore, no-updater rule, epoch interplay.
# ---------------------------------------------------------------------------
def _sweep_panel(AnalyticTolerancing, terms=(0.1, 0.1, 0.05)):
    """Real-evaluate Edmund panel: conic s1, conic s2, thickness s1 (K = 3)."""
    half_widths = {
        ("conic", 1): terms[0],
        ("conic", 2): terms[1],
        ("thickness", 1): terms[2],
    }
    return _edmund_panel(
        AnalyticTolerancing,
        [
            ("conic", {"surface_number": 1}, half_widths[("conic", 1)]),
            ("conic", {"surface_number": 2}, half_widths[("conic", 2)]),
            ("thickness", {"surface_number": 1}, half_widths[("thickness", 1)]),
        ],
    )


def test_trace_count_2k_plus_2():
    """REQ-030/REQ-034 [AT]: run() makes exactly 2K+2 evaluator calls, one
    trace each — instrumented trace count is 2K+2 (K = 3 -> 8)."""
    analytic, _ = _analytic()
    at = _sweep_panel(analytic)
    assert len(at.perturbations) == 3
    with instrument.counting() as counts:
        at.run()
    assert counts["trace"] == 2 * 3 + 2


def test_rerun_full_sweep_trace_count():
    """REQ-040 [AT]: a second run() performs the FULL 2K+2 sweep again."""
    analytic, _ = _analytic()
    at = _sweep_panel(analytic)
    at.run()
    with instrument.counting() as counts:
        at.run()
    assert counts["trace"] == 2 * 3 + 2


def test_one_trace_per_evaluate():
    """REQ-034 [AT]: one evaluator call costs exactly one Optic.trace."""
    analytic, _ = _analytic()
    at = _edmund_panel(analytic, [("conic", {"surface_number": 1}, 0.1)])
    with instrument.counting() as counts:
        result = at.evaluate()
    assert counts["trace"] == 1
    assert len(result) == 1


def test_simulate_zero_traces():
    """REQ-016 [AT]: simulate() is pure closed-form numpy — zero evaluator
    calls, zero traces."""
    analytic, _ = _analytic()
    at = _w4_panel(analytic)
    at.run()
    with instrument.counting() as counts:
        frame = at.simulate(n=200, seed=GOLDEN)
    assert counts["trace"] == 0
    assert len(frame.values) == 200


def test_raw_write_read_and_value_sync():
    """REQ-035/REQ-036 [AT]: after the sweep, every perturbation's .value is
    synced to the live variable and both are back at the snapshot nominal."""
    analytic, _ = _analytic()
    at = _sweep_panel(analytic)
    before = [float(p.variable.variable.get_value()) for p in at.perturbations]
    at.run()
    for perturbation, nominal in zip(at.perturbations, before, strict=True):
        live = float(perturbation.variable.variable.get_value())
        assert perturbation.value == nominal
        assert live == nominal


def test_g1_snapshot_restore():
    """REQ-036 [AT] G1: the snapshot is the value at run() time, not the value
    at registration time; restore returns to the snapshot."""
    analytic, _ = _analytic()
    at = _edmund_panel(analytic, [("radius", {"surface_number": 1}, 0.1)])
    moved = Variable(at.optic, "radius", surface_number=1)
    moved.variable.update_value(19.5)  # user moves the lens after registration
    _fake(at, lambda offs: 0.0)  # fake captures nominals at the MOVED values
    snapshot = float(moved.variable.get_value())
    assert snapshot == 19.5
    at.run()
    assert float(moved.variable.get_value()) == snapshot  # restored to snapshot
    radius_term = next(p for p in at.perturbations if p.variable.type == "radius")
    assert radius_term.value == snapshot  # REQ-036 sync on restore


def test_g1_restore_on_forced_error():
    """REQ-036 [AT] G1: a failure mid-sweep still restores every touched value
    (finally-restore on every exit path) and syncs .value."""
    analytic, _ = _analytic()
    at = _sweep_panel(analytic)
    before = [float(p.variable.variable.get_value()) for p in at.perturbations]
    calls = {"n": 0}

    def boom():
        calls["n"] += 1
        if calls["n"] == 3:
            raise RuntimeError("forced mid-sweep failure")
        return [0.0]

    at.evaluate = boom
    with pytest.raises(RuntimeError, match="forced mid-sweep failure"):
        at.run()
    for perturbation, nominal in zip(at.perturbations, before, strict=True):
        assert float(perturbation.variable.variable.get_value()) == nominal
        assert perturbation.value == nominal


def test_no_updater_side_effects():
    """REQ-037 [AT]: the sweep never applies solves/pickups — a solve on a
    non-term surface leaves its degree of freedom constant mid-sweep."""
    analytic, _ = _analytic()
    at = _edmund_panel(analytic, [("conic", {"surface_number": 1}, 0.1)])
    at.optic.solves.add("marginal_ray_height", surface_idx=2, height=3.0)
    spacing = Variable(at.optic, "thickness", surface_number=2)
    initial = float(spacing.variable.get_value())
    seen = []

    real_evaluate = at.evaluate

    def watching():
        seen.append(float(spacing.variable.get_value()))
        return real_evaluate()

    at.evaluate = watching
    at.run()
    assert len(seen) == 4  # 2K+2 with K = 1
    assert all(value == initial for value in seen)


def test_run_under_epoch_check_enabled(monkeypatch):
    """REQ-038 [AT]: with OPTILAND_EPOCH_CHECK=1 the sweep still costs exactly
    2K+2 traces (no extra verification traces)."""
    analytic, _ = _analytic()
    monkeypatch.setenv("OPTILAND_EPOCH_CHECK", "1")
    at = _edmund_panel(
        analytic,
        [("conic", {"surface_number": 1}, 0.1), ("conic", {"surface_number": 2}, 0.1)],
    )
    with instrument.counting() as counts:
        at.run()
    assert counts["trace"] == 2 * 2 + 2


def test_rerun_replaces():
    """REQ-014 [AT]: a second run() replaces the published results — rows do
    not accumulate and repeated runs agree bit-for-bit."""
    analytic, _ = _analytic()
    at = _w4_panel(analytic)
    at.run()
    first = [dict(row) for row in at.coefficients()]
    summary_first = list(at.summary().values())[0]
    at.run()
    second = at.coefficients()
    assert len(second) == len(first) == 2
    for row_a, row_b in zip(first, second, strict=True):
        for key in ("A2", "B1", "C0", "m", "v", "share"):
            assert row_a[key] == row_b[key]
    summary_second = list(at.summary().values())[0]
    for key in ("M", "S", "V"):
        assert summary_first[key] == summary_second[key]


def test_failed_run_publishes_nothing():
    """REQ-014/REQ-041 [AT]: a run() that refuses leaves the previously
    published results untouched (MC lifecycle discipline)."""
    analytic, error = _analytic()
    at = _w4_panel(analytic)
    at.run()
    first = [dict(row) for row in at.coefficients()]
    calls = {"n": 0}

    def jittery():
        calls["n"] += 1
        return [1e-11] if calls["n"] == 2 else [0.0]

    at.evaluate = jittery  # break the second run at the echo guard
    with pytest.raises(error):
        at.run()
    second = at.coefficients()
    for row_a, row_b in zip(first, second, strict=True):
        for key in ("A2", "B1", "C0", "m", "v"):
            assert row_a[key] == row_b[key]


def test_accessors_refuse_pre_run():
    """REQ-015 [AT]: before any run, every result accessor refuses — no
    half-initialised state is readable (REQ-042 k posture, ValueError family)."""
    analytic, _ = _analytic()
    at = _w4_panel(analytic)
    accessors = (
        lambda: at.coefficients(),
        lambda: at.summary(),
        lambda: at.ladder(),
        lambda: at.yield_at(0.008),
        lambda: at.simulate(n=10, seed=GOLDEN),
    )
    for accessor in accessors:
        with pytest.raises(ValueError):
            accessor()


def test_exception_attributes_and_no_partial_publish():
    """REQ-041 [AT]: the exception carries code/term_id attributes, the message
    carries the code, and the failed run published nothing."""
    analytic, error = _analytic()
    optic = _edmund_optic()
    at = analytic(optic)
    _criterion(at, optic)
    with pytest.raises(error) as excinfo:
        at.run()
    exc = excinfo.value
    assert isinstance(exc, ValueError)
    assert exc.code == "no-terms"
    assert exc.term_id is None
    assert "no-terms" in str(exc)  # messages carry the code
    with pytest.raises(ValueError):
        at.coefficients()  # nothing published by the failed run


# ---------------------------------------------------------------------------
# Public API surface and result schemas (REQ-007/008/012/059/060) and the
# seeded closed-form simulate() (REQ-016/051/063).
# ---------------------------------------------------------------------------
CRITERION_COL = (
    "0: rms spot size"  # REQ-060 MC naming (monte_carlo.py + Operand.__str__)
)


def test_module_surface_subclass():
    """REQ-007 [AT]: analytic.py defines AnalyticTolerancing(Tolerancing) and
    AnalyticTolerancingError(ValueError)."""
    analytic, error = _analytic()
    import optiland.tolerancing.analytic as analytic_mod

    assert issubclass(analytic, Tolerancing)
    assert issubclass(error, ValueError)
    assert analytic_mod.AnalyticTolerancing is analytic
    assert analytic_mod.AnalyticTolerancingError is error


def test_package_exports():
    """REQ-008 [AT]: the package __init__ exports both new names (and MonteCarlo,
    the I0 export-defect fix)."""
    from optiland.tolerancing import (
        AnalyticTolerancing,
        AnalyticTolerancingError,
        MonteCarlo,
    )
    from optiland.tolerancing import (
        Tolerancing as BaseTolerancing,
    )

    assert AnalyticTolerancing is not None
    assert AnalyticTolerancingError is not None
    assert MonteCarlo is not None
    assert BaseTolerancing is not None


def test_ctor_signature_additive():
    """REQ-012 [AT]: (optic, method='generic', tol=1e-5, *, cross=(),
    stencil_sigmas=3.0) — positional-compatible with Tolerancing, additive
    keyword-only additions."""
    import inspect

    analytic, _ = _analytic()
    params = inspect.signature(analytic.__init__).parameters
    names = list(params)
    assert names[:2] == ["self", "optic"]
    assert params["method"].default == "generic"
    assert params["tol"].default == 1e-5
    assert params["cross"].kind == inspect.Parameter.KEYWORD_ONLY
    assert params["cross"].default == ()
    assert params["stencil_sigmas"].kind == inspect.Parameter.KEYWORD_ONLY
    assert params["stencil_sigmas"].default == 3.0
    base = inspect.signature(Tolerancing.__init__).parameters
    assert list(base)[:3] == names[:3]  # subclass-compatible positionals


def test_coefficients_table_shape():
    """REQ-059 [AT]: one row per term in registration order with the pinned key
    set; term_id == str(p.variable); evals carry the raw criterion values."""
    analytic, _ = _analytic()
    at = _w4_panel(analytic)
    at.run()
    rows = at.coefficients()
    assert len(rows) == len(at.perturbations) == 2
    for index, (row, perturbation) in enumerate(
        zip(rows, at.perturbations, strict=True)
    ):
        assert row["term_id"] == str(perturbation.variable)
        assert index == 0 or row["term_id"] != rows[0]["term_id"]
    row = rows[0]
    assert {
        "term_id",
        "window",
        "evals",
        "A2",
        "B1",
        "C0",
        "a",
        "b",
        "m",
        "v",
        "share",
        "flags",
        "valid",
    } <= set(row)
    assert row["window"] == (-0.1, 0.1)  # x0 = 0 (conic), so offsets are exact
    assert set(row["evals"]) == {"nominal", "minus", "plus"}
    assert row["evals"]["nominal"] == 0.0
    assert row["evals"]["minus"] == 0.004
    assert row["evals"]["plus"] == 0.006
    assert row["valid"] is True


def test_summary_ladder_yield_shapes():
    """REQ-060 [AT]: summary keyed by criterion column name with C_nom/M/S/V;
    ladder rows + gated/exploratory metadata; yield_at returns a float."""
    analytic, _ = _analytic()
    at = _w4_panel(analytic)
    at.run()
    summary = at.summary()
    assert list(summary) == [CRITERION_COL]
    report = summary[CRITERION_COL]
    assert {"C_nom", "M", "S", "V"} <= set(report)
    _assert_close(report["C_nom"], 0.0)
    ladder = at.ladder()
    rows = ladder.get("rows", ladder)
    metadata = ladder.get("metadata", ladder)
    assert set(rows) == {"50.0", "84.1", "97.7", "99.9"}
    assert metadata["gated"] == ["50.0", "84.1", "97.7"]
    assert metadata["exploratory"] == ["99.9"]
    y = at.yield_at(0.008)
    assert isinstance(y, float)


def test_simulate_schema_and_column_key_identity():
    """REQ-060 [AT]: simulate() DataFrame — term columns keyed str(p.variable)
    with ABSOLUTE drawn x, then the MC-named criterion column with the absolute
    criterion C_nom + dC; column keys identical to MonteCarlo.get_results()."""
    import numpy as np

    analytic, _ = _analytic()
    from optiland.tolerancing import MonteCarlo

    at = _edmund_panel(
        analytic,
        [
            ("conic", {"surface_number": 1}, 0.1),
            ("thickness", {"surface_number": 1}, 0.05),
        ],
    )
    _fake(at, lambda offs: 0.004 if next(o for o in offs if o != 0.0) < 0 else 0.006)
    at.run()
    frame = at.simulate(n=50, seed=GOLDEN)
    term_ids = [str(p.variable) for p in at.perturbations]
    assert list(frame.columns) == term_ids + [CRITERION_COL]
    thickness_col = frame[term_ids[1]].to_numpy(dtype=float)
    assert 6.9 < thickness_col.mean() < 7.1  # absolute x, nominal 7.0
    criterion_col = frame[CRITERION_COL].to_numpy(dtype=float)
    assert np.all(criterion_col != thickness_col)  # absolute criterion, not a copy
    assert np.all(np.isfinite(criterion_col))
    assert np.abs(criterion_col).max() < 0.1  # model values stay on-scale

    # MonteCarlo twin on an identically-registered plain Tolerancing: identical keys
    twin = Tolerancing(_edmund_optic())
    twin.add_perturbation(
        "conic", DistributionSampler("uniform", low=-0.1, high=0.1), surface_number=1
    )
    twin.add_perturbation(
        "thickness",
        DistributionSampler("uniform", low=6.95, high=7.05),
        surface_number=1,
    )
    _criterion(twin, twin.optic)
    mc = MonteCarlo(twin)
    mc.run(3)  # positional: MonteCarlo.run(num_iterations), monte_carlo.py:54
    mc_columns = list(mc.get_results().columns)
    assert mc_columns == list(frame.columns)


def test_term_seeds_in_attrs():
    """REQ-060 rev3 [AT]: DataFrame.attrs records seed, term_seeds, n and a
    sha256 values_hash (attribution device, REQ-032)."""
    analytic, _ = _analytic()
    at = _w4_panel(analytic)
    at.run()
    frame = at.simulate(n=25, seed=GOLDEN)
    attrs = frame.attrs
    assert attrs["seed"] == GOLDEN
    assert attrs["n"] == 25
    term_ids = [str(p.variable) for p in at.perturbations]
    assert [pair[0] for pair in attrs["term_seeds"]] == term_ids
    assert len(attrs["values_hash"]) == 64
    int(attrs["values_hash"], 16)  # parseable sha256 hex


def test_seed_derivation_rule():
    """REQ-016 rev3/REQ-051 [AT]: per-term clone seeds are exactly S_i = S + i in
    registration order, for an arbitrary seed."""
    analytic, _ = _analytic()
    at = _w4_panel(analytic)
    at.run()
    frame = at.simulate(n=10, seed=17)
    assert frame.attrs["seed"] == 17
    assert [pair[1] for pair in frame.attrs["term_seeds"]] == [17, 18]


def test_seed_reproducible_frame():
    """REQ-016 [AT]: two simulate() calls with the same seed give bit-identical
    frames and the same values_hash; a different seed differs."""
    import numpy as np

    analytic, _ = _analytic()
    at = _w4_panel(analytic)
    at.run()
    first = at.simulate(n=40, seed=GOLDEN)
    second = at.simulate(n=40, seed=GOLDEN)
    third = at.simulate(n=40, seed=GOLDEN + 3)
    assert np.array_equal(first.to_numpy(dtype=float), second.to_numpy(dtype=float))
    assert first.attrs["values_hash"] == second.attrs["values_hash"]
    assert not np.array_equal(first.to_numpy(dtype=float), third.to_numpy(dtype=float))


def test_streams_distinct_per_term():
    """REQ-016 rev2 [AT] (one-shared-seed defect): per-term clones must give
    DIFFERENT streams — term columns of one simulate() are not copies."""
    import numpy as np

    analytic, _ = _analytic()
    at = _w4_panel(analytic)
    at.run()
    frame = at.simulate(n=200, seed=GOLDEN)
    columns = [frame[col].to_numpy(dtype=float) for col in frame.columns[:-1]]
    assert len(columns) == 2
    assert not np.allclose(columns[0], columns[1])
    seeds = [pair[1] for pair in frame.attrs["term_seeds"]]
    assert len(set(seeds)) == len(seeds)


def test_control_seed_separation_rule():
    """REQ-016 rev3/REQ-051 rev3 [AT]: with S_i = S + i, a seed-S+1 run replays
    the seed-S streams one term over — control term i == golden term i+1."""
    import numpy as np

    analytic, _ = _analytic()
    at = _w4_panel(analytic)
    at.run()
    term_ids = [str(p.variable) for p in at.perturbations]
    golden = at.simulate(n=30, seed=GOLDEN)
    control = at.simulate(n=30, seed=GOLDEN + 1)
    replay = np.array_equal(
        control[term_ids[0]].to_numpy(dtype=float),
        golden[term_ids[1]].to_numpy(dtype=float),
    )
    assert replay, "control seed S+1 must replay golden stream of term i+1"
    assert not np.array_equal(
        control[term_ids[1]].to_numpy(dtype=float),
        golden[term_ids[0]].to_numpy(dtype=float),
    )


def test_window_table_per_sampler():
    """REQ-017 [AT]: stencil windows per sampler class — uniform [low-x0,
    high-x0]; normal [loc-x0-s*sigma, loc-x0+s*sigma] with s = stencil_sigmas;
    RangeSampler grid ends; all in offset space."""
    analytic, _ = _analytic()
    optic = _edmund_optic()
    at = analytic(optic)
    at.add_perturbation(
        "conic", DistributionSampler("uniform", low=-0.1, high=0.1), surface_number=1
    )
    sigma = 0.01
    at.add_perturbation(
        "thickness",
        DistributionSampler("normal", loc=7.0, scale=sigma),
        surface_number=1,
    )
    at.add_perturbation("conic", RangeSampler(-0.05, 0.05, 5), surface_number=2)
    _criterion(at, optic)
    _fake(
        at,
        lambda offs: 0.004 if next(off for off in offs if off != 0.0) < 0 else 0.006,
    )
    at.run()
    rows = at.coefficients()
    uniform_lo, uniform_hi = rows[0]["window"]
    assert (uniform_lo, uniform_hi) == (-0.1, 0.1)  # x0 = 0, exact
    normal_lo, normal_hi = rows[1]["window"]  # loc == x0 == 7.0
    _assert_close(normal_lo, -3.0 * sigma)
    _assert_close(normal_hi, 3.0 * sigma)
    grid_lo, grid_hi = rows[2]["window"]
    _assert_close(grid_lo, -0.05)
    _assert_close(grid_hi, 0.05)


def test_ab_display_symmetric_none():
    """REQ-028 [AT]: symmetric windows report a = A2*t^2, b = B1*t (t = hi);
    asymmetric windows report a = b = None (display-only pair)."""
    analytic, _ = _analytic()
    symmetric = _single_conic_panel(analytic, -0.1, 0.1)
    _fake(symmetric, lambda offs: 0.004 if offs[0] < 0 else 0.006)
    symmetric.run()
    row = symmetric.coefficients()[0]
    assert row["flags"]["symmetric"] is True
    _assert_close(row["a"], row["A2"] * 0.1 * 0.1)
    _assert_close(row["b"], row["B1"] * 0.1)

    asymmetric = _single_conic_panel(analytic, -0.2, 0.1)
    _fake(asymmetric, lambda offs: 0.003 if offs[0] < 0 else 0.008)
    asymmetric.run()
    row2 = asymmetric.coefficients()[0]
    assert row2["flags"]["symmetric"] is False
    assert row2["a"] is None
    assert row2["b"] is None


def test_beyond_stencil_fraction_and_warn():
    """REQ-031 [AT]: untruncated normal draws outside the stencil window are
    reported as a trial fraction; > 1% carries a warning in the metadata."""
    analytic, _ = _analytic()
    optic = _edmund_optic()
    at = analytic(optic, stencil_sigmas=0.5)  # narrow stencil
    sigma = 0.01
    at.add_perturbation(
        "thickness",
        DistributionSampler("normal", loc=7.0 + sigma, scale=sigma),  # biased
        surface_number=1,
    )
    _criterion(at, optic)
    _fake(at, lambda offs: 0.004 if offs[0] < 0 else 0.006)
    at.run()
    import warnings

    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        frame = at.simulate(n=500, seed=GOLDEN)
    frac = frame.attrs["beyond_stencil_frac"]
    assert frac > 0.1  # window [0.5s, 1.5s] about the mean: most mass is out
    flagged = any(
        "stencil" in str(record.message).lower() for record in records
    ) or any(
        "stencil" in str(value).lower()
        for value in frame.attrs.values()
        if isinstance(value, str)
    )
    assert flagged, "beyond-stencil fraction above 1% must attach a warning"


def test_vignette_metadata_flags():
    """REQ-046 [AT]: simulate metadata carries the vignette-limitation flag
    True plus a warning string naming the at-risk decenter/tilt class."""
    analytic, _ = _analytic()
    at = _w4_panel(analytic)
    at.run()
    frame = at.simulate(n=10, seed=GOLDEN)
    assert frame.attrs["vignette_kinks_undetectable"] is True
    at_risk = any(
        ("tilt" in str(value) or "decenter" in str(value))
        for value in frame.attrs.values()
        if isinstance(value, str)
    )
    assert at_risk, "metadata warning must name the decenter/tilt at-risk class"


def test_empirical_yield_se():
    """REQ-026 [AT]: with a limit, simulate metadata reports the empirical
    yield count/n and the binomial SE; without a limit, no yield attrs."""
    import numpy as np

    analytic, _ = _analytic()
    at = _w4_panel(analytic)
    at.run()
    n = 200
    limit = 0.011
    frame = at.simulate(n=n, seed=GOLDEN, limit=limit)
    col = frame[CRITERION_COL].to_numpy(dtype=float)
    y_emp = float(np.count_nonzero(col <= limit)) / n
    _assert_close(frame.attrs["yield"], y_emp)
    _assert_close(frame.attrs["yield_se"], math.sqrt(y_emp * (1.0 - y_emp) / n))
    plain = at.simulate(n=n, seed=GOLDEN)
    assert "yield" not in plain.attrs
    assert "yield_se" not in plain.attrs


def test_public_surface_has_no_hash_or_parity_device():
    """REQ-058 [AT]: no PUBLIC attribute/method on AnalyticTolerancing may be a
    hash or parity device (values-hash stays private)."""
    import re

    analytic, _ = _analytic()
    banned = re.compile(r"hash|parity", re.IGNORECASE)
    offenders = [
        name
        for name in dir(analytic)
        if not name.startswith("_") and banned.search(name)
    ]
    assert offenders == []


def test_internal_moments_always_centered(monkeypatch):
    """REQ-062 b [AT]: every library-path moments() call passes a finite
    center=x0 (never raw-about-0) — recorded by wrapping the sampler classes."""
    analytic, _ = _analytic()
    calls = []

    def wrap(klass):
        original = klass.moments

        def spy(self, center=None):
            calls.append(center)
            return original(self, center=center)

        return spy

    for klass in (ScalarSampler, RangeSampler, DistributionSampler):
        monkeypatch.setattr(klass, "moments", wrap(klass))

    optic = _edmund_optic()
    at = analytic(optic)
    at.add_perturbation(
        "conic", DistributionSampler("uniform", low=-0.1, high=0.1), surface_number=1
    )
    at.add_perturbation(
        "thickness",
        DistributionSampler("normal", loc=7.0, scale=0.01),
        surface_number=1,
    )
    _criterion(at, optic)
    _fake(
        at,
        lambda offs: 0.004 if next(off for off in offs if off != 0.0) < 0 else 0.006,
    )
    at.run()
    at.simulate(n=100, seed=GOLDEN)
    assert calls, "the library must consume sampler moments() on the analytic path"
    assert all(center is not None and math.isfinite(center) for center in calls), (
        f"REQ-062 b: raw-about-0 call on the library path: {calls}"
    )


def test_closed_form_vs_simulate_20k_bands():
    """REQ-063 [AT]: closed form vs 20k closed-form draws at seed Z=9001 —
    mean band |dM| <= 3S/sqrt(n), variance band |dV| <= 3V*sqrt(2/(n-1));
    quantile rows are print-only monitors (REQ-052 rev4)."""
    import numpy as np

    analytic, _ = _analytic()
    at = _w4_panel(analytic)
    at.run()
    report = list(at.summary().values())[0]
    m_closed, s_closed, v_closed = report["M"], report["S"], report["V"]
    n, seed_z = 20000, 9001
    frame = at.simulate(n=n, seed=seed_z)
    assert frame.attrs["seed"] == seed_z
    draws = frame[CRITERION_COL].to_numpy(dtype=float)
    m_hat = float(np.mean(draws))
    v_hat = float(np.var(draws, ddof=1))
    assert abs(m_hat - m_closed) <= 3.0 * s_closed / math.sqrt(n), (
        m_hat,
        m_closed,
    )
    assert abs(v_hat - v_closed) <= 3.0 * v_closed * math.sqrt(2.0 / (n - 1.0)), (
        v_hat,
        v_closed,
    )
    print(
        f"[REQ-063 monitor] median={np.median(draws):.6g} "
        f"q84.1={np.quantile(draws, 0.841):.6g}"
    )


def test_simulate_backend_portable(set_test_backend):
    """Gate I2R1-01 [AT]: simulate() draws land on plain numpy float64 on every
    available backend (no raw backend tensors leak into columns or the criterion
    arithmetic), and per-term streams stay identical to the MonteCarlo twin on
    each backend (identity preserved, not bypassed)."""
    import numpy as np

    from optiland.tolerancing import MonteCarlo

    analytic, _ = _analytic()
    at = _edmund_panel(
        analytic,
        [
            ("conic", {"surface_number": 1}, 0.1),
            ("thickness", {"surface_number": 1}, 0.05),
        ],
    )
    _fake(at, lambda offs: 0.001 * next(o for o in offs if o != 0.0))
    at.run()
    frame = at.simulate(n=40, seed=GOLDEN)
    seeds = frame.attrs["term_seeds"]
    assert [s for _, s in seeds] == [GOLDEN + i for i in range(2)]
    for term_id, _seed in seeds:
        column = frame[term_id]
        # gate I2R2-01: dtype of the COLUMN itself, before any conversion —
        # to_numpy(dtype=float) would coerce a leaked-tensor (object) column.
        assert column.dtype == np.float64, (
            f"{term_id} column dtype {column.dtype}, expected float64 "
            "(raw backend tensor leak?)"
        )
        values = column.to_numpy(dtype=float)
        assert isinstance(values, np.ndarray), f"{term_id} not numpy-backed"
        assert values.dtype == np.float64, f"{term_id} not float64"
        assert np.isfinite(values).all()

    twin = Tolerancing(_edmund_optic())
    twin.add_perturbation(
        "conic",
        DistributionSampler("uniform", low=-0.1, high=0.1, seed=GOLDEN),
        surface_number=1,
    )
    twin.add_perturbation(
        "thickness",
        DistributionSampler("uniform", low=6.95, high=7.05, seed=GOLDEN + 1),
        surface_number=1,
    )
    _criterion(twin, twin.optic)
    mc = MonteCarlo(twin)
    mc.run(40)
    results = mc.get_results()
    for term_id, _seed in seeds:
        assert np.array_equal(
            frame[term_id].to_numpy(dtype=float),
            results[term_id].to_numpy(dtype=float),
        ), f"stream identity broken for {term_id!r} on this backend"
