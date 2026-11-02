"""PR-U1 pins for closed-form sampler moments (I1 Part B).

Tests for increment I1 Part B (upstream PR-U1) of the tolerancing roadmap. They
pin the not-yet-existing moment API of SPEC-FROZEN REQ-009/REQ-010/REQ-011:
``moments(center=None)`` as a concrete ``BaseSampler`` method raising
``NotImplementedError``, overridden on ``ScalarSampler``, ``RangeSampler`` and
``DistributionSampler``, returning the ``SamplerMoments`` NamedTuple with fields
``n1..n4`` of plain Python floats. Literal fixtures W-M1..W-M5 are quoted from
SPEC-FROZEN Appendix A and compared with the REQ-032 comparator
(``math.isclose(rel_tol=1e-9, abs_tol=1e-15)``); W-M5 is asserted exact. The
file is expected RED until PR-U1 lands: every ``moments()`` call fails with an
``AttributeError`` because the method does not exist yet.
"""

from __future__ import annotations

import inspect
import math

import pytest

import optiland.backend as be
from optiland.tolerancing.perturbation import (
    BaseSampler,
    DistributionSampler,
    RangeSampler,
    ScalarSampler,
)

REL_TOL = 1e-9  # REQ-032 fixture comparator
ABS_TOL = 1e-15


def _assert_close(actual, expected):
    """Compare four returned moments with the REQ-032 comparator."""
    values = tuple(actual)
    assert len(values) == 4
    for got, want in zip(values, expected, strict=True):
        assert math.isclose(got, want, rel_tol=REL_TOL, abs_tol=ABS_TOL), (got, want)


class _ThirdPartySampler(BaseSampler):
    """Third-party-style sampler implementing only ``sample()``.

    Simulates a subclass written before ``moments()`` existed: it must stay
    instantiable (REQ-009: ``moments`` is concrete on ``BaseSampler``, NOT
    abstract, so adding it stays purely additive).
    """

    def sample(self):
        return 4.2


# ---------------------------------------------------------------------------
# Appendix A literal fixtures W-M1..W-M5 (REQ-010 / REQ-057)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("make_sampler", "expected"),
    [
        (lambda: ScalarSampler(2.5), (2.5, 6.25, 15.625, 39.0625)),
        (
            lambda: RangeSampler(0.0, 1.0, 3),
            (0.5, 0.4166666666666667, 0.375, 0.3541666666666667),
        ),
        (
            lambda: DistributionSampler("uniform", low=-0.1, high=0.2),
            (0.05, 0.01, 0.00125, 0.00022),
        ),
        (
            lambda: DistributionSampler("normal", loc=0.5, scale=0.05),
            (0.5, 0.2525, 0.12875, 0.06626875),
        ),
    ],
    ids=["wm1_scalar", "wm2_range", "wm3_uniform", "wm4_normal"],
)
def test_wm1_wm4_raw(set_test_backend, make_sampler, expected):
    """W-M1..W-M4 [REQ-057]: raw (center=None) moments match Appendix A."""
    _assert_close(make_sampler().moments(), expected)


def test_wm1_centered_form(set_test_backend):
    """W-M1/REQ-010: centered ScalarSampler moments are (value - c)**k."""
    centre = 1.0
    expected = tuple((2.5 - centre) ** k for k in (1, 2, 3, 4))
    _assert_close(ScalarSampler(2.5).moments(center=centre), expected)


def test_wm2_grid_variance_cross_check(set_test_backend):
    """W-M2 cross-check: n2 - n1**2 equals (end-start)**2*(m+1)/(12*(m-1))."""
    sampler = RangeSampler(0.0, 1.0, 3)
    moments = sampler.moments()
    variance = moments.n2 - moments.n1**2
    # closed-form grid variance, m = sampler.size = 3: 4/24 = 1/6
    closed_form = (1.0 - 0.0) ** 2 * (sampler.size + 1) / (12 * (sampler.size - 1))
    assert math.isclose(variance, closed_form, rel_tol=REL_TOL, abs_tol=ABS_TOL)


def test_wm5_centered(set_test_backend):
    """W-M5 [rev3]: centered RangeSampler(100.0, 100.3, 4) moments, exact floats.

    The nonzero first moment is a property of the float grid (REQ-062(c)
    float-parameter ground truth), not loop error — the spec re-pinned these
    floats as *asserted* (Appendix A), so they are compared with exact
    equality, not with the REQ-032 comparator.
    """
    moments = RangeSampler(100.0, 100.3, 4).moments(center=100.15)
    assert tuple(moments) == (
        -7.105427357601002e-15,
        0.0125,
        -2.6638847377968844e-16,
        0.0002562499999999915,
    )


def test_range_grid_never_reads_values(set_test_backend):
    """REQ-010 rev2: moments come from the stored grid rule, never `.values`.

    Mutating the backend ``values`` array after construction must leave
    ``moments()`` untouched (the RangeSampler moments path performs zero
    backend calls).
    """
    sampler = RangeSampler(0.0, 1.0, 3)
    expected = tuple(sampler.moments())
    sampler.values = [100.0, 200.0, 300.0]
    assert tuple(sampler.moments()) == expected


# ---------------------------------------------------------------------------
# Return-type contract (REQ-009): NamedTuple shape, plain floats, hazard doc
# ---------------------------------------------------------------------------

_MOMENT_FIXTURES = {
    "scalar": lambda: ScalarSampler(2.5).moments(),
    "range": lambda: RangeSampler(0.0, 1.0, 3).moments(),
    "uniform": lambda: DistributionSampler("uniform", low=-0.1, high=0.2).moments(),
    "normal": lambda: DistributionSampler("normal", loc=0.5, scale=0.05).moments(),
}


@pytest.mark.parametrize(
    "make_moments",
    list(_MOMENT_FIXTURES.values()),
    ids=list(_MOMENT_FIXTURES),
)
def test_return_type_plain_float(set_test_backend, make_moments):
    """REQ-009/REQ-056: all four returned values are plain floats, any backend."""
    moments = make_moments()
    for field in ("n1", "n2", "n3", "n4"):
        value = getattr(moments, field)
        assert type(value) is float


def test_backend_bit_equal_parity(set_test_backend):
    """REQ-056: moments() values are bit-equal across every available backend.

    The whole moments path performs zero backend calls (REQ-010 rev2), so the
    numpy and torch legs must produce identical plain-float tuples.
    """
    samplers = [
        ScalarSampler(2.5),
        RangeSampler(0.0, 1.0, 3),
        DistributionSampler("uniform", low=-0.1, high=0.2),
        DistributionSampler("normal", loc=0.5, scale=0.05),
    ]
    references = None
    for backend in be.list_available_backends():
        be.set_backend(backend)
        values = tuple(tuple(sampler.moments()) for sampler in samplers)
        if references is None:
            references = values
        else:
            assert values == references, f"backend {backend} differs"


def test_namedtuple_shape_and_positional_order(set_test_backend):
    """REQ-009: result is the SamplerMoments NamedTuple, fields n1..n4 in order."""
    moments = ScalarSampler(2.5).moments()
    assert type(moments).__name__ == "SamplerMoments"
    assert moments._fields == ("n1", "n2", "n3", "n4")
    n1, n2, n3, n4 = moments  # positional unpack, first..fourth moment
    _assert_close((n1, n2, n3, n4), (2.5, 6.25, 15.625, 39.0625))


def test_concrete_notimplemented_custom(set_test_backend):
    """REQ-009: BaseSampler.moments is concrete (raises), third-party-safe.

    A subclass implementing only ``sample()`` must still instantiate (the
    default is NOT an abstractmethod) and its ``moments()`` must raise
    ``NotImplementedError``.
    """
    sampler = _ThirdPartySampler()
    assert sampler.sample() == 4.2
    with pytest.raises(NotImplementedError):
        sampler.moments()


def test_center_signature_and_hazard_docstring(set_test_backend):
    """REQ-009 rev2: moments takes ``center=None`` and documents the hazard."""
    signature = inspect.signature(BaseSampler.moments)
    assert "center" in signature.parameters
    assert signature.parameters["center"].default is None
    doc = " ".join((BaseSampler.moments.__doc__ or "").split()).lower()
    # hazard doc: consumers with a nominal should pass center=<nominal>
    assert "center=" in doc
    assert "nominal" in doc


# ---------------------------------------------------------------------------
# Offset semantics (REQ-010): center=c equals the sampler shifted by -c
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "centre"),
    [(2.5, 1.0), (0.5, 0.25), (-3.0, 1.25)],
)
def test_offset_semantics_scalar_shift_equivalence(set_test_backend, value, centre):
    """ScalarSampler(v).moments(center=c) == ScalarSampler(v - c).moments()."""
    centered = ScalarSampler(value).moments(center=centre)
    shifted = ScalarSampler(value - centre).moments()
    _assert_close(centered, shifted)


@pytest.mark.parametrize(
    ("start", "end", "steps", "centre"),
    [(0.0, 1.0, 5, 0.25), (1.0, 4.0, 3, 2.5)],
)
def test_offset_semantics_range_shift_equivalence(
    set_test_backend, start, end, steps, centre
):
    """RangeSampler centered moments == moments of the grid shifted by -centre.

    The chosen endpoints are dyadic rationals, so both grids hold identical
    floats (the W-M5 grid noise only appears on grids like 100.0..100.3).
    """
    centered = RangeSampler(start, end, steps).moments(center=centre)
    shifted = RangeSampler(start - centre, end - centre, steps).moments()
    _assert_close(centered, shifted)


@pytest.mark.parametrize(
    ("low", "high", "centre"),
    [(-0.1, 0.2, 0.1), (-0.5, 0.5, 0.25)],
)
def test_offset_semantics_uniform_centered_closed_form(
    set_test_backend, low, high, centre
):
    """REQ-010 uniform form: ((high-c)**(k+1)-(low-c)**(k+1))/((k+1)(high-low))."""
    lo, hi = low - centre, high - centre
    expected = tuple(
        (hi ** (k + 1) - lo ** (k + 1)) / ((k + 1) * (high - low)) for k in (1, 2, 3, 4)
    )
    centered = DistributionSampler("uniform", low=low, high=high).moments(center=centre)
    _assert_close(centered, expected)


@pytest.mark.parametrize(
    ("low", "high", "centre"),
    [(-0.1, 0.2, 0.1)],
)
def test_offset_semantics_uniform_shift_equivalence(
    set_test_backend, low, high, centre
):
    """Uniform centered moments == raw moments of the window shifted by -centre."""
    centered = DistributionSampler("uniform", low=low, high=high).moments(center=centre)
    shifted = DistributionSampler("uniform", low=low - centre, high=high - centre)
    _assert_close(centered, shifted.moments())


@pytest.mark.parametrize(
    ("loc", "scale", "centre"),
    [(0.5, 0.05, 0.3), (0.0, 1.0, 0.0)],
)
def test_offset_semantics_normal_centered_closed_form(
    set_test_backend, loc, scale, centre
):
    """REQ-010 normal forms on delta = loc - c and var = scale**2."""
    delta = loc - centre
    var = scale * scale
    expected = (
        delta,
        delta**2 + var,
        delta**3 + 3 * delta * var,
        delta**4 + 6 * delta**2 * var + 3 * var * var,
    )
    centered = DistributionSampler("normal", loc=loc, scale=scale).moments(
        center=centre
    )
    _assert_close(centered, expected)


@pytest.mark.parametrize(
    ("loc", "scale", "centre"),
    [(0.5, 0.05, 0.3), (1.25, 0.5, 0.25)],
)
def test_offset_semantics_normal_shift_equivalence(
    set_test_backend, loc, scale, centre
):
    """Normal centered moments == raw moments of the normal shifted by -centre."""
    centered = DistributionSampler("normal", loc=loc, scale=scale).moments(
        center=centre
    )
    shifted = DistributionSampler("normal", loc=loc - centre, scale=scale)
    _assert_close(centered, shifted.moments())


# ---------------------------------------------------------------------------
# Input errors (REQ-011); sample() behavior stays untouched
# ---------------------------------------------------------------------------


def test_valueerror_unknown_kind(set_test_backend):
    """REQ-011: moments() refuses an unknown distribution name."""
    sampler = DistributionSampler("exponential")
    with pytest.raises(ValueError):
        sampler.moments()


@pytest.mark.parametrize(
    ("distribution", "params"),
    [
        ("normal", {"loc": 0.5}),
        ("normal", {"scale": 0.05}),
        ("normal", {}),
        ("uniform", {"low": -0.1}),
        ("uniform", {"high": 0.2}),
        ("uniform", {}),
    ],
    ids=[
        "normal-missing-scale",
        "normal-missing-loc",
        "normal-missing-both",
        "uniform-missing-high",
        "uniform-missing-low",
        "uniform-missing-both",
    ],
)
def test_valueerror_missing_params(set_test_backend, distribution, params):
    """REQ-011: moments() refuses valid names with missing required parameters."""
    sampler = DistributionSampler(distribution, **params)
    with pytest.raises(ValueError):
        sampler.moments()


@pytest.mark.parametrize(
    "make_sampler",
    [
        lambda: ScalarSampler(2.5),
        lambda: RangeSampler(0.0, 1.0, 3),
        lambda: DistributionSampler("normal", loc=0.5, scale=0.05),
        lambda: DistributionSampler("uniform", low=-0.1, high=0.2),
    ],
    ids=["scalar", "range", "normal", "uniform"],
)
@pytest.mark.parametrize(
    "centre", [math.nan, math.inf, -math.inf], ids=["nan", "inf", "-inf"]
)
def test_valueerror_nonfinite_center(set_test_backend, make_sampler, centre):
    """REQ-011: moments(center=...) refuses a non-finite centre on any sampler."""
    with pytest.raises(ValueError):
        make_sampler().moments(center=centre)


def test_sample_behaviour_unchanged(set_test_backend):
    """REQ-011: the moments() addition must not change sample() behavior.

    This pin is green today and must stay green through PR-U1: a complete
    normal sampler keeps sampling, and the unknown-name ``sample()`` error
    (perturbation.py: "Unknown distribution: ...") is unchanged.
    """
    sampler = DistributionSampler("normal", seed=42, loc=0.5, scale=0.05)
    assert math.isfinite(float(sampler.sample()))
    with pytest.raises(ValueError, match="Unknown distribution"):
        DistributionSampler("exponential", seed=42).sample()
