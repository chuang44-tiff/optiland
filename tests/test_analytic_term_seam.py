"""S1a term-seam tests: the private ``optiland.tolerancing._term`` module.

Self-contained (helpers replicated from ``tests/test_analytic_tolerancing.py``;
nothing imported from that module). Zero-trace unit tests build a real
``Optic`` + ``Perturbation`` and never call ``evaluate()``; the counting
context manager verifies the trace count stays zero. Every test docstring
names the mutation that turns it red.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import optiland._instrument as instrument
import optiland.backend as be
from optiland.distribution import HexagonalDistribution
from optiland.optimization.variable import Variable
from optiland.samples.simple import Edmund_49_847
from optiland.tolerancing import AnalyticTolerancing, AnalyticTolerancingError
from optiland.tolerancing._term import (
    AnalysisTerm,
    LegacyTerm,
    build_terms,
)
from optiland.tolerancing.perturbation import (
    DistributionSampler,
    Perturbation,
    RangeSampler,
    ScalarSampler,
)


# ---------------------------------------------------------------------------
# Self-contained panel helpers (mirrors of the frozen suite's helpers).
# ---------------------------------------------------------------------------
def _criterion(at, optic, hy=0.0):
    """Register the single rms_spot_size criterion (127-ray hexagonal grid)."""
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


def _edmund_panel(terms, **engine_kwargs):
    """AnalyticTolerancing on Edmund_49_847 with uniform terms.

    Terms are ``(variable_type, variable kwargs, window half-width)`` tuples.
    """
    optic = Edmund_49_847()
    at = AnalyticTolerancing(optic, **engine_kwargs)
    for variable_type, kwargs, half_width in terms:
        nominal = float(Variable(optic, variable_type, **kwargs).variable.get_value())
        sampler = DistributionSampler(
            "uniform", low=nominal - half_width, high=nominal + half_width
        )
        at.add_perturbation(variable_type, sampler, **kwargs)
    _criterion(at, optic)
    return at


class _FakeEvaluate:
    """Synthetic criterion evaluator driving the fit algebra with ZERO traces."""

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
            f"expected a single-term stencil offset, got {offsets}"
        )
        return [self.response(offsets)]


def _fake(at, response):
    """Install a _FakeEvaluate on the instance; returns the fake (trace-free)."""
    fake = _FakeEvaluate(at, response)
    at.evaluate = fake
    return fake


def _w4_panel(**engine_kwargs):
    """W4 panel: two identical W1 symmetric conic terms, uniform ±0.1."""
    at = _edmund_panel(
        [("conic", {"surface_number": 1}, 0.1), ("conic", {"surface_number": 2}, 0.1)],
        **engine_kwargs,
    )
    _fake(
        at,
        lambda offs: 0.004 if next(off for off in offs if off != 0.0) < 0 else 0.006,
    )
    return at


def _perturbation(variable_type, sampler, **kwargs):
    """Build a real Perturbation on a fresh Edmund optic (no evaluate call)."""
    return Perturbation(Edmund_49_847(), variable_type, sampler, **kwargs)


class _BareVariable:
    """Duck-typed ``Variable`` with no ``surface_number`` kwarg.

    Every real variable behaviour takes ``surface_number`` positionally, so
    the missing-kwarg branches of ``driven_probe`` / ``surface_indices`` /
    ``target_key`` can only be reached through a source like this one.
    """

    def __init__(self, type_name, kwargs):
        self.type = type_name
        self.kwargs = kwargs
        self.variable = self

    def get_value(self):
        return 0.0

    def update(self, value):
        pass


class _BareSource:
    """Duck-typed ``Perturbation`` carrying only what the seam reads."""

    def __init__(self, variable_type, sampler, **kwargs):
        self.variable = _BareVariable(variable_type, kwargs)
        self.sampler = sampler
        self.value = None


def _assert_refusal(fn, code, term_id):
    """Call ``fn()``; assert an AnalyticTolerancingError with this code/id."""
    with pytest.raises(AnalyticTolerancingError) as excinfo:
        fn()
    exc = excinfo.value
    assert type(exc) is AnalyticTolerancingError
    assert exc.code == code, f"expected code {code!r}, got {exc.code!r}: {exc}"
    assert exc.term_id == term_id, f"expected term_id {term_id!r}, got {exc.term_id!r}"
    return exc


# Golden literals captured from the UNMODIFIED tree at 8ec10bd9 (pre-move),
# asserted here on both backends; never recomputed from the new code. The
# row-dicts are backend-identical; the simulate() values_hash is per-backend
# because DistributionSampler draws are not bit-identical across backends.
_GOLDEN_ROWS = [
    {
        "term_id": "Conic Constant, Surface 1",
        "x0": 0.0,
        "window": (-0.1, 0.1),
        "evals": {"nominal": 0.0, "minus": 0.004, "plus": 0.006},
        "A2": 0.5,
        "B1": 0.01,
        "C0": -8.673617379884035e-19,
        "a": 0.005000000000000001,
        "b": 0.001,
        "m": 0.001666666666666666,
        "v": 2.555555555555556e-06,
        "share": 0.5,
        "flags": {
            "finite_ok": True,
            "points_distinct": True,
            "residual_ok": True,
            "c0_ok": True,
            "symmetric": True,
        },
        "valid": True,
    },
    {
        "term_id": "Conic Constant, Surface 2",
        "x0": 0.0,
        "window": (-0.1, 0.1),
        "evals": {"nominal": 0.0, "minus": 0.004, "plus": 0.006},
        "A2": 0.5,
        "B1": 0.01,
        "C0": -8.673617379884035e-19,
        "a": 0.005000000000000001,
        "b": 0.001,
        "m": 0.001666666666666666,
        "v": 2.555555555555556e-06,
        "share": 0.5,
        "flags": {
            "finite_ok": True,
            "points_distinct": True,
            "residual_ok": True,
            "c0_ok": True,
            "symmetric": True,
        },
        "valid": True,
    },
]
_GOLDEN_TERM_SEEDS = [
    ("Conic Constant, Surface 1", 1),
    ("Conic Constant, Surface 2", 2),
]
_GOLDEN_VALUES_HASH = {
    "numpy": "b2a11bdfbdeb63e169f7d2b447da9a0d079f5091279f073eb331d3088dde172b",
    "torch": "e5c4dca8080d21c9332cb3c5f28dd999a77c2291455943c2fa695fe78c79c6cd",
}


# ---------------------------------------------------------------------------
# Error-class identity (spec §9, first bullet).
# ---------------------------------------------------------------------------
def test_error_class_identity_three_paths():
    """Mutation: duplicate the class definition in ``analytic.py`` instead of
    re-importing it -- the ``is`` identity fails."""
    import optiland.tolerancing as package
    import optiland.tolerancing._term as term_mod
    import optiland.tolerancing.analytic as analytic_mod

    assert analytic_mod.AnalyticTolerancingError is package.AnalyticTolerancingError
    assert package.AnalyticTolerancingError is term_mod.AnalyticTolerancingError
    assert analytic_mod.AnalyticTolerancingError is term_mod.AnalyticTolerancingError
    assert issubclass(term_mod.AnalyticTolerancingError, ValueError)
    err = term_mod.AnalyticTolerancingError("m", "some-code", "term-1")
    assert err.code == "some-code"
    assert err.term_id == "term-1"
    assert str(err) == "m"
    assert term_mod.AnalyticTolerancingError("m", "some-code").term_id is None


def test_error_class_defined_in_term_module():
    """Mutation: define the class in ``analytic.py`` (even with a re-export
    shim) -- ``__module__`` stops being ``optiland.tolerancing._term``."""
    assert AnalyticTolerancingError.__module__ == "optiland.tolerancing._term"


# ---------------------------------------------------------------------------
# LegacyTerm zero-trace units (spec §9, second bullet).
# ---------------------------------------------------------------------------
def test_legacy_term_id_matches_str_variable():
    """Mutation: use ``variable.type`` (e.g. ``"conic"``) as the id -- the
    ``str(variable)`` identity fails."""
    p = _perturbation(
        "conic", DistributionSampler("uniform", low=-0.1, high=0.1), surface_number=1
    )
    with instrument.counting() as counts:
        term = LegacyTerm(p)
        assert term.id == str(p.variable) == p.label
    assert counts["trace"] == 0


def test_legacy_term_id_embeds_live_reciprocal_value():
    """Mutation: snapshot or cache ``id`` at construction (or capture ``x0``
    with it) -- the ``__str__`` live read of the reciprocal value must be
    preserved, so the id changes when the surface radius moves."""
    p = _perturbation(
        "reciprocal_radius",
        DistributionSampler("uniform", low=-0.05, high=0.05),
        surface_number=1,
    )
    with instrument.counting() as counts:
        term = LegacyTerm(p)
        before = term.id
        assert before == str(p.variable)
        assert "value:" in before
        p.variable.update(0.04)
        assert term.id == str(p.variable)
        assert term.id != before
        assert "0.04" in term.id
    assert counts["trace"] == 0


def test_legacy_term_x0_first_access_cache():
    """Mutation: make ``x0`` re-read ``get_value()`` on every access (no
    cache) -- the post-move assertion fails; conversely, freezing at
    construction (Part B row 42) fails the pre-move assertion."""
    p = _perturbation(
        "conic", DistributionSampler("uniform", low=-0.1, high=0.1), surface_number=1
    )
    with instrument.counting() as counts:
        term = LegacyTerm(p)
        # first access captures the then-current value
        assert term.x0 == 0.0
        p.variable.update(0.25)
        assert float(p.variable.variable.get_value()) == 0.25
        assert term.x0 == 0.0  # cached, not re-read
        # window and moments are built from the cached centre
        assert term.window == (-0.1, 0.1)
        assert term.moments == p.sampler.moments(center=0.0)
    assert counts["trace"] == 0


def test_legacy_term_window_table(set_test_backend):
    """Mutation: drop the ``- x0`` shift (absolute bounds) -- the nonzero-x0
    uniform/normal cases fail."""
    # uniform about a nonzero nominal
    p = _perturbation(
        "thickness",
        DistributionSampler("uniform", low=6.9, high=7.1),
        surface_number=1,
    )
    term = LegacyTerm(p)
    assert term.x0 == 7.0
    low, high = term.window
    assert math.isclose(low, -0.1, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(high, 0.1, rel_tol=0.0, abs_tol=1e-12)
    # normal about a nonzero nominal, default stencil_sigmas=3.0
    q = _perturbation(
        "thickness",
        DistributionSampler("normal", loc=7.0, scale=0.01),
        surface_number=1,
    )
    assert LegacyTerm(q).window == (-0.03, 0.03)
    # normal centred away from x0: mid = loc - x0
    r = _perturbation(
        "thickness",
        DistributionSampler("normal", loc=7.02, scale=0.01),
        surface_number=1,
    )
    low, high = LegacyTerm(r).window
    assert math.isclose(low, -0.01, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(high, 0.05, rel_tol=0.0, abs_tol=1e-12)
    # RangeSampler grid ends shifted by x0
    s = _perturbation("thickness", RangeSampler(6.95, 7.05, 5), surface_number=1)
    low, high = LegacyTerm(s).window
    assert math.isclose(low, -0.05, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(high, 0.05, rel_tol=0.0, abs_tol=1e-12)


def test_legacy_term_window_stencil_sigmas_plumbing():
    """Mutation: hard-code ``3.0`` in ``LegacyTerm.window`` -- the
    ``stencil_sigmas=2.0`` half-width fails (and an import from
    ``analytic.py`` would cycle)."""
    p = _perturbation(
        "thickness",
        DistributionSampler("normal", loc=7.0, scale=0.01),
        surface_number=1,
    )
    assert build_terms([p], stencil_sigmas=2.0)[0].window == (-0.02, 0.02)
    assert LegacyTerm(p, stencil_sigmas=2.0).window == (-0.02, 0.02)
    assert LegacyTerm(p).window == (-0.03, 0.03)  # default 3.0


@pytest.mark.parametrize(
    ("sampler", "code", "message"),
    [
        (ScalarSampler(1.0), "zero-window", "scalar sampler has no sweep width"),
        (
            RangeSampler(0.0, 1.0, 1),
            "zero-window",
            "1-point grid is zero-window",
        ),
        (RangeSampler(0.0, float("inf"), 5), "nonfinite", "non-finite grid endpoints"),
        (RangeSampler(0.5, 0.5, 5), "zero-window", "degenerate grid endpoints"),
        (
            DistributionSampler("uniform", low=0.5, high=0.5),
            "zero-window",
            "uniform high == low",
        ),
        (
            DistributionSampler("uniform", low=float("nan"), high=1.0),
            "nonfinite",
            "non-finite window parameter",
        ),
        (
            DistributionSampler("normal", loc=0.0, scale=0.0),
            "zero-window",
            "normal half-width is zero",
        ),
        (
            DistributionSampler("normal", loc=float("inf"), scale=0.01),
            "nonfinite",
            "non-finite window parameter",
        ),
    ],
)
def test_legacy_term_window_refusals(sampler, code, message):
    """Mutation: drop a bounds gate (e.g. ``high == low``) -- the wrong code
    or a later moments error fires instead; or re-raise the raw sampler
    exception from moments -- the refusal type changes."""
    p = _perturbation("conic", sampler, surface_number=1)
    term = LegacyTerm(p)
    with instrument.counting() as counts:
        exc = _assert_refusal(lambda: term.window, code, term.id)
    assert counts["trace"] == 0
    assert str(exc) == f"{code}: {message}"


def test_legacy_term_window_unknown_family(set_test_backend):
    """Mutation: refuse the unknown family without calling moments first --
    a sampler whose ``moments()`` raises must give the moments refusal, not
    the unsupported-family one; and drop the moments call entirely -- a
    working-moments unknown family must still refuse as unsupported."""
    # moments() refuses: the moments refusal fires first, exactly as the
    # pre-seam _window fallthrough did.
    p = _perturbation(
        "conic", DistributionSampler("exponential", low=0.0), surface_number=1
    )
    term = LegacyTerm(p)
    with instrument.counting() as counts:
        exc = _assert_refusal(
            lambda: term.window, "distribution", term.id
        )
    assert counts["trace"] == 0
    assert str(exc) == "distribution: moments() refused for this sampler"

    # moments() works but there is no window table entry.
    class _WorkingUnknownSampler(BaseSamplerLike):
        pass

    q = _perturbation("conic", _WorkingUnknownSampler(), surface_number=1)
    unknown = LegacyTerm(q)
    with instrument.counting() as counts:
        exc = _assert_refusal(lambda: unknown.window, "distribution", unknown.id)
    assert counts["trace"] == 0
    assert str(exc) == f"distribution: unsupported family {_WorkingUnknownSampler.__name__}"


class BaseSamplerLike:
    """Stand-in sampler whose ``moments`` succeeds but has no window entry."""

    def moments(self, center=None):
        return (0.0, 1.0, 0.0, 3.0)


def test_legacy_term_moments_centered_at_x0(set_test_backend):
    """Mutation: call ``sampler.moments()`` without ``center`` (raw-about-0)
    -- the equality with ``moments(center=x0)`` fails at x0 != 0."""
    p = _perturbation(
        "thickness",
        DistributionSampler("uniform", low=6.9, high=7.1),
        surface_number=1,
    )
    with instrument.counting() as counts:
        term = LegacyTerm(p)
        assert term.moments == p.sampler.moments(center=term.x0)
        assert term.moments != p.sampler.moments()  # raw-about-0 differs
        assert term.moments.n1 == 0.0
    assert counts["trace"] == 0


def test_legacy_term_moments_refusal(set_test_backend):
    """Mutation: let the raw ``ValueError`` from the sampler propagate instead
    of converting it to the ``distribution`` refusal."""
    p = _perturbation(
        "conic", DistributionSampler("normal", loc=0.0), surface_number=1
    )  # missing scale -> moments() raises ValueError
    term = LegacyTerm(p)
    with instrument.counting() as counts:
        exc = _assert_refusal(lambda: term.moments, "distribution", term.id)
    assert counts["trace"] == 0
    assert str(exc) == "distribution: moments() refused for this sampler"


def test_legacy_term_write_offset_and_restore_sync_value():
    """Mutation: delete the ``source.value = value`` sync line -- the live
    variable assertion passes but the ``.value`` assertion fails."""
    p = _perturbation(
        "thickness",
        DistributionSampler("uniform", low=6.9, high=7.1),
        surface_number=1,
    )
    with instrument.counting() as counts:
        term = LegacyTerm(p)
        x0 = term.x0
        assert x0 == 7.0
        term.write_offset(0.05)
        assert float(p.variable.variable.get_value()) == x0 + 0.05
        assert p.value == x0 + 0.05
        term.restore()
        assert float(p.variable.variable.get_value()) == x0
        assert p.value == x0
    assert counts["trace"] == 0


def test_legacy_term_draw_seed_semantics(set_test_backend):
    """Mutation: ignore the seed and always draw from ``sampler.generator``
    -- two seeded calls would differ; or seed the sampler generator instead
    of a clone -- the same-seed reproducibility fails."""
    p = _perturbation(
        "conic",
        DistributionSampler("uniform", low=-0.1, high=0.1),
        surface_number=1,
    )
    term = LegacyTerm(p)
    first = term.draw(10, 7)
    second = term.draw(10, 7)
    assert isinstance(first, np.ndarray) and first.dtype == np.float64
    assert np.array_equal(first, second)  # same seed -> identical
    assert not np.array_equal(first, term.draw(10, 8))  # different seed -> differs
    assert np.isfinite(first).all()


def test_legacy_term_draw_seed_none_advances_generator(set_test_backend):
    """Mutation: replace the sampler's generator with a fixed
    ``be.default_rng(0)`` -- the two seed=None draws would be identical."""
    p = _perturbation(
        "conic",
        DistributionSampler("uniform", low=-0.1, high=0.1),
        surface_number=1,
    )
    term = LegacyTerm(p)
    first = term.draw(10, None)
    second = term.draw(10, None)
    assert not np.array_equal(first, second)
    assert np.isfinite(first).all() and np.isfinite(second).all()


def test_legacy_term_draw_range_seed_independent(set_test_backend):
    """Mutation: draw the RangeSampler grid from a seeded RNG instead of
    tiling the clone -- the draws would depend on the seed."""
    if be.get_backend() == "torch":
        pytest.skip("RangeSampler.values are torch tensors under torch; the "
                    "verbatim clone/tile path is a pre-existing limitation")
    p = _perturbation("conic", RangeSampler(-0.1, 0.1, 5), surface_number=1)
    term = LegacyTerm(p)
    assert np.array_equal(term.draw(12, 1), term.draw(12, 99))
    assert np.array_equal(term.draw(12, None), term.draw(12, 1))
    assert list(term.draw(12, 1)) == list(np.tile(np.linspace(-0.1, 0.1, 5), 3)[:12])


def test_legacy_term_draw_scalar_refuses(set_test_backend):
    """Mutation: return the scalar value instead of refusing -- the
    ``distribution`` refusal disappears."""
    p = _perturbation("conic", ScalarSampler(1.0), surface_number=1)
    term = LegacyTerm(p)
    with instrument.counting() as counts:
        exc = _assert_refusal(lambda: term.draw(5, 1), "distribution", term.id)
    assert counts["trace"] == 0
    assert str(exc) == f"distribution: {term.id}: cannot draw"


def test_legacy_term_draw_numpy_float64(set_test_backend):
    """Mutation: return the raw backend array without
    ``be.to_numpy(...).astype(float)`` -- the torch leg leaks a tensor."""
    p = _perturbation(
        "thickness",
        DistributionSampler("normal", loc=7.0, scale=0.01),
        surface_number=1,
    )
    draws = LegacyTerm(p).draw(20, 3)
    assert isinstance(draws, np.ndarray)
    assert draws.dtype == np.float64
    assert np.isfinite(draws).all()
    assert draws.shape == (20,)


def test_legacy_term_driven_probe_stripping():
    """Mutation: stop stripping ``reciprocal_`` (or stop returning ``None``
    for a missing ``surface_number``) -- the probe shape changes."""
    rr = _perturbation(
        "reciprocal_radius",
        DistributionSampler("uniform", low=-0.05, high=0.05),
        surface_number=1,
    )
    assert LegacyTerm(rr).driven_probe == ("radius", 1)
    # a variable whose kwargs carry no surface_number -> None surface
    dec = _perturbation(
        "decenter",
        DistributionSampler("uniform", low=-0.1, high=0.1),
        surface_number=1,
        axis="x",
    )
    # surface_number present: probe carries it (the None branch is covered
    # by the kwargs-less entry below).
    assert LegacyTerm(dec).driven_probe == ("decenter", 1)
    bare = _BareSource("conic", DistributionSampler("uniform", low=-0.1, high=0.1))
    assert LegacyTerm(bare).driven_probe == ("conic", None)
    assert LegacyTerm(bare).target_key == ("conic", ())


def test_legacy_term_target_key_canonicalisation():
    """Mutation: keep ``reciprocal_`` in the type or return unsorted kwargs
    -- ``reciprocal_radius`` would no longer canonicalise to ``radius``."""
    rr = _perturbation(
        "reciprocal_radius",
        DistributionSampler("uniform", low=-0.05, high=0.05),
        surface_number=1,
    )
    assert LegacyTerm(rr).target_key == ("radius", (("surface_number", 1),))
    dec = _perturbation(
        "decenter",
        DistributionSampler("uniform", low=-0.1, high=0.1),
        surface_number=2,
        axis="x",
    )
    assert LegacyTerm(dec).target_key == (
        "decenter",
        (("axis", "x"), ("surface_number", 2)),
    )


def test_legacy_term_span_and_surface_indices():
    """Mutation: return ``window[1] - window[0]`` signed (or a different
    quantity) -- the absolute span fails; return ``(surface_number,)``
    unconditionally -- the no-kwarg branch fails."""
    p = _perturbation(
        "conic", DistributionSampler("uniform", low=-0.1, high=0.1), surface_number=1
    )
    term = LegacyTerm(p)
    assert term.span() == abs(term.window[1] - term.window[0])
    assert term.span() == 0.2
    assert term.surface_indices() == (1,)
    q = _BareSource("conic", DistributionSampler("uniform", low=-0.1, high=0.1))
    assert LegacyTerm(q).surface_indices() == ()


def test_legacy_term_offsets_centre_on_cached_x0():
    """Mutation: centre on the live variable value -- after the move, the
    offsets would shift by the move."""
    p = _perturbation(
        "thickness",
        DistributionSampler("uniform", low=6.9, high=7.1),
        surface_number=1,
    )
    term = LegacyTerm(p)
    assert term.x0 == 7.0  # capture before the move
    p.variable.update(7.5)
    assert float(p.variable.variable.get_value()) == 7.5
    got = term.offsets(np.array([7.0, 7.1, 6.9]))
    assert np.allclose(got, np.array([0.0, 0.1, -0.1]), rtol=0.0, atol=1e-12)


def test_analysis_term_is_abstract():
    """Mutation: make the ABC instantiable (drop ``@abstractmethod``) -- a
    bare ``AnalysisTerm()`` would succeed instead of raising."""
    with pytest.raises(TypeError):
        AnalysisTerm()


# ---------------------------------------------------------------------------
# build_terms (spec §9, third bullet).
# ---------------------------------------------------------------------------
def test_build_terms_registration_order_and_source_identity():
    """Mutation: sort the panel (e.g. by phase via ordered_perturbations) --
    registration order breaks; copy the entry -- the ``is`` identity fails."""
    optic = Edmund_49_847()
    entries = [
        Perturbation(
            optic,
            "radius",
            DistributionSampler("uniform", low=19.9, high=20.1),
            surface_number=1,
        ),
        Perturbation(
            optic,
            "conic",
            DistributionSampler("uniform", low=-0.1, high=0.1),
            surface_number=1,
        ),
        Perturbation(
            optic,
            "thickness",
            DistributionSampler("uniform", low=6.9, high=7.1),
            surface_number=1,
        ),
    ]
    with instrument.counting() as counts:
        terms = build_terms(entries)
    assert counts["trace"] == 0
    assert [term.source for term in terms] == entries
    for term, entry in zip(terms, entries, strict=True):
        assert term.source is entry
        assert isinstance(term, LegacyTerm)
    assert [term.id for term in terms] == [str(e.variable) for e in entries]


def test_build_terms_empty_panel():
    """Mutation: raise in ``build_terms`` for an empty panel -- the
    ``no-terms`` refusal must stay engine-side in ``run()``."""
    assert build_terms([]) == []


def test_build_terms_construction_is_lazy():
    """Mutation: access a term property during construction (eager snapshot)
    -- the cache would be set before any first access, and a move between
    construction and first access would be invisible."""
    p = _perturbation(
        "conic", DistributionSampler("uniform", low=-0.1, high=0.1), surface_number=1
    )
    with instrument.counting() as counts:
        term = build_terms([p])[0]
        assert term._x0 is None and term._window is None and term._moments is None
        # move before first access: the capture must see the moved value
        p.variable.update(0.4)
        assert term.x0 == 0.4
    assert counts["trace"] == 0


def test_build_terms_tolerance_entry_crashes_at_ids():
    """Mutation: add an isinstance dispatch / new refusal in ``build_terms``
    -- the bare ``AttributeError`` from the ``ids`` comprehension must stay,
    zero traces, before any write."""
    from optiland.tolerancing.tolerance import Tolerance
    from optiland.tolerancing.registry import tolerance_registry

    optic = Edmund_49_847()
    p = Perturbation(
        optic,
        "conic",
        DistributionSampler("uniform", low=-0.1, high=0.1),
        surface_number=1,
    )
    tolerance = Tolerance(
        tolerance_registry.get("conic")(optic, surface_number=1), -0.1, 0.1
    )
    at = AnalyticTolerancing(optic)
    _criterion(at, optic)
    at.perturbations = [p, tolerance]
    live_before = float(p.variable.variable.get_value())
    with instrument.counting() as counts:
        with pytest.raises(AttributeError, match="'Tolerance' object has no attribute 'variable'"):
            at.run()
    assert counts["trace"] == 0
    assert float(p.variable.variable.get_value()) == live_before
    assert p.value is None


# ---------------------------------------------------------------------------
# simulate() after a failed re-run (spec §9, fourth bullet).
# ---------------------------------------------------------------------------
def test_simulate_after_failed_rerun_keeps_run1_terms():
    """Mutation: assign ``self._terms`` at ``build_terms`` time (before the
    pre-sweep refusals) or have ``simulate()`` rebuild terms -- the run-1
    list identity and the run-1-centred draws break."""
    at = _w4_panel()
    at.run()
    run1_terms = at._terms
    first = at.simulate(n=40, seed=1)
    assert at._terms is run1_terms

    # echo refusal on the re-run (pre-sweep-independent failure)
    calls = {"n": 0}

    def jittery():
        calls["n"] += 1
        return [1e-11] if calls["n"] == 2 else [0.0]

    at.evaluate = jittery
    with pytest.raises(AnalyticTolerancingError) as excinfo:
        at.run()
    assert excinfo.value.code == "echo"
    assert at._terms is run1_terms  # success-path-only assignment

    # simulate() still centres on the run-1 snapshot against run-1 rows
    second = at.simulate(n=40, seed=1)
    assert np.array_equal(first.to_numpy(dtype=float), second.to_numpy(dtype=float))
    assert second.attrs["values_hash"] == first.attrs["values_hash"]
    assert at._terms is run1_terms


def test_simulate_after_presweep_failed_rerun_keeps_run1_terms():
    """Mutation: capture ``x0`` at ``build_terms`` (before the pre-sweep
    refusals) -- the second run would freeze a moved value and the
    identity assertion would fail."""
    optic = Edmund_49_847()
    at = AnalyticTolerancing(optic)
    nominal = float(
        Variable(optic, "radius", surface_number=1).variable.get_value()
    )
    at.add_perturbation(
        "radius",
        DistributionSampler("uniform", low=nominal - 0.1, high=nominal + 0.1),
        surface_number=1,
    )
    _criterion(at, optic)
    _fake(at, lambda offs: 0.004 if next(off for off in offs if off != 0.0) < 0 else 0.006)
    at.run()
    run1_terms = at._terms
    first = at.simulate(n=40, seed=1)

    # break the pre-sweep phase: a curvature solve on surface 1 makes the
    # radius term driven (the run-1 term is untouched; only a fresh build
    # would see the new solve)
    at.optic.solves.add("marginal_ray_angle_curvature", surface_idx=1, angle=0.01)
    with pytest.raises(AnalyticTolerancingError) as excinfo:
        at.run()
    assert excinfo.value.code == "driven"
    assert at._terms is run1_terms

    second = at.simulate(n=40, seed=1)
    assert np.array_equal(first.to_numpy(dtype=float), second.to_numpy(dtype=float))
    assert at._terms is run1_terms


# ---------------------------------------------------------------------------
# Draws: per-backend only (spec §9, fifth bullet). No cross-backend
# bit-equality claim -- draws are not bit-identical across backends.
# ---------------------------------------------------------------------------
def test_draws_per_backend_finite_float64_reproducible(set_test_backend):
    """Mutation: return the raw backend array -- the dtype assertion fails on
    the torch leg; or use a shared stream -- same-seed reproducibility
    fails on both."""
    p = _perturbation(
        "conic",
        DistributionSampler("uniform", low=-0.1, high=0.1),
        surface_number=1,
    )
    term = LegacyTerm(p)
    first = term.draw(32, 11)
    second = term.draw(32, 11)
    assert isinstance(first, np.ndarray)
    assert first.dtype == np.float64
    assert np.isfinite(first).all()
    assert np.array_equal(first, second)


def test_draws_normal_per_backend_finite_float64(set_test_backend):
    """Mutation: skip ``be.to_numpy(...).astype(float)`` for the normal
    branch -- the torch leg leaks a tensor into the column."""
    p = _perturbation(
        "thickness",
        DistributionSampler("normal", loc=7.0, scale=0.01),
        surface_number=1,
    )
    draws = LegacyTerm(p).draw(32, 5)
    assert isinstance(draws, np.ndarray)
    assert draws.dtype == np.float64
    assert np.isfinite(draws).all()
    assert draws.shape == (32,)


# ---------------------------------------------------------------------------
# Golden parity (spec §9, sixth bullet).
# ---------------------------------------------------------------------------
def test_run_rows_golden_parity_w4(set_test_backend):
    """Mutation: swap minus/plus in the stencil call -- ``evals`` go red;
    centre ``simulate()`` offsets on the live value instead of the run()-time
    snapshot -- the per-backend ``values_hash`` goes red."""
    at = _w4_panel()
    at.run()
    assert at.coefficients() == _GOLDEN_ROWS
    frame = at.simulate(n=40, seed=1)
    assert frame.attrs["term_seeds"] == _GOLDEN_TERM_SEEDS
    assert frame.attrs["values_hash"] == _GOLDEN_VALUES_HASH[be.get_backend()]
    assert frame.attrs["seed"] == 1 and frame.attrs["n"] == 40
