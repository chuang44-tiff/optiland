"""Tests for the private buildability screen surface (F4).

Small sample optics with real F2 production for a small number of integration
cases; synthetic/model doubles for the summary unit cases so tests stay fast.
Every numeric leg runs on both backends via ``set_test_backend`` and compares
with ``assert_allclose`` from ``tests/utils.py``. Each test docstring names the
mutation that makes it red. No full MC benchmark is run here (that is F5).
"""

from __future__ import annotations

import math

import pytest

import optiland.backend as be
from optiland.optimization.operand.operand import operand_registry
from optiland.samples.objectives import CookeTriplet
from optiland.tolerancing._buildability_model import FocusResult
from optiland.tolerancing._buildability_screen import BuildabilityScreen
from optiland.tolerancing._term import AnalyticTolerancingError
from optiland.tolerancing.distributions import TruncatedNormal, Uniform
from optiland.tolerancing.perturbation import ScalarSampler
from optiland.tolerancing.registry import tolerance_registry
from tests.utils import assert_allclose


def _two_rows(panel):
    """Add a two-row panel: radius and thickness on surface 1."""
    panel.add_tolerance("radius", limit=0.1, surface_number=1)
    panel.add_tolerance("thickness", limit=0.05, surface_number=1)


def _expect_refusal(fn, code: str, match: str | None = None):
    """Assert that ``fn()`` raises ``AnalyticTolerancingError`` with ``code``."""
    with pytest.raises(AnalyticTolerancingError) as excinfo:
        fn()
    assert excinfo.value.code == code
    assert str(excinfo.value).startswith(f"{code}: ")
    if match is not None:
        assert match in str(excinfo.value)
    return excinfo.value


def _stub_screen(values, *, at_bound=None, threshold=1.0, seed=123, pack_sha="stub"):
    """Build a ``BuildabilityScreen`` whose last screen result is stubbed.

    The instance is constructed without touching a real optic (``optic=None``)
    and the acquired pack/model/result/metadata are filled with doubles, so the
    summary unit cases stay fast and backend-agnostic.
    """
    screen = BuildabilityScreen(None)  # type: ignore[arg-type]
    n = len(values)
    if at_bound is None:
        at_bound = [False] * n
    screen._pack = type("StubPack", (), {"sha256": pack_sha, "keys": ("k0",)})()
    screen._result = FocusResult(
        values=be.asarray(values, dtype=float),
        field_rms2=be.asarray([[v] for v in values], dtype=float),
        focus=be.zeros(n),
        at_bound=be.asarray(at_bound, dtype=bool),
        offsets=be.zeros((n, 1)),
    )
    screen._screen_meta = {
        "n": n,
        "seed": seed,
        "threshold": threshold,
        "pack_sha256": pack_sha,
        "row_keys": ("k0",),
        "backend": be.get_backend(),
    }
    return screen


# ---------------------------------------------------------------------------
# 1. Integration: run() returns pack/checks/restoration; screen() evaluates the
#    same pack on both backends.
# ---------------------------------------------------------------------------


def test_run_returns_pack_checks_restoration_and_screen_runs(set_test_backend):
    """``run()`` returns pack/checks/restoration and ``screen()`` evaluates.

    Mutation that makes it red: returning a bare ``ProductionResult`` from
    ``run()``, skipping the pack validation, or not building the F3 model from
    the acquired pack.
    """
    optic = CookeTriplet()
    screen = BuildabilityScreen(optic)
    _two_rows(screen)
    record = screen.run()
    assert isinstance(record, dict)
    assert "pack" in record and "checks" in record and "restoration" in record
    assert record["restoration"]["bit_identical"] is True
    assert record["restoration"]["geometry_identity_preserved"] is True
    assert record["pack"].K == 2
    assert record["pack_sha256"] == record["pack"].sha256
    assert record["keys"] == record["pack"].keys
    result = screen.screen(0.5, n=50, seed=7)
    assert isinstance(result, FocusResult)
    assert be.shape(result.values) == (50,)
    assert bool(be.all(be.isfinite(result.values)))
    summary = screen.summary()
    assert summary["n"] == 50
    assert summary["seed"] == 7
    assert summary["pack_sha256"] == record["pack_sha256"]
    assert summary["distribution_mismatch"] is None
    assert "left tail" in summary["does_not_prove"]


def test_screen_uses_acquired_pack_and_reproduces_per_backend(set_test_backend):
    """``screen()`` evaluates the pack acquired by ``run()`` (same object).

    Mutation that makes it red: re-acquiring the pack inside ``screen()``
    (producing a different pack object and digest), or caching results in a
    module-level store keyed by ``id(optic)``.

    The test is parametrized over both backends by ``set_test_backend``; within
    one backend, repeated ``screen()`` calls with the same ``(seed, n)`` are
    reproducible. Cross-backend draw identity is NOT claimed (the backend RNG
    APIs differ), and the ray-traced pack digest is NOT asserted equal across
    backends (captures differ in the last bits).
    """
    optic = CookeTriplet()
    screen = BuildabilityScreen(optic)
    _two_rows(screen)
    record = screen.run()
    pack = record["pack"]
    # screen() must use the very pack object acquired by run().
    result_a = screen.screen(0.5, n=20, seed=11)
    assert screen._pack is pack
    # Same (seed, n) on the same backend reproduces identical draws and values.
    result_b = screen.screen(0.5, n=20, seed=11)
    assert be.array_equal(result_a.offsets, result_b.offsets)
    assert be.array_equal(result_a.values, result_b.values)
    # A different seed produces a different stream.
    result_c = screen.screen(0.5, n=20, seed=12)
    assert not be.array_equal(result_a.offsets, result_c.offsets)
    # The summary metadata tracks the last screen() call.
    summary = screen.summary()
    assert summary["seed"] == 12
    assert summary["n"] == 20
    assert summary["pack_sha256"] == pack.sha256


# ---------------------------------------------------------------------------
# 2. Refusals: screen() before run() and summary() before screen().
# ---------------------------------------------------------------------------


def test_screen_before_run_refuses_stale_results(set_test_backend):
    """``screen()`` before ``run()`` refuses with ``stale-results``.

    Mutation that makes it red: lazily acquiring a pack inside ``screen()``
    instead of requiring a successful ``run()`` first.
    """
    optic = CookeTriplet()
    screen = BuildabilityScreen(optic)
    _expect_refusal(lambda: screen.screen(0.5, n=10), "stale-results")


def test_summary_before_screen_refuses_stale_results(set_test_backend):
    """``summary()`` before ``screen()`` refuses with ``stale-results``.

    Mutation that makes it red: returning an empty/default summary when no
    screen result exists instead of refusing.
    """
    optic = CookeTriplet()
    screen = BuildabilityScreen(optic)
    _expect_refusal(screen.summary, "stale-results")
    # After run() but before screen(), summary() still refuses.
    _two_rows(screen)
    screen.run()
    _expect_refusal(screen.summary, "stale-results")


# ---------------------------------------------------------------------------
# 3. Summary statistics on a known small array (synthetic double).
# ---------------------------------------------------------------------------


def test_summary_statistics_known_array(set_test_backend):
    """Yield, binomial SE, population std, min, and Type-7 quantiles are exact.

    Mutation that makes it red: using sample std (ddof=1) instead of population
    std, using a nearest-rank quantile instead of Type-7, or computing the
    binomial SE with the wrong formula.
    """
    values = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    threshold = 0.5
    screen = _stub_screen(values, threshold=threshold, seed=42, pack_sha="abc123")
    summary = screen.summary()
    n = len(values)
    # yield: values <= 0.5 -> 5 of 10
    assert_allclose([summary["yield"]], [0.5])
    expected_se = math.sqrt(0.5 * 0.5 / n)
    assert_allclose([summary["yield_se"]], [expected_se])
    # population std (ddof=0) of 0.1..1.0
    mean = sum(values) / n
    var = sum((v - mean) ** 2 for v in values) / n
    assert_allclose([summary["mean"]], [mean])
    assert_allclose([summary["std"]], [math.sqrt(var)])
    assert_allclose([summary["min"]], [0.1])
    # Type-7 quantiles on sorted values 0.1..1.0 (n=10, step 0.1)
    # q05: position (10-1)*0.05 = 0.45 -> 0.1 + 0.45*(0.2-0.1) = 0.145
    assert_allclose([summary["q05"]], [0.145], rtol=1e-10, atol=1e-12)
    # q50: position 9*0.5 = 4.5 -> (0.5+0.6)/2 = 0.55
    assert_allclose([summary["q50"]], [0.55], rtol=1e-10, atol=1e-12)
    # p90: position 9*0.9 = 8.1 -> 0.9 + 0.1*(1.0-0.9) = 0.91
    assert_allclose([summary["p90"]], [0.91], rtol=1e-10, atol=1e-12)
    assert summary["n_at_bound"] == 0
    assert summary["pack_sha256"] == "abc123"
    assert summary["threshold"] == threshold
    assert summary["seed"] == 42
    assert summary["distribution_mismatch"] is None
    assert "left tail" in summary["does_not_prove"]


# ---------------------------------------------------------------------------
# 4. P90 SE: finite case and explicit unavailable reason for a degenerate array.
# ---------------------------------------------------------------------------


def test_p90_se_finite_case(set_test_backend):
    """P90 SE is finite and positive for a spread-out array.

    Mutation that makes it red: returning ``None`` unconditionally, or using a
    nearest-rank density instead of the Type-7 spacing estimator.
    """
    # A spread-out array with n=1000: the density window is valid and the
    # spacing x(pb)-x(pa) is positive.
    values = [i / 1000.0 for i in range(1, 1001)]
    screen = _stub_screen(values, threshold=2.0)
    summary = screen.summary()
    assert summary["p90_se"] is not None
    assert summary["p90_se"] > 0.0
    assert math.isfinite(summary["p90_se"])
    assert summary["p90_se_reason"] is None
    # Hand-check the estimator: p=0.9, h=1/sqrt(1000), pa=p-h, pb=p+h
    n = 1000
    h = 1.0 / math.sqrt(n)
    pa, pb = 0.9 - h, 0.9 + h

    def type7(sorted_vals, p):
        q = (len(sorted_vals) - 1) * p
        lo, hi = math.floor(q), math.ceil(q)
        if lo == hi:
            return sorted_vals[lo]
        return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (q - lo)

    srt = sorted(values)
    x_pa, x_pb = type7(srt, pa), type7(srt, pb)
    f_hat = (pb - pa) / (x_pb - x_pa)
    expected = math.sqrt(0.9 * 0.1 / n) / f_hat
    assert_allclose([summary["p90_se"]], [expected], rtol=1e-10, atol=1e-12)


def test_p90_se_degenerate_array_refuses_with_reason(set_test_backend):
    """An all-equal array gives ``p90_se=None`` with ``zero-density`` reason.

    Mutation that makes it red: returning ``0.0`` (which would misreport
    certainty) or silently dropping the reason.
    """
    values = [0.5] * 100
    screen = _stub_screen(values, threshold=1.0)
    summary = screen.summary()
    assert summary["p90_se"] is None
    assert summary["p90_se_reason"] == "zero-density"
    # The P90 value itself is still reported (the degenerate value).
    assert_allclose([summary["p90"]], [0.5])


def test_p90_se_n_lt_2_refusal(set_test_backend):
    """A single-value array gives ``p90_se=None`` with ``n-lt-2`` reason.

    Mutation that makes it red: dividing by ``n-1`` or accepting ``n=1`` for
    the density estimator.
    """
    screen = _stub_screen([0.3], threshold=1.0)
    summary = screen.summary()
    assert summary["p90_se"] is None
    assert summary["p90_se_reason"] == "n-lt-2"
    assert_allclose([summary["p90"]], [0.3])
    assert_allclose([summary["q05"]], [0.3])
    assert_allclose([summary["q50"]], [0.3])


# ---------------------------------------------------------------------------
# 5. At-bound count and pack hash metadata.
# ---------------------------------------------------------------------------


def test_at_bound_count_and_pack_hash_metadata(set_test_backend):
    """``n_at_bound`` counts True flags and ``pack_sha256`` matches the pack.

    Mutation that makes it red: counting ``~at_bound`` instead of ``at_bound``,
    or reporting a hash of something other than the acquired pack.
    """
    values = [0.1, 0.2, 0.3, 0.4, 0.5]
    at_bound = [True, False, True, False, False]
    screen = _stub_screen(values, at_bound=at_bound, threshold=1.0, pack_sha="deadbeef")
    summary = screen.summary()
    assert summary["n_at_bound"] == 2
    assert summary["pack_sha256"] == "deadbeef"


# ---------------------------------------------------------------------------
# 6. Repeated run()/screen() replaces results and preserves restoration.
# ---------------------------------------------------------------------------


def test_repeated_run_and_screen_replace_results(set_test_backend):
    """A second ``run()``/``screen()`` replaces the previous result and metadata.

    Mutation that makes it red: accumulating results in a module-level store,
    or keeping the first screen result after a second ``screen()`` call.
    """
    optic = CookeTriplet()
    screen = BuildabilityScreen(optic)
    _two_rows(screen)
    first = screen.run()
    screen.screen(0.5, n=20, seed=1)
    first_summary = screen.summary()
    # A second screen() with different n/seed replaces the result and metadata.
    second_result = screen.screen(0.5, n=30, seed=2)
    second_summary = screen.summary()
    assert second_summary["n"] == 30
    assert second_summary["seed"] == 2
    assert be.shape(second_result.values) == (30,)
    assert first_summary["n"] == 20
    # A second run() re-acquires and preserves the restoration record.
    second = screen.run()
    assert second["restoration"]["bit_identical"] is True
    assert (
        second["restoration"]["initial_fingerprint"]
        == first["restoration"]["initial_fingerprint"]
    )
    # After the new run(), summary() refuses until screen() runs again.
    _expect_refusal(screen.summary, "stale-results")


# ---------------------------------------------------------------------------
# 7. No global registry mutation or package export.
# ---------------------------------------------------------------------------


def test_no_global_registry_mutation_or_package_export(set_test_backend):
    """Constructing and running the screen mutates no global registry.

    Mutation that makes it red: registering benchmark-only operands in the
    global ``operand_registry`` or the ``tolerance_registry`` during
    construction or ``run()``.
    """
    operands_before = set(operand_registry)
    tolerances_before = set(tolerance_registry.names())
    optic = CookeTriplet()
    screen = BuildabilityScreen(optic)
    _two_rows(screen)
    screen.run()
    screen.screen(0.5, n=10, seed=3)
    screen.summary()
    assert set(operand_registry) == operands_before
    assert set(tolerance_registry.names()) == tolerances_before


def test_no_package_export(set_test_backend):
    """``BuildabilityScreen`` is not re-exported from any public package.

    Mutation that makes it red: adding ``BuildabilityScreen`` (or
    ``ScreenCriterion``) to ``optiland/tolerancing/__init__.py`` or any public
    package ``__init__``.
    """
    import optiland.tolerancing as tolerancing_pkg

    assert not hasattr(tolerancing_pkg, "BuildabilityScreen")
    assert not hasattr(tolerancing_pkg, "ScreenCriterion")
    import optiland

    assert not hasattr(optiland, "BuildabilityScreen")
    assert not hasattr(optiland, "ScreenCriterion")


# ---------------------------------------------------------------------------
# 8. Producer-level panel refusals surface through BuildabilityScreen.run().
# ---------------------------------------------------------------------------


def test_run_with_legacy_perturbation_refuses_gauge_input(set_test_backend):
    """``run()`` with a legacy ``Perturbation`` row refuses with gauge-input.

    Mutation that makes it red: letting an ``AttributeError`` escape from the
    producer when it accesses ``.minus``/``.plus`` on a ``Perturbation``.
    """
    optic = CookeTriplet()
    screen = BuildabilityScreen(optic)
    screen.add_tolerance("radius", limit=0.1, surface_number=1)
    screen.add_perturbation("thickness", ScalarSampler(0.01), surface_number=1)
    _expect_refusal(screen.run, "gauge-input", "legacy")


def test_run_with_non_default_distribution_refuses_sampling_mismatch(
    set_test_backend,
):
    """``run()`` with a non-default distribution refuses with sampling-mismatch.

    Mutation that makes it red: silently honoring the declared non-default law
    instead of refusing at the producer door.
    """
    optic = CookeTriplet()
    screen = BuildabilityScreen(optic)
    screen.add_tolerance(
        "radius", limit=0.1, surface_number=1, distribution="uniform"
    )
    _expect_refusal(screen.run, "sampling-mismatch", "sampling law")


def test_run_with_explicit_default_law_produces(set_test_backend):
    """An explicit ``TruncatedNormal(num_sigma=2.0)`` row is accepted by run().

    Mutation that makes it red: refusing the explicit default-law instance
    instead of only the default ``"normal"`` string.
    """
    optic = CookeTriplet()
    screen = BuildabilityScreen(optic)
    screen.add_tolerance(
        "radius",
        limit=0.1,
        surface_number=1,
        distribution=TruncatedNormal(num_sigma=2.0),
    )
    record = screen.run()
    assert record["pack"].K == 1
    assert record["restoration"]["bit_identical"] is True


def test_run_refusal_does_not_mutate_optic_or_registry(set_test_backend):
    """A refused ``run()`` leaves the optic fingerprint and registries unchanged.

    Mutation that makes it red: mutating the optic, panel, or registries during
    the refused validation.
    """
    from optiland.tolerancing._buildability_pack_producer import _fingerprint

    optic = CookeTriplet()
    screen = BuildabilityScreen(optic)
    screen.add_tolerance(
        "radius", limit=0.1, surface_number=1, distribution="uniform"
    )
    before_fp = _fingerprint(optic)
    before_operands = set(operand_registry)
    before_tolerances = set(tolerance_registry.names())
    _expect_refusal(screen.run, "sampling-mismatch")
    assert _fingerprint(optic) == before_fp
    assert set(operand_registry) == before_operands
    assert set(tolerance_registry.names()) == before_tolerances
    # The screen instance state is also untouched: no pack was acquired.
    assert screen._pack is None
    assert screen._production is None
