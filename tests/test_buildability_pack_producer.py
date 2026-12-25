"""Tests for the private focus-only pack producer (F2).

Every numeric leg runs on both backends via ``set_test_backend`` and
compares with ``assert_allclose`` from ``tests/utils.py``. Each test
carries a docstring naming the mutation that makes it red.
"""

from __future__ import annotations

import pytest

import optiland.backend as be
from optiland.samples.objectives import CookeTriplet
from optiland.samples.simple import Edmund_49_847
from optiland.tolerancing._buildability_pack import BuildabilityPack, load_pack
from optiland.tolerancing._buildability_pack_producer import (
    _paraxial_bfl,
    produce_pack,
)
from optiland.tolerancing._term import AnalyticTolerancingError
from optiland.tolerancing.core import Tolerancing
from optiland.tolerancing.distributions import (
    Distribution,
    TruncatedNormal,
    Uniform,
)
from optiland.tolerancing.perturbation import ScalarSampler
from tests.utils import assert_allclose


class _CustomDistribution(Distribution):
    """A custom Distribution subclass that must be refused."""

    def sample(self, rng, minus, plus):
        return float(minus)


def _two_rows(optic):
    """Build a two-row panel: radius and thickness on surface 1."""
    panel = Tolerancing(optic)
    radius = panel.add_tolerance("radius", limit=0.1, surface_number=1)
    thickness = panel.add_tolerance("thickness", limit=0.05, surface_number=1)
    return [radius, thickness]


def _expect_refusal(fn, match: str):
    """Assert ``fn()`` refuses with ``AnalyticTolerancingError`` code gauge-input."""
    with pytest.raises(AnalyticTolerancingError) as excinfo:
        fn()
    assert excinfo.value.code == "gauge-input"
    assert str(excinfo.value).startswith("gauge-input: ")
    assert match in str(excinfo.value)
    return excinfo.value


def _expect_sampling_mismatch(fn, match: str):
    """Assert ``fn()`` refuses with ``AnalyticTolerancingError`` code sampling-mismatch."""
    with pytest.raises(AnalyticTolerancingError) as excinfo:
        fn()
    assert excinfo.value.code == "sampling-mismatch"
    assert str(excinfo.value).startswith("sampling-mismatch: ")
    assert match in str(excinfo.value)
    return excinfo.value


def test_two_row_production_shape_weights_and_focus(set_test_backend):
    """Valid two-row production: shape, weights, focus column, load_pack acceptance.

    Mutation that makes it red: capturing only one bound, skipping weight
    normalization, or writing the focus column at the wrong step.
    """
    optic = CookeTriplet()
    result = produce_pack(optic, _two_rows(optic))
    pack = result.pack
    assert isinstance(pack, BuildabilityPack)
    assert (pack.F, pack.W, pack.T, pack.K) == (3, 3, 37, 2)
    assert pack.row_widths == ("two_sided", "two_sided")
    assert pack.row_modes == ("edit", "edit")
    assert be.to_numpy(pack.z0).shape == (3, 3, 37)
    assert be.to_numpy(pack.row_z_lo).shape == (2, 3, 3, 37)
    assert be.to_numpy(pack.row_z_hi).shape == (2, 3, 3, 37)
    assert pack.focus_h > 0.0
    assert pack.focus_limits == (-4.0 * pack.focus_h, 4.0 * pack.focus_h)
    assert_allclose(be.to_numpy(pack.field_weights), [1.0 / 3.0] * 3)
    assert_allclose(be.to_numpy(pack.wave_weights), [1.0 / 3.0] * 3)
    assert pack.nominal_criterion >= 0.0
    # The returned document reloads through the F1 reader unchanged.
    assert load_pack(result.doc).sha256 == pack.sha256


def test_restoration_bit_exact_and_geometry_identity(set_test_backend):
    """Restoration is bit-exact after every capture and the final run.

    Mutation that makes it red: dropping the ``finally`` restore around a
    capture, or comparing fingerprints with ``==`` on raw ``to_dict``
    instead of the canonical fingerprint.
    """
    optic = CookeTriplet()
    geometries = [surface.geometry for surface in optic.surfaces]
    result = produce_pack(optic, _two_rows(optic))
    assert result.restoration["bit_identical"] is True
    assert result.restoration["geometry_identity_preserved"] is True
    assert (
        result.restoration["initial_fingerprint"]
        == result.restoration["final_fingerprint"]
    )
    # One restoration record per bound capture plus the two focus states.
    assert len(result.restoration["per_capture"]) == 6
    assert all(entry["restored"] for entry in result.restoration["per_capture"])
    assert all(
        surface.geometry is original
        for surface, original in zip(optic.surfaces, geometries, strict=True)
    )


def test_leaking_reset_mutation_is_refused(set_test_backend):
    """A deliberately leaking write mutation (no-op reset) refuses the run.

    Mutation that makes it red: restoring only at the end of the run, or
    fingerprinting before the first capture so the leak goes unnoticed.
    """
    optic = CookeTriplet()
    rows = _two_rows(optic)
    rows[0].reset = lambda: None  # the leak: the write is never undone
    _expect_refusal(lambda: produce_pack(optic, rows), "restoration drift")


def test_gram_residual_and_nonvacuity_controls(set_test_backend):
    """Weighted Gram residual is below tolerance; positive controls are non-vacuous.

    Mutation that makes it red: projecting with an unweighted or
    mis-normalized basis, or dropping the synthetic defocus control.
    """
    optic = CookeTriplet()
    result = produce_pack(optic, _two_rows(optic))
    assert result.checks["gram_residual"] < 1e-8
    assert_allclose(
        [result.checks["nonvacuity"]["synthetic_defocus"]], [1.0], atol=1e-6
    )
    assert result.checks["nonvacuity"]["nominal_norm"] > 1e-9
    assert result.checks["nonvacuity"]["focus_span"] > 1e-9
    assert all(
        norm > 1e-12 for norms in result.checks["response_norms"] for norm in norms
    )


def test_half_bound_slope_ratio_near_one(set_test_backend):
    """Half-bound slope/ratio is near 1 (not 0.5) for a two_sided row.

    Mutation that makes it red: comparing the half-bound slope against
    the published slope divided by 2, or capturing only one bound.
    """
    optic = CookeTriplet()
    result = produce_pack(optic, _two_rows(optic))
    ratios = result.checks["slope_ratios"][0]
    assert len(ratios) == 2
    for ratio in ratios:
        assert abs(ratio - 1.0) <= 0.05
        assert ratio > 0.9


def test_focus_write_uses_set_thickness_minus_two(set_test_backend):
    """Focus captures write only through ``set_thickness(-2)`` at ``t_nominal ± h``.

    Mutation that makes it red: falling back to a direct image-z
    assignment, or writing a thickness other than the nominal ± h.
    """
    optic = CookeTriplet()
    rows = _two_rows(optic)
    rows = [rows[0]]  # a radius row only: no thickness row in the panel
    calls = []
    original = optic.updater.set_thickness

    def recording(value, surface_number):
        calls.append((value, surface_number))
        return original(value, surface_number)

    optic.updater.set_thickness = recording
    result = produce_pack(optic, rows)
    assert calls, "focus capture made no thickness writes"
    # Every write uses surface_number -2; the two distinct written values
    # are t_nominal ± h, each written twice (displace + restore).
    assert all(surface_number == -2 for _value, surface_number in calls)
    h = result.pack.focus_h
    t_nominal = result.restoration["t_nominal"]
    assert_allclose(
        sorted(value for value, _ in calls),
        [t_nominal - h, t_nominal, t_nominal, t_nominal + h],
    )


def test_focus_refuses_non_global_z(set_test_backend):
    """A tilted (non-global-z) system refuses with a clear gauge-input refusal.

    Mutation that makes it red: catching the guard error and falling back
    to a direct image-z write instead of refusing.
    """
    # A singlet folded 90 degrees by a 45-degree mirror: the beam path is
    # off global z, so the focus write must refuse (no direct image-z
    # fallback). This is the folded fixture from test_folded_paraxial.
    import math

    from optiland.optic import Optic

    optic = Optic(name="folded")
    optic.surfaces.add(index=0, radius=be.inf, thickness=be.inf)
    optic.surfaces.add(
        index=1, radius=25.84, thickness=4.0, material="N-BK7", is_stop=True
    )
    optic.surfaces.add(index=2, radius=be.inf, thickness=20.0)
    optic.surfaces.add(index=3, x=0.0, y=0.0, z=24.0, rx=math.pi / 4, material="mirror")
    optic.surfaces.add(index=4, x=0.0, y=26.0, z=24.0, rx=-math.pi / 2)
    optic.set_aperture(aperture_type="EPD", value=10.0)
    optic.fields.set_type("angle")
    optic.fields.add(y=0.0)
    optic.wavelengths.add(value=0.55, is_primary=True)
    _expect_refusal(
        lambda: produce_pack(
            optic,
            [Tolerancing(optic).add_tolerance("radius", limit=0.1, surface_number=1)],
        ),
        "non-global-z",
    )


def test_starved_cell_refusal(set_test_backend, monkeypatch):
    """Fewer than 2T surviving nodes refuses the pack (no NaN published).

    Mutation that makes it red: publishing a capture with dropped nodes
    instead of refusing when the surviving count falls below 2T.
    """
    import optiland.tolerancing._buildability_pack_producer as producer

    monkeypatch.setattr(
        producer,
        "_surviving",
        lambda opd, intensity: be.zeros_like(opd) > 0,  # every node dropped
    )
    optic = CookeTriplet()
    _expect_refusal(lambda: produce_pack(optic, _two_rows(optic)), "starved")


def test_abbe_construction_failure_and_apply_failure_refuse(
    set_test_backend, monkeypatch
):
    """abbe on a non-dispersive material fails at registration; apply failures refuse.

    Mutation that makes it red: catching the construction failure and
    emitting a fold row, or letting an apply failure become a capture.
    """
    optic = CookeTriplet()
    panel = Tolerancing(optic)
    with pytest.raises(ValueError, match="non-dispersive"):
        panel.add_tolerance("abbe", limit=1.0, surface_number=2)  # air surface
    # A tolerance whose write fails mid-production is a producer-local
    # refusal, never a fold row.
    rows = _two_rows(optic)

    def failing_apply(value):
        raise RuntimeError("write failed")

    rows[0].apply_value = failing_apply
    _expect_refusal(lambda: produce_pack(optic, rows), "apply_value")
    assert optic.surfaces[1].geometry.radius == 22.01359


def test_focus_limits_and_step_from_bfl(set_test_backend):
    """Focus limits are ``[-4h, +4h]`` with ``h = 0.02 * |bfl0|``.

    Mutation that makes it red: using ``F2()`` sign conventions, or
    widening the box to follow a best-focus step.
    """
    optic = CookeTriplet()
    bfl0 = _paraxial_bfl(optic)
    result = produce_pack(optic, _two_rows(optic))
    assert_allclose([result.pack.focus_h], [0.02 * abs(bfl0)])
    assert result.doc["limits"]["focus"] == [
        -4.0 * result.pack.focus_h,
        4.0 * result.pack.focus_h,
    ]
    assert result.restoration["h"] == result.pack.focus_h


def test_one_sided_fixed_and_zero_widths(set_test_backend):
    """one_sided, fixed, and zero rows capture only their required bounds.

    Mutation that makes it red: capturing both bounds for one_sided rows,
    or refusing fixed/zero rows as malformed.
    """
    optic = CookeTriplet()
    panel = Tolerancing(optic)
    rows = [
        panel.add_tolerance("radius", minus=0.0, plus=0.1, surface_number=1),
        panel.add_tolerance("thickness", minus=0.05, plus=0.05, surface_number=1),
        panel.add_tolerance("radius", minus=0.0, plus=0.0, surface_number=1),
    ]
    result = produce_pack(optic, rows)
    assert result.pack.row_widths == ("one_sided", "fixed", "zero")
    assert result.pack.K == 3
    assert len(result.restoration["per_capture"]) == 4  # 1 + 1 + 0 + 2 focus
    assert load_pack(result.doc).sha256 == result.pack.sha256


def test_malformed_width_refusal(set_test_backend):
    """Bounds that do not bracket 0 refuse before any capture.

    Mutation that makes it red: treating non-bracketing bounds as
    two_sided and capturing a nonsense Jacobian.
    """
    optic = CookeTriplet()
    rows = _two_rows(optic)
    rows[0].minus = 1.0
    rows[0].plus = 2.0
    _expect_refusal(lambda: produce_pack(optic, rows), "malformed")


def test_backend_parity_weights_and_z0_shape(set_test_backend):
    """Normalized weights and z0 shape agree across the NumPy and torch legs.

    Mutation that makes it red: normalizing weights on only one backend,
    or returning backend arrays with a backend-dependent shape.
    """
    results = {}
    for backend in ("numpy", "torch"):
        be.set_backend(backend)
        if backend == "torch":
            be.set_device("cpu")
            be.grad_mode.enable()
            be.set_precision("float64")
        optic = CookeTriplet()
        results[backend] = produce_pack(optic, _two_rows(optic))
    try:
        assert_allclose(
            be.to_numpy(results["numpy"].pack.field_weights),
            be.to_numpy(results["torch"].pack.field_weights),
        )
        assert_allclose(
            be.to_numpy(results["numpy"].pack.wave_weights),
            be.to_numpy(results["torch"].pack.wave_weights),
        )
        assert be.to_numpy(results["numpy"].pack.z0).shape == (
            3,
            3,
            37,
        )
        assert (
            be.to_numpy(results["numpy"].pack.z0).shape
            == be.to_numpy(results["torch"].pack.z0).shape
        )
        assert_allclose(
            [results["numpy"].pack.focus_h], [results["torch"].pack.focus_h]
        )
    finally:
        be.set_backend("numpy")


def test_edmund_49_847_produces(set_test_backend):
    """A second sample optic produces a validated focus-only pack.

    Mutation that makes it red: hard-coding CookeTriplet field/wave
    counts or a nominal criterion measured with Zernike terms.
    """
    optic = Edmund_49_847()
    result = produce_pack(optic, _two_rows(optic))
    assert (result.pack.F, result.pack.W) == (3, 3)
    assert result.pack.focus_limits == (
        -4.0 * result.pack.focus_h,
        4.0 * result.pack.focus_h,
    )
    assert result.restoration["bit_identical"] is True
    assert load_pack(result.doc).sha256 == result.pack.sha256


# ---------------------------------------------------------------------------
# 8. Panel validation: gauge-input for legacy entries, sampling-mismatch for
#    non-default laws. Validation happens before any acquisition or write.
# ---------------------------------------------------------------------------


def test_legacy_perturbation_refuses_gauge_input(set_test_backend):
    """A real legacy ``Perturbation`` refuses ``produce_pack`` with gauge-input.

    Mutation that makes it red: letting an ``AttributeError`` escape when the
    producer accesses ``.minus``/``.plus`` on a ``Perturbation``, or silently
    omitting the legacy row from the panel.
    """
    optic = CookeTriplet()
    panel = Tolerancing(optic)
    panel.add_tolerance("radius", limit=0.1, surface_number=1)
    # A real legacy Perturbation added through add_perturbation.
    panel.add_perturbation("thickness", ScalarSampler(0.01), surface_number=1)
    _expect_refusal(lambda: produce_pack(optic, panel.perturbations), "legacy")


def test_unsupported_panel_entry_refuses_gauge_input(set_test_backend):
    """Any non-Tolerance panel entry refuses with gauge-input, identifying the row.

    Mutation that makes it red: silently skipping non-Tolerance entries or
    letting them reach the capture loop and crash with AttributeError.
    """
    optic = CookeTriplet()
    rows = _two_rows(optic)
    rows.insert(0, object())  # an unsupported entry at index 0
    exc = _expect_refusal(lambda: produce_pack(optic, rows), "row 0")
    assert "object" in str(exc) or "not a Tolerance" in str(exc)


@pytest.mark.parametrize(
    "distribution",
    [
        "uniform",
        "parabolic",
        "end_point",
        _CustomDistribution(),
        TruncatedNormal(num_sigma=3.0),
    ],
    ids=["uniform", "parabolic", "end_point", "custom", "num_sigma_3"],
)
def test_non_default_sampling_law_refuses_sampling_mismatch(
    set_test_backend, distribution
):
    """Non-default sampling laws refuse with sampling-mismatch before any write.

    Mutation that makes it red: silently honoring another law (drawing from the
    fixed truncated-normal law regardless of the declared distribution), or
    rescaling another law to match the default.
    """
    optic = CookeTriplet()
    panel = Tolerancing(optic)
    row = panel.add_tolerance(
        "radius", limit=0.1, surface_number=1, distribution=distribution
    )
    # Fingerprint the optic before the refused call: no write may have occurred.
    from optiland.tolerancing._buildability_pack_producer import _fingerprint

    before = _fingerprint(optic)
    _expect_sampling_mismatch(
        lambda: produce_pack(optic, [row]),
        "TruncatedNormal" if distribution == "normal" else "sampling law",
    )
    assert _fingerprint(optic) == before, "optic was modified before refusal"


def test_default_and_explicit_truncated_normal_rows_produce(set_test_backend):
    """Default 'normal' rows and an explicit TruncatedNormal() row produce fine.

    Mutation that makes it red: refusing the default law, or refusing an
    explicit ``TruncatedNormal(num_sigma=2.0)`` instance.
    """
    optic = CookeTriplet()
    panel = Tolerancing(optic)
    row_default = panel.add_tolerance("radius", limit=0.1, surface_number=1)
    row_explicit = panel.add_tolerance(
        "thickness",
        limit=0.05,
        surface_number=1,
        distribution=TruncatedNormal(),
    )
    result = produce_pack(optic, [row_default, row_explicit])
    assert result.pack.K == 2
    assert result.restoration["bit_identical"] is True


def test_validation_does_not_mutate_optic_or_registry(set_test_backend):
    """Panel validation leaves the optic fingerprint and registry state unchanged.

    Mutation that makes it red: mutating the panel, the optic, or any registry
    during validation (e.g. normalizing distributions in place).
    """
    from optiland.optimization.operand.operand import operand_registry
    from optiland.tolerancing.registry import tolerance_registry
    from optiland.tolerancing._buildability_pack_producer import _fingerprint

    optic = CookeTriplet()
    rows = _two_rows(optic)
    before_fp = _fingerprint(optic)
    before_operands = set(operand_registry)
    before_tolerances = set(tolerance_registry.names())
    # A refused call must not change anything.
    rows[0].distribution = Uniform()
    _expect_sampling_mismatch(lambda: produce_pack(optic, rows), "sampling law")
    assert _fingerprint(optic) == before_fp
    assert set(operand_registry) == before_operands
    assert set(tolerance_registry.names()) == before_tolerances
    # Restore and confirm a valid panel still produces.
    rows[0].distribution = TruncatedNormal()
    result = produce_pack(optic, rows)
    assert result.restoration["bit_identical"] is True
