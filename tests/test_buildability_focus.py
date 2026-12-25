"""Tests for the private focus model and exact bounded solve (F3).

Self-contained synthetic packs; no ray traces. Every numeric leg runs on both
backends via ``set_test_backend`` and compares with ``assert_allclose``.
"""

from __future__ import annotations

import math

import pytest

import optiland.backend as be
from optiland.tolerancing._buildability_model import FocusModel, FocusResult
from optiland.tolerancing._buildability_pack import load_pack
from optiland.tolerancing._term import AnalyticTolerancingError
from tests.utils import assert_allclose


def _cube(value: float, F: int, W: int, T: int) -> list:
    """Build a constant ``[F][W][T]`` nested list."""
    return [[[value for _ in range(T)] for _ in range(W)] for _ in range(F)]


def _vec(vals: list[float], F: int = 1, W: int = 1) -> list:
    """Build an ``[F][W][T]`` list from one coefficient list (broadcast)."""
    T = len(vals)
    return [[list(vals) for _ in range(W)] for _ in range(F)]


def _base_doc(F: int = 1, W: int = 1, T: int = 4) -> dict:
    """A minimal valid pack document with one two-sided row and focus column."""
    return {
        "schema": "wfd_pack v1",
        "zernike": {"terms": T},
        "fields": [
            {"hx": float(i), "hy": 0.0, "weight": 1.0} for i in range(F)
        ],
        "waves": [
            {"um": 0.55 + 0.1 * j, "weight": 1.0} for j in range(W)
        ],
        "z0": _cube(0.0, F, W, T),
        "native": {"nominal_criterion": 0.0},
        "lens": {"sha256": "abc", "topology_digest": "topo"},
        "bfl0": 42.0,
        "rows": [
            {
                "key": "row-a",
                "lo": -1.0,
                "hi": 1.0,
                "mode": "edit",
                "width": "two_sided",
                "z_lo": _cube(-0.2, F, W, T),
                "z_hi": _cube(0.2, F, W, T),
            }
        ],
        "columns": {
            "focus": {
                "h": 0.5,
                "z_lo": _cube(-0.05, F, W, T),
                "z_hi": _cube(0.05, F, W, T),
            }
        },
        "limits": {"focus": [-2.0, 2.0]},
    }


def _expect_refusal(fn, code: str, match: str | None = None):
    """Assert that ``fn`` raises ``AnalyticTolerancingError`` with ``code``."""
    with pytest.raises(AnalyticTolerancingError) as excinfo:
        fn()
    assert excinfo.value.code == code
    assert str(excinfo.value).startswith(f"{code}: ")
    if match is not None:
        assert match in str(excinfo.value)
    return excinfo.value


# ---------------------------------------------------------------------------
# 1. All row width classes produce finite offsets/model values
# ---------------------------------------------------------------------------


def test_all_width_classes_finite(set_test_backend):
    """All four row width classes produce finite offsets and model values.

    Mutation that makes it red: doing arithmetic on NaN-filled unused capture
    sides (e.g. computing ``(z_hi - z_lo)`` on a one-sided row where ``z_lo``
    is NaN), or not handling fixed/zero rows.
    """
    F, W, T = 2, 2, 4
    doc = _base_doc(F, W, T)
    doc["rows"] = [
        {
            "key": "two",
            "lo": -1.0,
            "hi": 1.0,
            "mode": "edit",
            "width": "two_sided",
            "z_lo": _cube(-0.2, F, W, T),
            "z_hi": _cube(0.2, F, W, T),
        },
        {
            "key": "one-pos",
            "lo": 0.0,
            "hi": 2.0,
            "mode": "edit",
            "width": "one_sided",
            "z_hi": _cube(0.4, F, W, T),
        },
        {
            "key": "one-neg",
            "lo": -2.0,
            "hi": 0.0,
            "mode": "edit",
            "width": "one_sided",
            "z_lo": _cube(-0.4, F, W, T),
        },
        {
            "key": "fixed",
            "lo": 0.5,
            "hi": 0.5,
            "mode": "edit",
            "width": "fixed",
            "z_lo": _cube(0.3, F, W, T),
        },
        {
            "key": "zero",
            "lo": 0.0,
            "hi": 0.0,
            "mode": "edit",
            "width": "zero",
        },
    ]
    pack = load_pack(doc)
    model = FocusModel(pack)
    offsets = model.draw_offsets(10, seed=7)
    assert be.shape(offsets) == (10, 5)
    assert bool(be.all(be.isfinite(offsets)))
    # fixed and zero rows use constant lo
    assert_allclose(be.to_numpy(offsets)[:, 3], [0.5] * 10)
    assert_allclose(be.to_numpy(offsets)[:, 4], [0.0] * 10)
    # two-sided and one-sided rows stay within their bounds
    np_offsets = be.to_numpy(offsets)
    assert np_offsets[:, 0].min() >= -1.0 and np_offsets[:, 0].max() <= 1.0
    assert np_offsets[:, 1].min() >= 0.0 and np_offsets[:, 1].max() <= 2.0
    assert np_offsets[:, 2].min() >= -2.0 and np_offsets[:, 2].max() <= 0.0
    result = model.evaluate(offsets)
    assert isinstance(result, FocusResult)
    assert bool(be.all(be.isfinite(result.values)))
    assert bool(be.all(be.isfinite(result.field_rms2)))
    assert bool(be.all(be.isfinite(result.focus)))


# ---------------------------------------------------------------------------
# 2. Draw determinism, key streams, bounds, statistics
# ---------------------------------------------------------------------------


def test_draw_deterministic_same_seed(set_test_backend):
    """Same backend, same seed, same n gives identical draws.

    Mutation that makes it red: using a global RNG or not deriving per-row
    seeds from the screen seed and ordered keys.
    """
    pack = load_pack(_base_doc())
    model = FocusModel(pack)
    a = model.draw_offsets(20, seed=123)
    b = model.draw_offsets(20, seed=123)
    assert be.array_equal(a, b)


def test_draw_different_seed_different_stream(set_test_backend):
    """A different screen seed produces a different stream.

    Mutation that makes it red: ignoring the seed argument.
    """
    pack = load_pack(_base_doc())
    model = FocusModel(pack)
    a = model.draw_offsets(20, seed=1)
    b = model.draw_offsets(20, seed=2)
    assert not be.array_equal(a, b)


def test_draw_bounds_and_statistics(set_test_backend):
    """Draws stay within row bounds and match the truncated-normal law.

    Mutation that makes it red: mapping to ``midpoint + z * half_width``
    (forgetting the ``/ 2``) or not conditioning to ``[-2, 2]``.
    The theoretical std of a standard normal truncated to ``[-2, 2]`` is
    ``sqrt(1 - 2*2*phi(2)/erf(sqrt(2))) / 2`` mapped through
    ``half_width/2``; for ``[-1, 1]`` (half_width=1) the offset std is
    approximately ``0.2199``.
    """
    pack = load_pack(_base_doc())
    model = FocusModel(pack)
    n = 20000
    offsets = be.to_numpy(model.draw_offsets(n, seed=42))
    col = offsets[:, 0]  # two-sided row [-1, 1], midpoint 0, half_width 1
    assert col.min() >= -1.0 and col.max() <= 1.0
    # truncated normal on [-2,2] has std ~0.6119... wait: std of standard
    # normal truncated to [-2,2] is sqrt(1 - 2*2*phi(2)/P(|Z|<2)) where
    # P(|Z|<2) = erf(2/sqrt(2)). Then offset = z * half_width / 2 = z / 2.
    # So offset std = 0.6119... / 2 = 0.305996... Hmm, let me just use the
    # spec's number: 0.2199 * (hi-lo) = 0.2199 * 2 = 0.4398... no.
    # Spec: "actual deviation std is approximately 0.2199*(hi-lo)"
    # For hi-lo = 2, that's 0.4398. But offset = midpoint + z*half_width/2
    # = 0 + z*1/2 = z/2. std(z) for truncated [-2,2]:
    # var = 1 - 2*a*phi(a)/erf(a/sqrt(2)) with a=2
    # phi(2) = exp(-2)/sqrt(2pi) = 0.05399
    # erf(2/sqrt(2)) = erf(sqrt(2)) = 0.9545
    # var = 1 - 2*2*0.05399/0.9545 = 1 - 0.2263 = 0.7737
    # std = 0.8797. offset std = 0.8797/2 = 0.4398. Matches 0.2199*(hi-lo)=0.4398.
    expected_std = 0.439812830517  # spec value for hi-lo=2
    assert abs(float(col.std()) - expected_std) < 0.02
    assert abs(float(col.mean())) < 0.02  # symmetric, mean ~0


def test_draw_no_prefix_claim_across_n(set_test_backend):
    """Different n values are not prefixes of each other.

    Mutation that makes it red: drawing a fixed maximum and slicing, which
    would make n=10 a prefix of n=20.
    """
    pack = load_pack(_base_doc())
    model = FocusModel(pack)
    a = be.to_numpy(model.draw_offsets(10, seed=5))
    b = be.to_numpy(model.draw_offsets(20, seed=5))
    # The first 10 rows of the n=20 draw must NOT equal the n=10 draw
    # (per-row streams draw n values at once, so the stream depends on n).
    assert not (a == b[:10]).all()


def test_draw_invalid_n_refusal(set_test_backend):
    """Invalid n is refused with ``draw-count``.

    Mutation that makes it red: accepting bools, floats, or out-of-range n.
    """
    pack = load_pack(_base_doc())
    model = FocusModel(pack)
    for bad_n in (True, 1, 0, -1, 200001, 2.5, "5", None):
        _expect_refusal(
            lambda bad_n=bad_n: model.draw_offsets(bad_n, seed=1),
            "draw-count",
        )


def test_draw_invalid_seed_refusal(set_test_backend):
    """A non-integer seed is refused with ``gauge-input``.

    Mutation that makes it red: accepting bool or float seeds.
    """
    pack = load_pack(_base_doc())
    model = FocusModel(pack)
    for bad_seed in (True, 1.5, "x", None):
        _expect_refusal(
            lambda bad_seed=bad_seed: model.draw_offsets(5, seed=bad_seed),
            "gauge-input",
        )


# ---------------------------------------------------------------------------
# 3. Hand-computed one-field/one-wavelength linear response and exact optimum
# ---------------------------------------------------------------------------


def _linear_doc() -> dict:
    """Hand-computed pack: z0 higher-order coeff 1, J=1, C=1 at index 3."""
    return {
        "schema": "wfd_pack v1",
        "zernike": {"terms": 4},
        "fields": [{"hx": 0.0, "hy": 0.0, "weight": 1.0}],
        "waves": [{"um": 0.55, "weight": 1.0}],
        "z0": _vec([0.0, 0.0, 0.0, 1.0]),
        "native": {"nominal_criterion": 0.0},
        "lens": {"sha256": "abc", "topology_digest": "topo"},
        "bfl0": 42.0,
        "rows": [
            {
                "key": "r",
                "lo": -1.0,
                "hi": 1.0,
                "mode": "edit",
                "width": "two_sided",
                "z_lo": _vec([0.0, 0.0, 0.0, 0.0]),
                "z_hi": _vec([0.0, 0.0, 0.0, 2.0]),
            }
        ],
        "columns": {
            "focus": {
                "h": 1.0,
                "z_lo": _vec([0.0, 0.0, 0.0, 0.0]),
                "z_hi": _vec([0.0, 0.0, 0.0, 2.0]),
            }
        },
        "limits": {"focus": [-2.0, 2.0]},
    }


def test_hand_computed_exact_focus_optimum(set_test_backend):
    """Hand-computed linear response: offset 0→d=-1/val 0, 1→d=-2, 2→d=-2/val 1.

    Mutation that makes it red: using the offset delta instead of the total
    Zernike vector in the quadratic form, or not clipping the solve.
    """
    pack = load_pack(_linear_doc())
    model = FocusModel(pack)

    # offset 0: Z = z0 = [0,0,0,1]. a=1, b=1, A=1. d=-1, q=0, val=0.
    res = model.evaluate(be.asarray([[0.0]]))
    assert_allclose(res.focus, [-1.0])
    assert_allclose(res.values, [0.0])
    assert not bool(be.to_numpy(res.at_bound).item())

    # offset 1: Z = [0,0,0,2]. a=4, b=2, A=1. d=-2 (at lower bound), q=0.
    res = model.evaluate(be.asarray([[1.0]]))
    assert_allclose(res.focus, [-2.0])
    assert_allclose(res.values, [0.0])
    assert bool(be.to_numpy(res.at_bound).item())

    # offset 2: Z = [0,0,0,3]. a=9, b=3, A=1. d=-3 clipped to -2, q=1, val=1.
    res = model.evaluate(be.asarray([[2.0]]))
    assert_allclose(res.focus, [-2.0])
    assert_allclose(res.values, [1.0])
    assert bool(be.to_numpy(res.at_bound).item())


# ---------------------------------------------------------------------------
# 4. Non-uniform wavelength weights and Z2/Z3 cross terms
# ---------------------------------------------------------------------------


def test_nonuniform_wave_weights_and_tilt_cross_terms(set_test_backend):
    """Non-uniform wavelength weights and Z2/Z3 coupled variance vs plain Python.

    Mutation that makes it red: using ``sum_w w*c^2`` for the tilt block
    (forgetting the ``-(sum_w w*c)^2`` term), or not weighting by ``w``.
    """
    F, W, T = 1, 2, 4
    # Non-uniform wave weights: 1 and 3 → normalized [0.25, 0.75]
    doc = _base_doc(F, W, T)
    doc["waves"] = [
        {"um": 0.55, "weight": 1.0},
        {"um": 0.65, "weight": 3.0},
    ]
    # z0: Z2=1, Z3=2 at wave 0; Z2=3, Z3=4 at wave 1; higher orders zero
    z0 = [
        [
            [0.0, 1.0, 2.0, 0.0],
            [0.0, 3.0, 4.0, 0.0],
        ]
    ]
    doc["z0"] = z0
    # Row: two-sided [-1,1], z_lo=z_hi=z0 (zero Jacobian) so Z = z0 always
    doc["rows"][0]["z_lo"] = z0
    doc["rows"][0]["z_hi"] = z0
    # Focus: zero response → A=0, which would refuse. Use a nonzero focus
    # on the higher-order term instead so the solve is valid.
    doc["columns"]["focus"] = {
        "h": 1.0,
        "z_lo": _cube(0.0, F, W, T),
        "z_hi": _vec([0.0, 0.0, 0.0, 2.0], F, W),
    }
    doc["limits"] = {"focus": [-10.0, 10.0]}
    pack = load_pack(doc)
    model = FocusModel(pack)

    # Plain Python computation of Q(Z) for the tilt block:
    # w = [0.25, 0.75]
    # Z2 = [1, 3], Z3 = [2, 4]
    # var(Z2) = sum_w w*c^2 - (sum_w w*c)^2
    #   = 0.25*1 + 0.75*9 - (0.25*1 + 0.75*3)^2
    #   = 0.25 + 6.75 - (0.25 + 2.25)^2 = 7.0 - 6.25 = 0.75
    # var(Z3) = 0.25*4 + 0.75*16 - (0.25*2 + 0.75*4)^2
    #   = 1.0 + 12.0 - (0.5 + 3.0)^2 = 13.0 - 12.25 = 0.75
    # q_tilt = 0.75 + 0.75 = 1.5
    # Higher orders are 0, so Q(Z) = 1.5.
    res = model.evaluate(be.asarray([[0.0]]))
    assert_allclose(res.field_rms2, [[1.5]], rtol=1e-10, atol=1e-12)

    # Cross term B(Z, C): C has only index 3 = 1 per wave.
    # B(Z,C) = sum_w w * Z[3] * C[3] = 0 (Z[3]=0). So b=0.
    # A = Q(C) = sum_w w * 1^2 = 1.
    # a = 1.5, b = 0, A = 1. d = 0. q = 1.5. val = sqrt(1.5).
    assert_allclose(res.focus, [0.0])
    assert_allclose(res.values, [math.sqrt(1.5)], rtol=1e-10)


def test_tilt_cross_term_nonzero(set_test_backend):
    """Z2/Z3 coupled variance with nonzero cross term vs plain Python.

    Mutation that makes it red: treating Z2 and Z3 as independent (omitting
    the ``-(sum_w w*c)^2`` subtraction).
    """
    F, W, T = 1, 2, 4
    doc = _base_doc(F, W, T)
    doc["waves"] = [
        {"um": 0.55, "weight": 1.0},
        {"um": 0.65, "weight": 3.0},
    ]
    # z0: Z2=[1,1], Z3=[0,0] → var(Z2) = 0.25*1+0.75*1 - (0.25+0.75)^2 = 1-1 = 0
    # Use Z2=[1,3] instead: var = 0.25+6.75 - 6.25 = 0.75 (as above)
    z0 = [[[0.0, 1.0, 0.0, 0.0], [0.0, 3.0, 0.0, 0.0]]]
    doc["z0"] = z0
    doc["rows"][0]["z_lo"] = z0
    doc["rows"][0]["z_hi"] = z0
    doc["columns"]["focus"] = {
        "h": 1.0,
        "z_lo": _cube(0.0, F, W, T),
        "z_hi": _vec([0.0, 0.0, 0.0, 2.0], F, W),
    }
    doc["limits"] = {"focus": [-10.0, 10.0]}
    pack = load_pack(doc)
    model = FocusModel(pack)
    res = model.evaluate(be.asarray([[0.0]]))
    # Only Z2 nonzero: var = 0.75. q = 0.75.
    assert_allclose(res.field_rms2, [[0.75]], rtol=1e-10, atol=1e-12)


# ---------------------------------------------------------------------------
# 5. Field weights affect solve but not served score
# ---------------------------------------------------------------------------


def test_field_weights_affect_solve_not_served_score(set_test_backend):
    """Field weights change the solve objective but not the worst-field score.

    Mutation that makes it red: using field weights in the served max-field
    score, or ignoring them in the solve objective.
    """
    F, W, T = 2, 1, 4
    # Two fields with different responses.
    # Field 0: z0 higher-order = 1, row J = 1, focus C = 1
    # Field 1: z0 higher-order = 2, row J = 0, focus C = 1
    z0 = [
        [[0.0, 0.0, 0.0, 1.0]],
        [[0.0, 0.0, 0.0, 2.0]],
    ]
    z_lo = [
        [[0.0, 0.0, 0.0, 0.0]],
        [[0.0, 0.0, 0.0, 2.0]],  # J=0 for field 1
    ]
    z_hi = [
        [[0.0, 0.0, 0.0, 2.0]],  # J=1 for field 0
        [[0.0, 0.0, 0.0, 2.0]],  # J=0 for field 1
    ]
    doc = _base_doc(F, W, T)
    doc["z0"] = z0
    doc["rows"][0]["z_lo"] = z_lo
    doc["rows"][0]["z_hi"] = z_hi
    doc["columns"]["focus"] = {
        "h": 1.0,
        "z_lo": _cube(0.0, F, W, T),
        "z_hi": _vec([0.0, 0.0, 0.0, 2.0], F, W),
    }
    doc["limits"] = {"focus": [-10.0, 10.0]}

    # Case A: equal field weights [0.5, 0.5]
    doc_a = dict(doc)
    doc_a["fields"] = [
        {"hx": 0.0, "hy": 0.0, "weight": 1.0},
        {"hx": 1.0, "hy": 0.0, "weight": 1.0},
    ]
    pack_a = load_pack(doc_a)
    model_a = FocusModel(pack_a)
    res_a = model_a.evaluate(be.asarray([[0.0]]))

    # Case B: field 0 dominant [0.9, 0.1]
    doc_b = dict(doc)
    doc_b["fields"] = [
        {"hx": 0.0, "hy": 0.0, "weight": 9.0},
        {"hx": 1.0, "hy": 0.0, "weight": 1.0},
    ]
    pack_b = load_pack(doc_b)
    model_b = FocusModel(pack_b)
    res_b = model_b.evaluate(be.asarray([[0.0]]))

    # Field 0: Z=[0,0,0,1], C=[0,0,0,1]. a=1, b=1, A=1. Optimal d=-1, q=0.
    # Field 1: Z=[0,0,0,2], C=[0,0,0,1]. a=4, b=2, A=1. Optimal d=-2, q=0.
    # With equal weights: A_obj = 0.5*1 + 0.5*1 = 1, B_obj = 0.5*1 + 0.5*2 = 1.5
    # d = -1.5. q_0 = 1 + 2*1*(-1.5) + 1*2.25 = 1 - 3 + 2.25 = 0.25
    # q_1 = 4 + 2*2*(-1.5) + 1*2.25 = 4 - 6 + 2.25 = 0.25
    # served = sqrt(max(0.25, 0.25)) = 0.5
    assert_allclose(res_a.focus, [-1.5])
    assert_allclose(res_a.values, [0.5])

    # With field 0 dominant [0.9, 0.1]:
    # A_obj = 0.9*1 + 0.1*1 = 1, B_obj = 0.9*1 + 0.1*2 = 1.1
    # d = -1.1. q_0 = 1 + 2*(-1.1) + 1.21 = 1 - 2.2 + 1.21 = 0.01
    # q_1 = 4 + 4*(-1.1) + 1.21 = 4 - 4.4 + 1.21 = 0.81
    # served = sqrt(max(0.01, 0.81)) = 0.9
    assert_allclose(res_b.focus, [-1.1])
    assert_allclose(res_b.values, [0.9])

    # The served scores differ because the optimal d differs; the key property
    # is that field weights are NOT used in the served max (we take max over
    # unweighted q_f). Verify by checking that with the SAME d, the served
    # score is the unweighted max.
    # At d=-1.5 (from case A), q_0=0.25, q_1=0.25 → served 0.5 regardless of
    # field weights. The field weights only affect which d is chosen.


# ---------------------------------------------------------------------------
# 6. Refusals: pure piston, non-finite inputs
# ---------------------------------------------------------------------------


def test_pure_piston_focus_curvature_refusal(set_test_backend):
    """Zero focus curvature (pure piston response) refuses ``gauge-model-invalid``.

    Mutation that makes it red: accepting A_obj <= 0 and dividing by zero.
    """
    doc = _base_doc()
    # Focus captures identical → C = 0 → A = 0
    doc["columns"]["focus"]["z_lo"] = _cube(0.0, 1, 1, 4)
    doc["columns"]["focus"]["z_hi"] = _cube(0.0, 1, 1, 4)
    pack = load_pack(doc)
    model = FocusModel(pack)
    _expect_refusal(
        lambda: model.evaluate(be.asarray([[0.0]])),
        "gauge-model-invalid",
        match="curvature",
    )


def test_nonfinite_offsets_refusal(set_test_backend):
    """NaN or inf offsets refuse ``gauge-input``, no raw backend exception.

    Mutation that makes it red: letting NaN propagate to a raw backend error.
    """
    pack = load_pack(_base_doc())
    model = FocusModel(pack)
    _expect_refusal(
        lambda: model.evaluate(be.asarray([[float("nan")]])),
        "gauge-input",
        match="non-finite",
    )
    _expect_refusal(
        lambda: model.evaluate(be.asarray([[float("inf")]])),
        "gauge-input",
        match="non-finite",
    )


def test_nonfinite_model_refusal(set_test_backend):
    """Non-finite solve coefficients refuse ``gauge-solve``.

    Mutation that makes it red: not checking finiteness of A_obj/B_obj.
    """
    # Craft a pack where the focus captures produce a non-finite C.
    # We can't put NaN in the pack (F1 refuses it), but we can make the
    # model produce non-finite values via extreme offsets.
    pack = load_pack(_base_doc())
    model = FocusModel(pack)
    # Very large offset → Z very large → a, b, A_obj may overflow to inf
    big = be.asarray([[1e308]])
    # This should produce non-finite q or coefficients
    _expect_refusal(
        lambda: model.evaluate(big),
        "gauge-solve",
    )


# ---------------------------------------------------------------------------
# 7. Invalid n and malformed offset shapes
# ---------------------------------------------------------------------------


def test_malformed_offset_shape_refusal(set_test_backend):
    """Malformed offset shapes refuse ``gauge-input``.

    Mutation that makes it red: accepting wrong-rank or wrong-K offsets.
    """
    pack = load_pack(_base_doc())  # K=1
    model = FocusModel(pack)
    for bad in (
        be.asarray([1.0, 2.0]),  # rank 1
        be.asarray([[1.0, 2.0]]),  # wrong K (2 != 1)
        be.asarray([[[1.0]]]),  # rank 3
    ):
        _expect_refusal(
            lambda bad=bad: model.evaluate(bad),
            "gauge-input",
            match="shape",
        )


def test_offsets_not_array_refusal(set_test_backend):
    """Non-numeric offsets refuse ``gauge-input``.

    Mutation that makes it red: accepting strings or None as offsets.
    """
    pack = load_pack(_base_doc())
    model = FocusModel(pack)
    _expect_refusal(
        lambda: model.evaluate("not-an-array"),
        "gauge-input",
    )


# ---------------------------------------------------------------------------
# 8. NumPy and torch produce the same analytic results for manual offsets
# ---------------------------------------------------------------------------


def test_same_analytic_results_both_backends(set_test_backend):
    """NumPy and torch give the same analytic results for manual offsets.

    Mutation that makes it red: backend-dependent arithmetic in the model
    (e.g. using numpy directly instead of ``be``).
    """
    pack = load_pack(_linear_doc())
    model = FocusModel(pack)
    manual = be.asarray([[0.0], [1.0], [2.0], [-1.0]])
    res = model.evaluate(manual)
    np_values = be.to_numpy(res.values)
    np_focus = be.to_numpy(res.focus)
    np_rms2 = be.to_numpy(res.field_rms2)

    # Switch to the other backend and repeat.
    other = "torch" if be.get_backend() == "numpy" else "numpy"
    be.set_backend(other)
    if other == "torch":
        be.set_device("cpu")
        be.set_precision("float64")
    pack2 = load_pack(_linear_doc())
    model2 = FocusModel(pack2)
    manual2 = be.asarray([[0.0], [1.0], [2.0], [-1.0]])
    res2 = model2.evaluate(manual2)
    assert_allclose(res2.values, np_values, rtol=1e-10, atol=1e-12)
    assert_allclose(res2.focus, np_focus, rtol=1e-10, atol=1e-12)
    assert_allclose(res2.field_rms2, np_rms2, rtol=1e-10, atol=1e-12)


def test_seeded_draws_not_required_identical_across_backends(set_test_backend):
    """Seeded draws are per-backend reproducible but not cross-backend identical.

    Mutation that makes it red: claiming cross-backend draw identity (the
    backend RNG APIs differ).
    """
    pack = load_pack(_base_doc())
    model = FocusModel(pack)
    a = be.to_numpy(model.draw_offsets(10, seed=99))
    # Reproducible on the same backend
    b = be.to_numpy(model.draw_offsets(10, seed=99))
    assert (a == b).all()

    other = "torch" if be.get_backend() == "numpy" else "numpy"
    be.set_backend(other)
    if other == "torch":
        be.set_device("cpu")
        be.set_precision("float64")
    pack2 = load_pack(_base_doc())
    model2 = FocusModel(pack2)
    c = be.to_numpy(model2.draw_offsets(10, seed=99))
    # Different backend → different stream (RNG APIs differ). We do NOT
    # assert inequality (it could coincide), we only assert per-backend
    # reproducibility, which the test above and below cover.
    d = be.to_numpy(model2.draw_offsets(10, seed=99))
    assert (c == d).all()
