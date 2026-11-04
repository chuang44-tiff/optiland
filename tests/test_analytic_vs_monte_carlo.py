"""I2 cross-check tests: AnalyticTolerancing vs full-trace MonteCarlo (REQ-051..055).

The paired same-seed oracle of the frozen spec (REQ-051 rev4). numpy-only leg:
no backend fixture is requested, mirroring the existing MC suite's posture
(REQ-056; budget). Test names match the SPEC-FROZEN REQ-055 matrix XC ids.

The module under test (`optiland/tolerancing/analytic.py`) does not exist yet:
every consumer imports it INSIDE the test or fixture body (fixtures import it
FIRST so the oracle build fails fast, without burning oracle trace time), and
the module-free fixture rows (panel definitions, term count, compensator-free,
quantile conventions) stay green as pinned.
"""

from __future__ import annotations

import math

import pytest

from optiland.distribution import HexagonalDistribution
from optiland.optimization.variable import Variable
from optiland.tolerancing import Tolerancing
from optiland.tolerancing.perturbation import DistributionSampler

# ---------------------------------------------------------------------------
# Pinned protocol values (REQ-051 rev3 / REQ-052 rev4 / REQ-054 rev4).
# ---------------------------------------------------------------------------
GOLDEN = 1  # golden run seed S
CONTROL = 5000  # stream-shift control seed S' (Edmund only; |S'-S| = 4999 >= K)
T_EDMUND = 500  # shared golden/control trial count (rebalanced [A1-05])
T_RT = 200  # ReverseTelephoto trials (mean and variance only)
TAU = 1e-9  # REQ-066 non-inert response threshold
FLOOR_REL = 1e-3  # REQ-049 rev4 bias-tolerance floor f = 1e-3 * |C_nom|
CRITERION_COL = "0: rms spot size"  # REQ-060 MC column naming


def _edmund():
    from optiland.samples.simple import Edmund_49_847

    return Edmund_49_847()


def _reverse_telephoto():
    from optiland.samples.objectives import ReverseTelephoto

    return ReverseTelephoto()


# REQ-054 rev4 frozen panels: (variable_type, variable kwargs, half-width).
# Windows in the sampler's own units; tilts/deceters are RADIANS end-to-end
# (half-widths are already radians — [A1-02], no unit conversion).
EDMUND_TERMS = [
    ("radius", {"surface_number": 1}, 0.05),
    ("conic", {"surface_number": 1}, 0.05),
    ("thickness", {"surface_number": 1}, 0.05),
    ("thickness", {"surface_number": 2}, 0.05),
    ("tilt", {"surface_number": 1, "axis": "x"}, 8.7266e-3),
    ("tilt", {"surface_number": 1, "axis": "y"}, 8.7266e-3),
]
RT_TERMS = [
    ("radius", {"surface_number": 1}, 0.05),
    ("radius", {"surface_number": 5}, 0.05),
    ("radius", {"surface_number": 7}, 0.05),
    # CR-I2-01 (owner ruling 2026-11-04): was 0.1; REQ-054 band-failure re-pick,
    # measured observations in _local/tor-spec/I2/CHANGE-REQUEST-I2-01.md
    ("thickness", {"surface_number": 13}, 0.02),
    ("tilt", {"surface_number": 7, "axis": "x"}, 5.2360e-3),
    ("decenter", {"surface_number": 5, "axis": "y"}, 0.05),
]

EDMUND = {
    "name": "Edmund_49_847",
    "build": _edmund,
    "hy": 0.0,
    "terms": EDMUND_TERMS,
    # descriptive measured C_nom (measured 2026-11-02, this repo's interpreter;
    # REQ-050: quoted as a measurement, never reused as a threshold)
    "c_nom": 1.799499718326609,
    "trials": T_EDMUND,
}
RT = {
    "name": "ReverseTelephoto",
    "build": _reverse_telephoto,
    "hy": 1.0,
    "terms": RT_TERMS,
    "c_nom": 0.0004851278035728423,
    "trials": T_RT,
}


def _criterion(tolerancing, optic, hy):
    """REQ-033 criterion registration (127-ray HexagonalDistribution object)."""
    dist = HexagonalDistribution()
    dist.generate_points(6)
    tolerancing.add_operand(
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


def _register_panel(tolerancing, panel, seed):
    """Register the frozen <=6-term panel on any Tolerancing (REQ-051 step 1).

    With an int `seed`, term i gets a freshly constructed uniform twin seeded
    S_i = seed + i (per-term streams, [A1-06]); with seed=None plain samplers.
    """
    optic = tolerancing.optic
    for index, (variable_type, kwargs, half_width) in enumerate(panel["terms"]):
        nominal = float(Variable(optic, variable_type, **kwargs).variable.get_value())
        term_seed = None if seed is None else seed + index
        sampler = DistributionSampler(
            "uniform",
            low=nominal - half_width,
            high=nominal + half_width,
            seed=term_seed,
        )
        tolerancing.add_perturbation(variable_type, sampler, **kwargs)


def _values_hash(column):
    """REQ-058 harness-only attribution device: sha256 over the repr(float)
    text of the values, in order (REQ-060 values_hash convention)."""
    import hashlib

    return hashlib.sha256(
        "".join(repr(float(v)) for v in column).encode("utf-8")
    ).hexdigest()


def _xhat(values, p):
    """REQ-027 linear-interpolation empirical quantile: h = (N-1)*p."""
    order = sorted(float(v) for v in values)
    h = (len(order) - 1) * p
    lo = math.floor(h)
    hi = math.ceil(h)
    return order[lo] + (h - lo) * (order[hi] - order[lo])


def _se_p(values, p):
    """REQ-027 rev2 order-statistics SE with the probability-window clamp:
    pa = max(p-h, 0.001), pb = min(p+h, 0.999), h = 1/sqrt(N)."""
    n = len(values)
    h = 1.0 / math.sqrt(n)
    pa = max(p - h, 0.001)
    pb = min(p + h, 0.999)
    density = (pb - pa) / (_xhat(values, pb) - _xhat(values, pa))
    return math.sqrt(p * (1.0 - p) / n) / density


# ---------------------------------------------------------------------------
# REQ-066 fixture-time gate — FIRST test: the panels themselves must not be
# inert; measured through the AnalyticTolerancing sweep (2K+2 real traces).
# ---------------------------------------------------------------------------
def test_panel_terms_non_inert():
    """REQ-066 [XC]: every registered panel term's measured sweep response
    |d+| + |d-| > tau = 1e-9 (REQ-054 rev3 fixture assertion, via the AT evals
    audit trail on both demo panels)."""
    from optiland.tolerancing import AnalyticTolerancing

    for panel in (EDMUND, RT):
        optic = panel["build"]()
        at = AnalyticTolerancing(optic)
        _register_panel(at, panel, seed=None)
        _criterion(at, optic, panel["hy"])
        at.run()
        for row in at.coefficients():
            c_nom = row["evals"]["nominal"]
            d_plus = row["evals"]["plus"] - c_nom
            d_minus = row["evals"]["minus"] - c_nom
            response = abs(d_plus) + abs(d_minus)
            assert response > TAU, (
                f"{panel['name']} term {row['term_id']} inert: |d+|+|d-| = {response!r}"
            )


def test_panel_definitions():
    """REQ-054 rev4 [XC]: the frozen panels — 6 terms each, unique ids, finite
    nominals, radian tilt windows, 127-ray criterion, descriptive C_nom."""
    dist = HexagonalDistribution()
    dist.generate_points(6)
    assert len(dist.x) == 127  # [A1-12] 6 rings
    assert EDMUND["terms"][4][2] == 8.7266e-3  # 0.5 deg in radians, [A1-02]
    assert EDMUND["terms"][5][2] == 8.7266e-3
    assert RT["terms"][4][2] == 5.2360e-3  # 0.3 deg in radians
    assert RT["hy"] == 1.0  # worst field

    for panel in (EDMUND, RT):
        optic = panel["build"]()
        ids = [
            str(Variable(optic, variable_type, **kwargs))
            for variable_type, kwargs, _ in panel["terms"]
        ]
        assert len(ids) == 6
        assert len(set(ids)) == 6, f"duplicate term ids: {ids}"
        for variable_type, kwargs, _ in panel["terms"]:
            nominal = Variable(optic, variable_type, **kwargs).variable.get_value()
            assert math.isfinite(nominal), (panel["name"], ids, nominal)

        twin = Tolerancing(panel["build"]())
        _register_panel(twin, panel, seed=None)
        _criterion(twin, twin.optic, panel["hy"])
        c_nom = float(twin.evaluate()[0])
        assert math.isfinite(c_nom)
        # descriptive measured value (measured 2026-11-02), loose re-assert
        assert math.isclose(c_nom, panel["c_nom"], rel_tol=1e-6), (
            panel["name"],
            c_nom,
            panel["c_nom"],
        )


def test_panel_term_count_le_6():
    """REQ-003/REQ-054 [XC]: the cross-check panels register <= 6 terms."""
    assert len(EDMUND["terms"]) <= 6
    assert len(RT["terms"]) <= 6


def test_panel_compensator_free():
    """REQ-053 [XC]: the oracle panels register no compensators (a compensator
    would run an inner optimizer per trial and break the oracle budget)."""
    for panel in (EDMUND, RT):
        twin = Tolerancing(panel["build"]())
        _register_panel(twin, panel, seed=None)
        _criterion(twin, twin.optic, panel["hy"])
        assert twin.compensator.has_variables is False


def test_quantile_se_conventions_synthetic():
    """REQ-027 [XC]: hand-computable convention checks on a synthetic uniform
    sample — linear-interpolation quantile and the clamped window SE (the
    quantile rows are monitor-only descriptive devices, REQ-052 rev4)."""
    import numpy as np

    xs = [i / 99.0 for i in range(100)]  # uniform grid on [0, 1], N = 100
    for p in (0.5, 0.9, 0.977):
        assert math.isclose(
            _xhat(xs, p), float(np.quantile(np.array(xs), p)), rel_tol=1e-12
        ), p

    # On this sample x_hat(q) == q exactly, so the central-difference density
    # over the [p-h, p+h] window is 1 and SE_p = sqrt(p(1-p)/N) by hand.
    assert math.isclose(_se_p(xs, 0.9), math.sqrt(0.9 * 0.1 / 100), rel_tol=1e-12)
    # p = 0.99: pb = min(0.99 + 0.1, 0.999) -> the 0.999 CLAMP binds ([A1-15]:
    # the clamp applies to the probabilities p +/- h, not to the window h).
    assert max(0.99 - 0.1, 0.001) == 0.89
    assert min(0.99 + 0.1, 0.999) == 0.999
    assert math.isclose(_se_p(xs, 0.99), math.sqrt(0.99 * 0.01 / 100), rel_tol=1e-12)


# ---------------------------------------------------------------------------
# The oracle pair (REQ-051 rev4). Module-scoped: ONE shared run per side
# produces gated mean/variance, monitors and the G-floor verification from a
# single stream ([A1-05] rebalancing). The analytic import is the FIRST
# statement so a missing module fails before any oracle trace time is burned.
# ---------------------------------------------------------------------------
def _oracle(panel, seed, trials):
    from optiland.tolerancing import AnalyticTolerancing, MonteCarlo

    at = AnalyticTolerancing(panel["build"]())
    _register_panel(at, panel, seed=None)
    _criterion(at, at.optic, panel["hy"])
    at.run()  # 2K+2 real traces

    twin = Tolerancing(panel["build"]())
    _register_panel(twin, panel, seed=seed)
    _criterion(twin, twin.optic, panel["hy"])
    mc = MonteCarlo(twin)
    mc.run(trials)  # positional: MonteCarlo.run(num_iterations), monte_carlo.py:54

    frame = at.simulate(n=trials, seed=seed)
    return {
        "at": at,
        "frame": frame,
        "mc_results": mc.get_results(),
        "c_nom": float(list(at.summary().values())[0]["C_nom"]),
    }


@pytest.fixture(scope="module")
def oracle_edmund_golden():
    return _oracle(EDMUND, GOLDEN, T_EDMUND)


@pytest.fixture(scope="module")
def oracle_edmund_control():
    return _oracle(EDMUND, CONTROL, T_EDMUND)


@pytest.fixture(scope="module")
def oracle_rt_golden():
    return _oracle(RT, GOLDEN, T_RT)


def _term_columns(at):
    return [str(p.variable) for p in at.perturbations]


def test_stream_identity_per_term(oracle_edmund_golden):
    """REQ-051 rev4 point 4 [XC]: before any paired comparison the harness
    asserts per-term stream identity — golden MC twin columns and analytic
    simulate columns carry equal values-hashes, term by term."""
    oracle = oracle_edmund_golden
    frame, mc_results = oracle["frame"], oracle["mc_results"]
    columns = _term_columns(oracle["at"])
    assert len(columns) == 6
    for column in columns:
        assert _values_hash(frame[column]) == _values_hash(mc_results[column]), (
            f"stream identity broken for {column!r}: paired comparison invalid"
        )
    # pairing is against the criterion column of the SAME trials
    assert len(frame) == T_EDMUND
    assert len(mc_results) == T_EDMUND


def test_control_seed_separation_streams_disjoint(
    oracle_edmund_golden, oracle_edmund_control
):
    """REQ-051 rev3/rev4 [A2-04][A3-06] [XC]: the control seed S'=5000 yields
    per-term seed sets disjoint from every golden stream (|S'-S| >= K), and no
    control term column equals any golden term column."""
    golden, control = oracle_edmund_golden, oracle_edmund_control
    golden_seeds = [seed for _, seed in golden["frame"].attrs["term_seeds"]]
    control_seeds = [seed for _, seed in control["frame"].attrs["term_seeds"]]
    assert golden_seeds == [GOLDEN + i for i in range(6)]
    assert control_seeds == [CONTROL + i for i in range(6)]
    assert set(golden_seeds).isdisjoint(control_seeds)
    assert abs(CONTROL - GOLDEN) >= len(golden_seeds)  # |S' - S| >= K

    columns = _term_columns(golden["at"])
    for golden_column in columns:
        golden_hash = _values_hash(golden["frame"][golden_column])
        for control_column in columns:
            assert _values_hash(control["frame"][control_column]) != golden_hash, (
                "control stream replays a golden stream: "
                f"{control_column!r} == {golden_column!r}"
            )


# ---------------------------------------------------------------------------
# Gated paired statistics (REQ-052 rev4): mean and variance only, band =
# max(3 SE, floor), floors f = 1e-3*|C_nom| and f^2; median/q84.1 are
# monitor-only.
# ---------------------------------------------------------------------------
def _paired_stats(a, b):
    """REQ-052 rev4 statistics of the paired difference Delta = a - b."""
    import numpy as np

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    t = len(a)
    delta = a - b
    delta_bar = float(delta.mean())
    se_mean = float(np.std(delta, ddof=1)) / math.sqrt(t)
    s_j = (a + b) - (float(a.mean()) + float(b.mean()))
    d_j = delta - delta_bar
    se_var = float(np.std(s_j * d_j, ddof=1)) / math.sqrt(t)
    delta_var = float(np.var(a, ddof=1) - np.var(b, ddof=1))
    # exact sample identity delta = cov(a+b, a-b) guards the estimand
    cov = float(np.cov(a + b, delta, ddof=1)[0][1])
    assert math.isclose(delta_var, cov, rel_tol=1e-9, abs_tol=1e-18), (
        delta_var,
        cov,
    )
    return {
        "t": t,
        "delta_bar": delta_bar,
        "se_mean": se_mean,
        "se_var": se_var,
        "delta_var": delta_var,
        "delta": delta,
    }


def _assert_gated_bands(oracle, label):
    a = oracle["mc_results"][CRITERION_COL]
    b = oracle["frame"][CRITERION_COL]
    stats = _paired_stats(a, b)
    floor = FLOOR_REL * abs(oracle["c_nom"])
    assert stats["se_var"] > 0.0, (
        f"{label}: SE_var vanished without Delta being constant (REQ-052 rev3 "
        "degeneracy contract)"
    )
    band_mean = max(3.0 * stats["se_mean"], floor)
    band_var = max(3.0 * stats["se_var"], floor * floor)
    assert abs(stats["delta_bar"]) <= band_mean, (
        f"{label}: mean band violated: |{stats['delta_bar']!r}| > {band_mean!r}"
    )
    assert abs(stats["delta_var"]) <= band_var, (
        f"{label}: variance band violated: |{stats['delta_var']!r}| > {band_var!r}"
    )
    return stats, floor


def test_bands_rebalanced_runs_second_seed(
    oracle_edmund_golden, oracle_edmund_control, oracle_rt_golden
):
    """REQ-052 [rev4] [XC]: gated mean and variance bands on the rebalanced
    run set — Edmund golden (T=500), the second-seed stream-shift control
    (S'=5000, Edmund only), and RT golden (T=200, mean and variance only).
    The G-floor single-run verification rides the shared golden stream."""
    golden_stats, golden_floor = _assert_gated_bands(
        oracle_edmund_golden, "Edmund golden"
    )
    assert golden_stats["t"] == T_EDMUND
    _assert_gated_bands(oracle_edmund_control, "Edmund control")
    rt_stats, _ = _assert_gated_bands(oracle_rt_golden, "RT golden")
    assert rt_stats["t"] == T_RT

    # G-floor verification [A2-09, A3-02]: on the shared golden run the
    # bias-tolerance floor, not the noise term, sets the mean band.
    assert 3.0 * golden_stats["se_mean"] < golden_floor, (
        "provisional floor not verified on single run: "
        f"3*SE={3.0 * golden_stats['se_mean']!r} floor={golden_floor!r}"
    )


def test_paired_bands_monitor(oracle_edmund_golden):
    """REQ-052 rev4 [A3-01] [XC]: median and q84.1 of the paired difference are
    REPORTED with the REQ-027 SE_p of Q_p(Delta) — descriptive only, no band
    is compared, no pass/fail reading exists."""
    delta = _paired_stats(
        oracle_edmund_golden["mc_results"][CRITERION_COL],
        oracle_edmund_golden["frame"][CRITERION_COL],
    )["delta"]
    for p in (0.5, 0.841):  # quantile reporting at p <= 0.977 (REQ-027)
        quantile = _xhat(delta, p)
        se_p = _se_p(delta, p)
        assert math.isfinite(quantile) and math.isfinite(se_p)
        print(
            f"[REQ-052 monitor-only, not a band] Q_{p}(Delta) = {quantile:.6g} "
            f"SE_p = {se_p:.3g}"
        )
