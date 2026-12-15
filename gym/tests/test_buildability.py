"""Track limit, track-ratio logging and the four thickness limits."""

from __future__ import annotations

import contextlib
import copy
import dataclasses as dc
import math

import pytest
from optivibe_gym import scoring as sc
from optivibe_gym.patent_loader import row_to_design
from optivibe_gym.scoring import Limits, ScoreConfig, limits_from, measure, score
from optivibe_gym.to_optiland import objective_efl
from test_env import make_env
from test_loader import DOUBLET

CFG = ScoreConfig(opt_iters=8, rings=4, opt_rings=4, edge_limits=True)


@pytest.fixture(scope="module")
def doublet():
    """The test doublet design."""
    return row_to_design(copy.deepcopy(DOUBLET)).design


def air_spaced(design, gap, front_radius):
    """The doublet with an air gap between crown and flint (a 3-surface lens +
    image); a steep front radius makes the two surfaces approach at the rim."""
    s0, s1, s2 = design.surfaces
    crown_rear = dc.replace(s1, glass=None, thickness=gap)
    flint_front = dc.replace(s1, radius=front_radius, thickness=2.5)
    return dc.replace(design, surfaces=[s0, crown_rear, flint_front, s2])


def _edge_operands(problem):
    return [o for o in problem.operands.operands if o.operand_type == "edge_thickness"]


def _thickness_vars(problem):
    return [v for v in problem.variables.variables if v.type == "thickness"]


# ----- item 0 / 0b: the track limit -----


def test_track_limit_defaults_to_110_percent(doublet):
    """The limit follows the config default (1.10), not a literal."""
    assert ScoreConfig().track_frac == pytest.approx(1.10)
    track = sum(s.thickness for s in doublet.surfaces)
    lim = limits_from(doublet, ScoreConfig())
    assert lim.track_max == pytest.approx(ScoreConfig().track_frac * track)


def test_no_track_cap_when_track_frac_is_none(doublet):
    """track_frac=None: no limit, no track operand, and polishing still runs."""
    cfg = dc.replace(CFG, track_frac=None)
    lim = limits_from(doublet, cfg)
    assert lim.track_max is None
    problem, _ = sc._build_problem(doublet, objective_efl(doublet), cfg, lim)
    names = [o.operand_type for o in problem.operands.operands]
    assert "optivibe_track" not in names
    capped, _ = sc._build_problem(
        doublet, objective_efl(doublet), CFG, limits_from(doublet, CFG)
    )
    assert "optivibe_track" in [o.operand_type for o in capped.operands.operands]
    m = measure(doublet, objective_efl(doublet), cfg)
    assert m.ok, (m.issue, m.error)


def test_optimizer_block_states_no_track_number_without_a_cap(tmp_path):
    """With no cap the block renders track_max as 'none' (the phrase already
    says 'none' means no limit); with a cap it shows the number."""
    capped = make_env(tmp_path, optimizer_report=True)
    capped.reset("TEST-doublet", mode="fix", seed=0)
    number = f"{capped._ep.limits.track_max:.4g}"
    assert number in capped._optimizer_block(100.0, capped._ep.limits)[0]

    row = row_to_design(copy.deepcopy(DOUBLET))
    from optivibe_gym.env import Env, EnvConfig

    env = Env(
        tasks=[row],
        score_config=dc.replace(
            ScoreConfig(opt_iters=3, rings=4, opt_rings=3), track_frac=None
        ),
        config=EnvConfig(optimizer_report=True),
        cache_dir=tmp_path / "c2",
    )
    env.reset("TEST-doublet", mode="fix", seed=0)
    assert env._ep.limits.track_max is None
    block = env._optimizer_block(100.0, env._ep.limits)[0]
    assert number not in block
    track_line = next(ln for ln in block.splitlines() if "Max total track" in ln)
    assert track_line.endswith(": none")
    capped_line = next(
        ln
        for ln in capped._optimizer_block(100.0, capped._ep.limits)[0].splitlines()
        if "Max total track" in ln
    )
    assert capped_line.endswith(f": {number}")


# ----- item 0c: the track ratio -----


def _tr(design):
    """The track as the cap defines it."""
    return sc._track(design)


def test_track_ratio_divides_by_the_raw_patent_track(doublet):
    """The denominator is the raw patent's track (the cap's), not the polished
    patent's: a polished reference scored against itself is not 1."""
    efl = objective_efl(doublet)
    ref = measure(doublet, efl, CFG)
    raw = _tr(doublet)
    assert abs(_tr(ref.design) - raw) > 1e-3 * raw  # polish moved the track
    out = score(ref, ref, efl, CFG, ref_track=raw)
    assert out["track_ratio"] == pytest.approx(_tr(ref.design) / raw)
    assert abs(out["track_ratio"] - 1.0) > 1e-3
    lim = limits_from(doublet, CFG)
    assert lim.track_max / CFG.track_frac == pytest.approx(raw)


def test_env_logs_track_ratios_against_the_raw_patent_track(tmp_path):
    """Two fix-mode edits: the candidate ratio is its own track over the raw
    patent's, the baseline ratio follows the chain index (k = n_opt), and
    neither is constant 1 or tied to the polished patent."""
    env = make_env(tmp_path)
    assert env.cfg.edits_on_optimized
    env.reset("TEST-doublet", mode="fix", seed=0)
    ep = env._ep
    raw = _tr(ep.row.design)
    assert abs(_tr(ep.ref.design) - raw) > 1e-3 * raw
    first = env.step("SET T2 2.0")["score_breakdown"]
    second = env.step("SET T2 2.6")["score_breakdown"]
    assert len(ep.chain) == 2 and ep.n_opt == 2
    cand = [m for m in (ep.base,)][0]
    # candidate ratio: the polished candidate over the raw patent
    assert second["track_ratio"] == pytest.approx(_tr(cand) / raw)
    assert abs(second["track_ratio"] - 1.0) > 1e-3
    assert second["track_ratio"] != pytest.approx(first["track_ratio"])
    # baseline ratio: chain[k-1] (k = 2 now), over the raw patent
    assert abs(_tr(ep.chain[1].design) - _tr(ep.chain[0].design)) > 1e-3 * raw
    assert first["baseline_track_ratio"] == pytest.approx(_tr(ep.chain[0].design) / raw)
    assert second["baseline_track_ratio"] == pytest.approx(
        _tr(ep.chain[1].design) / raw
    )
    assert second["baseline_track_ratio"] != pytest.approx(
        first["baseline_track_ratio"]
    )


def test_baseline_track_ratio_is_logged_on_every_fix_turn_where_known(tmp_path):
    """Malformed, DONE and failed turns carry the ratio of the baseline that
    is already measured; an unmeasured or failed baseline leaves it out."""
    env = make_env(tmp_path)
    env.reset("TEST-doublet", mode="fix", seed=0)
    ep = env._ep
    raw = _tr(ep.row.design)
    known = _tr(ep.chain[0].design) / raw
    bad = env.step("this is not an edit")["score_breakdown"]
    assert bad["malformed"] == 1.0
    assert bad["baseline_track_ratio"] == pytest.approx(known)
    done = env.step("DONE")["score_breakdown"]
    assert done["baseline_track_ratio"] == pytest.approx(known)
    env2 = make_env(tmp_path / "other")
    env2.reset("TEST-doublet", mode="fix", seed=0)
    env2._ep.chain[0] = dc.replace(env2._ep.chain[0], ok=False, issue="timeout")
    out = env2.step("this is not an edit")["score_breakdown"]
    assert "baseline_track_ratio" not in out


def test_baseline_track_ratio_of_an_unedited_reference_start(tmp_path, monkeypatch):
    """When the start is the reference lens itself, the baseline is the
    polished patent: its ratio is polished over raw track, not 1."""
    import optivibe_gym.env as env_module

    monkeypatch.setattr(env_module, "perturb", lambda design, rng, n: (design, []))
    env = make_env(tmp_path, fix_tries=1)
    env.reset("TEST-doublet", mode="fix", seed=0)
    out = env.step("SET T2 2.0")["score_breakdown"]
    ep = env._ep
    expected = _tr(ep.ref.design) / _tr(ep.row.design)
    assert abs(expected - 1.0) > 1e-3
    assert out["baseline_track_ratio"] == pytest.approx(expected)


# ----- item 0d: the four thickness limits -----


def test_glass_centre_thickness_is_bounded_below(doublet):
    """Variable bound: every glass thickness stays >= the thinnest glass."""
    problem, _ = sc._build_problem(
        doublet, 100.0, CFG, Limits(None, None, glass_t_min=0.7)
    )
    bounds = [v.min_val for v in _thickness_vars(problem)]
    assert bounds[0] == pytest.approx(0.7) and bounds[1] == pytest.approx(0.7)


def test_glass_centre_thickness_holds_under_squeeze(doublet):
    """A track limit far below the lens drives the glass to its floor, not past."""
    design = air_spaced(doublet, 1.0, -44.64)
    track = sum(s.thickness for s in design.surfaces)
    lim = Limits(bfd_min=None, track_max=0.1 * track, glass_t_min=0.5)
    out = sc.optimize(design, objective_efl(design), CFG, lim)
    glass = [s.thickness for s in out.surfaces if s.glass is not None]
    assert min(glass) == pytest.approx(0.5, abs=1e-3)  # pushed onto the floor
    assert min(glass) >= 0.5 - 1e-9  # and no further


def test_air_centre_gap_is_bounded_at_zero(doublet):
    """Variable bound: every air gap (also the image distance) is >= 0."""
    design = air_spaced(doublet, 1.0, -44.64)
    problem, _ = sc._build_problem(design, 100.0, CFG, limits_from(design, CFG))
    air_bounds = [
        v.min_val
        for v in _thickness_vars(problem)
        if design.surfaces[v.surface_number - 1].glass is None
    ]
    assert len(air_bounds) == 2
    assert all(b == 0.0 for b in air_bounds)


def test_edge_operand_for_every_glass_and_internal_air_gap(doublet):
    """Edge thickness >= 0 is an optimizer operand on each glass and internal
    air gap (not the image distance)."""
    design = air_spaced(doublet, 1.0, -44.64)
    problem, _ = sc._build_problem(design, 100.0, CFG, limits_from(design, CFG))
    ops = _edge_operands(problem)
    assert sorted(o.input_data["surface_number"] for o in ops) == [1, 2, 3]
    assert all(o.min_val == 0.0 and o.weight > 0 for o in ops)


def test_crossing_at_the_rim_is_logged_and_the_polish_repairs_it(doublet):
    """Two surfaces that cross at the rim log a negative air edge; the polish
    with the edge operands moves it to >= 0."""
    design = air_spaced(doublet, 0.1, -20.0)
    before = sc.edge_thicknesses(design)
    assert before["min_edge_air"] < 0
    assert before["min_center_air"] == pytest.approx(0.1)
    efl = objective_efl(design)
    m = measure(design, efl, CFG)
    assert m.ok
    assert m.min_edge_air >= -1e-6
    assert m.min_edge_air > before["min_edge_air"]
    terms = score(m, m, efl, CFG)
    for key in ("min_edge_glass", "min_edge_air", "min_center_glass", "min_center_air"):
        assert math.isfinite(terms[key])


def test_edge_operand_holds_the_rim_against_a_tight_track(doublet, monkeypatch):
    """With a track cap the polish would otherwise squeeze, the edge operands
    keep the rim of the air gap open: >= 0 with them, negative without."""
    design = air_spaced(doublet, 0.1, -30.0)
    track = sum(s.thickness for s in design.surfaces)
    lim = Limits(
        bfd_min=0.95 * design.surfaces[-1].thickness,
        track_max=0.5 * track,
        glass_t_min=0.3,
    )
    efl = objective_efl(design)
    before = sc.edge_thicknesses(design)["min_edge_air"]
    with_ops = sc.optimize(design, efl, CFG, lim)
    with monkeypatch.context() as mp:
        mp.setattr(sc, "_set_rim_apertures", lambda optic, d: False)
        without_ops = sc.optimize(design, efl, CFG, lim)
    kept = sc.edge_thicknesses(with_ops)["min_edge_air"]
    lost = sc.edge_thicknesses(without_ops)["min_edge_air"]
    assert before < 0
    assert kept >= -1e-3
    assert lost < -0.01


def test_lens_without_internal_air_gap_logs_nan_for_air(doublet):
    """No internal air gap: the air minima are nan, the glass ones are real."""
    efl = objective_efl(doublet)
    m = measure(doublet, efl, CFG)
    assert math.isnan(m.min_edge_air) and math.isnan(m.min_center_air)
    assert m.min_edge_glass > 0 and m.min_center_glass > 0


def test_a_failed_rim_trace_does_not_fail_the_design(doublet, monkeypatch):
    """No rim data: no edge operands, the polish still runs and scores."""
    import optivibe_gym.raydata as raydata

    def boom(optic):
        raise RuntimeError("rim trace failed")

    monkeypatch.setattr(raydata, "rim_heights", boom)
    efl = objective_efl(doublet)
    m = measure(doublet, efl, CFG)
    assert m.ok
    assert math.isnan(m.min_edge_glass)
    problem, _ = sc._build_problem(doublet, efl, CFG, limits_from(doublet, CFG))
    assert not _edge_operands(problem)


def test_a_polish_that_fails_only_with_edge_operands_is_retried_without(
    doublet, monkeypatch
):
    """The edge operands may never turn a lens that traces into a failed one:
    if the polish with them does not trace, the polish without them is used."""
    real = sc.optimize
    calls = []

    def flaky(design, target_efl, cfg, limits=None, edge_ops=True):
        calls.append(edge_ops)
        if edge_ops:
            raise ValueError("exit pupil at infinity")
        return real(design, target_efl, cfg, limits, edge_ops)

    monkeypatch.setattr(sc, "optimize", flaky)
    m = measure(doublet, objective_efl(doublet), CFG)
    assert m.ok, (m.issue, m.error)
    assert calls == [True, False]


def test_a_polish_that_fails_either_way_is_a_failed_design(doublet, monkeypatch):
    """When even the polish without edge operands fails, the design fails."""

    def always(design, target_efl, cfg, limits=None, edge_ops=True):
        raise ValueError("no trace")

    monkeypatch.setattr(sc, "optimize", always)
    m = measure(doublet, objective_efl(doublet), CFG)
    assert not m.ok and m.issue == "trace_failed" and m.error == "ValueError"


def test_edge_limits_can_be_switched_off(doublet, monkeypatch):
    """edge_limits=False polishes without the rim operands (and the switch is
    part of the polish's cache key); the rim is still logged."""
    real = sc.optimize
    calls = []

    def spy(design, target_efl, cfg, limits=None, edge_ops=True):
        calls.append(edge_ops)
        return real(design, target_efl, cfg, limits, edge_ops)

    monkeypatch.setattr(sc, "optimize", spy)
    off = dc.replace(CFG, edge_limits=False)
    m = measure(doublet, objective_efl(doublet), off)
    assert m.ok and calls == [False]
    assert math.isfinite(m.min_edge_glass)
    assert sc.measure_key(off) != sc.measure_key(CFG)
    measure(doublet, objective_efl(doublet), CFG)
    assert calls == [False, True]


# ----- fix round: defaults, timeouts, failed references, JSON-safe logs -----


OLD_SCORE_CONFIG_FIELDS = [
    "opt_iters", "opt_evals", "opt_timeout_s", "rings", "opt_rings",
    "efl_weight", "efl_tol", "bfd_frac", "track_frac", "glass_t_floor",
    "vary_glass_thickness", "w_agreement", "w_principles", "w_performance",
]  # fmt: skip
OLD_MEASUREMENT_FIELDS = [
    "design", "wfe_waves", "wfe_total", "efl", "achromat", "petzval",
    "seidel_peak", "ok", "issue", "error",
]  # fmt: skip


def test_edge_limits_default_off_and_fields_appended():
    """Run 4: edge limits are off by default; every new field comes after all
    the pre-existing ones, in their old order (positional callers)."""
    assert ScoreConfig().edge_limits is False
    names = [f.name for f in dc.fields(ScoreConfig)]
    assert names[: len(OLD_SCORE_CONFIG_FIELDS)] == OLD_SCORE_CONFIG_FIELDS
    assert set(names[len(OLD_SCORE_CONFIG_FIELDS) :]) == {
        "w_aoi", "w_sensitivity", "aoi_span", "sens_span", "edge_limits",
        "clear_apertures", "vignetting", "w_transmit", "vary_asphere",
        "edge_own_rim", "edge_min_glass", "edge_min_air", "center_min_air",
    }  # fmt: skip
    mnames = [f.name for f in dc.fields(sc.Measurement)]
    assert mnames[: len(OLD_MEASUREMENT_FIELDS)] == OLD_MEASUREMENT_FIELDS
    assert set(mnames[len(OLD_MEASUREMENT_FIELDS) :]) == {
        "min_edge_glass", "min_edge_air", "min_center_glass", "min_center_air",
        "transmitted_frac",
    }  # fmt: skip


def test_optimize_edge_ops_default_follows_the_config(doublet):
    """optimize() with no edge_ops takes cfg.edge_limits."""
    real = sc._build_problem
    seen = []

    def spy(design, target_efl, cfg, limits, edge_ops=True):
        seen.append(edge_ops)
        return real(design, target_efl, cfg, limits, edge_ops)

    efl = objective_efl(doublet)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sc, "_build_problem", spy)
        sc.optimize(doublet, efl, dc.replace(CFG, edge_limits=False))
        sc.optimize(doublet, efl, dc.replace(CFG, edge_limits=True))
    assert seen == [False, True]


def test_a_timeout_is_never_cached(tmp_path, monkeypatch):
    """A timed-out measurement is neither memoized nor written to disk."""
    import optivibe_gym.env as env_module

    env = make_env(tmp_path)
    row = env.tasks["TEST-doublet"]
    efl = objective_efl(row.design)
    calls = []

    def slow(design, target_efl, cfg, limits=None):
        calls.append(1)
        return sc.Measurement(design=design, ok=False, issue="timeout")

    monkeypatch.setattr(env_module, "measure", slow)
    first = env._measure(row.design, efl, limits_from(row.design, env.scfg))
    env._measure(row.design, efl, limits_from(row.design, env.scfg))
    assert first.issue == "timeout"
    assert len(calls) == 2
    assert not env._memo
    assert not list((tmp_path / "cache").glob("m-*.pkl"))


def test_a_failed_reference_scores_without_raising(doublet):
    """A good model against a timed-out reference scores -1 with ref_failed;
    no log10(0)."""
    efl = objective_efl(doublet)
    good = measure(doublet, efl, CFG)
    bad_ref = sc.Measurement(design=doublet, ok=False, issue="timeout")
    out = score(good, bad_ref, efl, CFG)
    assert out["total"] == -1.0 and out["failed"] == 1.0
    assert out["ref_failed"] == 1.0


def test_env_survives_a_timed_out_reference(tmp_path, monkeypatch):
    """Reset and a step against a reference that timed out do not raise."""
    import optivibe_gym.env as env_module

    env = make_env(tmp_path)
    row = env.tasks["TEST-doublet"]
    real = env_module.measure

    def fake(design, target_efl, cfg, limits=None):
        if design == row.design:
            return sc.Measurement(design=design, ok=False, issue="timeout")
        return real(design, target_efl, cfg, limits)

    monkeypatch.setattr(env_module, "measure", fake)
    env.reset("TEST-doublet", mode="design", seed=0)
    s0, s1, s2 = row.design.surfaces
    tweaked = dc.replace(
        row.design, surfaces=[s0, dc.replace(s1, thickness=s1.thickness * 1.1), s2]
    )
    out = env.step(env._table_text(tweaked))
    assert "malformed" not in out["score_breakdown"]
    assert out["score_breakdown"]["total"] == -1.0
    assert out["score_breakdown"]["ref_failed"] == 1.0
    fix = make_env(tmp_path / "fix")
    fix.reset("TEST-doublet", mode="fix", seed=0)
    out = fix.step("SET T2 2.0")
    assert out["score_breakdown"]["ref_failed"] == 1.0


def test_a_timeout_in_the_rim_trace_is_not_swallowed(doublet, monkeypatch):
    """The alarm firing inside the rim trace ends the measurement as a timeout
    (the rim trace must not mistake it for missing rim data)."""
    import optivibe_gym.raydata as raydata

    def alarm(optic):
        raise sc._Timeout

    monkeypatch.setattr(raydata, "rim_heights", alarm)
    m = measure(doublet, objective_efl(doublet), CFG)
    assert not m.ok and m.issue == "timeout"


def test_one_time_budget_covers_the_retry(doublet, monkeypatch):
    """time_limit is entered once per measure, not once per attempt."""
    entered = []
    real = sc.time_limit

    def counting(seconds):
        entered.append(seconds)
        return real(seconds)

    def flaky(design, target_efl, cfg, limits=None, edge_ops=None):
        raise ValueError("no trace")

    monkeypatch.setattr(sc, "time_limit", counting)
    monkeypatch.setattr(sc, "optimize", flaky)
    measure(doublet, objective_efl(doublet), CFG)
    assert len(entered) == 1


def test_no_retry_when_no_edge_operand_was_installed(doublet, monkeypatch):
    """With the rim trace failed there are no edge operands, so a failing
    polish is a failed design at once (no identical second try)."""
    import optivibe_gym.raydata as raydata

    def boom(optic):
        raise RuntimeError("rim trace failed")

    calls = []

    def failing(design, target_efl, cfg, limits=None, edge_ops=None):
        calls.append(edge_ops)
        raise ValueError("transient")

    monkeypatch.setattr(raydata, "rim_heights", boom)
    monkeypatch.setattr(sc, "optimize", failing)
    m = measure(doublet, objective_efl(doublet), CFG)
    assert not m.ok and m.issue == "trace_failed"
    assert calls == [True]


def test_breakdown_is_strict_json_without_undefined_keys(doublet):
    """No NaN in a breakdown: undefined diagnostics (here the air gap of a
    cemented doublet) are absent, and json.dumps(allow_nan=False) works."""
    import json

    efl = objective_efl(doublet)
    m = measure(doublet, efl, CFG)
    out = score(m, m, efl, CFG, ref_track=_tr(doublet))
    json.dumps(out, allow_nan=False)
    assert "min_edge_air" not in out and "min_center_air" not in out
    assert "min_edge_glass" in out and "min_center_glass" in out
    failed_rim = dc.replace(m, min_edge_glass=math.nan)
    assert "min_edge_glass" not in score(failed_rim, m, efl, CFG)


def test_an_undefined_edge_makes_its_minimum_undefined(doublet, monkeypatch):
    """One unmeasurable glass edge must not vanish from the minimum."""
    from optiland.optimization.operand.lens import LensOperand

    real = LensOperand.edge_thickness
    calls = []

    def one_nan(optic, k):
        calls.append(k)
        return math.nan if len(calls) == 1 else real(optic, k)

    monkeypatch.setattr(LensOperand, "edge_thickness", staticmethod(one_nan))
    out = sc.edge_thicknesses(doublet)
    assert len(calls) == 2
    assert math.isnan(out["min_edge_glass"])
    assert out["min_center_glass"] > 0


# ----- fix round 3: the alarm survives callees, strict JSON, cached timeouts -----


def test_an_alarm_inside_an_except_exception_callee_still_times_out(
    doublet, monkeypatch
):
    """optiland's least-squares and the chief-ray trace wrap their work in
    ``except Exception``; the real alarm must still end measure() as a timeout
    within the budget, not be swallowed (the callee then goes on to fail)."""
    import time

    def swallowing(design, target_efl, cfg, limits=None, edge_ops=None):
        for _ in range(100):  # 5 s if the alarm is swallowed
            with contextlib.suppress(Exception):  # what the callees do
                time.sleep(0.05)
        raise RuntimeError("alarm was swallowed")

    monkeypatch.setattr(sc, "optimize", swallowing)
    cfg = dc.replace(CFG, opt_timeout_s=0.3)
    t0 = time.monotonic()
    m = measure(doublet, objective_efl(doublet), cfg)
    assert not m.ok and m.issue == "timeout"
    assert time.monotonic() - t0 < 2.0


def test_env_info_is_strict_json_with_a_failed_reference(tmp_path, monkeypatch):
    """A failed reference puts no inf in info (json.dumps would write
    ``Infinity``)."""
    import json

    import optivibe_gym.env as env_module

    env = make_env(tmp_path)
    row = env.tasks["TEST-doublet"]
    real = env_module.measure

    def fake(design, target_efl, cfg, limits=None):
        if design == row.design:
            return sc.Measurement(design=design, ok=False, issue="timeout")
        return real(design, target_efl, cfg, limits)

    monkeypatch.setattr(env_module, "measure", fake)
    env.reset("TEST-doublet", mode="design", seed=0)
    assert env.info["ref_wfe_waves"] is None
    json.dumps(env.info, allow_nan=False)


def test_defined_drops_infinite_values():
    """The breakdown filter drops inf and nan alike."""
    out = sc._defined({"a": 1.0, "b": math.inf, "c": -math.inf, "d": math.nan})
    assert out == {"a": 1.0}


def test_a_cached_timeout_on_disk_is_ignored(tmp_path, monkeypatch):
    """A timeout pickle already under the key is re-measured, never trusted."""
    import pickle

    import optivibe_gym.env as env_module

    env = make_env(tmp_path)
    row = env.tasks["TEST-doublet"]
    efl = objective_efl(row.design)
    lim = limits_from(row.design, env.scfg)
    real = env_module.measure
    calls = []

    def counting(design, target_efl, cfg, limits=None):
        calls.append(1)
        return real(design, target_efl, cfg, limits)

    monkeypatch.setattr(env_module, "measure", counting)
    env._measure(row.design, efl, lim)  # writes the good entry
    (path,) = list((tmp_path / "cache").glob("m-*.pkl"))
    with open(path, "wb") as fh:
        pickle.dump(sc.Measurement(design=row.design, ok=False, issue="timeout"), fh)
    env._memo.clear()
    calls.clear()
    m = env._measure(row.design, efl, lim)
    assert calls == [1] and m.ok
