"""Task-start polish fixes (brief 2026-12-15): redraw reasons, pick by total,
cycle-cap convergence, ReferenceMeasureFailed, MeasureHang, warm_reference.

Most tests run on fakes (no optimizer): ``World`` scripts the polish and the
final measurement of each attempt so every rejection reason is reachable alone.
"""

from __future__ import annotations

import copy
import dataclasses as dc
import json
import math
import time
from pathlib import Path

import pytest
from optivibe_gym import env as env_mod
from optivibe_gym import scoring as sc
from optivibe_gym import task_start as ts_mod
from optivibe_gym.env import Env, EnvConfig
from optivibe_gym.patent_loader import row_to_design
from optivibe_gym.perturb import NotApplicable, perturb
from optivibe_gym.scoring import MeasureHang, ScoreConfig, measure_key
from optivibe_gym.table_parser import design_to_table
from optivibe_gym.task_start import (
    ReferenceMeasureFailed,
    TaskStartFailed,
    build_task_start,
    pick_polished,
    polish_held_stop,
)
from test_env import SCFG, make_env
from test_loader import DOUBLET

TASK = "TEST-doublet"
OK_REF = sc.Measurement(design=None, ok=True)  # only .ok is read


@pytest.fixture(scope="module")
def ref():
    """The test doublet design."""
    return row_to_design(copy.deepcopy(DOUBLET)).design


def cand(design, *, buildable=True, wfe=1.0):
    """A polish candidate as the fake polish returns it."""
    return {"design": design, "buildable": buildable, "wfe": wfe}


def good_polish(design, totals=(0.5, 0.6), **kw):
    """A polish result: round 0 + one buildable round per further total."""
    return {
        "cands": [cand(design) for _ in totals],
        "totals": list(totals),
        "converged": True,
        "last_rel_change": 0.0,
        "cycles": 10 * (len(totals) - 1),
        **kw,
    }


class World:
    """Fakes around ``build_task_start``: scripted polish per attempt, scripted
    final total per attempt that reaches the final measurement."""

    def __init__(self, monkeypatch, ref, polishes, finals):
        """Install the fakes; ``polishes`` / ``finals`` are consumed per attempt."""
        self.ref = ref
        self.polishes = list(polishes)
        self.finals = list(finals)
        self.perturbs = 0
        self.polish_calls = 0
        mp = monkeypatch

        def fake_perturb(design, rng, n=2, first_kind=None):
            self.perturbs += 1
            # A distinct broken lens per attempt: an identical one is rejected
            # as the same breakage (brief 2026-12-16, amendment 1: keyed on the
            # lens, not the log) and never reaches the fake polish.
            first = design.surfaces[0]
            nudged = dc.replace(first, thickness=first.thickness + 1e-9 * self.perturbs)
            out = dc.replace(design, surfaces=[nudged, *design.surfaces[1:]])
            return out, [{"kind": "fake"}]

        def fake_polish(broken, reference, **kw):
            self.polish_calls += 1
            item = self.polishes[min(self.polish_calls, len(self.polishes)) - 1]
            if isinstance(item, BaseException):
                raise item
            return item

        def fake_measure(design, efl, cfg, limits=None):
            item = self.finals[0] if self.finals else 0.5
            if isinstance(item, BaseException):
                self.finals.pop(0)
                raise item
            return sc.Measurement(design=design, ok=True)

        def fake_score(m, ref_m, efl, cfg, **kw):
            return {"total": self.finals.pop(0) if self.finals else 0.5}

        mp.setattr(ts_mod, "perturb", fake_perturb)
        mp.setattr(ts_mod, "polish_held_stop", fake_polish)
        mp.setattr(
            ts_mod, "_round_detail", lambda c, raw: {"buildable": c["buildable"]}
        )
        mp.setattr(ts_mod.scoring, "measure", fake_measure)
        mp.setattr(ts_mod.scoring, "score", fake_score)

    def build(self, **kw):
        """``build_task_start`` with a good reference and 3 redraws by default."""
        kw.setdefault("reference_measurement", OK_REF)
        kw.setdefault("max_redraws", 3)
        return build_task_start(self.ref, TASK, 1, "move_stop", **kw)


def reasons(err):
    """The rejection reasons of a ``TaskStartFailed`` in attempt order."""
    return [a["reason"] for a in err.value.attempts]


# ----- A: one test per rejection reason -----


def test_no_buildable_round_is_redrawn(monkeypatch, ref):
    """Attempt 0 has no buildable polished round: redrawn, not accepted with
    buildable=False. (Round 0 being buildable does not count.)"""
    bad = good_polish(ref)
    bad["cands"] = [cand(ref, buildable=True)] + [cand(ref, buildable=False)] * 2
    bad["totals"] = [0.5, 0.6, 0.7]
    w = World(monkeypatch, ref, [bad, good_polish(ref)], [0.6])
    s = w.build()
    assert s.redraws == 1 and w.perturbs == 2
    assert s.buildable is True

    w = World(monkeypatch, ref, [bad], [])
    with pytest.raises(TaskStartFailed) as err:
        w.build(max_redraws=2)
    assert reasons(err) == ["no buildable round"] * 3
    assert [a["attempt"] for a in err.value.attempts] == [0, 1, 2]


def test_not_converged_is_redrawn(monkeypatch, ref):
    """A polish that did not converge within the cap is rejected."""
    bad = good_polish(ref, converged=False)
    w = World(monkeypatch, ref, [bad, good_polish(ref)], [0.6])
    assert w.build().redraws == 1
    w = World(monkeypatch, ref, [bad], [])
    with pytest.raises(TaskStartFailed) as err:
        w.build(max_redraws=1)
    assert all(r.startswith("not converged") for r in reasons(err))


def test_total_at_the_floor_or_not_finite_is_redrawn(monkeypatch, ref):
    """The final measured total <= -1 (the floor) or not finite is rejected."""
    w = World(monkeypatch, ref, [good_polish(ref)], [-1.0, 0.6])
    assert w.build().redraws == 1
    w = World(monkeypatch, ref, [good_polish(ref)], [-3.0, 0.6])
    assert w.build().redraws == 1
    w = World(monkeypatch, ref, [good_polish(ref)], [math.nan, 0.6])
    assert w.build().redraws == 1
    w = World(monkeypatch, ref, [good_polish(ref)], [-1.0] * 3)
    with pytest.raises(TaskStartFailed) as err:
        w.build(max_redraws=1)
    assert all("floor" in r for r in reasons(err))
    # Just above the floor is accepted.
    p = good_polish(ref, totals=(-0.995, -0.99))  # rule B: not below round 0
    w = World(monkeypatch, ref, [p], [-0.99])
    assert w.build().redraws == 0


def test_a_kept_round_with_no_finite_total_is_redrawn(monkeypatch, ref):
    """Buildable rounds whose totals are None / nan leave nothing to keep."""
    bad = good_polish(ref, totals=(0.5, None, math.nan))
    w = World(monkeypatch, ref, [bad, good_polish(ref)], [0.6])
    assert w.build().redraws == 1


def test_a_hang_is_redrawn_with_reason_hang(monkeypatch, ref):
    """A MeasureHang inside the polish, or in the final measurement, rejects
    the attempt with reason 'hang' (not 'polish raised ...'), never a -1."""
    w = World(monkeypatch, ref, [MeasureHang("x"), good_polish(ref)], [0.6])
    s = w.build()
    assert s.redraws == 1 and s.start_total == 0.6
    w = World(monkeypatch, ref, [MeasureHang("x")], [])
    with pytest.raises(TaskStartFailed) as err:
        w.build(max_redraws=1)
    assert reasons(err) == ["hang", "hang"]
    # A hang in the final re-measurement of an otherwise good attempt.
    w = World(monkeypatch, ref, [good_polish(ref)], [MeasureHang("x")])
    with pytest.raises(TaskStartFailed) as err:
        w.build(max_redraws=0)
    assert reasons(err) == ["hang"]


# ----- B: pick by total, never keep a worse round -----


def test_polish_that_lowers_the_total_is_redrawn(monkeypatch, ref):
    """Every buildable polished round scores below the unpolished breakage."""
    lowered = good_polish(ref, totals=(0.9, 0.5, 0.6))
    w = World(monkeypatch, ref, [lowered, good_polish(ref, totals=(0.5, 0.6))], [0.6])
    s = w.build()
    assert s.redraws == 1
    w = World(monkeypatch, ref, [lowered], [])
    with pytest.raises(TaskStartFailed) as err:
        w.build(max_redraws=1)
    assert reasons(err) == ["polish lowered the total"] * 2


def test_an_equal_total_is_not_lowered_and_none_total0_is_not_compared(
    monkeypatch, ref
):
    """Equal totals pass; an unpolished breakage that does not trace (None)
    cannot reject."""
    w = World(monkeypatch, ref, [good_polish(ref, totals=(0.6, 0.6))], [0.6])
    assert w.build().redraws == 0
    w = World(monkeypatch, ref, [good_polish(ref, totals=(None, -0.5))], [0.4])
    assert w.build().redraws == 0


def test_the_kept_round_is_the_highest_total_not_the_lowest_wfe(monkeypatch, ref):
    """Rounds: 1 (0.3, lowest WFE), 2 (0.6, not buildable), 3 (0.5), 4 (0.5
    tie): the best BUILDABLE polished total is round 3 (tie -> lower index)."""
    p = good_polish(ref, totals=(0.1, 0.3, 0.6, 0.5, 0.5))
    p["cands"] = [
        cand(ref, wfe=0.9),
        cand(ref, wfe=0.01),
        cand(ref, buildable=False, wfe=0.5),
        cand(ref, wfe=0.4),
        cand(ref, wfe=0.4),
    ]
    s = World(monkeypatch, ref, [p], [0.5]).build()
    assert s.chosen_round == 3
    assert s.redraws == 0


def test_pick_polished_never_returns_round_zero_and_breaks_ties_low():
    """Index >= 1 only, buildable only, finite totals only, ties -> lower."""
    c = [cand(None), cand(None), cand(None), cand(None)]
    assert pick_polished(c, [9.0, 1.0, 2.0, 2.0]) == 2
    assert pick_polished(c, [9.0, None, math.nan, math.inf]) is None
    c[2]["buildable"] = False
    assert pick_polished(c, [0.0, 1.0, 5.0, 0.5]) == 1
    assert pick_polished([cand(None)], [1.0]) is None


# ----- C: the cycle cap and the convergence rule -----


class CountingOptimize:
    """Stands in for ``scoring.optimize`` inside the polish: records each
    round's cycle budget and returns the design unchanged."""

    def __init__(self, monkeypatch, buildable=True):
        """Patch ``optimize`` and ``_candidate`` inside the task_start module."""
        self.budgets = []

        def fake(design, target, cfg, limits=None, edge_ops=None):
            self.budgets.append(cfg.opt_iters)
            return design

        monkeypatch.setattr(ts_mod.scoring, "optimize", fake)
        monkeypatch.setattr(
            ts_mod,
            "_candidate",
            lambda d, *a, **k: {
                "design": d,
                "buildable": buildable,
                "wfe": 1.0,
                # The measurements a real candidate carries (the stall rule
                # reads them while nothing is buildable).
                "efl_rel": 0.0,
                "edges": {
                    "min_edge_glass": 1.0,
                    "min_edge_air": float("nan"),
                    "min_center_glass": 3.0,
                    "min_center_air": float("nan"),
                },
            },
        )


def run_polish(ref, totals, **kw):
    """polish_held_stop with a scripted score_total (first call = breakage)."""
    seq = iter(totals)
    return polish_held_stop(ref, ref, score_total=lambda d: next(seq), **kw)


def test_defaults_are_the_owner_numbers():
    """10 cycles a round, 500 in total, 0.1 percent, floor 0.05, hang guard 15 min."""
    assert (ts_mod.POLISH_ROUND_CYCLES, ts_mod.POLISH_MAX_CYCLES) == (10, 500)
    assert ts_mod.CONVERGE_TOL == 1e-3
    assert ts_mod.REL_FLOOR == 0.05
    assert ScoreConfig().opt_timeout_s == 900.0


def test_the_polish_never_runs_more_than_the_cap(monkeypatch, ref):
    """A total that never settles stops at exactly POLISH_MAX_CYCLES (500)
    cycles in 50 rounds of POLISH_ROUND_CYCLES (10); reads the constants."""
    cap, rnd = ts_mod.POLISH_MAX_CYCLES, ts_mod.POLISH_ROUND_CYCLES
    rounds = cap // rnd
    opt = CountingOptimize(monkeypatch)
    out = run_polish(ref, [1.0 * 1.05**k for k in range(rounds + 10)])
    assert opt.budgets == [rnd] * rounds
    assert rounds == 50
    assert out["cycles"] == cap
    assert out["converged"] is False
    assert len(out["cands"]) == rounds + 1


def test_the_cap_is_a_keyword_and_the_last_round_is_shortened(monkeypatch, ref):
    """max_cycles / round_cycles are keywords; 25 cycles in rounds of 10 run
    10 + 10 + 5."""
    opt = CountingOptimize(monkeypatch)
    out = run_polish(
        ref, [1.0 * 1.5**k for k in range(60)], max_cycles=25, round_cycles=10
    )
    assert opt.budgets == [10, 10, 5]
    assert out["cycles"] == 25


def test_convergence_stops_early_at_the_first_settled_checkpoint(monkeypatch, ref):
    """Two checkpoints in a row within 0.1 percent: converged, no more rounds."""
    opt = CountingOptimize(monkeypatch)
    out = run_polish(ref, [0.5, 0.8, 0.9, 0.9004, 0.95, 0.99])
    assert out["converged"] is True
    assert opt.budgets == [10, 10, 10]
    assert out["last_rel_change"] == pytest.approx(0.0004 / 0.9)


def test_a_decreasing_total_is_not_converged(monkeypatch, ref):
    """The change is |.|: a round that LOWERS the total by a lot is not
    converged (signed, -0.5 < tol would say it was)."""
    opt = CountingOptimize(monkeypatch)
    out = run_polish(ref, [1.0, 0.5, 0.25, 0.12, 0.06, 0.03], max_cycles=50)
    assert out["converged"] is False
    assert opt.budgets == [10] * 5
    assert out["last_rel_change"] < 0


def test_the_floor_makes_a_total_near_zero_converge(monkeypatch, ref):
    """0.0010 -> 0.00104 is 4% of the total but 8e-4 of the 0.05 floor:
    converged. With the old 1e-6 floor the same step is 0.04: not converged."""
    opt = CountingOptimize(monkeypatch)
    out = run_polish(ref, [0.0, 0.0010, 0.00104, 0.5, 0.5, 0.5])
    assert out["converged"] is True
    assert opt.budgets == [10, 10]
    assert ts_mod._rel_change(0.001, 0.00104) == pytest.approx(8e-4)
    assert ts_mod._rel_change(0.0, 1.0) == pytest.approx(20.0)  # floored, finite
    assert ts_mod._rel_change(-0.5, -0.4) == pytest.approx(0.2)  # |prev| above floor


def test_convergence_needs_a_buildable_polished_round(monkeypatch, ref):
    """Settled totals with no buildable round are not converged."""
    opt = CountingOptimize(monkeypatch, buildable=False)
    out = run_polish(ref, [1.0, 1.0, 1.0, 1.0, 1.0, 1.0], max_cycles=50)
    assert out["converged"] is False
    assert opt.budgets == [10] * 5


def test_a_round_whose_total_is_none_does_not_count_as_a_checkpoint(monkeypatch, ref):
    """No total, no change to read: the polish goes on."""
    opt = CountingOptimize(monkeypatch)
    out = run_polish(ref, [1.0, None, 1.0, 1.0])
    assert out["converged"] is True
    assert opt.budgets == [10, 10, 10]


def test_deprecated_aliases_map_onto_the_cycles(monkeypatch, ref):
    """polish_iters is round_cycles; max_rounds is that many rounds."""
    opt = CountingOptimize(monkeypatch)
    run_polish(ref, [1.0 * 1.5**k for k in range(10)], max_rounds=2, polish_iters=3)
    assert opt.budgets == [3, 3]


def test_real_optimizer_sees_at_most_50_iterations(monkeypatch, ref):
    """End to end through the real ``scoring.optimize``: its callback runs at
    most 50 times in total over a never-settling polish."""
    seen = []
    real = sc.LeastSquares

    class Counting:
        def __init__(self, problem):
            self.inner = real(problem)

        def optimize(self, **kw):
            cb = kw["callback"]

            def counted(*a, **k):
                seen.append(1)
                return cb(*a, **k)

            return self.inner.optimize(**{**kw, "callback": counted})

    monkeypatch.setattr(sc, "LeastSquares", Counting)
    seq = iter([1.0 * 1.5**k for k in range(60)])
    out = polish_held_stop(
        ref, ref, score_total=lambda d: next(seq), rings=3, max_cycles=6, round_cycles=3
    )
    assert out["cycles"] == 6
    assert 0 < len(seen) <= 6


# ----- E: a reference that does not measure -----


def test_failed_reference_raises_before_any_draw(monkeypatch, ref):
    """ref not ok -> ReferenceMeasureFailed with task_id and issue; no perturb."""
    w = World(monkeypatch, ref, [good_polish(ref)], [0.6])
    bad = sc.Measurement(design=ref, ok=False, issue="trace_failed")
    with pytest.raises(ReferenceMeasureFailed) as err:
        w.build(reference_measurement=bad)
    assert (err.value.task_id, err.value.issue) == (TASK, "trace_failed")
    assert w.perturbs == 0 and w.polish_calls == 0
    assert isinstance(err.value, RuntimeError)


def test_a_hanging_reference_is_reference_failed_hang(monkeypatch, ref):
    """No reference_measurement given and measure hangs: issue 'hang', no draw."""
    w = World(monkeypatch, ref, [good_polish(ref)], [MeasureHang("x")])
    with pytest.raises(ReferenceMeasureFailed) as err:
        w.build(reference_measurement=None)
    assert err.value.issue == "hang"
    assert w.perturbs == 0


def test_not_applicable_still_propagates(monkeypatch, ref):
    """A kind that cannot apply (remove_element on the doublet: no singlet) is not
    redrawn. (insert_element is not a structural kind any more.)"""
    calls = []

    def spy(*a, **k):
        calls.append(1)
        return perturb(*a, **k)

    monkeypatch.setattr(ts_mod, "perturb", spy)
    with pytest.raises(NotApplicable):
        build_task_start(
            ref, TASK, 1, "remove_element", reference_measurement=OK_REF,
            score_config=SCFG, rings=3, max_cycles=3, round_cycles=3,
        )  # fmt: skip
    assert calls == [1]


def test_env_reset_raises_on_a_failed_reference_in_both_modes(tmp_path, monkeypatch):
    """Reference not ok: reset raises instead of running a -1 episode."""
    env = make_env(tmp_path)
    row = env.tasks[TASK]
    real = env_mod.measure

    def fake(design, efl, cfg, limits=None):
        if design == row.design:
            return sc.Measurement(design=design, ok=False, issue="trace_failed")
        return real(design, efl, cfg, limits)

    monkeypatch.setattr(env_mod, "measure", fake)
    for mode in ("design", "fix"):
        with pytest.raises(ReferenceMeasureFailed) as err:
            env.reset(TASK, mode=mode, seed=0)
        assert (err.value.task_id, err.value.issue) == (TASK, "trace_failed")


# ----- F: the hang guard -----


def test_import_paths_and_reexports():
    """The trainer catches these exact names."""
    assert issubclass(MeasureHang, RuntimeError)
    assert sc.MeasureHang is MeasureHang
    assert ts_mod.ReferenceMeasureFailed is ReferenceMeasureFailed
    assert env_mod.MeasureHang is MeasureHang
    assert env_mod.ReferenceMeasureFailed is ReferenceMeasureFailed
    e = ReferenceMeasureFailed("T", "hang")
    assert (e.task_id, e.issue) == ("T", "hang")


def test_measure_raises_measure_hang_on_the_alarm(monkeypatch, ref):
    """A slow body under a tiny opt_timeout_s raises MeasureHang quickly; no
    Measurement with issue 'timeout' comes back."""

    def slow(design, target_efl, cfg, limits):
        time.sleep(10)

    monkeypatch.setattr(sc, "_measure_body", slow)
    cfg = dc.replace(SCFG, opt_timeout_s=0.2)
    t0 = time.monotonic()
    with pytest.raises(MeasureHang):
        sc.measure(ref, 1.0, cfg)
    assert time.monotonic() - t0 < 3.0


def test_env_reset_and_step_propagate_a_hang_unchanged(tmp_path, monkeypatch):
    """A hanging reference measurement raises MeasureHang out of reset; a
    hanging step measurement raises it out of step; nothing scores -1."""
    env = make_env(tmp_path)
    real = env_mod.measure

    def hang(*a, **k):
        raise MeasureHang("stuck")

    monkeypatch.setattr(env_mod, "measure", hang)
    with pytest.raises(MeasureHang):
        env.reset(TASK, mode="design", seed=0)
    monkeypatch.setattr(env_mod, "measure", real)
    env.reset(TASK, mode="design", seed=0)
    table = json.dumps(design_to_table(env.tasks[TASK].design))
    monkeypatch.setattr(env_mod, "measure", hang)
    with pytest.raises(MeasureHang):
        env.step(table)


def test_a_hang_is_never_cached(tmp_path, monkeypatch):
    """_measure memoizes nothing and writes nothing for a hang; the next call
    measures again."""
    env = make_env(tmp_path)
    row = env.tasks[TASK]
    calls = []

    def hang(*a, **k):
        calls.append(1)
        raise MeasureHang("stuck")

    monkeypatch.setattr(env_mod, "measure", hang)
    lim = sc.limits_from(row.design, env.scfg)
    for _ in range(2):
        with pytest.raises(MeasureHang):
            env._measure(row.design, 1.0, lim)
    assert len(calls) == 2
    assert not env._memo
    assert not list((tmp_path / "cache").glob("m-*.pkl"))


def test_opt_timeout_s_is_not_part_of_the_measure_key():
    """A time limit never changes what a finished measurement returns."""
    a = ScoreConfig(opt_timeout_s=900.0)
    b = ScoreConfig(opt_timeout_s=5.0)
    assert measure_key(a) == measure_key(b)
    assert measure_key(a) != measure_key(ScoreConfig(opt_iters=21))
    assert "('opt_timeout_s', 120.0)" in measure_key(a)  # the old keys, unchanged


# ----- G: the reference measured once, offline -----


def test_warm_reference_fills_the_disk_cache_for_a_second_env(tmp_path, monkeypatch):
    """After warm_reference, a second Env on the same cache_dir resets without
    calling measure for the reference."""
    row = row_to_design(copy.deepcopy(DOUBLET))
    cache = tmp_path / "cache"
    env1 = Env(tasks=[row], score_config=SCFG, config=EnvConfig(), cache_dir=cache)
    m = env1.warm_reference(TASK)
    assert m.ok
    assert list(Path(cache).glob("m-*.pkl"))

    def boom(*a, **k):
        raise AssertionError("measure called for a warmed reference")

    monkeypatch.setattr(env_mod, "measure", boom)
    env2 = Env(tasks=[row], score_config=SCFG, config=EnvConfig(), cache_dir=cache)
    env2.reset(TASK, mode="design", seed=0)
    assert env2._ep.ref.ok
    # Only the time limit differs: still the same cache entry.
    slow_cfg = dc.replace(SCFG, opt_timeout_s=33.0)
    env3 = Env(tasks=[row], score_config=slow_cfg, config=EnvConfig(), cache_dir=cache)
    env3.reset(TASK, mode="design", seed=0)


def test_a_warmed_measurement_is_not_reused_under_another_opt_iters(
    tmp_path, monkeypatch
):
    """A different opt_iters changes what measure returns: it measures again."""
    row = row_to_design(copy.deepcopy(DOUBLET))
    cache = tmp_path / "cache"
    Env(
        tasks=[row], score_config=SCFG, config=EnvConfig(), cache_dir=cache
    ).warm_reference(TASK)
    real = env_mod.measure
    calls = []

    def counting(*a, **k):
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(env_mod, "measure", counting)
    other = dc.replace(SCFG, opt_iters=SCFG.opt_iters + 1)
    Env(tasks=[row], score_config=other, config=EnvConfig(), cache_dir=cache).reset(
        TASK, mode="design", seed=0
    )
    assert calls == [1]


def test_warm_reference_raises_when_the_reference_does_not_measure(
    tmp_path, monkeypatch
):
    """warm_reference raises ReferenceMeasureFailed with the issue."""
    env = make_env(tmp_path)
    monkeypatch.setattr(
        env_mod,
        "measure",
        lambda d, *a, **k: sc.Measurement(design=d, ok=False, issue="trace_failed"),
    )
    with pytest.raises(ReferenceMeasureFailed) as err:
        env.warm_reference(TASK)
    assert (err.value.task_id, err.value.issue) == (TASK, "trace_failed")


def test_reference_measure_failed_pickles():
    """It crosses a process pool as itself, with task_id, issue and message."""
    import pickle

    e = pickle.loads(pickle.dumps(ReferenceMeasureFailed("T", "hang")))
    assert type(e) is ReferenceMeasureFailed
    assert (e.task_id, e.issue) == ("T", "hang")
    assert str(e) == str(ReferenceMeasureFailed("T", "hang"))


def test_a_legacy_cached_timeout_is_ignored_and_remeasured(tmp_path, monkeypatch):
    """A timeout pickle under the key is never trusted: the reference is
    measured again."""
    import pickle

    env = make_env(tmp_path)
    row = env.tasks[TASK]
    env.warm_reference(TASK)
    (path,) = list((tmp_path / "cache").glob("m-*.pkl"))
    with open(path, "wb") as fh:
        pickle.dump(sc.Measurement(design=row.design, ok=False, issue="timeout"), fh)
    env._memo.clear()
    real = env_mod.measure
    calls = []

    def counting(*a, **k):
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(env_mod, "measure", counting)
    assert env.warm_reference(TASK).ok
    assert calls == [1]


# ----- amendment 3 (Codex audit) -----


def test_the_kept_rounds_raw_total_at_the_floor_is_redrawn(monkeypatch, ref):
    """Raw totals [-1, -1] (no lowering) with a rebuilt -0.9999: the kept
    round itself is at the floor, so the attempt is redrawn."""
    w = World(
        monkeypatch,
        ref,
        [good_polish(ref, totals=(-1.0, -1.0)), good_polish(ref)],
        [0.6],
    )
    assert w.build().redraws == 1
    w = World(monkeypatch, ref, [good_polish(ref, totals=(-1.0, -1.0))], [-0.9999] * 3)
    with pytest.raises(TaskStartFailed) as err:
        w.build(max_redraws=1)
    assert all("floor" in r for r in reasons(err))


def test_the_rebuilt_lens_lowering_the_total_is_redrawn(monkeypatch, ref):
    """Round 0 0.5, kept round 0.5001, rebuilt lens 0.4999: rule B on the
    delivered lens."""
    w = World(
        monkeypatch,
        ref,
        [good_polish(ref, totals=(0.5, 0.5001)), good_polish(ref)],
        [0.4999, 0.6],
    )
    assert w.build().redraws == 1
    w = World(monkeypatch, ref, [good_polish(ref, totals=(0.5, 0.5001))], [0.4999] * 3)
    with pytest.raises(TaskStartFailed) as err:
        w.build(max_redraws=1)
    assert reasons(err) == ["polish lowered the total"] * 2


def test_a_table_rebuild_exception_is_redrawn(monkeypatch, ref):
    """design_from_table raising (kept design, then broken_unpolished) rejects
    with 'table rebuild failed: <type>' and never escapes."""
    from optivibe_gym.table_parser import TableError

    real = ts_mod.design_from_table
    for fail_on in (1, 2):  # 1st call: kept design; 2nd: broken_unpolished
        n = []

        def flaky(*a, _n=n, _f=fail_on, **k):
            _n.append(1)
            if len(_n) == _f:
                raise TableError([])
            return real(*a, **k)

        monkeypatch.setattr(ts_mod, "design_from_table", flaky)
        w = World(monkeypatch, ref, [good_polish(ref)], [0.6])
        assert w.build().redraws == 1
    monkeypatch.setattr(
        ts_mod, "design_from_table", lambda *a, **k: (_ for _ in ()).throw(KeyError())
    )
    w = World(monkeypatch, ref, [good_polish(ref)], [0.6] * 3)
    with pytest.raises(TaskStartFailed) as err:
        w.build(max_redraws=1)
    assert reasons(err) == ["table rebuild failed: KeyError"] * 2


def test_first_kind_none_is_drawn_once_and_reused(monkeypatch, ref):
    """With first_kind=None every redraw forces the kind attempt 0 drew."""
    World(monkeypatch, ref, [good_polish(ref, converged=False)], [])
    seen = []

    def spy(design, rng, n=2, first_kind=None):
        seen.append(first_kind)
        broken, log = perturb(design, rng, n, first_kind=first_kind)
        seen.append(log[0]["kind"])
        return broken, log

    monkeypatch.setattr(ts_mod, "perturb", spy)
    with pytest.raises(TaskStartFailed):
        build_task_start(
            ref, TASK, 1, None, reference_measurement=OK_REF, max_redraws=3
        )
    drawn = seen[1]
    assert seen[0] is None
    assert seen[2::2] == [drawn] * 3  # first_kind passed to the redraws
    assert seen[3::2] == [drawn] * 3  # and honoured in each log
