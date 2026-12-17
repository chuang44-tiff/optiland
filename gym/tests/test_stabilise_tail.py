"""Brief 2026-12-17 (+ amendment 1): stabilise tail.

No-progress stop, 6 h backstop, per-lens timing and progress lines, dedup of
identical designs, ``design_key``, stalled task starts, the time-row summary and
the alias file copy. Everything runs on fakes: ``scoring.optimize`` and
``_candidate`` replay scripted rounds, ``_work`` is replaced for the directory
tests. No real optimization.
"""

from __future__ import annotations

import contextlib
import copy
import io
import json
import math
import time
from dataclasses import replace

import pytest
from optivibe_gym import scoring, stabilise
from optivibe_gym import task_start as ts_mod
from optivibe_gym.patent_loader import row_to_design
from optivibe_gym.stabilise import (
    STAB_MAX_CYCLES,
    STAB_STALL_ROUNDS,
    _gather_in_order,
    _optimize_to_buildable,
    _pick_buildable,
    _shortfall,
    design_key,
    stabilise_dir,
    stabilise_row,
)
from optivibe_gym.task_start import POLISH_STALL_ROUNDS, TaskStartFailed
from test_loader import DOUBLET
from test_stabilise import TRIPLET
from test_stabilise_optimize import run, singlet
from test_task_start_polish_fixes import (
    World,
    cand,
    good_polish,
    reasons,
    run_polish,
)

BAD_EDGE = -1.0  # a rim far under the 0.5 mm glass minimum
OK_EDGE = 1.0


def spec_of(plan, i):
    """Round ``i`` of a plan (a list of dicts); the last entry repeats."""
    return plan[min(i, len(plan) - 1)]


class Rounds:
    """Scripted rounds: ``plan[i]`` is candidate ``i`` (``wfe``, ``edge``,
    optionally ``centre`` as an offset from ``t_min``).

    Replaces ``scoring.optimize`` (the design moves a little, ``bump`` seconds
    pass on ``self.now`` per call) and ``stabilise._candidate`` (a real
    ``_violation`` / ``failed_limits`` over the scripted numbers).
    """

    def __init__(self, monkeypatch, plan, bump=0.0, sleep=0.0):
        """Install the fakes."""
        self.plan = plan
        self.calls = 0
        self.now = 0.0
        self.bump = bump
        self.sleep = sleep
        self.n_cands = 0
        mp = monkeypatch

        def fake_optimize(design, target, cfg, limits=None, edge_ops=None):
            self.calls += 1
            self.now += self.bump
            if self.sleep:
                time.sleep(self.sleep)
            return replace(
                design,
                surfaces=[
                    replace(s, thickness=s.thickness + 0.001 * self.calls)
                    if k == 0
                    else s
                    for k, s in enumerate(design.surfaces)
                ],
                flags=list(design.flags),
            )

        def fake_candidate(design, target, cfg, t_min, rings, v, tol=None):
            sp = spec_of(self.plan, self.n_cands)
            self.n_cands += 1
            tol = stabilise.EDGE_TOLERANCE_MM if tol is None else tol
            c = {
                "design": design,
                "wfe": sp["wfe"],
                "efl": target,
                "efl_rel": 0.0,
                "edges": {
                    "min_edge_glass": sp["edge"],
                    "min_edge_air": math.nan,
                    "min_center_glass": t_min + sp.get("centre", 2.0),
                    "min_center_air": math.nan,
                },
            }
            mins = (0.5, 0.0, 0.0)
            c["violation"] = stabilise._violation(c, t_min, *mins, tol=tol)
            c["failed"] = stabilise.failed_limits(c, t_min, *mins, tol=tol)
            c["buildable"] = c["violation"] == 0.0
            return c

        @contextlib.contextmanager
        def fake_limit(seconds):
            yield

        mp.setattr(scoring, "optimize", fake_optimize)
        mp.setattr(scoring, "time_limit", fake_limit)
        mp.setattr(scoring, "variable_kinds", lambda *a, **k: [])
        mp.setattr(stabilise, "_candidate", fake_candidate)

    def clock(self):
        """The fake clock the backstop reads."""
        return self.now


def loop(monkeypatch, plan, max_cycles=STAB_MAX_CYCLES, **kw):
    """``_optimize_to_buildable`` on the singlet over scripted rounds."""
    r = Rounds(monkeypatch, plan, bump=kw.pop("bump", 0.0))
    kw.setdefault("clock", r.clock)
    start = row_to_design(singlet()).design
    cands, _, _, info = _optimize_to_buildable(
        start, 40.0, 4, 0.7, max_cycles, False, **kw
    )
    return r, cands, info


FROZEN = [{"wfe": 1.0, "edge": BAD_EDGE}]


# ===== 1. stall ============================================================


def test_constants_are_the_owner_numbers():
    """Stall after 5 rounds, backstop 6 h, task-start stall 5, caps unchanged."""
    assert STAB_STALL_ROUNDS == 5 and POLISH_STALL_ROUNDS == 5
    assert stabilise.STAB_LENS_MAX_S == 6 * 3600
    assert STAB_MAX_CYCLES == 160 and ts_mod.POLISH_MAX_CYCLES == 500


def test_unbuildable_and_frozen_stops_after_exactly_5_rounds(monkeypatch):
    """Nothing improves, nothing is buildable: 5 rounds, ``stalled``."""
    r, cands, info = loop(monkeypatch, FROZEN, max_cycles=500)
    assert r.calls == 5 and len(cands) == 6
    assert info["stop"] == "stalled" and info["stall_rounds"] == 5
    assert info["settled"] is False and info["cycles"] == 50 and info["hang"] is None


def test_progress_every_4th_round_never_stalls_and_runs_to_the_cap(monkeypatch):
    """WFE falls every 4th candidate: at most 3 non-progress rounds in a row."""
    plan = [{"wfe": 0.9 ** (i // 4), "edge": BAD_EDGE} for i in range(40)]
    r, cands, info = loop(monkeypatch, plan)
    assert r.calls == 16 and info["stop"] == "cap" and info["cycles"] == 160


def test_a_progress_round_resets_the_count(monkeypatch):
    """4 frozen rounds, one improving, then 5 frozen: stops at round 5 + 5 = 10."""
    plan = [{"wfe": 1.0, "edge": BAD_EDGE}] * 5 + [{"wfe": 0.5, "edge": BAD_EDGE}]
    r, _, info = loop(monkeypatch, plan, max_cycles=500)
    # cand 5 improves on cand 4 (progress, reset); cands 6..10 are frozen.
    assert r.calls == 10 and info["stop"] == "stalled"


def test_once_buildable_the_stall_rule_never_fires(monkeypatch):
    """Buildable from round 2 with a WFE that gets worse (no progress, and not
    settled): the loop runs to the cap, it does not stall."""
    plan = [{"wfe": 1.0, "edge": BAD_EDGE}] * 2 + [
        {"wfe": 1.0 + 0.1 * i, "edge": OK_EDGE} for i in range(1, 60)
    ]
    r, cands, info = loop(monkeypatch, plan)
    assert info["stop"] == "cap" and r.calls == 16
    assert _pick_buildable(cands) is cands[2]  # the pick: lowest WFE buildable


def test_once_buildable_settle_governs(monkeypatch):
    """Buildable and two equal WFEs: settled (not stalled)."""
    plan = [{"wfe": 1.0, "edge": BAD_EDGE}] * 2 + [{"wfe": 0.5, "edge": OK_EDGE}]
    r, _, info = loop(monkeypatch, plan)
    assert info["stop"] == "settled" and info["settled"] is True and r.calls == 3


def test_a_buildable_round_after_unbuildable_ones_resets_nothing_it_just_ends_stall(
    monkeypatch,
):
    """4 frozen unbuildable rounds, then buildable: not stalled (4 < 5)."""
    plan = (
        FROZEN * 1
        + [{"wfe": 1.0, "edge": BAD_EDGE}] * 3
        + [{"wfe": 1.0, "edge": OK_EDGE}]
    )
    r, _, info = loop(monkeypatch, plan)
    assert info["stop"] == "settled" and r.calls == 4


# ===== 2/3. the progress arms alone ========================================


def test_shortfall_counts_while_the_wfe_is_not_finite(monkeypatch):
    """The US10754169-ex1 shape: no WFE at all, rims moving: progress. The same
    lens with frozen rims stalls at 5."""
    moving = [{"wfe": math.inf, "edge": -1.0 + 0.05 * i} for i in range(40)]
    r, _, info = loop(monkeypatch, moving)
    assert info["stop"] == "cap" and r.calls == 16
    still = [{"wfe": math.inf, "edge": BAD_EDGE}]
    r, _, info = loop(monkeypatch, still, max_cycles=500)
    assert info["stop"] == "stalled" and r.calls == 5


def test_shortfall_unit_ignores_a_non_finite_wfe_but_not_non_finite_edges():
    """``_shortfall`` is ``_violation`` minus the WFE test."""
    e = {
        "min_edge_glass": 0.4,
        "min_edge_air": math.nan,
        "min_center_glass": 3.0,
        "min_center_air": math.nan,
    }
    c = {"wfe": math.inf, "efl_rel": 0.0, "edges": e}
    assert _shortfall(c, 0.3, 0.5, 0.0, 0.0, tol=0.0) == pytest.approx(0.1)
    assert stabilise._violation(c, 0.3, 0.5, 0.0, 0.0, tol=0.0) == math.inf
    assert _shortfall({**c, "efl_rel": math.nan}, 0.3) == math.inf
    bad = {**c, "edges": {**e, "min_edge_glass": math.inf}}
    assert _shortfall(bad, 0.3, 0.5) == math.inf
    # An edge of a kind the lens does not have (no centre) is not read.
    none = {
        **c,
        "edges": {**e, "min_center_glass": math.nan, "min_edge_glass": math.nan},
    }
    assert _shortfall(none, 0.3, 0.5) == 0.0


def test_fewer_failed_limits_counts_as_progress(monkeypatch):
    """Two limits fail; at candidate 3 the thin-rim one is fixed by 5e-5 mm
    (under the shortfall arm's 1e-4) while the WFE is frozen: only the
    failed-limit count moves. Progress at round 3, then 5 frozen rounds: 8."""
    still = {"wfe": 1.0, "edge": 0.49895, "centre": -0.01}
    fewer = {"wfe": 1.0, "edge": 0.4991, "centre": -0.01}
    r, _, info = loop(monkeypatch, [still] * 3 + [fewer], max_cycles=500)
    assert info["stop"] == "stalled" and r.calls == 8


# ===== 4. backstop =========================================================


def test_backstop_stops_after_the_current_round_and_keeps_the_candidates(monkeypatch):
    """100 s a round, backstop 250 s: stops after round 3, ``stop == "time"``;
    the pick is the lowest-WFE buildable candidate of those found."""
    plan = [{"wfe": 1.0, "edge": BAD_EDGE}] + [
        {"wfe": 2.0 - 0.3 * i, "edge": OK_EDGE} for i in range(1, 30)
    ]
    r, cands, info = loop(monkeypatch, plan, bump=100.0, max_s=250.0)
    assert info["stop"] == "time" and r.calls == 3 and len(cands) == 4
    assert info["cycles"] == 30
    assert _pick_buildable(cands) is cands[3]
    # Without the backstop (the default is 6 h) the same lens runs on.
    r, cands, info = loop(monkeypatch, plan, bump=100.0)
    assert info["stop"] != "time" and r.calls > 3


def test_backstop_is_read_between_rounds_and_time_wins_a_tie(monkeypatch):
    """The first round is always run; a backstop of 0 stops after it. At the
    cap the stop is ``time`` when the time is also up (amendment 2, item 3:
    this test used to expect ``cap`` there)."""
    r, cands, info = loop(monkeypatch, FROZEN, max_s=0.0, bump=1.0)
    assert r.calls == 1 and info["stop"] == "time" and len(cands) == 2
    r, cands, info = loop(monkeypatch, FROZEN, max_s=0.0, bump=1.0, max_cycles=10)
    assert r.calls == 1 and info["stop"] == "time"
    # Under the backstop the cap is still ``cap``.
    r, cands, info = loop(monkeypatch, FROZEN, max_s=99.0, bump=1.0, max_cycles=10)
    assert r.calls == 1 and info["stop"] == "cap"


def test_backstop_flags_the_row_and_keeps_it(monkeypatch):
    """Through ``stabilise_row``: a buildable lens stopped by time is kept,
    flagged, and the report says ``time``; no seconds leak into the row."""
    r = Rounds(
        monkeypatch,
        [{"wfe": 1.0, "edge": BAD_EDGE}]
        + [{"wfe": 2.0 - 0.3 * i, "edge": OK_EDGE} for i in range(1, 30)],
        bump=100.0,
    )
    rep = run(
        singlet(), max_rounds=None, max_cycles=160, lens_max_s=250.0, clock=r.clock
    )
    assert rep["kept"], rep
    assert rep["stop"] == "time" and rep["cycles"] == 30
    assert "polish: time backstop reached" in rep["flags"]
    opt = rep["row"]["stabilised"]["optimize"]
    assert not {"stop", "polish_s", "wall_s", "s_per_cycle"} & set(opt)


def test_a_timed_row_with_no_pick_has_the_plain_flag_and_is_dropped(monkeypatch):
    """Amendment 3, item 2: the flag does not claim a pick was kept."""
    r = Rounds(monkeypatch, FROZEN, bump=100.0)
    rep = run(
        singlet(), max_rounds=None, max_cycles=500, lens_max_s=50.0, clock=r.clock
    )
    assert rep["stop"] == "time" and rep["kept"] is False, rep
    assert "polish: time backstop reached" in rep["flags"]
    assert not any("best so far kept" in f for f in rep["flags"])


# ===== 6. timing fields ====================================================


def test_timing_fields_are_present_and_sane(monkeypatch):
    """wall_s >= polish_s, s_per_cycle * cycles == polish_s; also on a drop."""
    Rounds(monkeypatch, [{"wfe": 1.0, "edge": OK_EDGE}] * 1, sleep=0.01)
    rep = run(singlet())
    assert rep["kept"], rep
    assert rep["cycles"] > 0 and rep["stop"] == "settled"
    assert rep["wall_s"] >= rep["polish_s"] > 0.0
    assert rep["s_per_cycle"] * rep["cycles"] == pytest.approx(rep["polish_s"])
    # A stalled drop carries them too.
    Rounds(monkeypatch, FROZEN, sleep=0.01)
    drop = run(singlet(), max_rounds=None, max_cycles=500)
    assert not drop["kept"] and drop["stop"] == "stalled" and drop["cycles"] == 50
    assert drop["wall_s"] >= drop["polish_s"] > 0.0
    assert drop["s_per_cycle"] * drop["cycles"] == pytest.approx(drop["polish_s"])


def test_a_row_that_never_polished_has_zero_cycles_and_no_rate():
    """Non-optimize mode: the fields exist, ``s_per_cycle`` None, ``stop`` None."""
    rep = stabilise_row(TRIPLET, rings=4)
    assert rep["cycles"] == 0 and rep["s_per_cycle"] is None and rep["stop"] is None
    assert rep["polish_s"] == 0.0 and rep["wall_s"] > 0.0


def test_an_error_row_carries_wall_s(monkeypatch, tmp_path):
    """``_work`` on a row that raises still reports its time."""

    def boom(*a, **k):
        raise ValueError("nope")

    monkeypatch.setattr(stabilise, "stabilise_row", boom)
    rep = stabilise._work((TRIPLET, 4, 2.0, [], None, False, None, None, None, 160))
    assert rep["kept"] is False and rep["reason"].startswith("error: ValueError")
    assert rep["wall_s"] >= 0.0


# ===== 5. task start =======================================================


class Plan:
    """Scripts the task-start polish: ``plan[i]`` is candidate ``i``."""

    def __init__(self, monkeypatch, plan):
        """Patch ``optimize`` and ``_candidate`` inside ``task_start``."""
        self.plan = plan
        self.n = 0
        self.budgets = []

        def fake(design, target, cfg, limits=None, edge_ops=None):
            self.budgets.append(cfg.opt_iters)
            return design

        def fake_candidate(d, target, cfg, t_min, rings, v, tol=None):
            sp = spec_of(self.plan, self.n)
            self.n += 1
            tol = stabilise.EDGE_TOLERANCE_MM if tol is None else tol
            c = {
                "design": d,
                "wfe": sp["wfe"],
                "efl_rel": 0.0,
                "edges": {
                    "min_edge_glass": sp["edge"],
                    "min_edge_air": math.nan,
                    "min_center_glass": t_min + sp.get("centre", 2.0),
                    "min_center_air": math.nan,
                },
            }
            mins = (cfg.edge_min_glass, cfg.edge_min_air, cfg.center_min_air)
            c["violation"] = stabilise._violation(c, t_min, *mins, tol=tol)
            c["failed"] = stabilise.failed_limits(c, t_min, *mins, tol=tol)
            c["buildable"] = c["violation"] == 0.0
            return c

        monkeypatch.setattr(ts_mod.scoring, "optimize", fake)
        monkeypatch.setattr(ts_mod, "_candidate", fake_candidate)


def totals_const(n=80, v=0.5):
    """A total that never moves (no progress on the total arm)."""
    return [v] * n


@pytest.fixture(scope="module")
def ref():
    """The test doublet design."""
    return row_to_design(copy.deepcopy(DOUBLET)).design


def test_task_start_stalls_after_5_frozen_unbuildable_rounds(monkeypatch, ref):
    """Same rule on the task-start loop; ``converged`` stays False."""
    p = Plan(monkeypatch, FROZEN)
    out = run_polish(ref, totals_const(), max_cycles=500)
    assert out["stop"] == "stalled" and out["stall_rounds"] == 5
    assert out["converged"] is False and out["cycles"] == 50
    assert p.budgets == [10] * 5


def test_task_start_total_rising_every_4th_round_runs_to_the_cap(monkeypatch, ref):
    """Arm 1 on this loop is the total: it rises every 4th round (the WFE and
    the limits stay frozen), so there are never 5 non-progress rounds in a row."""
    Plan(monkeypatch, FROZEN)
    totals = [0.5 * 1.2 ** (k // 4) for k in range(80)]
    out = run_polish(ref, totals)
    assert out["stop"] == "cap" and out["cycles"] == 500


def test_task_start_a_falling_total_is_not_progress(monkeypatch, ref):
    """The total is better when higher: a lower one does not reset the count."""
    Plan(monkeypatch, FROZEN)
    out = run_polish(ref, [1.0 * 0.8**k for k in range(80)])
    assert out["stop"] == "stalled" and out["cycles"] == 50


def test_total_progress_unit():
    """``None`` totals: a measured total after an unmeasured one is progress."""
    tp = ts_mod._total_progress
    assert tp(None, 0.5, 1e-3) and not tp(0.5, None, 1e-3)
    assert not tp(None, None, 1e-3) and not tp(0.5, math.nan, 1e-3)
    assert tp(0.5, 0.6, 1e-3) and not tp(0.5, 0.5004, 1e-3) and not tp(0.5, 0.4, 1e-3)


def test_task_start_stall_ignored_once_buildable_and_converge_unchanged(
    monkeypatch, ref
):
    """A buildable round: no stall (falling totals, never converges: cap); with
    settled totals it converges as before (``stop == "settled"``)."""
    plan = FROZEN * 1 + [{"wfe": 1.0, "edge": OK_EDGE}] * 90
    Plan(monkeypatch, plan)
    out = run_polish(ref, [1.0 * 0.9**k for k in range(80)])
    assert out["stop"] == "cap" and out["converged"] is False
    Plan(monkeypatch, plan)
    out = run_polish(ref, [0.5, 0.8, 0.9, 0.9004, 0.95])
    assert out["converged"] is True and out["stop"] == "settled"


def test_task_start_shortfall_arm_with_non_finite_wfe(monkeypatch, ref):
    """The shared limits helper: rims moving under an untraceable WFE is
    progress (the total stays flat, so only this arm can fire)."""
    Plan(monkeypatch, [{"wfe": math.inf, "edge": -1.0 + 0.01 * i} for i in range(80)])
    out = run_polish(ref, totals_const())
    assert out["stop"] == "cap"


def test_task_start_fewer_failed_limits_is_progress(monkeypatch, ref):
    """Failed-limit count 2 -> 1 at candidate 3 (shortfall change under 1e-4):
    stalls at 3 + 5 = 8 rounds, not 5."""
    still = {"wfe": 1.0, "edge": 0.49895, "centre": -0.01}
    fewer = {"wfe": 1.0, "edge": 0.4991, "centre": -0.01}
    p = Plan(monkeypatch, [still] * 3 + [fewer])
    out = run_polish(ref, totals_const(), max_cycles=500)
    assert out["stop"] == "stalled" and len(p.budgets) == 8


def test_a_stalled_start_takes_the_cap_path(monkeypatch, ref):
    """A scripted stalled start and a scripted cap-hit start fail the same way
    (same attempts, same redraws, same rejection); only the stop text differs."""

    def bad(stop):
        p = good_polish(ref)
        p["cands"] = [cand(ref)] + [cand(ref, buildable=False)] * 2
        p["totals"] = [0.5, 0.6, 0.7]
        p["converged"] = False
        p["stop"] = stop
        return p

    out = {}
    for stop in ("stalled", "cap"):
        w = World(monkeypatch, ref, [bad(stop)], [])
        with pytest.raises(TaskStartFailed) as err:
            w.build(max_redraws=2)
        out[stop] = (w.perturbs, w.polish_calls, reasons(err), err.value.attempts)
    assert out["stalled"][:2] == out["cap"][:2] == (3, 3)
    assert reasons_text(out["stalled"][2]) == ["(stop: stalled)"] * 3
    assert reasons_text(out["cap"][2]) == ["(stop: cap)"] * 3
    strip = lambda ats: [  # noqa: E731
        {**a, "reason": a["reason"].split(" (stop")[0]} for a in ats
    ]
    assert strip(out["stalled"][3]) == strip(out["cap"][3])
    # And a good redraw after a stalled start recovers like after a cap hit.
    w = World(monkeypatch, ref, [bad("stalled"), good_polish(ref)], [0.6])
    s = w.build()
    assert s.redraws == 1 and w.perturbs == 2


def reasons_text(rs):
    """The ``(stop: ...)`` tail of each reason after ``no buildable round``."""
    out = []
    for r in rs:
        assert r.startswith("no buildable round ")
        out.append(r[len("no buildable round ") :])
    return out


def test_the_stop_text_reaches_the_failure_record(monkeypatch, ref):
    """What ``failures.json`` stores is the attempts list of ``TaskStartFailed``;
    its reason carries the stop value."""
    p = good_polish(ref)
    p["cands"] = [cand(ref), cand(ref, buildable=False)]
    p["totals"] = [0.5, 0.6]
    p["stop"] = "stalled"
    w = World(monkeypatch, ref, [p], [])
    with pytest.raises(TaskStartFailed) as err:
        w.build(max_redraws=0)
    assert err.value.attempts[0]["reason"] == "no buildable round (stop: stalled)"


# ===== 7. progress lines ===================================================


def tiny_rows(n=3):
    """``n`` distinct rows (a radius each) of the test doublet."""
    rows = []
    for k in range(n):
        r = copy.deepcopy(DOUBLET)
        r["id"] = f"US100000{k}-ex1"
        r["surfaces"][1]["radius"] = str(61.47 + k)
        rows.append(r)
    return rows


def write_dir(root, rows, cls="singlet-doublet"):
    """A dataset dir with one class file of ``rows``."""
    d = root / cls
    d.mkdir(parents=True)
    (d / f"{cls}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return root


def fake_work(monkeypatch, record=None, extra=None):
    """Replace ``_work``: keep every row, with a distinct fake wall time."""

    def work(args):
        row = args[0]
        if record is not None:
            record.append(row["id"])
        rep = {
            "id": row["id"],
            "kept": True,
            "reason": "ok",
            "row": {**row, "stabilised": {"x": 1}},
            "wall_s": 1.5,
            "cycles": 20,
            "stop": "settled",
        }
        rep.update((extra or {}).get(row["id"], {}))
        return rep

    monkeypatch.setattr(stabilise, "_work", work)


class FakeCtx:
    """``multiprocessing.get_context`` stand-in: the pool completes in REVERSE."""

    def Pool(self, n):  # noqa: N802
        """A pool whose ``imap_unordered`` yields the results backwards."""

        class P:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def imap_unordered(self, fn, it, chunksize=1):
                return iter([fn(x) for x in reversed(list(it))])

        return P()


TIMING = ("wall_s", "polish_s", "s_per_cycle")


def strip_timing(reports):
    """Reports without the wall-clock fields."""
    return [{k: v for k, v in r.items() if k not in TIMING} for r in reports]


def test_gather_restores_input_order_and_prints_one_line_each():
    """Results arriving in reverse come back in input order; lines are k/N in
    arrival order with id, KEEP|DROP, wall, cycles, stop, reason."""
    reps = [
        {
            "id": "A",
            "kept": True,
            "wall_s": 2.0,
            "cycles": 30,
            "stop": "settled",
            "reason": "ok",
        },
        {
            "id": "B",
            "kept": False,
            "wall_s": 3.25,
            "cycles": 50,
            "stop": "stalled",
            "reason": "not buildable after stabilise",
        },
        {"id": "C", "kept": False, "wall_s": 0.1, "reason": "load: x"},
    ]
    buf = io.StringIO()
    got = _gather_in_order(iter(list(enumerate(reps))[::-1]), 3, out=buf)
    assert [r["id"] for r in got] == ["A", "B", "C"]
    assert buf.getvalue().splitlines() == [
        "[1/3] C DROP 0.1s 0cyc - load: x",
        "[2/3] B DROP 3.2s 50cyc stalled not buildable after stabilise",
        "[3/3] A KEEP 2.0s 30cyc settled ok",
    ]


def test_stabilise_dir_prints_one_line_per_row_and_orders_the_outputs(
    monkeypatch, tmp_path, capsys
):
    """jobs=2 through a pool that completes backwards: outputs, report and
    summary equal the jobs=1 run (timing fields aside)."""
    rows = tiny_rows(3)
    write_dir(tmp_path / "in", rows)
    fake_work(monkeypatch)
    one = stabilise_dir(tmp_path / "in", tmp_path / "o1", jobs=1)
    out1 = capsys.readouterr().out
    monkeypatch.setattr("multiprocessing.get_context", lambda name: FakeCtx())
    two = stabilise_dir(tmp_path / "in", tmp_path / "o2", jobs=2)
    out2 = capsys.readouterr().out
    assert [r["id"] for r in two] == [r["id"] for r in rows]
    assert strip_timing(two) == strip_timing(one)
    f = "singlet-doublet/singlet-doublet.jsonl"
    assert (tmp_path / "o1" / f).read_bytes() == (tmp_path / "o2" / f).read_bytes()
    for name in ("stabilise_report.json", "stabilise_summary.json"):
        assert json.loads((tmp_path / "o1" / name).read_text()) == json.loads(
            (tmp_path / "o2" / name).read_text()
        )
    for out in (out1, out2):
        lines = [x for x in out.splitlines() if x.startswith("[")]
        assert len(lines) == 3 and lines[0].startswith("[1/3] ")
        assert all(" KEEP 1.5s 20cyc settled ok" in x for x in lines)
    # The reversed pool prints the last row first.
    assert out2.splitlines()[1].startswith("[1/3] US1000002-ex1")
    assert out1.splitlines()[1].startswith("[1/3] US1000000-ex1")


def test_real_two_job_pool_matches_one_job(tmp_path):
    """Smoke: a real spawn pool on tiny rows gives the one-job outputs."""
    rows = tiny_rows(2)
    write_dir(tmp_path / "in", rows)
    one = stabilise_dir(tmp_path / "in", tmp_path / "o1", jobs=1, rings=3)
    two = stabilise_dir(tmp_path / "in", tmp_path / "o2", jobs=2, rings=3)
    assert strip_timing(two) == strip_timing(one)
    f = "singlet-doublet/singlet-doublet.jsonl"
    p1, p2 = tmp_path / "o1" / f, tmp_path / "o2" / f
    assert p1.exists() == p2.exists()
    if p1.exists():
        assert p1.read_bytes() == p2.read_bytes()


# ===== 8. dedup / design_key ==================================================


def test_design_key_ignores_id_and_patent_number_and_sees_a_radius():
    """Amendment A1."""
    a = copy.deepcopy(DOUBLET)
    b = copy.deepcopy(DOUBLET)
    b["id"] = "US9999999-ex7"
    b["family_id"] = "other"
    k = design_key(a)
    assert isinstance(k, str) and len(k) == 64
    assert design_key(b) == k
    c = copy.deepcopy(DOUBLET)
    c["surfaces"][1]["radius"] = "61.48"
    assert design_key(c) != k


def test_design_key_none_for_a_row_that_does_not_build():
    """No field and no class default: the row does not load."""
    r = copy.deepcopy(TRIPLET)
    r["spec"]["field"] = None
    assert design_key(r) is None
    assert design_key({"id": "X"}) is None


def test_design_key_none_for_a_row_without_an_id():
    """Amendment 3, item 1: no id, no key (the loader needs one)."""
    r = copy.deepcopy(DOUBLET)
    del r["id"]
    assert design_key(r) is None
    assert design_key(copy.deepcopy(DOUBLET)) is not None


def test_a_row_without_an_id_never_knocks_out_its_valid_twin(monkeypatch, tmp_path):
    """Amendment 3, item 1: both rows reach the workers; the valid one is kept
    and written out."""
    bad = copy.deepcopy(DOUBLET)
    del bad["id"]
    good = copy.deepcopy(DOUBLET)
    seen = []

    def work(args):
        row = args[0]
        seen.append(row.get("id"))
        if "id" not in row:
            return {"id": "?", "kept": False, "reason": "load failed", "wall_s": 0.0}
        return {
            "id": row["id"],
            "kept": True,
            "reason": "ok",
            "row": {**row, "stabilised": {"x": 1}},
            "wall_s": 1.0,
            "cycles": 1,
            "stop": "settled",
        }

    monkeypatch.setattr(stabilise, "_work", work)
    reps = stabilise_dir(dup_dir(tmp_path, [bad, good]), tmp_path / "out")
    assert sorted(seen, key=str) == [None, good["id"]]
    assert not any("duplicate_of" in r for r in reps)
    written = "".join(p.read_text() for p in (tmp_path / "out").rglob("*.jsonl"))
    assert good["id"] in written


def test_the_design_repr_holds_neither_id_nor_patent_but_a_flag_that_does_is_cleared():
    """Brief 5: check first whether the repr holds the id. The loaded design's
    does not; if a flag ever did, the key still ignores it."""
    row = copy.deepcopy(TRIPLET)
    d = row_to_design(row).design
    assert "TEST-triplet" not in repr(d)
    a = copy.deepcopy(DOUBLET)
    a["id"] = "US5-ex1"
    b = copy.deepcopy(a)
    b["id"] = "US6-ex1"
    real = stabilise.row_to_design

    def with_id_flag(r):
        loaded = real(r)
        loaded.design.flags.append(f"note on {r['id']} / {r['id'].split('-ex')[0]}")
        return loaded

    plain = design_key(a)
    stabilise.row_to_design = with_id_flag
    try:
        ka, kb = design_key(a), design_key(b)
    finally:
        stabilise.row_to_design = real
    assert ka == kb and ka != plain


def dup_dir(tmp_path, rows):
    """Write ``rows`` as one class file; return its dataset root."""
    return write_dir(tmp_path / "in", rows)


def test_two_rows_identical_but_for_id_stabilise_once(monkeypatch, tmp_path, capsys):
    """One canonical (smallest id), one ``duplicate of``, not written out."""
    a = copy.deepcopy(DOUBLET)
    a["id"] = "US2-ex1"
    b = copy.deepcopy(DOUBLET)
    b["id"] = "US1-ex1"
    seen = []
    fake_work(monkeypatch, record=seen)
    reps = stabilise_dir(dup_dir(tmp_path, [a, b]), tmp_path / "out")
    assert seen == ["US1-ex1"]
    assert [r["id"] for r in reps] == ["US2-ex1", "US1-ex1"]  # input order
    assert reps[0] == {
        "id": "US2-ex1",
        "kept": False,
        "reason": "duplicate of US1-ex1",
        "duplicate_of": "US1-ex1",
        "wall_s": 0,
        "polish_s": 0.0,
        "cycles": 0,
        "s_per_cycle": None,
        "stop": None,
    }
    assert reps[1]["kept"] is True
    out = capsys.readouterr().out
    assert "dedup: 1 duplicate rows skipped" in out
    # Amendment 2, item 5: the duplicate gets its line too (was 1 line).
    assert [x for x in out.splitlines() if x.startswith("[")] == [
        "[1/2] US2-ex1 DROP 0s 0cyc - duplicate of US1-ex1",
        "[2/2] US1-ex1 KEEP 1.5s 20cyc settled ok",
    ]
    f = tmp_path / "out" / "singlet-doublet" / "singlet-doublet.jsonl"
    assert [json.loads(x)["id"] for x in f.read_text().splitlines()] == ["US1-ex1"]
    assert (
        json.loads((tmp_path / "out" / "stabilise_summary.json").read_text())[
            "duplicates_skipped"
        ]
        == 1
    )


def test_a_row_differing_in_one_radius_is_not_a_duplicate(monkeypatch, tmp_path):
    """Both are stabilised."""
    a = copy.deepcopy(DOUBLET)
    b = copy.deepcopy(DOUBLET)
    b["id"] = "TEST-other"
    b["surfaces"][1]["radius"] = "61.48"
    seen = []
    fake_work(monkeypatch, record=seen)
    reps = stabilise_dir(dup_dir(tmp_path, [a, b]), tmp_path / "out")
    assert sorted(seen) == ["TEST-doublet", "TEST-other"]
    assert not any("duplicate_of" in r for r in reps)


def test_with_aliases_the_granted_id_is_canonical_even_when_it_sorts_later(
    monkeypatch, tmp_path
):
    """Publication US2020-ex1 sorts before the granted US9-ex1: the granted one
    is stabilised. Without the aliases file the smaller id wins."""
    pub = copy.deepcopy(DOUBLET)
    pub["id"] = "US20200001-ex1"
    granted = copy.deepcopy(DOUBLET)
    granted["id"] = "US9000001-ex1"
    root = dup_dir(tmp_path, [pub, granted])
    alias = tmp_path / "patent_aliases.json"
    alias.write_text(json.dumps({"US20200001": "US9000001"}, indent=1) + "\n")
    seen = []
    fake_work(monkeypatch, record=seen)
    reps = stabilise_dir(root, tmp_path / "out", aliases=alias)
    assert seen == ["US9000001-ex1"]
    assert reps[0]["duplicate_of"] == "US9000001-ex1" and reps[1]["kept"]
    seen.clear()
    reps = stabilise_dir(root, tmp_path / "out2")
    assert seen == ["US20200001-ex1"]
    assert reps[1]["duplicate_of"] == "US20200001-ex1"


def test_aliases_file_is_copied_verbatim(monkeypatch, tmp_path):
    """Amendment A4: ``<out>/patent_aliases.json`` is byte-equal to the input."""
    alias = tmp_path / "patent_aliases.json"
    alias.write_bytes(b'{\n "JP1": "US2",\r\n "US3":"US4"\n}')
    fake_work(monkeypatch)
    stabilise_dir(dup_dir(tmp_path, tiny_rows(1)), tmp_path / "out", aliases=alias)
    assert (tmp_path / "out" / "patent_aliases.json").read_bytes() == alias.read_bytes()
    stabilise_dir(dup_dir(tmp_path / "x", tiny_rows(1)), tmp_path / "out2")
    assert not (tmp_path / "out2" / "patent_aliases.json").exists()


def test_a_row_that_does_not_build_is_not_dropped_by_dedup(monkeypatch, tmp_path):
    """Two identical unbuildable rows are both dispatched (and fail as today)."""
    a = copy.deepcopy(TRIPLET)
    a["spec"]["field"] = None
    b = copy.deepcopy(a)
    b["id"] = "TEST-triplet-2"
    seen = []
    fake_work(monkeypatch, record=seen)
    reps = stabilise_dir(dup_dir(tmp_path, [a, b]), tmp_path / "out")
    assert sorted(seen) == ["TEST-triplet", "TEST-triplet-2"]
    assert not any("duplicate_of" in r for r in reps)


def test_dedup_scope_is_one_call(monkeypatch, tmp_path):
    """A duplicate inside one call is caught; the same design in a separate
    call is stabilised again."""
    a = copy.deepcopy(DOUBLET)
    a["id"] = "US1-ex1"
    b = copy.deepcopy(DOUBLET)
    b["id"] = "US2-ex1"
    seen = []
    fake_work(monkeypatch, record=seen)
    stabilise_dir(dup_dir(tmp_path / "one", [a, b]), tmp_path / "o1")
    assert seen == ["US1-ex1"]
    seen.clear()
    stabilise_dir(dup_dir(tmp_path / "two", [b]), tmp_path / "o2")
    assert seen == ["US2-ex1"]


# ===== A3. time-backstop rows ===========================================


def test_time_backstop_rows_are_listed_in_print_and_summary(
    monkeypatch, tmp_path, capsys
):
    """The printed line and ``stabilise_summary.json`` list ``stop == "time"``
    ids; ``stabilise_report.json`` stays a bare list."""
    rows = tiny_rows(3)
    fake_work(
        monkeypatch,
        extra={rows[1]["id"]: {"stop": "time"}, rows[2]["id"]: {"stop": "time"}},
    )
    stabilise_dir(dup_dir(tmp_path, rows), tmp_path / "out")
    out = capsys.readouterr().out
    assert f"time backstop (2): {rows[1]['id']}, {rows[2]['id']}" in out
    rep = json.loads((tmp_path / "out" / "stabilise_report.json").read_text())
    assert isinstance(rep, list) and len(rep) == 3
    summ = json.loads((tmp_path / "out" / "stabilise_summary.json").read_text())
    assert summ["time_backstop_ids"] == [rows[1]["id"], rows[2]["id"]]
    assert summ["rows"] == 3 and summ["kept"] == 3


def test_no_time_rows_prints_no_time_line(monkeypatch, tmp_path, capsys):
    """Nothing hit the backstop: no line, an empty list in the summary."""
    fake_work(monkeypatch)
    stabilise_dir(dup_dir(tmp_path, tiny_rows(1)), tmp_path / "out")
    assert "time backstop" not in capsys.readouterr().out
    summ = json.loads((tmp_path / "out" / "stabilise_summary.json").read_text())
    assert summ["time_backstop_ids"] == []


def test_cli_aliases_option(monkeypatch, tmp_path):
    """``--aliases`` reaches ``stabilise_dir``."""
    seen = {}

    def fake_dir(*a, **k):
        seen.update(k)
        return []

    monkeypatch.setattr(stabilise, "stabilise_dir", fake_dir)
    stabilise.main([str(tmp_path), str(tmp_path / "o"), "--aliases", "A.json"])
    assert seen["aliases"] == "A.json"


# ===== amendment 2 =========================================================

TIMING_KEYS = {"wall_s", "polish_s", "cycles", "s_per_cycle", "stop"}


def real_work(monkeypatch, r, gate, max_s):
    """``_work`` that runs the real ``stabilise_row`` (optimize) on the fake
    rounds and the fake clock, so a real report reaches the directory summary."""

    def work(args):
        return stabilise_row(
            args[0],
            rings=4,
            gate=gate,
            optimize=True,
            max_cycles=160,
            lens_max_s=max_s,
            clock=r.clock,
        )

    monkeypatch.setattr(stabilise, "_work", work)


TIMED_OUT = [{"wfe": 3.0, "edge": BAD_EDGE}] + [
    {"wfe": 3.0 - 0.5 * i, "edge": OK_EDGE} for i in range(1, 30)
]


def assert_time_row(rep, tmp_path, capsys):
    """The report, summary and printed lines of a timed-out, rejected lens."""
    assert rep["kept"] is False
    assert rep["stop"] == "time" and rep["cycles"] == 30
    assert rep["polish_s"] == 300.0 and rep["s_per_cycle"] == 10.0
    summ = json.loads((tmp_path / "out" / "stabilise_summary.json").read_text())
    assert summ["time_backstop_ids"] == [rep["id"]]
    out = capsys.readouterr().out
    assert f"time backstop (1): {rep['id']}" in out
    assert any(
        x.startswith("[1/1] ") and " 30cyc time " in x for x in out.splitlines()
    ), out


def test_a_timed_out_lens_rejected_by_the_wave_gate_keeps_its_timing(
    monkeypatch, tmp_path, capsys
):
    """Item 1: polish hits the backstop, the pick is over the gate."""
    r = Rounds(monkeypatch, TIMED_OUT, bump=100.0)
    real_work(monkeypatch, r, gate=0.5, max_s=250.0)
    (rep,) = stabilise_dir(write_dir(tmp_path / "in", [singlet()]), tmp_path / "out")
    assert rep["reason"].startswith("gate:")
    assert_time_row(rep, tmp_path, capsys)


def test_a_timed_out_lens_rejected_by_the_mtf_gate_keeps_its_timing(
    monkeypatch, tmp_path, capsys
):
    """Item 1: the same through the camera MTF gate."""
    r = Rounds(monkeypatch, TIMED_OUT, bump=100.0)
    monkeypatch.setattr(
        stabilise,
        "camera_mtf",
        lambda *a, **k: {"ok": False, "axis_mtf10": 0.0, "field07_mtf10": 0.0},
    )
    real_work(monkeypatch, r, gate=1e9, max_s=250.0)
    row = singlet(lens_class="camera")
    (rep,) = stabilise_dir(write_dir(tmp_path / "in", [row]), tmp_path / "out")
    assert rep["reason"].startswith("camera MTF gate:")
    assert_time_row(rep, tmp_path, capsys)


def test_settle_needs_a_buildable_polished_round_not_just_the_start(monkeypatch):
    """Item 2, the audit's replay: buildable start at 1 wave, unbuildable round 1
    at 1 wave, buildable round 2 at 0.2. Round 2 runs and is the pick."""
    plan = [
        {"wfe": 1.0, "edge": OK_EDGE},
        {"wfe": 1.0, "edge": BAD_EDGE},
        {"wfe": 0.2, "edge": OK_EDGE},
        {"wfe": 0.2, "edge": OK_EDGE},
    ]
    r, cands, info = loop(monkeypatch, plan)
    assert r.calls == 3 and info["stop"] == "settled" and info["settled"] is True
    assert _pick_buildable(cands) is cands[2]
    # The start stays eligible for the pick when the polish never beats it.
    plan = [{"wfe": 0.1, "edge": OK_EDGE}] + [{"wfe": 1.0, "edge": OK_EDGE}] * 2
    r, cands, info = loop(monkeypatch, plan)
    assert _pick_buildable(cands) is cands[0] and info["stop"] == "settled"


def test_time_stop_at_exactly_the_backstop(monkeypatch):
    """Item 3: 100 s a round, backstop 200 s: elapsed == backstop is ``time``."""
    plan = [{"wfe": 1.0, "edge": BAD_EDGE}] + [
        {"wfe": 2.0 - 0.3 * i, "edge": OK_EDGE} for i in range(1, 30)
    ]
    r, _, info = loop(monkeypatch, plan, bump=100.0, max_s=200.0)
    assert r.calls == 2 and info["stop"] == "time"
    r, _, info = loop(monkeypatch, plan, bump=100.0, max_s=200.5)
    assert r.calls == 3 and info["stop"] == "time"


def test_time_wins_when_it_coincides_with_a_settle(monkeypatch):
    """Item 3: ``stop == "time"``, and ``settled`` is still the settle rule's."""
    plan = [{"wfe": 1.0, "edge": BAD_EDGE}, {"wfe": 1.0, "edge": OK_EDGE}]
    r, cands, info = loop(monkeypatch, plan, bump=1.0, max_s=0.0)
    assert r.calls == 1 and info["stop"] == "time" and info["settled"] is True
    assert _pick_buildable(cands) is cands[1]


def test_time_wins_when_it_coincides_with_a_stall(monkeypatch):
    """Item 3: the 5th frozen round is also past the backstop."""
    r, _, info = loop(monkeypatch, FROZEN, bump=100.0, max_s=500.0, max_cycles=500)
    assert r.calls == 5 and info["stop"] == "time"
    r, _, info = loop(monkeypatch, FROZEN, bump=100.0, max_s=501.0, max_cycles=500)
    assert r.calls == 5 and info["stop"] == "stalled"


def test_time_wins_on_the_final_capped_round(monkeypatch):
    """Item 3: 16 rounds fill the 160-cycle cap; the clock is read on the last."""
    plan = [{"wfe": 0.9 ** (i // 4), "edge": BAD_EDGE} for i in range(40)]
    r, _, info = loop(monkeypatch, plan, bump=10.0, max_s=160.0)
    assert r.calls == 16 and info["stop"] == "time" and info["cycles"] == 160


# ----- 4. one timing schema on every row ------------------------------------


def test_an_error_row_has_the_whole_timing_schema(monkeypatch):
    """Item 4: defaults 0.0, 0, None, None next to the real wall time."""

    def boom(*a, **k):
        raise ValueError("nope")

    monkeypatch.setattr(stabilise, "stabilise_row", boom)
    rep = stabilise._work((TRIPLET, 4, 2.0, [], None, False, None, None, None, 160))
    assert set(rep) >= TIMING_KEYS and rep["wall_s"] >= 0.0
    assert (rep["polish_s"], rep["cycles"]) == (0.0, 0)
    assert rep["s_per_cycle"] is None and rep["stop"] is None


def test_a_stale_record_does_not_leak_into_the_next_error_row(monkeypatch):
    """Item 4: the per-call record is reset by every ``_work`` call."""
    stabilise._CALL.timing = {"polish_s": 9.0, "cycles": 99, "stop": "time"}

    def boom(*a, **k):
        raise ValueError("nope")

    monkeypatch.setattr(stabilise, "stabilise_row", boom)
    rep = stabilise._work((TRIPLET, 4, 2.0, [], None, False, None, None, None, 160))
    assert (rep["polish_s"], rep["cycles"], rep["stop"]) == (0.0, 0, None)


def test_a_raise_after_the_polish_keeps_the_real_timing_and_stop(monkeypatch):
    """Item 4: the write-back raises after a timed polish; the error row still
    has that polish's seconds, cycles and stop."""
    Rounds(monkeypatch, [{"wfe": 1.0, "edge": OK_EDGE}], sleep=0.01)

    def boom(*a, **k):
        raise RuntimeError("write-back")

    monkeypatch.setattr(stabilise, "_write_back", boom)
    rep = stabilise._work((singlet(), 4, 1e9, [], None, True, None, None, None, 160))
    assert rep["kept"] is False and rep["reason"].startswith("error: RuntimeError")
    assert set(rep) >= TIMING_KEYS
    assert rep["stop"] == "settled" and rep["cycles"] == 10
    assert rep["polish_s"] > 0.0
    assert rep["s_per_cycle"] * rep["cycles"] == pytest.approx(rep["polish_s"])
    assert rep["wall_s"] >= rep["polish_s"]


def test_a_duplicate_row_has_the_whole_timing_schema(monkeypatch, tmp_path):
    """Item 4: the duplicate report carries every timing key."""
    a, b = tiny_rows(1)[0], copy.deepcopy(tiny_rows(1)[0])
    b["id"] = "US9-ex1"
    fake_work(monkeypatch)
    reps = stabilise_dir(dup_dir(tmp_path, [a, b]), tmp_path / "out")
    dup = next(r for r in reps if "duplicate_of" in r)
    assert set(dup) >= TIMING_KEYS
    assert (dup["wall_s"], dup["polish_s"], dup["cycles"]) == (0.0, 0.0, 0)
    assert dup["s_per_cycle"] is None and dup["stop"] is None


# ----- 5. progress lines for duplicates -------------------------------------


def test_duplicates_print_a_line_and_completed_rows_keep_their_places(
    monkeypatch, tmp_path, capsys
):
    """Item 5: three rows, the middle one a duplicate, through a pool that
    completes backwards: one worker call per distinct row, three lines [k/3],
    reports in input order."""
    rows = tiny_rows(3)
    rows[1] = {**copy.deepcopy(rows[0]), "id": "US9-ex1"}
    seen = []
    fake_work(monkeypatch, record=seen)
    monkeypatch.setattr("multiprocessing.get_context", lambda name: FakeCtx())
    reps = stabilise_dir(dup_dir(tmp_path, rows), tmp_path / "out", jobs=2)
    assert sorted(seen) == sorted([rows[0]["id"], rows[2]["id"]])
    assert [r["id"] for r in reps] == [r["id"] for r in rows]
    assert reps[1]["duplicate_of"] == rows[0]["id"]
    lines = [x for x in capsys.readouterr().out.splitlines() if x.startswith("[")]
    assert [x[:5] for x in lines] == ["[1/3]", "[2/3]", "[3/3]"]
    assert lines[0] == f"[1/3] US9-ex1 DROP 0s 0cyc - duplicate of {rows[0]['id']}"


def test_two_identical_rows_give_two_lines_and_one_worker_call(
    monkeypatch, tmp_path, capsys
):
    """Item 5, the brief's exact case."""
    a = copy.deepcopy(DOUBLET)
    b = {**copy.deepcopy(DOUBLET), "id": "TEST-doublet-2"}
    seen = []
    fake_work(monkeypatch, record=seen)
    stabilise_dir(dup_dir(tmp_path, [a, b]), tmp_path / "out")
    lines = [x for x in capsys.readouterr().out.splitlines() if x.startswith("[")]
    assert len(lines) == 2 and len(seen) == 1
    assert sum(" DROP 0s 0cyc - duplicate of " in x for x in lines) == 1


# ----- 6. identity-free key ---------------------------------------------------


def test_design_key_leaves_loader_text_alone_when_the_id_is_its_substring():
    """Item 6, the audit's collision: the loader's own flag ``stop: PLACEHOLDER
    at first lens surface`` holds the id ``PLACEHOLDER-ex1``'s text; the key
    must not depend on that."""
    base = copy.deepcopy(DOUBLET)
    for sf in base["surfaces"]:
        sf.pop("is_stop", None)
    base["stop"] = {"stated": False}
    a = {**copy.deepcopy(base), "id": "PLACEHOLDER-ex1"}
    b = {**copy.deepcopy(base), "id": "US123-ex1"}
    flags = row_to_design(b).design.flags
    assert "stop: PLACEHOLDER at first lens surface" in flags
    assert design_key(a) == design_key(b)
    assert design_key(a) == design_key({**base, "id": "US123-ex2"})


# ----- 7. optimizer errors are not cap hits -----------------------------------


def raise_on_call(monkeypatch, n):
    """Make the ``n``-th ``scoring.optimize`` call (the fakes' own) raise."""
    real = scoring.optimize
    calls = {"n": 0}

    def maybe(*a, **k):
        calls["n"] += 1
        if calls["n"] == n:
            raise ValueError("solver blew up")
        return real(*a, **k)

    monkeypatch.setattr(scoring, "optimize", maybe)


def test_a_stabilise_optimizer_error_is_stop_error_with_the_earlier_rounds(
    monkeypatch,
):
    """Item 7: round 2 raises after round 1 was buildable: ``error``, not
    ``cap``; round 1 is kept and picked; the flag names the exception type."""
    plan = [{"wfe": 2.0, "edge": BAD_EDGE}, {"wfe": 1.0, "edge": OK_EDGE}]
    Rounds(monkeypatch, plan)
    raise_on_call(monkeypatch, 2)
    rep = run(singlet(), max_rounds=None, max_cycles=500)
    assert rep["kept"], rep
    assert rep["stop"] == "error" and rep["cycles"] == 10
    assert "polish: optimizer error ValueError" in rep["flags"]
    assert not any("not settled" in f for f in rep["flags"])
    assert rep["row"]["stabilised"]["optimize"]["chosen_round"] == 1


def test_a_stabilise_loop_reports_the_error_in_its_info(monkeypatch):
    """Item 7, at the loop: ``stop == "error"``, the type in ``info["error"]``."""
    r = Rounds(monkeypatch, [{"wfe": 2.0, "edge": BAD_EDGE}] * 3)
    raise_on_call(monkeypatch, 2)
    start = row_to_design(singlet()).design
    cands, _, _, info = _optimize_to_buildable(
        start, 40.0, 4, 0.7, 500, False, clock=r.clock
    )
    assert info["stop"] == "error" and info["error"] == "ValueError"
    assert len(cands) == 2 and info["cycles"] == 10


def test_a_task_start_optimizer_error_is_stop_error(monkeypatch, ref):
    """Item 7: round 2 raises after an unbuildable round 1."""
    Plan(monkeypatch, FROZEN)
    raise_on_call(monkeypatch, 2)
    out = run_polish(ref, totals_const(), max_cycles=500)
    assert out["stop"] == "error" and len(out["cands"]) == 2 and out["cycles"] == 10


def test_task_start_error_reasons(monkeypatch, ref):
    """Item 7: ``no buildable round (stop: error)``; with a buildable round the
    existing not-converged reason gets the same tail."""

    def polish(buildable):
        p = good_polish(ref)
        p["cands"] = [cand(ref), cand(ref, buildable=buildable)]
        p["totals"] = [0.5, 0.6]
        p["converged"] = False
        p["stop"] = "error"
        return p

    for buildable, text in (
        (False, "no buildable round (stop: error)"),
        (True, f"not converged within {ts_mod.POLISH_MAX_CYCLES} cycles (stop: error)"),
    ):
        w = World(monkeypatch, ref, [polish(buildable)], [])
        with pytest.raises(TaskStartFailed) as err:
            w.build(max_redraws=0)
        assert err.value.attempts[0]["reason"] == text


def test_task_start_a_first_call_error_keeps_its_cause(monkeypatch, ref):
    """Amendment 3, item 3: the first optimizer call raises; the attempt's
    reason names the stop, not just a polish that ran no round."""
    Plan(monkeypatch, FROZEN)
    raise_on_call(monkeypatch, 1)
    p = run_polish(ref, totals_const(), max_cycles=500)
    assert p["stop"] == "error" and len(p["cands"]) == 1
    q = dict(p, stop="cap")
    for polish, text in (
        (p, "polish ran no round (stop: error)"),
        (q, "polish ran no round"),
    ):
        w = World(monkeypatch, ref, [polish], [])
        with pytest.raises(TaskStartFailed) as err:
            w.build(max_redraws=0)
        assert err.value.attempts[0]["reason"] == text


# ===== 8. test gaps ============================================================

BACK_TO_BAD = (
    [{"wfe": 2.0, "edge": BAD_EDGE}]
    + [{"wfe": 1.0, "edge": OK_EDGE}]
    + [{"wfe": 1.0 + 0.2 * i, "edge": BAD_EDGE} for i in range(1, 6)]
    + [{"wfe": 0.2, "edge": OK_EDGE}] * 3
)


def test_stabilise_one_good_round_then_five_bad_ones_does_not_stall(monkeypatch):
    """Item 8: back to unbuildable with worsening WFE: no stall; the later
    better round runs and is picked."""
    r, cands, info = loop(monkeypatch, BACK_TO_BAD, max_cycles=500)
    assert info["stop"] == "settled" and r.calls == 8
    assert _pick_buildable(cands) is cands[7]


def test_task_start_one_good_round_then_five_bad_ones_does_not_stall(monkeypatch, ref):
    """Item 8: the same with a falling total."""
    Plan(monkeypatch, BACK_TO_BAD)
    totals = [0.9, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.8, 0.8]
    out = run_polish(ref, totals, max_cycles=500)
    assert out["stop"] == "settled" and out["converged"] is True
    assert len(out["cands"]) == 9 and out["cands"][7]["buildable"]
    # The later round wins (a first-good-round picker returns 1).
    assert ts_mod.pick_polished(out["cands"], out["totals"]) == 7


E0 = 0.4  # a rim 0.099 mm short of the 0.5 mm limit (0.499 with the slack)


def shortfall_pair():
    """Two candidates one limit apart; the ``(above, below)`` improvements."""
    out = []
    for gain in (1.5e-4, 0.5e-4):
        edges = {
            "min_edge_glass": E0 + gain,
            "min_edge_air": math.nan,
            "min_center_glass": 5.0,
            "min_center_air": math.nan,
        }
        c0 = {"wfe": 1.0, "efl_rel": 0.0, "edges": {**edges, "min_edge_glass": E0}}
        c1 = {"wfe": 1.0, "efl_rel": 0.0, "edges": edges}
        d = _shortfall(c0, 0.3, 0.5) - _shortfall(c1, 0.3, 0.5)
        n0 = len(stabilise.failed_limits(c0, 0.3, 0.5))
        n1 = len(stabilise.failed_limits(c1, 0.3, 0.5))
        out.append((d, n0, n1))
    return out


def test_the_shortfall_arm_alone_has_a_strict_threshold_in_stabilise(monkeypatch):
    """Item 8: same failed count, WFE frozen; 1.5e-4 of rim gain is progress
    (stalls at round 3 + 5 = 8), 0.5e-4 is not (stalls at 5)."""
    (d_hi, a0, a1), (d_lo, b0, b1) = shortfall_pair()
    assert d_hi > stabilise.STALL_SHORTFALL_MM > d_lo and a0 == a1 == b0 == b1 == 1
    still = {"wfe": 1.0, "edge": E0}
    r, _, info = loop(
        monkeypatch, [still] * 3 + [{**still, "edge": E0 + 1.5e-4}], max_cycles=500
    )
    assert info["stop"] == "stalled" and r.calls == 8
    r, _, info = loop(
        monkeypatch, [still] * 3 + [{**still, "edge": E0 + 0.5e-4}], max_cycles=500
    )
    assert info["stop"] == "stalled" and r.calls == 5


def test_the_shortfall_arm_alone_has_a_strict_threshold_in_task_start(monkeypatch, ref):
    """Item 8: the same pair on the task-start loop (flat totals)."""
    still = {"wfe": 1.0, "edge": E0}
    p = Plan(monkeypatch, [still] * 3 + [{**still, "edge": E0 + 1.5e-4}])
    out = run_polish(ref, totals_const(), max_cycles=500)
    assert out["stop"] == "stalled" and len(p.budgets) == 8
    p = Plan(monkeypatch, [still] * 3 + [{**still, "edge": E0 + 0.5e-4}])
    out = run_polish(ref, totals_const(), max_cycles=500)
    assert out["stop"] == "stalled" and len(p.budgets) == 5
