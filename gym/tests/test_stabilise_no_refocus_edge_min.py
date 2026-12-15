"""Tests: optimize-mode stabilise writes no MTF refocus and holds edge minimums.

Owner 2026-12-14: "yeah MTF refocusing is not really need."; edge minimums
(glass 0.5 / air 0.1 / centre air 0.1 mm): "2: yes we can do that this is a good
choice".
"""

from __future__ import annotations

import dataclasses as dc
import math

import pytest
from optivibe_gym import scoring, stabilise
from optivibe_gym.patent_loader import row_to_design
from optivibe_gym.scoring import PolishConfig, ScoreConfig, measure_key
from optivibe_gym.stabilise import _violation, failed_limits
from test_stabilise import AIR
from test_stabilise_optimize import BK7, run, singlet


def doublet_row() -> dict:
    """Two air-spaced glass elements: one internal air gap (2.0 mm)."""
    row = singlet()
    row["surfaces"][2]["thickness"] = "2.0"
    row["surfaces"][2]["radius"] = "-200.0"
    row["surfaces"] += [
        {"label_in_patent": "3", "radius": "60.0", "thickness": "2.5", "material": BK7},
        {
            "label_in_patent": "4",
            "radius": "-60.0",
            "thickness": "7.0",
            "material": AIR,
        },
    ]
    return row


def cand(eg: float = 1.0, ea: float = 1.0, cg: float = 3.0, ca: float = 1.0) -> dict:
    """A candidate with finite WFE/EFL and the given edge numbers."""
    return {
        "wfe": 1.0,
        "efl_rel": 0.0,
        "edges": {
            "min_edge_glass": eg,
            "min_edge_air": ea,
            "min_center_glass": cg,
            "min_center_air": ca,
        },
    }


MINS = (0.5, 0.1, 0.1)


# --- 1. no MTF refocus ------------------------------------------------------------


def stub_mtf(monkeypatch, shift: float):
    """Replace the MTF gate with one that returns ``shift`` and logs its calls."""
    calls: list[dict] = []

    def fake(design, lens_class=None, vignetting=None, **kw):
        calls.append(kw)
        return {"ok": True, "focus_shift": shift}

    monkeypatch.setattr(stabilise, "camera_mtf", fake)
    return calls


def test_optimize_mode_writes_no_focus_shift_and_wfe_after_is_chosen(monkeypatch):
    """A nonzero stub shift leaves the last thickness alone; wfe_after = wfe_chosen."""
    last, opts = {}, {}
    for shift in (0.0, 0.2):
        stub_mtf(monkeypatch, shift)
        rep = run(singlet(lens_class="phone"), max_rounds=1)
        assert rep["kept"], rep
        last[shift] = row_to_design(rep["row"]).design.surfaces[-1].thickness
        opts[shift] = rep["optimize"]
        assert rep["last_thickness_after"] == pytest.approx(last[shift], abs=1e-6)
    assert last[0.2] == last[0.0]
    for opt in opts.values():
        assert opt["wfe_after"] == pytest.approx(opt["wfe_chosen"], rel=1e-4)


def test_optimize_gate_is_called_with_no_refocus(monkeypatch):
    """The optimize-mode MTF gate runs with refocus=False."""
    calls = stub_mtf(monkeypatch, 0.0)
    assert run(singlet(lens_class="phone"), max_rounds=1)["kept"]
    assert calls == [{"refocus": False}]


def test_default_mode_still_refocuses_and_writes_the_shift(monkeypatch):
    """Default stabilise: refocus asked (default True) and the shift is written."""
    last = {}
    for shift in (0.0, 0.05):
        calls = stub_mtf(monkeypatch, shift)
        rep = stabilise.stabilise_row(
            singlet(lens_class="phone"), rings=4, gate=1e9, vignetting=None
        )
        assert rep["kept"], rep
        assert calls == [{"refocus": True}]
        last[shift] = rep["row"]["surfaces"][-1]["thickness"]
    assert last[0.05] - last[0.0] == pytest.approx(0.05, abs=1e-6)


def test_camera_mtf_without_refocus_measures_at_zero_shift():
    """camera_mtf(refocus=False) reports shift 0.0 and runs no search."""
    d = row_to_design(singlet(lens_class="phone")).design
    on = stabilise.camera_mtf(d, "phone")
    off = stabilise.camera_mtf(d, "phone", refocus=False)
    assert off["focus_shift"] == 0.0
    assert on["focus_shift"] != 0.0  # the search moves a f/1.5 singlet's focus


# --- 2. buildable minimums ----------------------------------------------------------


@pytest.mark.parametrize(
    ("kw", "bad", "good"),
    [
        ("eg", 0.3, 0.6),
        ("ea", 0.05, 0.15),
        ("ca", 0.05, 0.15),
    ],
)
def test_minimums_decide_buildable(kw, bad, good):
    """Glass edge 0.3 / air edge 0.05 / centre air 0.05 fail; 0.6 / 0.15 pass."""
    assert _violation(cand(**{kw: good}), 0.3, *MINS) == 0.0
    assert _violation(cand(**{kw: bad}), 0.3, *MINS) > 0.0
    # With no minimums (the defaults) the thin value is buildable.
    assert _violation(cand(**{kw: bad}), 0.3) == 0.0


def test_the_tolerance_still_applies_to_each_minimum():
    """A value within EDGE_TOLERANCE_MM of its minimum is buildable."""
    tol = stabilise.EDGE_TOLERANCE_MM
    assert _violation(cand(eg=0.5 - 0.5 * tol), 0.3, *MINS) == 0.0
    assert _violation(cand(ea=0.1 - 0.5 * tol), 0.3, *MINS) == 0.0
    assert _violation(cand(ca=0.1 - 0.5 * tol), 0.3, *MINS) == 0.0
    assert _violation(cand(eg=0.5 - 2 * tol), 0.3, *MINS) > 0.0


def test_no_air_gap_means_no_air_limit():
    """A lens without an internal air gap (nan) is not held to the air minimums."""
    c = cand(ea=math.nan, ca=math.nan)
    assert _violation(c, 0.3, *MINS) == 0.0


def test_failed_limits_names_each_limit_that_failed():
    """``closest`` can say which limit failed."""
    assert failed_limits(cand(), 0.3, *MINS) == []
    assert failed_limits(cand(eg=0.3), 0.3, *MINS) == ["edge_glass"]
    assert failed_limits(cand(ea=0.05), 0.3, *MINS) == ["edge_air"]
    assert failed_limits(cand(ca=0.05), 0.3, *MINS) == ["center_air"]
    assert failed_limits(cand(cg=0.1), 0.3, *MINS) == ["center_glass"]


def test_failed_limits_names_efl_and_unknown():
    """An EFL off target, or a non-finite WFE / EFL / edge, is named too."""
    off = cand()
    off["efl_rel"] = -0.00255
    assert failed_limits(off, 0.3, *MINS) == ["efl"]
    within = cand()
    within["efl_rel"] = 0.5 * stabilise.EFL_TOLERANCE
    assert failed_limits(within, 0.3, *MINS) == []
    for key, value in (("wfe", math.inf), ("efl_rel", math.nan)):
        bad = cand()
        bad[key] = value
        assert failed_limits(bad, 0.3, *MINS) == ["unknown"]
    assert failed_limits(cand(eg=math.nan), 0.3, *MINS) == ["unknown"]
    # A lens with no glass gap (centre nan) has no glass edge to be unknown.
    c = cand(eg=math.nan)
    c["edges"]["min_center_glass"] = math.nan
    assert failed_limits(c, 0.3, *MINS) == []


def test_stabilise_constants_and_polish_config(monkeypatch):
    """The constants are 0.5 / 0.1 / 0.1 and the polish and check both get them."""
    assert (
        stabilise.EDGE_MIN_GLASS_MM,
        stabilise.EDGE_MIN_AIR_MM,
        stabilise.CENTER_MIN_AIR_MM,
    ) == (0.5, 0.1, 0.1)
    polish, check = [], []
    real = scoring.edge_thicknesses

    def stub(design, target, cfg, limits=None, edge_ops=None):
        polish.append(cfg)
        return design

    def spy(design, cfg=None):
        check.append(cfg)
        return real(design, cfg)

    monkeypatch.setattr(scoring, "optimize", stub)
    monkeypatch.setattr(scoring, "edge_thicknesses", spy)
    stabilise.stabilise_row(singlet(), optimize=True, rings=4, gate=1e9, max_rounds=1)
    for cfgs in (polish, check):
        assert cfgs
        for c in cfgs:
            assert (c.edge_min_glass, c.edge_min_air, c.center_min_air) == MINS


def test_a_thin_candidate_is_dropped_with_the_failed_limit(monkeypatch):
    """Not buildable after stabilise: ``closest`` names the failed limit and limits."""
    monkeypatch.setattr(scoring, "optimize", lambda design, *a, **k: design)

    def thin(design, cfg=None):
        return cand(eg=0.3)["edges"]

    monkeypatch.setattr(scoring, "edge_thicknesses", thin)
    rep = run(singlet(), max_rounds=1)
    assert not rep["kept"] and rep["reason"] == "not buildable after stabilise"
    assert rep["closest"]["failed_limits"] == ["edge_glass"]
    assert rep["closest"]["limits"] == {
        "edge_min_glass": 0.5,
        "edge_min_air": 0.1,
        "center_min_air": 0.1,
    }


# --- 2. polish operands and variables -----------------------------------------------


class Spy:
    """Records the operands and variables a polish problem is built with."""

    def __init__(self, monkeypatch):
        """Patch ``OptimizationProblem`` to record what it is given."""
        from optiland.optimization import OptimizationProblem

        self.operands: list[tuple[str, dict]] = []
        self.variables: list[tuple[str, dict]] = []
        add_op, add_var = (
            OptimizationProblem.add_operand,
            OptimizationProblem.add_variable,
        )

        def op(me, name, *a, **kw):
            self.operands.append((name, kw))
            return add_op(me, name, *a, **kw)

        def var(me, optic, kind, *a, **kw):
            self.variables.append((kind, kw))
            return add_var(me, optic, kind, *a, **kw)

        monkeypatch.setattr(OptimizationProblem, "add_operand", op)
        monkeypatch.setattr(OptimizationProblem, "add_variable", var)

    def edge_mins(self) -> list[float]:
        """The ``min_val`` of every edge operand, in order."""
        return [
            kw["min_val"]
            for n, kw in self.operands
            if n in ("edge_thickness", "optivibe_edge_own_rim")
        ]

    def thickness_floors(self) -> list[float]:
        """The ``min_val`` of every thickness variable, in order."""
        return [kw["min_val"] for n, kw in self.variables if n == "thickness"]


def build(cfg: ScoreConfig):
    """Build the doublet's polish problem (the spy records it)."""
    d = row_to_design(doublet_row()).design
    limits = scoring.limits_from(d, cfg)
    scoring._build_problem(d, 10.0, cfg, limits)
    return d


def test_polish_installs_the_minimums_in_optimize_mode(monkeypatch):
    """Glass edge 0.5, air edge 0.1, air thickness floor 0.1; last stays 0.0."""
    spy = Spy(monkeypatch)
    cfg = ScoreConfig(
        edge_limits=True,
        edge_own_rim=True,
        edge_min_glass=0.5,
        edge_min_air=0.1,
        center_min_air=0.1,
    )
    d = build(cfg)
    kinds = [("glass" if s.glass is not None else "air") for s in d.surfaces]
    assert kinds == ["glass", "air", "glass", "air"]
    # Edge operands: surfaces 0..2 (the last gap is the image distance).
    assert spy.edge_mins() == [0.5, 0.1, 0.5]
    floors = spy.thickness_floors()
    assert floors[1] == 0.1  # the internal air gap
    assert floors[3] == 0.0  # the image distance (7.0 mm) is not limited
    assert floors[0] <= 0.5 and floors[2] <= 0.5  # glass keeps its own floor


def test_polish_floors_are_zero_at_the_defaults(monkeypatch):
    """Default config: edge min_val 0.0 and every air thickness floor 0.0."""
    spy = Spy(monkeypatch)
    build(ScoreConfig(edge_limits=True))
    assert spy.edge_mins() == [0.0, 0.0, 0.0]
    floors = spy.thickness_floors()
    assert floors[1] == 0.0 and floors[3] == 0.0


def test_an_air_gap_below_the_minimum_may_stay_but_not_shrink(monkeypatch):
    """Floor = min(center_min_air, start): a 0.05 gap has floor 0.05, not 0.1."""
    spy = Spy(monkeypatch)
    row = doublet_row()
    row["surfaces"][2]["thickness"] = "0.05"
    d = row_to_design(row).design
    cfg = ScoreConfig(edge_limits=True, center_min_air=0.1)
    scoring._build_problem(d, 10.0, cfg, scoring.limits_from(d, cfg))
    assert spy.thickness_floors()[1] == pytest.approx(0.05)


def test_negative_air_gap_keeps_the_old_floor_at_the_defaults(monkeypatch):
    """At the default, a negative printed gap keeps floor 0.0 (not loosened)."""
    spy = Spy(monkeypatch)
    row = doublet_row()
    row["surfaces"][2]["thickness"] = "-1.0"
    d = row_to_design(row).design
    cfg = ScoreConfig(edge_limits=True)
    scoring._build_problem(d, 10.0, cfg, scoring.limits_from(d, cfg))
    assert spy.thickness_floors()[1] == 0.0


# --- cache key -----------------------------------------------------------------------


def test_measure_key_is_unchanged_at_the_defaults():
    """The three fields are out of the key at 0.0 and in it when set."""
    base = ScoreConfig()
    for name in ("edge_min_glass", "edge_min_air", "center_min_air"):
        assert name not in measure_key(base)
        on = dc.replace(base, **{name: 0.1})
        assert name in measure_key(on)
        assert measure_key(on) != measure_key(base)
    assert measure_key(PolishConfig()) == measure_key(base)
