"""Tests for the Codex-audit fixes to stabilise's optimize mode (2026-12-14)."""

from __future__ import annotations

import copy
import math
from dataclasses import replace

import pytest
from optivibe_gym import scoring, stabilise
from optivibe_gym.patent_loader import row_to_design
from optivibe_gym.scoring import PolishConfig, ScoreConfig, measure_key
from optivibe_gym.stabilise import _violation
from test_stabilise import AIR
from test_stabilise_optimize import run, singlet, spy_variables, stubbed  # noqa: F401


def microscope_singlet() -> dict:
    """A microscope-dry row whose last thickness is null (to the tube lens)."""
    row = singlet()
    row["lens_class"] = "microscope-dry"
    row["surfaces"][0:1] = [
        {
            "label_in_patent": "1",
            "radius": "inf",
            "thickness": 0.17,
            "material": {"name": None, "nd": 1.52216, "vd": 58.8},
            "role": "object",
        },
        {
            "label_in_patent": "2",
            "radius": "inf",
            "thickness": 20.0,
            "material": AIR,
            "role": "object_space",
        },
    ]
    row["spec"] = {
        "aperture": {"type": "object_NA", "value": 0.02},
        "field": None,
        "tube_lens_efl": 200.0,
        "last_thickness_is": "unknown",
    }
    return row


# --- HIGH 1: infinity output ----------------------------------------------------


def test_infinity_output_keeps_its_null_last_thickness(monkeypatch):
    """The loader's substituted 10.0 is never written over the null."""
    stubbed(monkeypatch, [(9.0, -1.0), (2.0, 0.5), (3.0, 0.5)])
    row = microscope_singlet()
    assert row_to_design(row).design.spec.image_at_infinity
    rep = run(row)
    assert rep["kept"], rep
    out = rep["row"]
    assert out["surfaces"][-1]["thickness"] is None
    assert out["surfaces"][2]["thickness"] == pytest.approx(11.0)  # others written
    again = row_to_design(out).design
    assert again.spec.image_at_infinity
    assert again.surfaces[-1].thickness == 10.0


# --- HIGH 2: focus shift after keep-best ----------------------------------------


def test_camera_write_back_reports_the_written_lens(monkeypatch):
    """Last thickness = chosen + focus shift; wfe_after is the written lens's."""
    shift = 0.04
    last, wfe_after = {}, {}
    for s in (0.0, shift):
        stubbed(monkeypatch, [(9.0, -1.0), (2.0, 0.5), (3.0, 0.5)])
        monkeypatch.setattr(
            stabilise,
            "camera_mtf",
            lambda *a, s=s, **k: {"ok": True, "focus_shift": s},
        )
        rep = run(singlet(lens_class="phone"))
        assert rep["kept"], rep
        opt = rep["optimize"]
        assert opt["chosen_round"] == 1 and opt["wfe_chosen"] == 2.0
        written = row_to_design(rep["row"]).design
        last[s] = written.surfaces[-1].thickness
        wfe_after[s] = opt["wfe_after"]
        assert opt["wfe_after"] == pytest.approx(stabilise._wfe_total(written, 4, 0.7))
        assert rep["row"]["stabilised"]["optimize"] == opt
    assert last[shift] - last[0.0] == pytest.approx(shift, abs=1e-6)
    assert wfe_after[0.0] != 2.0  # always the written lens's own error
    assert wfe_after[shift] != wfe_after[0.0]  # and it moves with the focus


def test_polish_failure_before_any_round_keeps_the_start(monkeypatch):
    """No round ran: the buildable start is kept and nothing is reported varied."""
    stubbed(monkeypatch, [(2.0, 0.5)])

    def boom(*a, **k):
        raise RuntimeError("no problem")

    monkeypatch.setattr(scoring, "optimize", boom)
    monkeypatch.setattr(scoring, "_build_problem", boom)
    rep = stabilise.stabilise_row(
        singlet(aspheric=True), rings=4, gate=1e9, optimize=True, max_rounds=3
    )
    assert rep["kept"], rep
    assert rep["optimize"]["chosen_round"] == 0
    assert rep["optimize"]["varied"] == []


# --- HIGH 3: non-finite edge ----------------------------------------------------


@pytest.mark.parametrize("edge", [math.inf, -math.inf, math.nan])
def test_non_finite_edge_is_not_buildable(edge):
    """A NaN or infinite rim edge is unknown, never buildable."""
    cand = {
        "wfe": 1.0,
        "efl_rel": 0.0,
        "edges": {
            "min_edge_glass": edge,
            "min_edge_air": math.nan,
            "min_center_glass": 3.0,
            "min_center_air": math.nan,
        },
    }
    assert _violation(cand, 0.3) == math.inf
    cand["edges"]["min_edge_glass"] = 0.5
    assert _violation(cand, 0.3) == 0.0


# --- MED 4: as_printed ----------------------------------------------------------


def test_as_printed_is_the_input_surfaces_before_headline_scaling(monkeypatch):
    """A row that is scaled to its headline EFL keeps its printed strings."""
    from optivibe_gym.to_optiland import objective_efl

    row = singlet()
    efl = abs(objective_efl(row_to_design(row).design))
    row["spec"]["headline_efl"] = 2.0 * efl
    original = copy.deepcopy(row["surfaces"])
    stubbed(monkeypatch, [(9.0, -1.0), (2.0, 0.5), (3.0, 0.5)])
    rep = run(row, max_rounds=1)
    assert rep["kept"], rep
    assert any("scaled" in f for f in rep["flags"]), rep["flags"]
    assert rep["row"]["as_printed"] == original
    assert rep["row"]["as_printed"][1]["radius"] == "40.0"
    assert row["surfaces"] == original  # the input row is not modified


# --- MED 5, 6, LOW 8: conic rules and varied ------------------------------------


def odd_row(k: str) -> dict:
    """The singlet with an odd asphere (A3 to A6) and printed conic ``k``."""
    row = singlet()
    row["surfaces"][1]["asphere"] = {
        "type": "odd",
        "k": k,
        "coeffs": {"A3": "1e-4", "A4": "1e-5", "A5": "-1e-6", "A6": "-2e-8"},
    }
    return row


def installed(spy, row, cfg=None):
    """Variable kinds a polish problem installs for ``row``."""
    design = row_to_design(row).design
    cfg = cfg or ScoreConfig(
        edge_limits=True, vary_asphere=True, vary_glass_thickness=True, opt_rings=4
    )
    limits = scoring.limits_from(design, cfg)
    spy.clear()
    scoring._build_problem(design, 40.0, cfg, limits, True)
    return list(spy)


def test_odd_asphere_with_a_conic_varies_k_and_a6_only(spy_variables):  # noqa: F811
    """Printed k != 0: k and A6 only; A3, A4, A5 are held."""
    kinds = installed(spy_variables, odd_row("-0.5"))
    assert kinds.count("conic") == 1
    assert kinds.count("asphere_coeff") == 1  # A6; A3, A4, A5 held


def test_odd_asphere_without_a_conic_varies_every_term(spy_variables):  # noqa: F811
    """Printed k = 0: no conic variable and every term is free."""
    kinds = installed(spy_variables, odd_row("0"))
    assert kinds.count("conic") == 0
    assert kinds.count("asphere_coeff") == 4


def test_printed_conic_decides_every_round(monkeypatch, spy_variables):  # noqa: F811
    """A round returning k = 0.0 is still written, and still varies k next round."""
    stubbed(monkeypatch, [(9.0, -1.0), (2.0, 0.5), (3.0, 0.5)])
    rounds: list[dict] = []

    def fake_optimize(design, target, cfg, limits=None, edge_ops=None):
        before = list(spy_variables)
        problem_kinds = scoring.variable_kinds(design, target, cfg, limits)
        added = spy_variables[len(before) :]
        rounds.append(
            {
                "conic_in": design.surfaces[0].conic,
                "kinds": problem_kinds,
                "n_asph": added.count("asphere_coeff"),
            }
        )
        surfaces = [replace(design.surfaces[0], conic=0.0), *design.surfaces[1:]]
        return replace(design, surfaces=surfaces, flags=list(design.flags))

    monkeypatch.setattr(scoring, "optimize", fake_optimize)
    rep = run(singlet(aspheric=True, k="-0.5"), max_rounds=2)
    assert rep["kept"], rep
    assert rep["optimize"]["chosen_round"] == 1
    assert [r["conic_in"] for r in rounds] == [-0.5, 0.0]
    for r in rounds:  # round 2 sees k == 0.0 but the printed k decides
        assert "conic" in r["kinds"] and r["n_asph"] == 1  # k and A6, A4 held
    assert float(rep["row"]["surfaces"][1]["asphere"]["k"]) == 0.0


def test_varied_lists_only_installed_kinds(monkeypatch):
    """k != 0 with A4 only: A4 is held, so no asphere variable and no asph change."""
    stubbed(monkeypatch, [(9.0, -1.0), (2.0, 0.5), (3.0, 0.5)])
    row = singlet(aspheric=True, k="-0.5")
    row["surfaces"][1]["asphere"]["coeffs"] = {"A4": "1e-5"}
    opt = run(row, max_rounds=1)["optimize"]
    assert opt["varied"] == ["radius", "thickness", "conic"]
    assert "max_rel_asph_change" not in opt


def test_no_rounds_means_nothing_varied(monkeypatch):
    """No polish round runs: no variable kinds are reported."""
    stubbed(monkeypatch, [(2.0, 0.5)])
    opt = run(singlet(aspheric=True), max_rounds=0)["optimize"]
    assert opt["varied"] == []
    assert "max_rel_asph_change" not in opt


def test_conic_surfaces_stays_out_of_the_default_key():
    """The new field stays out of the default measure key."""
    assert "conic_surfaces" not in measure_key(PolishConfig())
    assert "conic_surfaces" in measure_key(PolishConfig(conic_surfaces=(0,)))
    assert measure_key(PolishConfig()) == measure_key(ScoreConfig())
