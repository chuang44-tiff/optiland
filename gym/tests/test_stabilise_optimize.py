"""Tests for stabilise's optimize mode (make the patent lens buildable)."""

from __future__ import annotations

import copy
import math
from dataclasses import replace

import pytest
from optivibe_gym import scoring, stabilise
from optivibe_gym.patent_loader import row_to_design
from optivibe_gym.scoring import ScoreConfig, edge_thicknesses, measure_key
from optivibe_gym.stabilise import stabilise_dir, stabilise_row
from test_stabilise import AIR, TRIPLET

BK7 = {"name": None, "nd": "1.5168", "vd": "64.2"}

# Captured from the code before vary_asphere existed: the measurement cache and
# runs 4/5 depend on these exact keys.
KEY_DEFAULT = (
    "(('opt_iters', 20), ('opt_evals', None), ('opt_timeout_s', 120.0), "
    "('rings', 6), ('opt_rings', 6), ('efl_weight', 10.0), ('bfd_frac', 0.95), "
    "('track_frac', 1.1), ('glass_t_floor', 0.3), ('vary_glass_thickness', True), "
    "('edge_limits', False), ('clear_apertures', False), ('vignetting', 1.0))"
)
KEY_SMOKE = (
    "(('opt_iters', 20), ('opt_evals', None), ('opt_timeout_s', 120.0), "
    "('rings', 6), ('opt_rings', 4), ('efl_weight', 10.0), ('bfd_frac', 0.95), "
    "('track_frac', 1.1), ('glass_t_floor', 0.3), ('vary_glass_thickness', False), "
    "('edge_limits', False), ('clear_apertures', False), ('vignetting', 1.0))"
)


def singlet(
    aspheric: bool = False, lens_class: str = "eyepiece", k: str = "-0.5"
) -> dict:
    """A biconvex singlet at f/1.5: its rim is thinner than zero as printed.

    The eyepiece class keeps the wave gate (the camera MTF gate would judge a
    f/1.5 singlet); tests pass a huge ``gate`` so only buildability decides.
    """
    s1 = {"label_in_patent": "1", "radius": "40.0", "thickness": "3.0", "material": BK7}
    if aspheric:
        s1["asphere"] = {
            "type": "even",
            "k": k,
            "coeffs": {"A4": "1e-5", "A6": "-2e-8"},
        }
    return {
        "id": "TEST-singlet",
        "lens_class": lens_class,
        "index_line": "d",
        "spec": {
            "aperture": {"type": "image_FNO", "value": 1.5},
            "field": {"type": "half_angle_deg", "max": 3.0},
            "last_thickness_is": "unknown",
        },
        "printed": {"efl": "40.0"},
        "surfaces": [
            {"radius": "inf", "thickness": "inf", "material": AIR, "role": "object"},
            s1,
            {
                "label_in_patent": "2",
                "radius": "-40.0",
                "thickness": None,
                "material": AIR,
            },
        ],
    }


def run(row, **kw):
    """Optimize-mode stabilise with a fast, gate-free setup."""
    kw.setdefault("rings", 4)
    kw.setdefault("gate", 1e9)
    kw.setdefault("max_rounds", 3)
    return stabilise_row(row, optimize=True, **kw)


@pytest.fixture(scope="module")
def real_singlet():
    """One real optimize run of the singlet, shared by the tests that read it."""
    return run(singlet())


@pytest.fixture
def spy_variables(monkeypatch):
    """Record the type of every optimization variable the polish adds."""
    from optiland.optimization import OptimizationProblem

    seen: list[str] = []
    orig = OptimizationProblem.add_variable

    def spy(self, optic, variable_type, *a, **kw):
        seen.append(variable_type)
        return orig(self, optic, variable_type, *a, **kw)

    monkeypatch.setattr(OptimizationProblem, "add_variable", spy)
    return seen


# --- the real lens -----------------------------------------------------------


def test_negative_edge_lens_becomes_buildable(real_singlet):
    """A rim below zero as printed is fixed, the EFL held, as_printed kept."""
    rep = real_singlet
    assert rep["kept"], rep
    opt = rep["optimize"]
    assert opt["vignetting"] == 0.7
    assert opt["edges_before"]["min_edge_glass"] < -0.5
    assert opt["edges_after"]["min_edge_glass"] >= -1e-3
    assert abs(opt["efl_after"] / opt["efl_before"] - 1.0) <= 1e-3
    assert opt["varied"] == ["radius", "thickness"]
    out = rep["row"]
    assert out["stabilised"]["optimize"] == opt
    printed = out["as_printed"]
    assert printed == singlet()["surfaces"]  # every input surface, verbatim
    # The written row, re-measured, is as buildable as the record says.
    cfg = ScoreConfig(clear_apertures=True, vignetting=0.7)
    again = edge_thicknesses(row_to_design(out).design, cfg)
    assert again["min_edge_glass"] >= -1e-3


def test_polish_config_is_the_stated_one(monkeypatch):
    """Rounds use edge limits at the vignetted clear apertures, all thicknesses."""
    cfgs = []

    def stub(design, target, cfg, limits=None, edge_ops=None):
        cfgs.append(cfg)
        return design

    monkeypatch.setattr(scoring, "optimize", stub)
    run(singlet(), max_rounds=1)
    cfg = cfgs[0]
    assert (cfg.edge_limits, cfg.clear_apertures, cfg.vignetting) == (True, True, 0.7)
    assert cfg.vary_glass_thickness and not cfg.vary_asphere
    cfgs.clear()
    run(singlet(), vignetting=0.5, max_rounds=1)
    assert cfgs[0].vignetting == 0.5
    cfgs.clear()
    run(singlet(aspheric=True), max_rounds=1)
    assert cfgs[0].vary_asphere


# --- the stop ----------------------------------------------------------------


def floating_stop_row() -> dict:
    """The triplet with a plane air surface (label 3) in the gap after lens 2."""
    row = copy.deepcopy(TRIPLET)
    surfaces = row["surfaces"]
    surfaces[2]["thickness"] = "3.0"
    surfaces.insert(
        3,
        {
            "label_in_patent": "3",
            "radius": "inf",
            "thickness": "3.00755",
            "material": AIR,
        },
    )
    for i, s in enumerate(surfaces[4:], 4):
        s["label_in_patent"] = str(i)
    row["stop_as_printed"] = "3"
    return row


def test_stated_floating_stop_stays_on_the_plane_surface():
    """Both modes keep the stated plane stop (the old default scan moved it)."""
    row = floating_stop_row()
    default = stabilise_row(row, rings=4)
    assert default["stop_label"] == "3"  # was "4": the default scan is retired
    assert "optimize" not in default and "as_printed" not in default["row"]
    rep = run(row, max_rounds=1)
    assert rep["stop_label"] == "3"
    # A bare number on a flat air-air row is the table's own plane (floating stop).
    assert rep["stop_source"] == "table plane"
    plane = row_to_design(rep["row"]).design.surfaces[2]
    assert math.isinf(plane.radius) and plane.is_stop


# Measured 168s (full run, 6 workers); limit about 3x. Method: see conftest.py.
@pytest.mark.timeout(500, method="thread")
def test_stop_marked_by_an_earlier_stabilise_run_is_not_the_patents():
    """A stale scan-chosen is_stop in the row does not beat the printed text."""
    row = floating_stop_row()
    row["surfaces"][4]["is_stop"] = True  # label 4, the old scan's choice
    row["stabilised"] = {"stop_label": "4", "stop_source": "scan"}
    assert run(row, max_rounds=1)["stop_label"] == "3"
    row["stabilised"]["stop_source"] = "patent table"
    # A table stop on a lens surface is not a plane stop: the stop is never a lens
    # surface in optimize mode, so the printed text (the flat row 3) still wins.
    assert run(row, max_rounds=1)["stop_label"] == "3"


# --- the variables -----------------------------------------------------------


def test_printed_conic_is_varied_with_a4_held_and_no_new_order(spy_variables):
    """k != 0: k and A6 move, A4 (also r^4) is held, no order is added."""
    row = singlet(aspheric=True, k="-0.5")
    rep = run(row)
    assert rep["kept"], rep
    opt = rep["optimize"]
    assert "asphere" in opt["varied"] and "conic" in opt["varied"]
    assert opt["max_rel_asph_change"] > 0 and opt["max_rel_conic_change"] > 0
    # One conic and one aspheric variable (A6): A4 is held, A8 is not an order here.
    problems = spy_variables.count("radius") // 2  # two radii per polish round
    assert spy_variables.count("conic") == problems
    assert spy_variables.count("asphere_coeff") == problems
    asph = rep["row"]["surfaces"][1]["asphere"]
    assert float(asph["k"]) != -0.5
    assert set(asph["coeffs"]) == {"A4", "A6"}
    assert float(asph["coeffs"]["A4"]) == 1e-5
    assert float(asph["coeffs"]["A6"]) != -2e-8
    printed = rep["row"]["as_printed"][1]["asphere"]  # [0] is the object row
    assert printed["coeffs"] == {"A4": "1e-5", "A6": "-2e-8"}
    assert printed["k"] == "-0.5"
    design = row_to_design(rep["row"]).design
    assert set(design.surfaces[0].asph) == {4, 6}
    assert design.surfaces[0].conic != -0.5


# Measured 145s (second full run, 6 workers); limit about 3x. Method: see conftest.py.
@pytest.mark.timeout(450, method="thread")
def test_zero_printed_conic_is_never_varied(spy_variables):
    """k == 0: the conic stays 0 and A4 is free."""
    # 5 rounds: with the 0.5 mm glass-edge minimum the EFL needs more than 3.
    rep = run(singlet(aspheric=True, k="0"), max_rounds=5)
    assert rep["kept"], rep
    opt = rep["optimize"]
    assert "asphere" in opt["varied"] and "conic" not in opt["varied"]
    assert "max_rel_conic_change" not in opt
    assert "conic" not in spy_variables
    problems = spy_variables.count("radius") // 2
    assert spy_variables.count("asphere_coeff") == 2 * problems  # A4 and A6 only
    asph = rep["row"]["surfaces"][1]["asphere"]
    assert float(asph["k"]) == 0.0
    assert set(asph["coeffs"]) == {"A4", "A6"}
    assert float(asph["coeffs"]["A4"]) != 1e-5
    assert row_to_design(rep["row"]).design.surfaces[0].conic == 0.0


def test_row_without_aspheres_gets_no_asphere_variables(spy_variables):
    """No asph terms: no asphere variables and no asph in the record."""
    rep = run(singlet(), max_rounds=1)
    assert rep["kept"], rep
    assert "asphere_coeff" not in spy_variables and "conic" not in spy_variables
    assert rep["optimize"]["varied"] == ["radius", "thickness"]
    assert "max_rel_asph_change" not in rep["optimize"]
    assert (
        "asphere" not in rep["row"]["surfaces"][1]
        or not rep["row"]["surfaces"][1]["asphere"]
    )


def test_phone_class_is_not_special(spy_variables):
    """The decision keys on the design having asph terms, not on the class."""
    # The f/1.5 singlet fails the camera MTF gate of the phone class; only the
    # variables the polish added matter here.
    run(singlet(aspheric=True, lens_class="phone"), max_rounds=1)
    assert "asphere_coeff" in spy_variables


# --- keep-best, nothing buildable, round trip ---------------------------------


def stubbed(monkeypatch, plan):
    """Replace the polish and its measurements with ``plan``.

    ``plan`` is a list of ``(wfe, min_edge_glass)``, one per candidate: the
    start first, then one per round. The designs carry the round number in the
    first thickness and scaled aspheric terms so the write-back is visible.
    """
    calls = {"round": 0, "cand": 0}

    def fake_optimize(design, target, cfg, limits=None, edge_ops=None):
        calls["round"] += 1
        n = calls["round"]
        surfaces = [
            replace(
                s,
                thickness=10.0 + n if k == 0 else s.thickness,
                radius=s.radius * (1.0 + 0.01 * n),
                asph={p: v * (1.0 + 0.1 * n) for p, v in s.asph.items()},
            )
            for k, s in enumerate(design.surfaces)
        ]
        return replace(design, surfaces=surfaces, flags=list(design.flags))

    def fake_candidate(design, target, cfg, t_min, rings, v, tol=0.001):
        # The settle rule (brief 2026-12-16) no longer stops at a worse round,
        # so a loop runs past a short plan: the last entry repeats, which
        # settles it (and stays unbuildable when it is).
        wfe, edge = plan[min(calls["cand"], len(plan) - 1)]
        calls["cand"] += 1
        cand = {
            "design": design,
            "wfe": wfe,
            "efl": target,
            "efl_rel": 0.0,
            "edges": {
                "min_edge_glass": edge,
                "min_edge_air": math.nan,
                "min_center_glass": 3.0,
                "min_center_air": math.nan,
            },
        }
        cand["violation"] = stabilise._violation(cand, t_min)
        cand["buildable"] = cand["violation"] == 0.0
        return cand

    monkeypatch.setattr(scoring, "optimize", fake_optimize)
    monkeypatch.setattr(stabilise, "_candidate", fake_candidate)


def test_a_later_worse_round_does_not_replace_the_best(monkeypatch):
    """Keep-best: round 2 is worse, so round 1 is written, not the last round."""
    stubbed(monkeypatch, [(9.0, -1.0), (2.0, 0.5), (3.0, 0.5)])
    rep = run(singlet(aspheric=True))
    assert rep["kept"], rep
    opt = rep["optimize"]
    assert opt["chosen_round"] == 1 and opt["wfe_chosen"] == 2.0
    chosen = row_to_design(rep["row"]).design
    assert chosen.surfaces[0].thickness == pytest.approx(11.0)


def test_a_better_round_that_is_not_buildable_is_skipped(monkeypatch):
    """A lower WFE with a negative rim loses to the buildable candidate."""
    stubbed(monkeypatch, [(9.0, -1.0), (4.0, 0.5), (1.0, -0.5), (1.0, -0.5)])
    rep = run(singlet(aspheric=True))
    assert rep["optimize"]["chosen_round"] == 1
    assert rep["optimize"]["wfe_chosen"] == 4.0


def test_rounds_continue_while_nothing_is_buildable(monkeypatch):
    """A round worse than an unbuildable start is not convergence."""
    stubbed(monkeypatch, [(1.0, -1.0), (3.0, -0.5), (2.0, 0.5), (2.0, 0.5)])
    rep = run(singlet())
    assert rep["kept"], rep
    assert rep["optimize"]["chosen_round"] == 2


def test_the_start_is_a_candidate(monkeypatch):
    """When every round is worse than a buildable start, the start is kept."""
    stubbed(monkeypatch, [(2.0, 0.5), (5.0, 0.5)])
    rep = run(singlet())
    assert rep["optimize"]["chosen_round"] == 0


def test_no_buildable_candidate_drops_the_row(monkeypatch):
    """Nothing buildable: dropped with the stated reason, closest recorded."""
    stubbed(monkeypatch, [(9.0, -2.0), (5.0, -0.7), (4.0, -0.9), (4.0, -0.9)])
    rep = run(singlet())
    assert not rep["kept"]
    assert rep["reason"] == "not buildable after stabilise"
    assert rep["closest"]["edges"]["min_edge_glass"] == pytest.approx(-0.7)
    assert "row" not in rep


def test_written_row_reproduces_the_chosen_design(monkeypatch):
    """Radii, thicknesses and aspheric terms round-trip through the row."""
    stubbed(monkeypatch, [(9.0, -1.0), (2.0, 0.5), (3.0, 0.5)])
    base = row_to_design(singlet(aspheric=True)).design
    rep = run(singlet(aspheric=True))
    out = row_to_design(rep["row"]).design
    k = 1.0 + 0.1
    assert out.surfaces[0].radius == pytest.approx(base.surfaces[0].radius * 1.01)
    assert out.surfaces[1].radius == pytest.approx(base.surfaces[1].radius * 1.01)
    assert out.surfaces[0].thickness == pytest.approx(11.0)
    for p, v in base.surfaces[0].asph.items():
        assert out.surfaces[0].asph[p] == pytest.approx(v * k)
    assert out.surfaces[0].conic == base.surfaces[0].conic  # stub leaves k alone


# --- measure_key and the directory entry --------------------------------------


def test_default_measure_keys_are_unchanged():
    """vary_asphere off leaves the cache keys byte-identical to before."""
    assert measure_key(ScoreConfig()) == KEY_DEFAULT
    assert measure_key(ScoreConfig.smoke()) == KEY_SMOKE
    assert measure_key(ScoreConfig(vary_asphere=True)) != KEY_DEFAULT


def test_optimize_mode_writes_only_to_a_new_directory(tmp_path):
    """An output directory that already holds files is refused."""
    src = tmp_path / "in" / "x"
    src.mkdir(parents=True)
    (src / "x.jsonl").write_text("")
    out = tmp_path / "out"
    out.mkdir()
    (out / "old.txt").write_text("keep")
    with pytest.raises(FileExistsError):
        stabilise_dir(tmp_path / "in", out, optimize=True)
    assert (out / "old.txt").read_text() == "keep"


def test_cli_optimize_flags_reach_stabilise_dir(tmp_path, monkeypatch):
    """--optimize and --max-rounds arrive; without --optimize nothing extra does."""
    seen = {}

    def fake(data, out, jobs, gate, rings, vignetting, **kw):
        seen.update(kw, vignetting=vignetting)
        return []

    monkeypatch.setattr(stabilise, "stabilise_dir", fake)
    stabilise.main(
        [str(tmp_path), str(tmp_path / "o"), "--optimize", "--max-rounds", "3"]
    )
    assert seen == {
        "optimize": True,
        "max_cycles": 160,
        "max_rounds": 3,
        "vignetting": None,
    }
    seen.clear()
    stabilise.main([str(tmp_path), str(tmp_path / "o")])
    assert seen == {"vignetting": None}
