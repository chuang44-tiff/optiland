"""Tests for the edge thickness with each face at its own rim."""

from __future__ import annotations

import dataclasses as dc
import math

import pytest
from optivibe_gym import scoring, stabilise
from optivibe_gym.patent_loader import row_to_design
from optivibe_gym.scoring import ScoreConfig, edge_thicknesses, measure_key
from test_stabilise_optimize import singlet

R1, H1 = 8.228, 4.983  # the probe: front face and its clear rim
R2, H2 = 3.435, 3.237  # back face and its clear rim
T = 2.0


def sphere_sag(r: float, h: float) -> float:
    """Sag of a sphere of radius r at height h (the oracle, not optiland's)."""
    return r - math.copysign(math.sqrt(r * r - h * h), r)


def meniscus(r1: float = R1, r2: float = R2, t: float = T):
    """A one-glass design whose faces have the given radii."""
    row = singlet()
    row["surfaces"][1]["radius"] = str(r1)
    row["surfaces"][1]["thickness"] = str(t)
    row["surfaces"][2]["radius"] = str(r2)
    return row_to_design(row).design


@pytest.fixture
def rims(monkeypatch):
    """Set the two faces' semi-apertures by hand (the real rim trace is stubbed)."""
    state = {"h": (H1, H2)}

    def fake(optic, design, cfg=None):
        first, _ = scoring._lens_range(design)
        for k, h in zip((first, first + 1), state["h"], strict=True):
            optic.surfaces[k].set_semi_aperture(r_max=h)
        return True

    monkeypatch.setattr(scoring, "_rim_apertures", fake)
    return state


def test_own_rim_edge_is_finite_and_matches_the_sphere_formula(rims):
    """Each face at its own rim: t - sag1(h1) + sag2(h2), by the sphere formula."""
    want = T - sphere_sag(R1, H1) + sphere_sag(R2, H2)
    got = edge_thicknesses(meniscus(), ScoreConfig(edge_own_rim=True))
    assert math.isfinite(got["min_edge_glass"])
    assert got["min_edge_glass"] == pytest.approx(want, abs=1e-9)


def test_the_front_face_is_at_its_own_rim_when_it_is_the_smaller(rims):
    """Rims the other way round (front smaller): the front face is not pushed out."""
    rims["h"] = (3.0, 3.2)
    want = T - sphere_sag(R1, 3.0) + sphere_sag(R2, 3.2)
    got = edge_thicknesses(meniscus(), ScoreConfig(edge_own_rim=True))
    assert got["min_edge_glass"] == pytest.approx(want, abs=1e-9)


def test_default_is_still_nan_for_the_same_lens(rims):
    """Flag off keeps optiland's value: the back face is evaluated off its sphere."""
    got = edge_thicknesses(meniscus(), ScoreConfig())
    assert math.isnan(got["min_edge_glass"])


def test_equal_rims_equal_optilands_edge(rims):
    """With one rim on both faces the two rules agree."""
    rims["h"] = (3.0, 3.0)
    d = meniscus()
    on = edge_thicknesses(d, ScoreConfig(edge_own_rim=True))["min_edge_glass"]
    off = edge_thicknesses(d, ScoreConfig())["min_edge_glass"]
    assert math.isfinite(on)
    assert abs(on - off) < 1e-12


def test_a_face_nan_at_its_own_rim_stays_nan(rims):
    """A back radius smaller than its own rim is a genuine failure."""
    got = edge_thicknesses(meniscus(r2=3.0), ScoreConfig(edge_own_rim=True))
    assert math.isnan(got["min_edge_glass"])


def test_build_problem_installs_the_matching_operand(monkeypatch):
    """Flag on: the gym operand, not edge_thickness; flag off: the reverse."""
    from optiland.optimization import OptimizationProblem

    names: list[str] = []
    orig = OptimizationProblem.add_operand

    def spy(self, name, *a, **kw):
        names.append(name)
        return orig(self, name, *a, **kw)

    monkeypatch.setattr(OptimizationProblem, "add_operand", spy)
    d = row_to_design(singlet()).design
    limits = scoring.limits_from(d, ScoreConfig())
    for flag in (True, False):
        names.clear()
        cfg = ScoreConfig(edge_limits=True, edge_own_rim=flag)
        scoring._build_problem(d, 10.0, cfg, limits)
        assert ("optivibe_edge_own_rim" in names) is flag
        assert ("edge_thickness" in names) is (not flag)


def test_measure_key_is_unchanged_at_default():
    """The flag is out of the key when off, in it when on."""
    base = ScoreConfig()
    assert "edge_own_rim" not in measure_key(base)
    assert measure_key(base) != measure_key(dc.replace(base, edge_own_rim=True))
    assert "edge_own_rim" in measure_key(dc.replace(base, edge_own_rim=True))


def test_edge_own_rim_is_the_last_field_and_defaults_off():
    """edge_own_rim precedes the three edge-minimum fields and is off by default."""
    names = [f.name for f in dc.fields(ScoreConfig)]
    assert names[-5:] == [
        "vary_asphere",
        "edge_own_rim",
        "edge_min_glass",
        "edge_min_air",
        "center_min_air",
    ]
    assert ScoreConfig().edge_own_rim is False


def test_stabilise_optimize_passes_the_flag_to_polish_and_check(monkeypatch):
    """Polish config and the buildable-check measurement both carry the flag."""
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
    assert polish and all(c.edge_own_rim for c in polish)
    assert check and all(c is not None and c.edge_own_rim for c in check)


def test_default_stabilise_does_not_use_the_flag(monkeypatch):
    """Non-optimize stabilise never asks for own-rim edges."""
    seen = []
    real = scoring.edge_thicknesses

    def spy(design, cfg=None):
        seen.append(cfg)
        return real(design, cfg)

    monkeypatch.setattr(scoring, "edge_thicknesses", spy)
    stabilise.stabilise_row(singlet(), rings=4, gate=1e9)
    assert all(c is None or not c.edge_own_rim for c in seen)
