"""AOI-load and tolerance-sensitivity terms: scoring, wiring and cost."""

from __future__ import annotations

import copy
import dataclasses as dc

import optivibe_gym.env as env_module
import optivibe_gym.raydata as raydata
import pytest
from optivibe_gym import scoring as sc
from optivibe_gym.env import Env
from optivibe_gym.patent_loader import row_to_design
from optivibe_gym.scoring import ScoreConfig, measure, measure_key, score
from optivibe_gym.stabilise import refocus, stabilise_row
from optivibe_gym.to_optiland import objective_efl, to_optic
from test_buildability import air_spaced
from test_env import SCFG, make_env
from test_loader import DOUBLET
from test_stabilise import TRIPLET

CFG = ScoreConfig(opt_iters=4, rings=4, opt_rings=4)


@pytest.fixture(scope="module")
def doublet():
    """The test doublet design."""
    return row_to_design(copy.deepcopy(DOUBLET)).design


@pytest.fixture(scope="module")
def triplet():
    """The TRIPLET fixture with its stop found and its focus set."""
    return row_to_design(stabilise_row(TRIPLET, rings=4)["row"]).design


def _sag(c, y):
    """Sphere sag at height y for curvature c."""
    return c * y * y / (1 + (1 - (c * y) ** 2) ** 0.5)


def steepened(design, j, factor):
    """The design with surface ``j``'s radius multiplied by ``factor``."""
    surfaces = list(design.surfaces)
    surfaces[j] = dc.replace(surfaces[j], radius=surfaces[j].radius * factor)
    return dc.replace(design, surfaces=surfaces)


# ----- AOI load -----


def test_aoi_term_of_the_patent_itself_is_one(doublet):
    """Equal RMS rim angle is 1 by definition, and the raw load is real."""
    assert sc.aoi_score(doublet, doublet) == pytest.approx(1.0)
    load = sc.aoi_metrics(doublet)
    assert 0 < load["aoi_rms_deg"] <= load["aoi_max_deg"]


def test_doubling_a_curvature_raises_the_aoi_load_and_lowers_the_term(doublet):
    """A surface twice as curved bends the rim rays harder."""
    steep = steepened(doublet, 0, 0.5)
    assert sc.aoi_metrics(steep)["aoi_rms_deg"] > sc.aoi_metrics(doublet)["aoi_rms_deg"]
    assert sc.aoi_score(steep, doublet) < 1.0


def test_a_flat_air_plane_carries_no_aoi_load(doublet):
    """A surface with the same medium on both sides does not refract, so
    inserting one in an air gap leaves the RMS rim angle unchanged."""
    gapped = air_spaced(doublet, 4.0, -44.64)
    crown, rear, front, last = gapped.surfaces
    plane = dc.replace(rear, radius=float("inf"), thickness=2.0)
    split = dc.replace(
        gapped, surfaces=[crown, dc.replace(rear, thickness=2.0), plane, front, last]
    )
    assert raydata._refracting(split) == [True, True, False, True, True]
    assert sc.aoi_metrics(split)["aoi_rms_deg"] == pytest.approx(
        sc.aoi_metrics(gapped)["aoi_rms_deg"], rel=1e-6
    )


def test_aoi_term_is_zero_at_twice_the_patent_load_and_capped_at_1_2():
    """The mapping: 1 equal, 0 at the span, capped above 1."""
    assert sc._log_span_score(10.0, 10.0, 2.0) == pytest.approx(1.0)
    assert sc._log_span_score(20.0, 10.0, 2.0) == pytest.approx(0.0)
    assert sc._log_span_score(14.142135623730951, 10.0, 2.0) == pytest.approx(0.5)
    assert sc._log_span_score(1.0, 10.0, 2.0) == pytest.approx(1.2)
    assert sc._log_span_score(40.0, 10.0, 4.0) == pytest.approx(0.0)
    assert sc._log_span_score(20.0, 10.0, 4.0) == pytest.approx(0.5)
    assert sc._log_span_score(float("nan"), 10.0, 2.0) == 0.0


def test_a_ray_failure_scores_zero_without_raising(doublet, monkeypatch):
    """A rim-angle trace that fails gives a 0 term, not a crashed episode."""
    efl = objective_efl(doublet)
    ref = measure(doublet, efl, CFG)
    broken = dc.replace(ref, design=steepened(doublet, 0, 0.51))

    def boom(design):
        raise RuntimeError("trace failed")

    monkeypatch.setattr(raydata, "surface_rows", boom)
    cfg = dc.replace(CFG, w_aoi=0.1)
    terms = score(broken, ref, efl, cfg)
    assert terms["aoi"] == 0.0
    assert terms["total"] > -1.0


def test_aoi_load_returns_nan_instead_of_raising(doublet, monkeypatch):
    """The rim-angle trace itself never raises: a failure is nan."""

    def boom(design):
        raise RuntimeError("trace failed")

    monkeypatch.setattr(raydata, "surface_rows", boom)
    load = raydata.aoi_load(doublet)
    assert load["aoi_rms_deg"] != load["aoi_rms_deg"]  # nan
    assert sc._log_span_score(load["aoi_rms_deg"], 10.0, 2.0) == 0.0


def test_a_failing_term_computation_scores_zero_in_score(doublet, monkeypatch):
    """Even if the metric function itself raises, score() gives 0, not a crash."""
    efl = objective_efl(doublet)
    ref = measure(doublet, efl, CFG)

    def boom(*args, **kwargs):
        raise RuntimeError("metric failed")

    monkeypatch.setattr(sc, "aoi_metrics", boom)
    monkeypatch.setattr(sc, "sensitivity_metrics", boom)
    cfg = dc.replace(CFG, w_aoi=0.1, w_sensitivity=0.1)
    terms = score(ref, ref, efl, cfg)
    assert terms["aoi"] == 0.0 and terms["sensitivity"] == 0.0


# ----- sensitivity -----


def test_sensitivity_term_of_the_patent_itself_is_one(triplet):
    """Same lens, same tolerance set: equal RSS, term 1."""
    assert sc.sensitivity_score(triplet, triplet) == pytest.approx(1.0)
    assert (
        sc.sensitivity_metrics(triplet, sc._track(triplet) / 100, 4)["sens_rss_waves"]
        > 0
    )


def test_correction_moved_onto_a_steep_surface_is_more_sensitive(triplet):
    """A much steeper first surface shows larger wavefront changes for the
    same tolerances, so it scores below the original."""
    steep = steepened(triplet, 0, 0.5)
    scale = sc._track(triplet) / 100
    assert (
        sc.sensitivity_metrics(steep, scale, 4)["sens_rss_waves"]
        > sc.sensitivity_metrics(triplet, scale, 4)["sens_rss_waves"]
    )
    assert sc.sensitivity_score(steep, triplet) < 1.0


def test_fast_refocus_matches_the_least_squares_refocus(triplet):
    """The one-dimensional parabola solve reaches the same best-focus wavefront."""
    fast = sc._refocused_wfe(triplet, 6)
    slow = sc._rms(sc._wfe(to_optic(refocus(triplet, rings=6)), 6))
    assert fast == pytest.approx(slow, rel=1e-3)


def test_tolerance_set_covers_radius_thickness_and_index(triplet):
    """Every surface a radius step, every surface but the last a thickness
    step, every glass an index step; the radius step moves the rim sag by
    1 um x scale."""
    items = sc._tolerance_set(triplet, 1.0, [10.0] * 20)
    kinds = [k for k, _, _ in items]
    assert kinds.count("curvature") == len(triplet.surfaces)
    assert kinds.count("thickness") == len(triplet.surfaces) - 1
    assert kinds.count("index") == sum(s.glass is not None for s in triplet.surfaces)
    assert (("thickness", len(triplet.surfaces) - 1)) not in [
        (k, j) for k, j, _ in items
    ]
    step = {(k, j): v for k, j, v in items}
    for j, s in enumerate(triplet.surfaces):
        c = 1.0 / s.radius
        change = abs(_sag(c + step[("curvature", j)], 10.0) - _sag(c, 10.0))
        assert change == pytest.approx(1e-3, rel=1e-2)


# ----- wiring -----


def test_weights_default_to_zero_and_terms_are_absent():
    """Off by default: no terms, same total as before."""
    cfg = ScoreConfig()
    assert cfg.w_aoi == 0.0 and cfg.w_sensitivity == 0.0


def test_weight_zero_runs_neither_computation(doublet, monkeypatch):
    """With both weights 0 the metric functions are never called."""
    efl = objective_efl(doublet)

    def boom(*args, **kwargs):
        raise AssertionError("computed with weight 0")

    monkeypatch.setattr(sc, "aoi_metrics", boom)
    monkeypatch.setattr(sc, "sensitivity_metrics", boom)
    monkeypatch.setattr(raydata, "aoi_load", boom)
    monkeypatch.setattr(sc, "_refocused_wfe", boom)
    monkeypatch.setattr(sc, "_tolerance_set", boom)
    ref = measure(doublet, efl, CFG)
    terms = score(ref, ref, efl, CFG)
    assert "aoi" not in terms and "sensitivity" not in terms
    assert terms["total"] == pytest.approx(
        CFG.w_agreement + CFG.w_principles + CFG.w_performance
    )


def test_weights_add_the_terms_and_raw_values(triplet):
    """On: terms, raw values and the weighted total are in the detail."""
    cfg = dc.replace(CFG, w_aoi=0.1, w_sensitivity=0.2)
    efl = objective_efl(triplet)
    ref = measure(triplet, efl, cfg)
    off = score(ref, ref, efl, CFG)["total"]
    terms = score(ref, ref, efl, cfg)
    assert terms["aoi"] == pytest.approx(1.0)
    assert terms["sensitivity"] == pytest.approx(1.0)
    for key in ("aoi_rms_deg", "aoi_max_deg", "sens_rss_waves"):
        assert terms[key] > 0
    assert terms["total"] == pytest.approx(off + 0.1 + 0.2)


def test_changing_the_new_weights_does_not_repolish(tmp_path, monkeypatch):
    """w_aoi, w_sensitivity and the spans are score-only: the cache key and
    the polished lenses are unchanged."""
    changed = dc.replace(
        SCFG, w_aoi=0.2, w_sensitivity=0.1, aoi_span=3.0, sens_span=5.0
    )
    assert measure_key(changed) == measure_key(SCFG)
    first = make_env(tmp_path)
    first.reset("TEST-doublet", mode="fix", seed=0)
    first.step("DONE")

    def no_polish(*args, **kwargs):
        raise AssertionError("polished again")

    monkeypatch.setattr(env_module, "measure", no_polish)
    other = Env(
        tasks=[row_to_design(copy.deepcopy(DOUBLET))],
        score_config=changed,
        cache_dir=tmp_path / "cache",
    )
    other.reset("TEST-doublet", mode="fix", seed=0)
