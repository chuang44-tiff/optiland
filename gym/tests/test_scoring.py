"""Tests for the scorer, on the small test doublet."""

from __future__ import annotations

import copy

import pytest
from test_loader import DOUBLET

from optivibe_gym.patent_loader import row_to_design
from optivibe_gym.scoring import (
    Limits,
    ScoreConfig,
    limits_from,
    measure,
    optimize,
    score,
    structure_score,
    structure_signature,
)
from optivibe_gym.to_optiland import objective_efl

CFG = ScoreConfig(opt_iters=4, rings=4, opt_rings=4)


@pytest.fixture(scope="module")
def doublet():
    """The test doublet and its measurement."""
    design = row_to_design(copy.deepcopy(DOUBLET)).design
    efl = objective_efl(design)
    return design, efl, measure(design, efl, CFG)


def test_signature_of_an_achromat(doublet):
    """A cemented crown-flint pair reads as + -, C F, one cemented interface."""
    sig = structure_signature(doublet[0])
    assert sig["signs"] == "+-"
    assert sig["kinds"] == "CF"
    assert sig["cemented"] == 1
    assert sig["elements"] == 2


def test_reference_scores_itself_at_the_weight_sum(doublet):
    """Model == reference gives every term at its maximum of 1."""
    _, efl, ref = doublet
    terms = score(ref, ref, efl, CFG)
    assert terms["structure"] == pytest.approx(1.0)
    assert terms["performance"] == pytest.approx(1.0)
    assert terms["total"] == pytest.approx(
        CFG.w_structure + CFG.w_principles + CFG.w_performance
    )


def test_singlet_scores_below_the_achromat(doublet):
    """Dropping the flint costs structure and colour correction."""
    design, efl, ref = doublet
    singlet = copy.deepcopy(design)
    singlet.surfaces[0].thickness += singlet.surfaces[1].thickness
    del singlet.surfaces[1]
    assert structure_score(singlet, design) < 1.0
    terms = score(measure(singlet, efl, CFG), ref, efl, CFG)
    assert terms["total"] < score(ref, ref, efl, CFG)["total"]


def test_broken_design_fails_cleanly(doublet):
    """A lens that cannot be traced scores -1 instead of raising."""
    design, efl, ref = doublet
    broken = copy.deepcopy(design)
    broken.surfaces[0].radius = 1e-3
    m = measure(broken, efl, CFG)
    assert not m.ok
    assert score(m, ref, efl, CFG)["total"] == -1.0


LIMIT_CFG = ScoreConfig(opt_iters=8, rings=4, opt_rings=4)


def _track(design):
    return sum(s.thickness for s in design.surfaces)


def test_limits_come_from_the_lens_itself(doublet):
    """Image clearance and track are the lens's own, with the set margins."""
    design = doublet[0]
    lim = limits_from(design, CFG)
    assert lim.bfd_min == pytest.approx(0.95 * design.surfaces[-1].thickness)
    assert lim.track_max == pytest.approx(1.05 * _track(design))
    assert lim.glass_t_min == pytest.approx(0.3)


def test_small_scale_lens_still_optimizes(doublet):
    """A lens printed at a small scale has glass thinner than 0.3: the
    thinnest-glass limit follows its scale instead of making it untraceable."""
    from optivibe_gym.stabilise import scale_design

    from dataclasses import replace

    small = scale_design(doublet[0], 0.01)
    small = replace(small, spec=replace(small.spec, aperture_value=0.1))
    assert min(s.thickness for s in small.surfaces if s.glass) < 0.3
    lim = limits_from(small, CFG)
    assert lim.glass_t_min < min(s.thickness for s in small.surfaces if s.glass)
    m = measure(small, objective_efl(small), CFG)
    assert m.ok, (m.issue, m.error)


def test_optimizer_holds_image_clearance(doublet):
    """With a clearance above the start, the optimizer opens the back focus."""
    design, efl, _ = doublet
    bfd = design.surfaces[-1].thickness
    lim = Limits(bfd_min=1.05 * bfd, track_max=None, glass_t_min=0.3)
    out = optimize(design, efl, LIMIT_CFG, lim)
    assert out.surfaces[-1].thickness > bfd


def test_optimizer_holds_total_track(doublet):
    """With a track limit below the start, the optimizer shortens the lens."""
    design, efl, _ = doublet
    track = _track(design)
    lim = Limits(bfd_min=None, track_max=0.97 * track, glass_t_min=0.3)
    out = optimize(design, efl, LIMIT_CFG, lim)
    assert _track(out) < track
