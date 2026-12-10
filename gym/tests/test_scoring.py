"""Tests for the scorer, on the small test doublet."""

from __future__ import annotations

import copy

import pytest
from test_loader import DOUBLET

from optivibe_gym.patent_loader import row_to_design
from optivibe_gym.scoring import (
    ScoreConfig,
    measure,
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
