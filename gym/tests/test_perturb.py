"""Tests for the fix-mode breakages and the edit that undoes cementing."""

from __future__ import annotations

import copy
import random

from test_loader import DOUBLET

from optivibe_gym.edits import apply_edits
from optivibe_gym.patent_loader import row_to_design
from optivibe_gym.perturb import (
    CROWNS,
    FLINTS,
    STRUCTURAL,
    insert_element,
    merge_doublet,
    perturb,
    rng_for,
    scale_air_gap,
    split_cemented,
    swap_glass,
)


def doublet():
    """The cemented test doublet."""
    return row_to_design(copy.deepcopy(DOUBLET)).design


def glasses(design):
    return [(s.glass.n, s.glass.v) if s.glass else None for s in design.surfaces]


def test_split_cemented_is_undone_by_cement():
    """Splitting the doublet opens an air gap; CEMENT on it restores the
    glass sequence."""
    ref = doublet()
    broken = doublet()
    rec = split_cemented(broken, random.Random(0))
    assert rec["kind"] == "split_cemented"
    assert len(broken.surfaces) == len(ref.surfaces) + 1
    assert len(broken.elements()) == 2
    fixed, ops = apply_edits(broken, f"CEMENT {rec['surface']}", 3)
    assert ops == ["cement"]
    assert glasses(fixed) == glasses(ref)


def test_merge_doublet_leaves_one_singlet():
    """The doublet becomes one singlet of its first glass, same length."""
    ref = doublet()
    broken = doublet()
    rec = merge_doublet(broken, random.Random(0))
    assert rec["kind"] == "merge_doublet"
    assert len(broken.elements()) == 1
    track = sum(s.thickness for s in ref.surfaces)
    assert sum(s.thickness for s in broken.surfaces) == track


def test_insert_then_cement_rebuilds_a_doublet():
    """INSERT ELEMENT after the singlet, then CEMENT, gives a doublet again."""
    broken = doublet()
    merge_doublet(broken, random.Random(0))
    back = len(broken.surfaces)  # 1-based number of the singlet back surface
    step1, _ = apply_edits(broken, f"INSERT ELEMENT AFTER {back} -200 2 1.62/36.4 -150", 3)
    step2, _ = apply_edits(step1, f"CEMENT {back}", 3)
    assert len(step2.elements()) == 2
    interfaces = [i for i in range(1, len(step2.surfaces) - 1)
                  if step2.surfaces[i - 1].glass and step2.surfaces[i].glass]
    assert len(interfaces) == 1


def test_cement_refuses_a_surface_without_two_elements_around_it():
    """CEMENT on the front surface is refused with a clear issue."""
    import pytest

    from optivibe_gym.table_parser import TableError

    with pytest.raises(TableError) as err:
        apply_edits(doublet(), "CEMENT 1", 3)
    assert err.value.issues[0].code == "not_cementable"


def test_insert_element_is_undone_by_remove():
    """A stray singlet goes in an air gap; REMOVE ELEMENT takes it out."""
    from optivibe_gym.scoring import ScoreConfig  # noqa: F401 - import check

    ref = doublet()
    broken = doublet()
    # the doublet has no inner air gap: open one first
    split_cemented(broken, random.Random(1))
    n = len(broken.elements())
    rec = insert_element(broken, random.Random(2))
    assert rec is not None
    assert len(broken.elements()) == n + 1
    fixed, _ = apply_edits(broken, f"REMOVE ELEMENT {rec['after'] + 1}", 3)
    assert len(fixed.elements()) == n
    assert len(ref.elements()) == 2


def test_scale_air_gap_changes_one_gap():
    """One inner air gap grows or shrinks by 1.5-3x."""
    broken = doublet()
    split_cemented(broken, random.Random(1))
    before = [s.thickness for s in broken.surfaces]
    rec = scale_air_gap(broken, random.Random(3))
    i = rec["surface"] - 1
    ratio = broken.surfaces[i].thickness / before[i]
    assert 1 / 3.0 - 1e-9 <= ratio <= 3.0 + 1e-9
    assert abs(ratio - 1) >= 1 / 3.0 - 1e-9


def test_swap_glass_draws_from_a_spread():
    """The replacement glass varies, so no single value marks the breakage."""
    seen = set()
    for seed in range(40):
        d = doublet()
        rec = swap_glass(d, random.Random(seed))
        seen.add(tuple(rec["to"]))
    assert len(seen) >= 4
    assert seen <= set(CROWNS) | set(FLINTS)


def test_first_breakage_is_structural_and_seeded():
    """The first breakage is always structural, and (task, seed) fixes it."""
    for seed in range(10):
        a, log_a = perturb(doublet(), rng_for("T", seed), 2)
        b, log_b = perturb(doublet(), rng_for("T", seed), 2)
        assert log_a == log_b
        assert log_a[0]["kind"] in STRUCTURAL
        assert len(log_a) == 2
