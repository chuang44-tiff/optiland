"""Tests for revision edit lists."""

from __future__ import annotations

import copy

import pytest
from test_loader import DOUBLET

from optivibe_gym.edits import apply_edits, parse_edits
from optivibe_gym.patent_loader import row_to_design
from optivibe_gym.table_parser import TableError


@pytest.fixture
def doublet():
    """The test doublet as a Design."""
    return row_to_design(copy.deepcopy(DOUBLET)).design


def codes(exc: pytest.ExceptionInfo) -> list[str]:
    """Issue codes from a TableError."""
    return [i.code for i in exc.value.issues]


def test_ops_parse_and_ignore_prose():
    """Edit lines are found among other text, with their costs."""
    ops = parse_edits("I'll bend it:\nSET R1 55.0\nMOVE STOP 3\nthanks")
    assert [(name, cost) for name, _, cost in ops] == [("set_r", 1), ("stop", 2)]


def test_set_and_glass_change_only_their_surface(doublet):
    """SET and GLASS touch one surface and leave the input unchanged."""
    new, names = apply_edits(doublet, "SET R1 50\nSET T3 90\nGLASS 2 1.70/30", 3)
    assert names == ["set_r", "set_t", "glass"]
    assert new.surfaces[0].radius == 50
    assert new.surfaces[2].thickness == 90
    assert new.surfaces[1].glass.n == 1.70
    assert doublet.surfaces[0].radius == pytest.approx(61.47)


def test_insert_and_remove_element(doublet):
    """INSERT adds two surfaces in an air gap; REMOVE takes them out again."""
    new, _ = apply_edits(doublet, "INSERT ELEMENT AFTER 3 40 3 1.6/50 -200", 3)
    assert len(new.surfaces) == 5
    assert new.surfaces[3].glass.n == 1.6
    back, _ = apply_edits(new, "REMOVE ELEMENT 4", 3)
    assert len(back.surfaces) == 3


def test_budget_and_bad_ops_are_rejected(doublet):
    """Too many points, unknown ops and impossible edits apply nothing."""
    with pytest.raises(TableError) as exc:
        apply_edits(doublet, "MOVE STOP 2\nSET R1 1\nSET R2 1", 3)
    assert codes(exc) == ["over_budget"]
    with pytest.raises(TableError) as exc:
        apply_edits(doublet, "SET R9 1", 3)
    assert codes(exc) == ["no_such_surface"]
    with pytest.raises(TableError) as exc:
        apply_edits(doublet, "SET Q1 1", 3)
    assert codes(exc) == ["bad_edit"]
    with pytest.raises(TableError) as exc:
        apply_edits(doublet, "", 3)
    assert codes(exc) == ["empty_output"]
    with pytest.raises(TableError) as exc:
        apply_edits(doublet, "INSERT ELEMENT AFTER 1 40 3 1.6/50 -200", 3)
    assert codes(exc) == ["inside_element"]
