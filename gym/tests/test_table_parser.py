"""Tests for parsing the model's prescription table."""

from __future__ import annotations

import copy
import json

import pytest
from test_loader import DOUBLET

from optivibe_gym.patent_loader import row_to_design
from optivibe_gym.table_parser import (
    TableError,
    design_to_table,
    extract_json,
    parse_table,
)
from optivibe_gym.to_optiland import as_d_line, objective_efl


@pytest.fixture
def doublet():
    """The test doublet as a Design."""
    return row_to_design(copy.deepcopy(DOUBLET)).design


def codes(exc: pytest.ExceptionInfo) -> list[str]:
    """Issue codes from a TableError."""
    return [i.code for i in exc.value.issues]


def test_round_trip_keeps_the_lens(doublet):
    """Design -> table text -> Design gives the same EFL and stop."""
    text = "Here is my design:\n```json\n" + json.dumps(design_to_table(doublet)) + "\n```"
    parsed = parse_table(text, doublet.spec)
    assert parsed.stop_index == doublet.stop_index
    assert objective_efl(parsed) == pytest.approx(objective_efl(doublet), rel=1e-9)


def test_spec_comes_from_the_task_not_the_model(doublet):
    """A system block written by the model is ignored."""
    table = design_to_table(doublet)
    table["system"] = {"aperture": {"type": "EPD", "value": 1.0}}
    parsed = parse_table(json.dumps(table), doublet.spec)
    assert parsed.spec is doublet.spec


def test_last_fenced_block_wins():
    """With several JSON blocks, the final one is the answer."""
    text = '```json\n{"surfaces": [1]}\n```\nfixed:\n```json\n{"surfaces": [2]}\n```'
    assert extract_json(text) == {"surfaces": [2]}


@pytest.mark.parametrize("text", ["", "   ", "no table here", "```json\n{bad\n```"])
def test_unusable_text_is_malformed(text, doublet):
    """Empty or non-JSON turns raise with a single code."""
    with pytest.raises(TableError) as exc:
        parse_table(text, doublet.spec)
    assert codes(exc) in (["empty_output"], ["no_json"])


def test_every_issue_is_reported(doublet):
    """Bad values are all collected, with the surface number in the slots."""
    table = design_to_table(doublet)
    rows = table["surfaces"]
    rows[0]["radius"] = 0
    rows[1]["nd"] = 3.5
    rows[1]["vd"] = "x"
    rows[2]["thickness"] = -1
    rows[0]["stop"] = False
    with pytest.raises(TableError) as exc:
        parse_table(json.dumps(table), doublet.spec)
    assert codes(exc) == [
        "bad_radius",
        "bad_index",
        "bad_abbe",
        "bad_thickness",
        "stop_count",
    ]
    assert exc.value.issues[0].slots == {"surface": 1}


def test_aspheric_terms_and_flat_surfaces(doublet):
    """Power-keyed terms parse; odd or out-of-range powers are rejected."""
    table = design_to_table(doublet)
    table["surfaces"][0]["asph"] = {"A4": 1e-6, "A6": 0}
    table["surfaces"][2]["radius"] = "inf"
    parsed = parse_table(json.dumps(table), doublet.spec)
    assert parsed.surfaces[0].asph == {4: 1e-6}
    table["surfaces"][0]["asph"] = {"A5": 1e-6}
    with pytest.raises(TableError) as exc:
        parse_table(json.dumps(table), doublet.spec)
    assert codes(exc) == ["bad_asphere_term"]


def test_e_line_glass_is_shown_at_d_line():
    """An e-line design is restated at the d-line with nearly the same EFL."""
    row = copy.deepcopy(DOUBLET)
    row["index_line"] = "e"
    design = row_to_design(row).design
    shown = as_d_line(design)
    assert shown.surfaces[0].glass.line == "d"
    assert shown.surfaces[0].glass.n < design.surfaces[0].glass.n
    assert objective_efl(shown) == pytest.approx(objective_efl(design), rel=1e-3)
