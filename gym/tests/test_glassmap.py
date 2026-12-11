"""Tests for the glass-map rule on the model's glass edits."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest
from optivibe_gym import glassmap, perturb
from optivibe_gym.edits import apply_edits
from optivibe_gym.glassmap import on_glass_map
from optivibe_gym.patent_loader import row_to_design
from optivibe_gym.table_parser import TableError, design_to_table, parse_table
from test_env import make_env
from test_loader import DOUBLET

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture
def doublet():
    """The test doublet as a Design."""
    return row_to_design(copy.deepcopy(DOUBLET)).design


def codes(exc: pytest.ExceptionInfo) -> list[str]:
    """Issue codes from a TableError."""
    return [i.code for i in exc.value.issues]


@pytest.mark.parametrize(
    ("nd", "vd"), [(1.90, 90), (1.45, 20), (2.2, 60), (1.5, 120), (1.5, 5)]
)
def test_off_map_points(nd, vd):
    """Points no real glass reaches are off the map, above, below and beyond vd."""
    assert not on_glass_map(nd, vd)


@pytest.mark.parametrize(
    ("nd", "vd"), [(1.5168, 64.2), (1.4338, 94.95), (1.8052, 25.4), (1.9, 31.0)]
)
def test_on_map_points(nd, vd):
    """BK7, CaF2 fluorite and flint-range glasses are on the map."""
    assert on_glass_map(nd, vd)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_is_off_map(bad):
    """A non-finite number is never on the map."""
    assert not on_glass_map(bad, 60.0)
    assert not on_glass_map(1.5, bad)


def test_every_perturb_glass_is_on_the_map():
    """The glasses the perturbation code can insert are real glasses."""
    for nd, vd in perturb.CROWNS + perturb.FLINTS:
        assert on_glass_map(nd, vd), (nd, vd)


def test_version_is_exposed():
    """The map carries a version for the run log."""
    assert isinstance(glassmap.GLASS_MAP_VERSION, int)


def test_glass_edit_off_map_is_refused(doublet):
    """A GLASS edit inside the old box but off the map is off_glass_map."""
    with pytest.raises(TableError) as exc:
        apply_edits(doublet, "GLASS 2 1.90/90", 3)
    assert codes(exc) == ["off_glass_map"]


def test_out_of_range_glass_is_still_bad_glass(doublet):
    """The old range check still runs first."""
    with pytest.raises(TableError) as exc:
        apply_edits(doublet, "GLASS 2 2.5/50", 3)
    assert codes(exc) == ["bad_glass"]


def test_insert_off_map_is_refused(doublet):
    """An INSERT with an off-map glass is off_glass_map."""
    with pytest.raises(TableError) as exc:
        apply_edits(doublet, "INSERT ELEMENT AFTER 3 40 3 1.9/90 -200", 3)
    assert codes(exc) == ["off_glass_map"]


def test_on_map_edit_still_applies(doublet):
    """A real glass pair goes through GLASS and INSERT."""
    new, _ = apply_edits(
        doublet, "GLASS 2 1.5168/64.2\nINSERT ELEMENT AFTER 3 40 3 1.62/36.4 -200", 3
    )
    assert new.surfaces[1].glass.n == 1.5168
    assert new.surfaces[3].glass.v == 36.4


def test_first_round_table_off_map_is_refused(doublet):
    """The design-mode table is checked the same way, per offending surface."""
    table = design_to_table(doublet)
    table["surfaces"][0]["nd"], table["surfaces"][0]["vd"] = 1.9, 90.0
    with pytest.raises(TableError) as exc:
        parse_table(json.dumps(table), doublet.spec)
    assert codes(exc) == ["off_glass_map"]
    # An out-of-range index keeps its own code and is not also reported off-map.
    table["surfaces"][0]["nd"] = 2.9
    with pytest.raises(TableError) as exc:
        parse_table(json.dumps(table), doublet.spec)
    assert codes(exc) == ["bad_index"]


def test_off_map_round_is_malformed_through_env(tmp_path):
    """Env.step counts both an off-map edit and an off-map table as malformed."""
    env = make_env(tmp_path, max_edit_rounds=3)
    env.reset("TEST-doublet", mode="fix", seed=3)
    r = env.step("GLASS 2 1.90/90")
    assert env._say("issue_off_glass_map") in r["report_text"]
    assert r["score_breakdown"]["malformed"] == 1.0

    env = make_env(tmp_path, max_edit_rounds=3)
    env.reset("TEST-doublet", mode="design")
    table = design_to_table(env.tasks["TEST-doublet"].design)
    table["surfaces"][0]["nd"], table["surfaces"][0]["vd"] = 1.9, 90.0
    r = env.step(json.dumps(table))
    assert env._say("issue_off_glass_map") in r["report_text"]
    assert r["score_breakdown"]["malformed"] == 1.0


def test_on_map_edit_is_not_malformed_through_env(tmp_path):
    """The same step with a real glass is scored, not refused."""
    env = make_env(tmp_path, max_edit_rounds=3)
    env.reset("TEST-doublet", mode="fix", seed=3)
    r = env.step("GLASS 2 1.6204/60.3")
    assert "malformed" not in r["score_breakdown"]


def _build_script():
    spec = importlib.util.spec_from_file_location(
        "build_glass_map", REPO / "gym" / "scripts" / "build_glass_map.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_frozen_table_matches_the_build_script():
    """The committed table is what the script builds from the catalogue."""
    mod = _build_script()
    points, _ = mod.catalogue_points()
    built = mod.build_table(points)
    frozen = json.loads(mod.OUT.read_text())
    assert built == frozen
    assert mod.OUT.read_text() == json.dumps(built, indent=1) + "\n"


def test_patent_glass_off_the_map_is_not_rejected_offline(tmp_path, monkeypatch):
    """A logged table that keeps a patent's own off-map glass still scores.

    The rule is for the model's edits; dataset glasses are real (a moulded
    plastic, say) even when the glass map leaves them out.
    """
    row = copy.deepcopy(DOUBLET)
    row["surfaces"][1]["material"].update(nd="1.5297", vd="42.7")
    assert not on_glass_map(1.5297, 42.7)
    env = make_env(tmp_path, max_edit_rounds=3)
    env.tasks["TEST-doublet"] = row_to_design(row)
    table = design_to_table(env.tasks["TEST-doublet"].design)
    seen = {}
    monkeypatch.setattr(
        type(env),
        "_converged",
        lambda self, r, e, lim, broken, final: seen.update(f=final),
    )
    env.converged_score_for("TEST-doublet", 1, json.dumps(table))
    assert seen["f"].surfaces[0].glass.n == 1.5297
    with pytest.raises(TableError):
        parse_table(json.dumps(table), seen["f"].spec)
    assert parse_table(json.dumps(table), seen["f"].spec, check_glass_map=False)


def _two_task_env(tmp_path):
    """An env over a patent task with an off-map glass and a plain doublet."""
    a = copy.deepcopy(DOUBLET)
    a["id"] = "TASK-A"
    a["surfaces"][1]["material"].update(nd="1.5297", vd="42.7")
    b = copy.deepcopy(DOUBLET)
    b["id"] = "TASK-B"
    env = make_env(tmp_path, max_edit_rounds=3)
    env.tasks = {"TASK-A": row_to_design(a), "TASK-B": row_to_design(b)}
    return env


def _glass_surface(env) -> int:
    """1-based number of a glass surface in the episode's current design."""
    return next(i for i, s in enumerate(env._ep.base.surfaces, 1) if s.glass)


def test_task_glass_is_allowed_in_its_own_episode(tmp_path):
    """Restoring the patent's off-map glass works in fix and design mode."""
    assert not on_glass_map(1.5297, 42.7)
    env = _two_task_env(tmp_path)
    env.reset("TASK-A", mode="fix", seed=3)
    i = _glass_surface(env)
    env.step(f"GLASS {i} 1.6204/60.3")  # move off the patent glass, then restore it
    r = env.step(f"GLASS {i} 1.5297/42.7")
    assert env._say("issue_off_glass_map") not in r["report_text"]
    assert "malformed" not in r["score_breakdown"]
    assert env._ep.base.surfaces[i - 1].glass.n == 1.5297
    env.reset("TASK-A", mode="design")
    table = design_to_table(env.tasks["TASK-A"].design)
    r = env.step(json.dumps(table))
    assert env._say("issue_off_glass_map") not in r["report_text"]
    assert "malformed" not in r["score_breakdown"]


def test_task_glass_is_refused_in_another_task(tmp_path):
    """The same nd/vd is off the map for a task whose own glasses lack it."""
    env = _two_task_env(tmp_path)
    env.reset("TASK-B", mode="fix", seed=3)
    r = env.step(f"GLASS {_glass_surface(env)} 1.5297/42.7")
    assert env._say("issue_off_glass_map") in r["report_text"]
    env.reset("TASK-B", mode="design")
    table = design_to_table(env.tasks["TASK-A"].design)
    r = env.step(json.dumps(table))
    assert env._say("issue_off_glass_map") in r["report_text"]


@pytest.mark.parametrize(
    "edit", ["GLASS 2 1.5299/42.7", "GLASS 2 1.5297/42.76", "GLASS 2 1.5297/42.9"]
)
def test_near_but_not_matching_glass_is_refused(tmp_path, edit):
    """The allowance is 1e-4 in nd and 0.05 in vd, not a neighbourhood."""
    env = _two_task_env(tmp_path)
    env.reset("TASK-A", mode="fix", seed=3)
    r = env.step(edit.replace("2", str(_glass_surface(env)), 1))
    assert env._say("issue_off_glass_map") in r["report_text"]


def test_allowance_is_per_call_not_global(doublet):
    """apply_edits and parse_table take the allowed set as an argument."""
    with pytest.raises(TableError):
        apply_edits(doublet, "GLASS 2 1.5297/42.7", 3)
    new, _ = apply_edits(doublet, "GLASS 2 1.5297/42.7", 3, [(1.5297, 42.7)])
    assert new.surfaces[1].glass.n == 1.5297
    with pytest.raises(TableError):
        apply_edits(doublet, "GLASS 2 1.5297/42.7", 3)
    new, _ = apply_edits(
        doublet, "INSERT ELEMENT AFTER 3 40 3 1.5297/42.7 -200", 3, [(1.5297, 42.7)]
    )
    assert new.surfaces[3].glass.v == 42.7


# --- audit round: overflow, allowance order, end bins, wider Env coverage ---


def test_huge_json_integer_is_a_malformed_table_not_a_crash(doublet):
    """A 311-digit integer for nd is bad_index, not an OverflowError."""
    table = design_to_table(doublet)
    text = json.dumps(table).replace(
        f'"nd": {table["surfaces"][0]["nd"]}', '"nd": ' + "9" * 311, 1
    )
    assert "9" * 311 in text
    with pytest.raises(TableError) as exc:
        parse_table(text, doublet.spec)
    assert codes(exc) == ["bad_index"]


def test_huge_numbers_in_edits_are_refused_cleanly(doublet):
    """Edit numbers parse from text, so a giant one is just out of range."""
    with pytest.raises(TableError) as exc:
        apply_edits(doublet, "GLASS 2 " + "9" * 400 + "/50", 3)
    assert codes(exc) == ["bad_glass"]


def test_huge_json_integer_through_env_step(tmp_path):
    """Env.step reports the overflow as a malformed round."""
    env = make_env(tmp_path, max_edit_rounds=3)
    env.reset("TEST-doublet", mode="design")
    table = design_to_table(env.tasks["TEST-doublet"].design)
    text = json.dumps(table).replace(
        f'"nd": {table["surfaces"][0]["nd"]}', '"nd": ' + "9" * 311, 1
    )
    r = env.step(text)
    assert env._say("issue_bad_index", surface=1) in r["report_text"]
    assert r["score_breakdown"]["malformed"] == 1.0


def test_task_glass_outside_the_old_rectangle_is_still_allowed(doublet):
    """The task's own glass skips the range check too (the loader accepts it)."""
    own = [(1.5, 120.0)]
    with pytest.raises(TableError) as exc:
        apply_edits(doublet, "GLASS 2 1.5/120", 3)
    assert codes(exc) == ["bad_glass"]
    new, _ = apply_edits(doublet, "GLASS 2 1.5/120", 3, own)
    assert new.surfaces[1].glass.v == 120.0
    new, _ = apply_edits(doublet, "INSERT ELEMENT AFTER 3 40 3 1.5/120 -200", 3, own)
    assert new.surfaces[3].glass.v == 120.0
    table = design_to_table(doublet)
    table["surfaces"][0]["nd"], table["surfaces"][0]["vd"] = 1.5, 120.0
    with pytest.raises(TableError) as exc:
        parse_table(json.dumps(table), doublet.spec)
    assert codes(exc) == ["bad_abbe"]
    got = parse_table(json.dumps(table), doublet.spec, allowed_glasses=own)
    assert got.surfaces[0].glass.v == 120.0


def test_map_ends_are_clipped_to_the_stated_margin():
    """Every source point is on the map; just beyond each vd end is off."""
    mod = _build_script()
    points, _ = mod.catalogue_points()
    assert all(on_glass_map(nd, vd) for _, nd, vd in points)
    lo = min(points, key=lambda p: p[2])
    hi = max(points, key=lambda p: p[2])
    m = mod.VD_MARGIN
    assert on_glass_map(lo[1], lo[2] - m + 0.05)
    assert not on_glass_map(lo[1], lo[2] - m - 0.05)
    assert on_glass_map(hi[1], hi[2] + m - 0.05)
    assert not on_glass_map(hi[1], hi[2] + m + 0.05)
    assert not on_glass_map(1.99, 14.1)
    assert not on_glass_map(1.4254, 99.9)


def test_insert_off_map_through_env_step(tmp_path):
    """An INSERT with an off-map glass is a malformed round in Env.step."""
    env = _two_task_env(tmp_path)
    env.reset("TASK-B", mode="design")
    env.step(json.dumps(design_to_table(env.tasks["TASK-B"].design)))
    r = env.step("INSERT ELEMENT AFTER 3 40 3 1.9/90 -200")
    assert env._say("issue_off_glass_map") in r["report_text"]
    assert r["score_breakdown"]["malformed"] == 1.0
    own = _two_task_env(tmp_path)
    own.reset("TASK-A", mode="design")
    own.step(json.dumps(design_to_table(own.tasks["TASK-A"].design)))
    r = own.step("INSERT ELEMENT AFTER 3 40 3 1.5297/42.7 -200")
    assert "malformed" not in r["score_breakdown"]


def test_later_off_map_edit_commits_nothing(tmp_path):
    """One bad edit in a round leaves the design exactly as it was."""
    env = _two_task_env(tmp_path)
    env.reset("TASK-B", mode="design")
    env.step(json.dumps(design_to_table(env.tasks["TASK-B"].design)))
    before = design_to_table(env._ep.base)
    r = env.step("GLASS 2 1.6204/60.3\nGLASS 1 1.9/90")
    assert env._say("issue_off_glass_map") in r["report_text"]
    assert design_to_table(env._ep.base) == before


def test_allowance_does_not_carry_over_a_reset(tmp_path):
    """After A, a reset to B refuses A's glass in the same Env."""
    env = _two_task_env(tmp_path)
    env.reset("TASK-A", mode="fix", seed=3)
    i = _glass_surface(env)
    env.step(f"GLASS {i} 1.6204/60.3")
    r = env.step(f"GLASS {i} 1.5297/42.7")
    assert env._say("issue_off_glass_map") not in r["report_text"]
    env.reset("TASK-B", mode="fix", seed=3)
    r = env.step(f"GLASS {_glass_surface(env)} 1.5297/42.7")
    assert env._say("issue_off_glass_map") in r["report_text"]


def _eline_row():
    row = copy.deepcopy(DOUBLET)
    row["id"] = "TASK-E"
    row["index_line"] = "e"
    row["surfaces"][1]["material"].update(nd="1.5297", vd="42.7")
    return row


def test_allowance_uses_the_d_line_restated_glass(tmp_path):
    """An e-line patent glass is allowed at its d-line value, not its raw one."""
    from optivibe_gym.env import _task_glasses
    from optivibe_gym.to_optiland import as_d_line

    row = row_to_design(_eline_row())
    assert row.design.surfaces[0].glass.line == "e"
    want = as_d_line(row.design).surfaces[0].glass
    got = _task_glasses(row)[0]
    assert got == (want.n, want.v)
    assert abs(got[0] - 1.5297) > 1e-4 or abs(got[1] - 42.7) > 0.05
    env = make_env(tmp_path, max_edit_rounds=3)
    env.tasks = {"TASK-E": row}
    env.reset("TASK-E", mode="fix", seed=3)
    i = _glass_surface(env)
    env.step(f"GLASS {i} 1.6204/60.3")
    r = env.step(f"GLASS {i} {want.n:.6f}/{want.v:.4f}")
    assert env._say("issue_off_glass_map") not in r["report_text"]
    # The raw e-line numbers are a different glass: refused if off the map.
    if not on_glass_map(1.5297, 42.7):
        r = env.step(f"GLASS {i} 1.5297/42.7")
        assert env._say("issue_off_glass_map") in r["report_text"]


def test_final_table_of_an_eline_task_is_exported_at_the_d_line(tmp_path):
    """The logged table replays as the same optics the episode scored."""
    from optivibe_gym.to_optiland import as_d_line

    row = row_to_design(_eline_row())
    env = make_env(tmp_path, max_edit_rounds=3)
    env.tasks = {"TASK-E": row}
    env.reset("TASK-E", mode="fix", seed=3)
    env.step("DONE")
    table = env.final_table()
    want = design_to_table(as_d_line(env._ep.base))
    assert table == want


def test_object_media_are_not_in_the_allowed_set(tmp_path):
    """An off-map immersion medium does not open that glass to the model."""
    from optivibe_gym.env import _task_glasses

    raw = copy.deepcopy(DOUBLET)
    raw["id"] = "TASK-M"
    raw["surfaces"].insert(
        1,
        {
            "radius": "inf",
            "thickness": "1.0",
            "material": {"name": None, "nd": "1.4041", "vd": "51.9"},
            "role": "object_space",
        },
    )
    row = row_to_design(raw)
    assert row.design.object_medium
    assert not on_glass_map(1.4041, 51.9)
    assert (1.4041, 51.9) not in _task_glasses(row)
    env = make_env(tmp_path, max_edit_rounds=3)
    env.tasks = {"TASK-M": row}
    env.reset("TASK-M", mode="fix", seed=3)
    r = env.step(f"GLASS {_glass_surface(env)} 1.4041/51.9")
    assert env._say("issue_off_glass_map") in r["report_text"]


def test_offline_replay_accepts_the_task_glass_outside_the_rectangle(
    tmp_path, monkeypatch
):
    """The offline scorer allows the task's own glass, even beyond nd/vd ranges."""
    row = copy.deepcopy(DOUBLET)
    row["surfaces"][1]["material"].update(nd="1.5", vd="120")
    env = make_env(tmp_path, max_edit_rounds=3)
    env.tasks["TEST-doublet"] = row_to_design(row)
    table = design_to_table(env.tasks["TEST-doublet"].design)
    seen = {}

    def fake(self, row, efl, limits, broken, final):
        seen["f"] = final

    monkeypatch.setattr(type(env), "_converged", fake)
    env.converged_score_for("TEST-doublet", 1, json.dumps(table))
    assert seen["f"].surfaces[0].glass.v == 120.0
