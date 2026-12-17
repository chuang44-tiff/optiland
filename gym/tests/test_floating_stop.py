"""Tests: the stop is always a floating plane (an iris) in optimize mode.

Owner, 2026-12-14: "ah i know stop location is wrong it should be at the
center!!!"; "yeah that scan is basd make sure stop is a flaoting surface by
itself just like a real lense"; "objective is the same"; "riris gets clearance
becuase this is mechncial". Also: clear rims come from every scored field.

The lens is the Cooke triplet (``test_stabilise.TRIPLET``): lens surfaces
0..4 are glass / air (6.00755) / glass / air (4.75041) / glass, surface 5 the
image distance, so the internal air gaps follow surfaces 1 and 3.
"""

from __future__ import annotations

import copy
import json
import math
import warnings

import pytest
from optivibe_gym import raydata, scoring, stabilise, to_optiland
from optivibe_gym.patent_loader import row_to_design
from optivibe_gym.scoring import PolishConfig
from optivibe_gym.stabilise import (
    CENTER_MIN_AIR_MM,
    choose_stop,
    insert_stop_plane,
    is_plane_stop_row,
    parse_stop_reading,
    reread_reading,
    resolve_stop_reading,
    stabilise_row,
)
from optivibe_gym.stabilise import (
    insert_external_stop as insert_stop_plane_behind,
)
from optivibe_gym.to_optiland import objective_efl, to_optic
from test_real_ray_aiming import _design
from test_stabilise import TRIPLET
from test_stabilise_optimize import floating_stop_row, singlet

LABELS = ["1", "2", "3", "4", "5", "6"]
GAP_A, GAP_B = 1, 3  # air after lens surfaces 1 (6.00755 mm) and 3 (4.75041 mm)
T_A, T_B = 6.00755, 4.75041


def triplet_design():
    """The triplet's patent-order design (no stop marked: placeholder)."""
    return row_to_design(TRIPLET).design


def tri_row(lens_class: str = "eyepiece") -> dict:
    """The triplet as a row the wave gate judges (the MTF gate is stubbed)."""
    row = copy.deepcopy(TRIPLET)
    row["lens_class"] = lens_class
    return row


def reread(kind: str, agreed: bool = True, **a) -> dict:
    """A one-row stop re-read file content, reading A only."""
    return {"TEST-triplet": {"A": {"stop_kind": kind, **a}, "agreed": agreed}}


@pytest.fixture
def fast(monkeypatch):
    """No polish and no MTF trace: these tests are about the stop only."""
    monkeypatch.setattr(scoring, "optimize", lambda design, *a, **k: design)
    monkeypatch.setattr(
        stabilise, "camera_mtf", lambda *a, **k: {"ok": True, "focus_shift": 0.0}
    )


def run(row, **kw):
    """Optimize-mode stabilise with a fast, gate-free setup."""
    kw.setdefault("rings", 4)
    kw.setdefault("gate", 1e9)
    kw.setdefault("max_rounds", 1)
    return stabilise_row(row, optimize=True, **kw)


def assert_plane_stop(row: dict) -> int:
    """The stop of a written row is flat with air on both sides; its index."""
    design = row_to_design(row).design
    (k,) = [i for i, s in enumerate(design.surfaces) if s.is_stop]
    assert math.isinf(design.surfaces[k].radius)
    assert design.surfaces[k].glass is None
    assert k > 0 and design.surfaces[k - 1].glass is None
    assert is_plane_stop_row(design, k)
    return k


# ----- insert_stop_plane -----


def test_insert_keeps_efl_and_track_and_both_parts_hold_the_minimum():
    """Track and EFL unchanged to 1e-9; the plane is flat air; parts >= 0.1."""
    d = triplet_design()
    track = sum(s.thickness for s in d.surfaces)
    efl = objective_efl(d)
    for gap, dist in ((GAP_A, 2.0), (GAP_B, 0.0), (GAP_A, 1e9), (GAP_B, -3.0)):
        e = insert_stop_plane(d, gap, dist)
        assert len(e.surfaces) == len(d.surfaces) + 1
        assert sum(s.thickness for s in e.surfaces) == pytest.approx(track, abs=1e-9)
        assert objective_efl(e) == pytest.approx(efl, abs=1e-9)
        plane = e.surfaces[gap + 1]
        assert plane.is_stop and math.isinf(plane.radius) and plane.glass is None
        assert [s.is_stop for s in e.surfaces].count(True) == 1
        assert e.surfaces[gap].thickness >= CENTER_MIN_AIR_MM - 1e-12
        assert plane.thickness >= CENTER_MIN_AIR_MM - 1e-12
        # every other surface is untouched
        rest = [s for i, s in enumerate(e.surfaces) if i not in (gap, gap + 1)]
        orig = [s for i, s in enumerate(d.surfaces) if i != gap]
        assert [(s.radius, s.thickness) for s in rest] == [
            (s.radius, s.thickness) for s in orig
        ]
    assert insert_stop_plane(d, GAP_A, 2.0).surfaces[GAP_A].thickness == 2.0
    assert insert_stop_plane(d, GAP_A, 0.0).surfaces[GAP_A].thickness == 0.1
    assert insert_stop_plane(d, GAP_A, 1e9).surfaces[
        GAP_A + 1
    ].thickness == pytest.approx(0.1)
    assert d.surfaces[GAP_A].thickness == T_A  # the input is not modified


def test_insert_refuses_a_gap_too_thin_a_glass_and_the_image_distance():
    """A gap under twice the minimum, a glass and the image distance are refused."""
    d = triplet_design()
    d.surfaces[GAP_A].thickness = 0.19  # < 2 x 0.1
    with pytest.raises(ValueError, match="too thin"):
        insert_stop_plane(d, GAP_A, 0.1)
    d.surfaces[GAP_A].thickness = 0.2  # exactly two minimums: fits
    assert insert_stop_plane(d, GAP_A, 5.0).surfaces[GAP_A].thickness == pytest.approx(
        0.1
    )
    for bad in (0, 2, 4, 5):  # glass, glass, glass, image distance
        with pytest.raises(ValueError, match="internal air gap"):
            insert_stop_plane(d, bad, 1.0)


# ----- reading the stop position -----


def test_surface_reading_goes_into_the_adjacent_gap_at_the_minimum():
    """Gap after k (air) at 0.1 from k; else the gap before k at 0.1 from k."""
    d = triplet_design()
    assert resolve_stop_reading(d, LABELS, {"kind": "surface", "surface": "2"}) == (
        "gap",
        1,
        0.1,
    )
    # surface 3 is followed by glass: the gap before it, 0.1 from surface 3
    kind, g, dist = resolve_stop_reading(d, LABELS, {"kind": "surface", "surface": "3"})
    assert (kind, g) == ("gap", 1)
    assert dist == pytest.approx(T_A - 0.1)
    # the design with that plane has the plane 0.1 in front of surface 3
    e = insert_stop_plane(d, g, dist)
    assert e.surfaces[2].thickness == pytest.approx(0.1)
    # the last surface has no internal gap after it; its gap before is glass
    assert resolve_stop_reading(d, LABELS, {"kind": "surface", "surface": "6"}) is None
    # the same name written the way the re-read writes it
    assert resolve_stop_reading(d, LABELS, {"kind": "surface", "surface": "S2"})[1] == 1


def test_between_reading_distance_clamp_origin_and_scale():
    """A printed distance counts from the named surface, scales with the row, clamps."""
    d = triplet_design()
    between = {"kind": "between", "between": ["2", "3"], "distance": None, "from": None}
    assert resolve_stop_reading(d, LABELS, between) == ("gap", 1, T_A / 2)
    printed = dict(between, distance=1.5, **{"from": "2"})
    assert resolve_stop_reading(d, LABELS, printed) == ("gap", 1, 1.5)
    # measured from the rear surface of the pair: from the front it is T - d
    behind = dict(between, distance=1.5, **{"from": "3"})
    assert resolve_stop_reading(d, LABELS, behind)[2] == pytest.approx(T_A - 1.5)
    # a printed distance is in the patent's units: scaled with the row
    assert resolve_stop_reading(d, LABELS, printed, scale=2.0)[2] == 3.0
    # clamped into the gap
    far = dict(between, distance=50.0, **{"from": "2"})
    assert resolve_stop_reading(d, LABELS, far)[2] == 50.0  # clamp is in insert
    assert insert_stop_plane(d, 1, 50.0).surfaces[2].thickness == pytest.approx(0.1)
    # reversed names read the same gap
    flipped = dict(between, between=["3", "2"])
    assert resolve_stop_reading(d, LABELS, flipped) == ("gap", 1, T_A / 2)


def test_ambiguous_or_gapless_between_is_skipped():
    """Two air gaps between a and b: ambiguous; none (glass): skipped."""
    d = triplet_design()
    wide = {"kind": "between", "between": ["2", "5"], "distance": None, "from": None}
    assert resolve_stop_reading(d, LABELS, wide) is None
    glass = dict(wide, between=["1", "2"])  # surface 1 -> 2 is the glass, no air
    assert resolve_stop_reading(d, LABELS, glass) is None
    unnamed = dict(wide, between=["image plane", "2"])
    assert resolve_stop_reading(d, LABELS, unnamed) is None
    thin = triplet_design()
    thin.surfaces[1].thickness = 0.15
    ok = {"kind": "between", "between": ["2", "3"], "distance": None, "from": None}
    assert resolve_stop_reading(thin, LABELS, ok) is None


def test_text_reading():
    """The patent text is read as a surface or as a gap, with its distance."""
    assert parse_stop_reading("4", LABELS) == {"kind": "surface", "surface": "4"}
    assert parse_stop_reading("at surface 4", LABELS)["kind"] == "surface"
    assert parse_stop_reading("between 2 and 3", LABELS) == {
        "kind": "between",
        "between": ["2", "3"],
        "distance": None,
        "from": None,
    }
    assert parse_stop_reading("after 2", LABELS)["between"] == ["2", "3"]
    assert parse_stop_reading("in front of 3", LABELS)["between"] == ["2", "3"]
    near = parse_stop_reading("5.2 in front of surface 5", LABELS)
    assert (near["between"], near["distance"], near["from"]) == (["4", "5"], 5.2, "5")
    behind = parse_stop_reading("1.5 mm behind surface 2", LABELS)
    assert (behind["between"], behind["distance"], behind["from"]) == (
        ["2", "3"],
        1.5,
        "2",
    )
    assert parse_stop_reading("somewhere", LABELS) is None
    assert parse_stop_reading("9", LABELS) is None  # no such surface
    assert parse_stop_reading(None, LABELS) is None
    assert parse_stop_reading("in front of 1", LABELS) is None  # no gap before 1


def test_reread_uses_agreed_entries_and_reading_a_only():
    """Only agreed re-read entries count, and only reading A."""
    ok = reread("between", between=["2", "3"], distance_mm="1.5")
    ok["TEST-triplet"]["B"] = {"stop_kind": "at_surface", "surface": "5"}
    assert reread_reading(ok, "TEST-triplet") == {
        "kind": "between",
        "between": ["2", "3"],
        "distance": 1.5,
        "from": None,
    }
    assert (
        reread_reading(reread("between", False, between=["2", "3"]), "TEST-triplet")
        is None
    )
    assert reread_reading(ok, "OTHER") is None
    assert reread_reading(None, "TEST-triplet") is None
    assert reread_reading(reread("NOT STATED", surface="2"), "TEST-triplet") is None
    assert reread_reading(reread("between", between=["2"]), "TEST-triplet") is None
    for kind in ("table_row", "at_surface"):
        got = reread_reading(reread(kind, surface="S4"), "TEST-triplet")
        assert got == {"kind": "surface", "surface": "S4"}


# ----- the order of the sources -----


def pick(
    design=None, labels=LABELS, planes=(), rr=None, text=None, cls=None, scale=1.0
):
    """``choose_stop`` on the triplet unless another design is given."""
    return choose_stop(
        design or triplet_design(), labels, cls, list(planes), rr, text, scale
    )


def test_table_plane_is_first_and_kept():
    """A flat air-air stop row in the table beats every other source."""
    d = row_to_design(floating_stop_row()).design  # a flat air row, lens index 2
    labels = [str(i) for i in range(1, 8)]
    assert is_plane_stop_row(d, 2)
    rr = {"kind": "between", "between": ["2", "3"], "distance": None, "from": None}
    got = choose_stop(d, labels, "double-gauss", [2], rr, "5", 1.0)
    assert got == ("table plane", ("plane", 2, 0.0))


def test_reread_wins_over_the_text_hint():
    """The re-read is tried before the patent text and the class rule."""
    rr = {"kind": "between", "between": ["4", "5"], "distance": None, "from": None}
    source, (kind, g, _) = pick(rr=rr, text="between 2 and 3", cls="double-gauss")
    assert (source, kind, g) == ("stop reread", "gap", GAP_B)


def test_ambiguous_reread_falls_through_to_the_text():
    """A re-read spanning two air gaps is skipped; the text is used."""
    wide = {"kind": "between", "between": ["2", "5"], "distance": None, "from": None}
    source, (kind, g, _) = pick(rr=wide, text="between 2 and 3")
    assert (source, kind, g) == ("patent text", "gap", GAP_A)


def test_unreadable_text_falls_through_to_the_class_rule():
    """With no readable text only double-gauss has a rule: the largest gap midpoint."""
    assert pick(text="somewhere") is None
    source, (kind, g, d) = pick(text="somewhere", cls="double-gauss")
    assert (source, kind, g) == ("class rule", "gap", GAP_A)  # the larger gap
    assert d == pytest.approx(T_A / 2)
    assert pick(cls="camera-prime") is None  # no other class has a rule


def test_a_bare_number_on_a_flat_air_row_is_the_table_plane():
    """A bare number naming a flat air-air row keeps that row (case 1)."""
    d = row_to_design(floating_stop_row()).design
    labels = [str(i) for i in range(1, 8)]
    source, placed = choose_stop(d, labels, None, [], None, "3", 1.0)
    assert (source, placed) == ("table plane", ("plane", 2, 0.0))
    # a bare number on a lens surface is a gap, not a plane
    source, placed = choose_stop(d, labels, None, [], None, "2", 1.0)
    assert (source, placed[0]) == ("patent text", "gap")


def test_a_gap_too_thin_for_the_stop_falls_through():
    """An unusable gap is not a result: the next source is tried."""
    d = triplet_design()
    d.surfaces[GAP_A].thickness = 0.15
    rr = {"kind": "between", "between": ["2", "3"], "distance": None, "from": None}
    source, (kind, g, _) = pick(design=d, rr=rr, text="between 4 and 5")
    assert (source, g) == ("patent text", GAP_B)
    d.surfaces[GAP_B].thickness = 0.15
    assert pick(design=d, rr=rr, text="between 4 and 5", cls="double-gauss") is None


# ----- the whole optimize pass -----


def test_table_plane_stop_is_kept_and_not_moved(fast):
    """The table's plane stays; source and gap are recorded in the written row."""
    rep = run(floating_stop_row())
    assert rep["kept"], rep
    assert rep["stop_source"] == "table plane"
    assert rep["stop_label"] == "3"
    out = rep["row"]
    assert out["stabilised"]["stop_source"] == "table plane"
    assert out["stabilised"]["stop_gap"] == ["2", "4"]
    assert assert_plane_stop(out) == 2


def test_reread_places_a_plane_row_with_a_scaled_distance(fast):
    """A re-read inserts a labelled plane row at the scaled printed distance."""
    row = tri_row()
    row["scaled"] = {"factor": 2.0, "reason": "test"}
    rep = run(row, stop_reread=reread("between", between=["2", "3"], distance_mm="1.5"))
    assert rep["kept"], rep
    assert rep["stop_source"] == "stop reread"
    assert rep["stop_gap"] == ["2", "3"]
    assert rep["stop_distance_mm"] == 3.0  # 1.5 mm printed x the row's scale 2
    out = rep["row"]
    assert out["stabilised"]["stop_gap"] == ["2", "3"]
    assert out["stabilised"]["stop_distance_mm"] == 3.0
    k = assert_plane_stop(out)
    assert k == 2
    d = row_to_design(out).design
    # total track and the glass are as the table had them; the gap was split
    assert d.surfaces[1].thickness == 3.0
    assert d.surfaces[2].thickness == pytest.approx(T_A - 3.0)
    assert out["surfaces"][3]["label_in_patent"] == "stop"  # no clash with a number
    # an untouched copy of the printed table is kept
    assert [s["label_in_patent"] for s in out["as_printed"][1:]] == LABELS


def test_text_hint_places_a_plane_row(fast):
    """A printed 'between' puts the plane at the middle of that gap."""
    row = tri_row()
    row["stop_as_printed"] = "between 4 and 5"
    rep = run(row)
    assert rep["kept"], rep
    assert rep["stop_source"] == "patent text"
    assert rep["stop_gap"] == ["4", "5"]
    assert rep["stop_distance_mm"] == pytest.approx(T_B / 2)
    assert assert_plane_stop(rep["row"]) == 4


def test_reread_beats_the_text_in_the_pipeline(fast):
    """The pass takes the re-read over the text hint."""
    row = tri_row()
    row["stop_as_printed"] = "between 4 and 5"
    rep = run(row, stop_reread=reread("at_surface", surface="2"))
    assert rep["stop_source"] == "stop reread"
    assert rep["stop_gap"] == ["2", "3"]
    assert rep["stop_distance_mm"] == pytest.approx(0.1)


def test_unagreed_reread_is_not_used(fast):
    """A re-read the two readings did not agree on is ignored."""
    row = tri_row()
    row["stop_as_printed"] = "between 4 and 5"
    rep = run(row, stop_reread=reread("at_surface", agreed=False, surface="2"))
    assert rep["stop_source"] == "patent text"


def test_double_gauss_class_rule_lands_in_the_largest_air_gap(fast):
    """Class rule: midpoint of the largest internal air gap, no uncertainty flag."""
    rep = run(tri_row("double-gauss"))
    assert rep["kept"], rep
    assert rep["stop_source"] == "class rule"
    assert rep["stop_gap"] == ["2", "3"]  # the 6.0 mm gap, not the 4.75 mm one
    assert rep["stop_distance_mm"] == pytest.approx(T_A / 2)
    assert assert_plane_stop(rep["row"]) == 2
    assert not any("uncertain" in f for f in rep["flags"])


def test_plane_scan_is_the_last_resort_and_flagged(fast):
    """The plane scan sets the uncertain flag and the plane scan source."""
    rep = run(tri_row())
    assert rep["kept"], rep
    assert rep["stop_source"] == "plane scan"
    assert "stop: uncertain (plane scan)" in rep["flags"]
    assert "stop: uncertain (plane scan)" in rep["row"]["stabilised"]["flags"]
    # one finite candidate per air gap, keyed by the gap's front surface
    assert sorted(rep["scan"]) == ["2", "4"]
    best = min(rep["scan"], key=lambda k: rep["scan"][k])
    assert rep["stop_gap"][0] == best
    assert rep["stop_distance_mm"] == pytest.approx(
        {"2": T_A, "4": T_B}[best] / 2, abs=1e-6
    )
    assert assert_plane_stop(rep["row"]) > 0


def test_a_lens_with_no_air_gap_keeps_the_stop_on_its_first_surface():
    """Nothing stated and no gap: no plane, no stop gap; the stop is surface 1.
    Both modes; optimize mode runs the real polish and keeps the row."""
    printed = singlet()
    for rep in (stabilise_row(singlet(), rings=4, gate=1e9), run(singlet())):
        assert rep["kept"], rep
        assert rep["stop_source"] == "first lens surface (no gap)"
        assert rep["stop_label"] == "1"
        assert rep["stop_gap"] is None and rep["stop_distance_mm"] is None
        out = rep["row"]
        assert out["stabilised"]["stop_source"] == "first lens surface (no gap)"
        assert out["stabilised"]["stop_gap"] is None
        d = row_to_design(out).design
        assert len(d.surfaces) == len(row_to_design(printed).design.surfaces)
        assert d.stop_index == 0
        assert not is_plane_stop_row(d, 0)  # the lens surface itself
        assert len(out["surfaces"]) == len(printed["surfaces"])  # nothing inserted


def test_a_stated_stop_beats_the_first_surface_rule(fast):
    """A re-read behind the lens (no gap needed) wins over the no-gap rule."""
    rr = {
        "TEST-singlet": {
            "A": {"stop_kind": "between", "between": ["2", "image plane"]},
            "agreed": True,
        }
    }
    rep = run(singlet(), stop_reread=rr)  # unpolished: dropped as not buildable
    assert rep["stop_source"] == "stop reread"
    assert rep["reason"] == "not buildable after stabilise"


def test_default_mode_places_the_stop_the_same_way(fast):
    """Default stabilise no longer scans lens surfaces: the plane rules apply."""
    row = tri_row("double-gauss")
    rep = stabilise_row(row, rings=4, gate=1e9)
    assert rep["kept"], rep
    assert rep["stop_source"] == "class rule"
    assert rep["stop_gap"] == ["2", "3"]
    assert assert_plane_stop(rep["row"]) == 2
    assert "optimize" not in rep  # still no re-optimization of the lens
    rep = stabilise_row(singlet(), rings=4, gate=1e9)
    assert rep["stop_source"] == "first lens surface (no gap)"


# Measured 224s (full run, 6 workers); limit about 3x. Method: see conftest.py.
@pytest.mark.timeout(700, method="thread")
def test_stop_is_never_a_lens_surface_in_any_optimize_fixture(fast):
    """The property: for every fixture row, radius inf and air both sides."""
    stale = tri_row()
    stale["surfaces"][4]["is_stop"] = True  # a lens surface marked by a scan
    stale["stabilised"] = {"stop_source": "scan", "stop_label": "4"}
    rows = [
        floating_stop_row(),
        tri_row(),
        tri_row("double-gauss"),
        stale,
    ]
    for row in rows:
        rep = run(row)
        assert rep["kept"], rep
        assert_plane_stop(rep["row"])
    # a table stop marked on a glass surface is not a plane stop: not kept there
    assert run(stale)["stop_source"] == "plane scan"


# ----- the polish -----


def test_both_parts_of_the_gap_are_air_variables_and_the_plane_has_no_radius(
    monkeypatch,
):
    """Thickness variables (0.1 floor) on the gap's front and on the plane."""
    from optiland.optimization import OptimizationProblem

    seen: list[tuple[str, dict]] = []
    add = OptimizationProblem.add_variable

    def spy(self, optic, kind, *a, **kw):
        seen.append((kind, kw))
        return add(self, optic, kind, *a, **kw)

    monkeypatch.setattr(OptimizationProblem, "add_variable", spy)
    d = insert_stop_plane(triplet_design(), GAP_A, 2.0)  # plane = lens surface 2
    cfg = PolishConfig(edge_limits=True, center_min_air=0.1, vary_glass_thickness=True)
    scoring._build_problem(d, 50.0, cfg, scoring.limits_from(d, cfg))
    first = 1  # the object row
    radii = [kw["surface_number"] for k, kw in seen if k == "radius"]
    assert first + 2 not in radii  # the plane is never curved
    assert radii == [first + i for i in (0, 1, 3, 4, 5, 6)]
    floors = {kw["surface_number"]: kw["min_val"] for k, kw in seen if k == "thickness"}
    assert floors[first + GAP_A] == 0.1  # the front part
    assert floors[first + 2] == 0.1  # the plane's own thickness (the rear part)


# ----- the CLI and the plumbing -----


def test_cli_passes_the_reread_path_only_when_given(tmp_path, monkeypatch):
    """--stop-reread reaches stabilise_dir; without it nothing extra does."""
    seen = {}

    def fake(data, out, jobs, gate, rings, vignetting, **kw):
        seen.clear()
        seen.update(kw)
        return []

    monkeypatch.setattr(stabilise, "stabilise_dir", fake)
    stabilise.main([str(tmp_path), str(tmp_path / "o"), "--optimize"])
    assert "stop_reread" not in seen
    stabilise.main(
        [str(tmp_path), str(tmp_path / "o"), "--optimize", "--stop-reread", "x.json"]
    )
    assert seen["stop_reread"] == "x.json"


def test_stabilise_dir_gives_each_row_its_own_reread_entry(tmp_path, monkeypatch):
    """Each row gets only its own re-read entry (positional, after max_rounds)."""
    src = tmp_path / "in" / "x"
    src.mkdir(parents=True)
    a, b = tri_row(), tri_row()
    a["id"], b["id"] = "A", "B"
    # The rows must be different designs: identical ones are deduplicated.
    b["surfaces"][1]["radius"] = "22.02"
    (src / "x.jsonl").write_text(json.dumps(a) + "\n" + json.dumps(b) + "\n")
    path = tmp_path / "rr.json"
    entry = {"A": {"stop_kind": "at_surface", "surface": "2"}, "agreed": True}
    path.write_text(json.dumps({"A": entry, "Z": entry}))
    got = {}

    def fake(row, *args):
        got[row["id"]] = args
        return {"id": row["id"], "kept": False, "reason": "stub"}

    monkeypatch.setattr(stabilise, "stabilise_row", fake)
    stabilise.stabilise_dir(
        tmp_path / "in", tmp_path / "out", optimize=True, stop_reread=path
    )
    assert got["A"][-1] == {"A": entry}
    assert got["B"][-1] is None
    assert got["A"][3:6] == (None, True, None)  # max_rounds default is None now


# ----- clear rims from every scored field -----


def _old_rim(optic, design, v):
    """The rims the full-field-only rule derived."""
    first = max(len(design.object_medium), 1)
    rays = ((0.0, 1.0), (1.0, v), (1.0, -v), (1.0, 0.0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        traced = [raydata._ray(optic, hy, py)[0] for hy, py in rays]
    heights = raydata._max_heights(traced, math.nan)
    return heights[first : first + len(design.surfaces)]


def test_clear_apertures_use_the_07_field_rim_rays():
    """At 30 deg the full-field lower rim ray cannot be aimed (vignetted), so
    the full-field-only rule under-sizes the rims of the beam the 0.7 field
    carries: the new rims are never smaller and larger on some surface."""
    d = _design(30.0)
    optic = to_optic(d)
    old = _old_rim(optic, d, 0.7)
    new = raydata.clear_apertures(d, 0.7, optic)
    assert len(new) == len(old)
    assert all(n >= o - 1e-12 for n, o in zip(new, old, strict=True))
    assert any(n > o + 1e-6 for n, o in zip(new, old, strict=True))


def test_clear_apertures_trace_the_rule_rays_at_every_scored_field(monkeypatch):
    """Marginal rays at pupil +-1; at each scored field above the axis the rim
    rays at +-vignetting and the chief ray; nothing else."""
    d = _design(14.0)
    optic = to_optic(d)
    asked = []
    orig = raydata._ray

    def spy(o, hy, py):
        asked.append((hy, py))
        return orig(o, hy, py)

    monkeypatch.setattr(raydata, "_ray", spy)
    raydata.clear_apertures(d, 0.6, optic)
    want = {(0.0, 1.0), (0.0, -1.0)}
    for hy in to_optiland.FIELD_POINTS:
        if hy > 0.0:
            want |= {(hy, 0.6), (hy, -0.6), (hy, 0.0)}
    assert sorted(asked) == sorted(want)
    assert {hy for hy, _ in asked} == set(to_optiland.FIELD_POINTS)


def test_aperture_margin_is_the_original_tiny_slack():
    """The clipping margin is back at 1e-6."""
    assert to_optiland.APERTURE_MARGIN == 1e-6


# ----- amendment: a stated stop wins; objectives get an external stop -----
# Owner, 2026-12-14: "put a a stop at the back not on the glass. the diea is that
# external stop (input hole of objective body). lEt it floow to be like stop s1
# s2 etc...."; "correct but i also clearifty that if the patent or drawing having
# stop inside put it inside".


def micro_row(stated: str | None = None) -> dict:
    """Two air-spaced elements as a microscope-dry row, null last thickness."""
    from test_stabilise import AIR
    from test_stabilise_audit_fixes import microscope_singlet
    from test_stabilise_optimize import BK7

    row = microscope_singlet()
    row["surfaces"][3]["thickness"] = "2.0"  # lens surface 2: air gap 2.0 mm
    row["surfaces"] += [
        {"label_in_patent": "3", "radius": "60.0", "thickness": "2.5", "material": BK7},
        {"label_in_patent": "4", "radius": "-60.0", "thickness": None, "material": AIR},
    ]
    if stated:
        row["stop_as_printed"] = stated
    return row


def test_external_stop_is_a_surface_of_its_own_behind_the_last_lens():
    """insert_external_stop: flat air plane after the last lens, EFL unchanged."""
    d = row_to_design(micro_row()).design
    efl = objective_efl(d)
    e = insert_stop_plane_behind(d, 0.0)
    assert len(e.surfaces) == len(d.surfaces) + 1
    assert e.surfaces[-1].is_stop and math.isinf(e.surfaces[-1].radius)
    assert e.surfaces[-1].glass is None
    assert e.surfaces[-2].thickness == 0.1  # floored, never on the glass
    assert [s.is_stop for s in e.surfaces].count(True) == 1
    assert objective_efl(e) == pytest.approx(efl, abs=1e-9)
    assert insert_stop_plane_behind(d, 50.0).surfaces[-2].thickness == 50.0  # no cap
    glass_last = triplet_design()
    glass_last.surfaces[-1].glass = triplet_design().surfaces[0].glass
    with pytest.raises(ValueError, match="followed by air"):
        insert_stop_plane_behind(glass_last)


def test_microscope_without_a_stated_stop_gets_an_external_plane(fast):
    """Class rule: plane 0.1 mm behind the last lens, null last thickness kept."""
    row = micro_row()
    assert row_to_design(row).design.spec.image_at_infinity
    rep = run(row)
    assert rep["kept"], rep
    assert rep["stop_source"] == "class rule (external, behind last lens)"
    assert rep["stop_gap"] == ["4", "image"]
    assert rep["stop_distance_mm"] == 0.1
    out = rep["row"]
    assert out["stabilised"]["stop_source"] == rep["stop_source"]
    k = assert_plane_stop_last(out)
    assert out["surfaces"][-1]["thickness"] is None  # to the tube lens, untouched
    assert out["surfaces"][-2]["thickness"] == pytest.approx(0.1)
    assert out["surfaces"][-1]["label_in_patent"] == "stop"
    again = row_to_design(out).design
    assert again.spec.image_at_infinity and again.surfaces[-1].thickness == 10.0
    assert again.stop_index == k


def assert_plane_stop_last(row: dict) -> int:
    """The written row's stop is its last surface, flat with air either side."""
    k = assert_plane_stop(row)
    assert k == len(row_to_design(row).design.surfaces) - 1
    return k


def test_external_rule_is_for_objectives_only_and_stated_beats_it():
    """The external rule is for objectives; a stated stop beats it; no gap needed."""
    d = row_to_design(micro_row()).design
    labels = ["1", "2", "3", "4"]
    got = choose_stop(d, labels, "microscope-immersion", [], None, None)
    assert got == (
        "class rule (external, behind last lens)",
        ("behind", 3, 0.1),
    )
    assert choose_stop(d, labels, "camera-prime", [], None, None) is None
    # a stated stop inside wins over the class rule
    source, (kind, g, _) = choose_stop(
        d, labels, "microscope-dry", [], None, "between 2 and 3"
    )
    assert (source, kind, g) == ("patent text", "gap", 1)
    # the rule does not need an internal gap
    single = row_to_design(micro_row()).design
    single.surfaces = single.surfaces[:2]
    assert choose_stop(single, ["1", "2"], "microscope-dry", [], None, None)[1][0] == (
        "behind"
    )


def test_microscope_with_a_stated_inside_stop_keeps_it_inside(fast):
    """A stated stop inside an objective stays inside (patent text)."""
    rep = run(micro_row("between 2 and 3"))
    assert rep["kept"], rep
    assert rep["stop_source"] == "patent text"
    assert rep["stop_gap"] == ["2", "3"]
    k = assert_plane_stop(rep["row"])
    d = row_to_design(rep["row"]).design
    assert k == 2 and k < len(d.surfaces) - 1  # inside, not the last surface
    assert rep["row"]["surfaces"][-1]["thickness"] is None


def test_between_k_and_image_plane_lands_behind_the_lens(fast):
    """A re-read 'between 6 and image plane': 0.1 mm if no distance, else the
    printed one (scaled, not capped by the infinity placeholder)."""
    rr = reread("between", between=["6", "image plane"])
    rep = run(tri_row(), stop_reread=rr)
    assert rep["kept"], rep
    assert (rep["stop_source"], rep["stop_gap"]) == ("stop reread", ["6", "image"])
    assert rep["stop_distance_mm"] == 0.1
    assert assert_plane_stop_last(rep["row"])
    row = tri_row()
    row["scaled"] = {"factor": 2.0, "reason": "test"}
    rr = reread("between", between=["6", "IMG"], distance_mm="3")
    rep = run(row, stop_reread=rr)
    assert rep["stop_distance_mm"] == 6.0
    # the text hint reads the same way
    row = tri_row()
    row["stop_as_printed"] = "between 6 and image plane"
    rep = run(row)
    assert (rep["stop_source"], rep["stop_gap"]) == ("patent text", ["6", "image"])


def test_image_side_readings_resolve_behind_without_a_cap():
    """Image-side readings default to 0.1 mm and have no rear cap."""
    d = triplet_design()
    d.surfaces[-1].thickness = 10.0  # the infinity placeholder
    base = {"kind": "between", "between": ["6", "image plane"], "from": None}
    assert resolve_stop_reading(d, LABELS, dict(base, distance=None)) == (
        "behind",
        5,
        0.1,
    )
    far = resolve_stop_reading(d, LABELS, dict(base, distance=50.0), scale=2.0)
    assert far == ("behind", 5, 100.0)
    near = resolve_stop_reading(d, LABELS, dict(base, distance=0.01))
    assert near == ("behind", 5, 0.1)
    # from surface 5 to the image spans two air gaps: ambiguous
    wide = dict(base, between=["4", "image"], distance=None)
    assert resolve_stop_reading(d, LABELS, wide) is None
    assert parse_stop_reading("between 6 and image plane", LABELS) == dict(
        base, between=["6", "image"], distance=None
    )
    assert parse_stop_reading("3.72 behind surface No. 4", LABELS)["between"] == [
        "4",
        "5",
    ]
    assert parse_stop_reading("5.8 ahead of surface 5", LABELS)["between"] == ["4", "5"]


def test_unmarked_flat_row_named_by_the_reread_is_the_stop(fast):
    """The re-read's table_row names a flat air-air row the table did not mark."""
    row = floating_stop_row()
    row.pop("stop_as_printed")
    assert not any(s.get("is_stop") for s in row["surfaces"])
    rep = run(row, stop_reread=reread("table_row", surface="3"))
    assert rep["kept"], rep
    assert (rep["stop_source"], rep["stop_label"]) == ("table plane", "3")
    assert assert_plane_stop(rep["row"]) == 2
    # and the label is matched the way the re-read prints it
    rep = run(row, stop_reread=reread("table_row", surface="S3"))
    assert rep["stop_label"] == "3"


def test_external_gap_is_a_floored_variable_with_an_edge_operand(monkeypatch):
    """The gap between the last lens and the stop floats: thickness variable with
    the 0.1 floor, and an edge-thickness operand like any internal air gap."""
    from optiland.optimization import OptimizationProblem

    vars_, ops = [], []
    add_v, add_o = OptimizationProblem.add_variable, OptimizationProblem.add_operand

    def v(self, optic, kind, *a, **kw):
        vars_.append((kind, kw))
        return add_v(self, optic, kind, *a, **kw)

    def o(self, name, *a, **kw):
        ops.append((name, kw))
        return add_o(self, name, *a, **kw)

    monkeypatch.setattr(OptimizationProblem, "add_variable", v)
    monkeypatch.setattr(OptimizationProblem, "add_operand", o)
    d = insert_stop_plane_behind(row_to_design(micro_row()).design)
    cfg = PolishConfig(edge_limits=True, center_min_air=0.1, vary_glass_thickness=True)
    scoring._build_problem(d, 50.0, cfg, scoring.limits_from(d, cfg))
    last_lens = max(len(d.object_medium), 1) + len(d.surfaces) - 2
    floors = {
        kw["surface_number"]: kw["min_val"] for k, kw in vars_ if k == "thickness"
    }
    assert floors[last_lens] == 0.1
    assert last_lens + 1 not in floors or floors[last_lens + 1] == 0.0  # image side
    edges = [n for n, _ in ops if n in ("edge_thickness", "optivibe_edge_own_rim")]
    assert len(edges) == len(d.surfaces) - 1  # every gap but the last one


def test_stop_row_labels_the_tables_use_are_recognised():
    """A flat air row labelled "(St)" or "Diaphragm" is the table's stop without
    any re-read."""
    for label in ("3(St)", "3 (Diaphragm)", "3絞"):
        row = floating_stop_row()
        row.pop("stop_as_printed")
        row["surfaces"][3]["label_in_patent"] = label
        rep = stabilise_row(row, rings=4, gate=1e9)
        assert rep["stop_source"] == "table plane", label
        assert rep["stop_label"] == label
