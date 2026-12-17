"""Tests: stop source order with the patent drawing; objective fallback at the
back focal point; the initial plane clear of the lens rims.

Owner, 2026-12-15: "for clear stop locations with objective we put them at the
stop location base on patent"; "always let the stop float again only exception
is singlet"; "agy need to ID the chief ray in drawing to id the stop location";
"all the chief-ray based location are better".
"""

from __future__ import annotations

import json
import math

import pytest
from optivibe_gym import stabilise
from optivibe_gym.design import Design, Glass, Surface
from optivibe_gym.patent_loader import row_to_design
from optivibe_gym.stabilise import (
    CENTER_MIN_AIR_MM,
    SRC_BFP,
    SRC_CHIEF,
    SRC_DRAWN,
    SRC_EXTERNAL,
    back_focal_placement,
    choose_stop,
    clear_of_rims,
    reread_reading,
)
from test_floating_stop import LABELS, fast, run, tri_row, triplet_design  # noqa: F401

N = Glass(n=1.5, v=60.0)


def between(a: str, b: str) -> dict:
    """A drawn / chief-ray reading: the gap between two surfaces, midpoint."""
    return {"kind": "between", "between": [a, b], "distance": None, "from": None}


def vision(source: str, a: str, b: str, agreed: bool = True) -> dict:
    """A one-row stop-vision file content in the ``stop_reread.py`` format."""
    return {
        "TEST-triplet": {
            "agreed": agreed,
            "source": source,
            "A": {"stop_kind": "between", "between": [a, b], "distance_mm": None},
        }
    }


# ----- order of the sources -----


def test_drawn_loses_to_the_text_and_to_the_reread():
    """Text and the agy re-read beat a drawn stop; a drawn stop beats nothing."""
    drawn = between("4", "5")  # gap 3
    got = choose_stop(
        triplet_design(), LABELS, None, [], None, "between 2 and 3", 1.0, drawn=drawn
    )
    assert got[0] == "patent text" and got[1][1] == 1
    rr = between("2", "3")
    got = choose_stop(triplet_design(), LABELS, None, [], rr, None, 1.0, drawn=drawn)
    assert got[0] == "stop reread" and got[1][1] == 1
    got = choose_stop(triplet_design(), LABELS, None, [], None, None, 1.0, drawn=drawn)
    assert got[0] == SRC_DRAWN and got[1][1] == 3


def test_chief_loses_to_drawn_and_wins_over_the_class_rule():
    """Drawn beats chief ray; chief ray beats the class rule."""
    drawn, chief = between("4", "5"), between("2", "3")
    got = choose_stop(
        triplet_design(),
        LABELS,
        "double-gauss",
        [],
        None,
        None,
        1.0,
        drawn=drawn,
        chief=chief,
    )
    assert (got[0], got[1][1]) == (SRC_DRAWN, 3)
    got = choose_stop(
        triplet_design(), LABELS, "double-gauss", [], None, None, 1.0, chief=chief
    )
    assert (got[0], got[1][1]) == (SRC_CHIEF, 1)
    # an unusable drawn reading falls through to the chief ray
    wide = between("2", "5")  # spans two air gaps: ambiguous
    got = choose_stop(
        triplet_design(), LABELS, None, [], None, None, 1.0, drawn=wide, chief=chief
    )
    assert got[0] == SRC_CHIEF


def test_each_new_label_is_in_the_report(fast):  # noqa: F811
    """stabilise_row reports the drawn / chief-ray label, picked by ``source``."""
    for source, label, gap in (
        ("drawn stop", SRC_DRAWN, ["4", "5"]),
        ("chief ray", SRC_CHIEF, ["2", "3"]),
    ):
        rep = run(tri_row(), stop_vision=vision(source, *gap))
        assert rep["kept"], rep
        assert rep["stop_source"] == label
        assert rep["row"]["stabilised"]["stop_source"] == label
    # drawn wins over chief when both exist is a choose_stop matter; an entry
    # with another source, or one that is not agreed, is not used.
    for bad in (
        vision("guess", "2", "3"),
        vision("drawn stop", "2", "3", agreed=False),
    ):
        rep = run(tri_row(), stop_vision=bad)
        assert rep["stop_source"] not in (SRC_DRAWN, SRC_CHIEF)


def test_labels_are_the_documented_strings():
    """The report labels the docs and the pipeline read."""
    assert SRC_DRAWN == "patent drawing (stop)"
    assert SRC_CHIEF == "patent drawing (chief ray)"
    assert SRC_BFP == "class rule (back focal point)"


def test_image_in_a_drawn_entry_is_the_behind_the_last_lens_placement():
    """US4213674-shaped: a drawn stop between the last surface and the image."""
    d = Design(
        spec=triplet_design().spec,
        surfaces=[
            Surface(radius=20.0, thickness=3.0, glass=N),
            Surface(radius=-20.0, thickness=4.0),
            Surface(radius=30.0, thickness=3.0, glass=N),
            Surface(radius=-30.0, thickness=20.0),
        ],
    )
    labels = ["1", "2", "3", "7"]
    entry = {
        "x": {
            "agreed": True,
            "A": {
                "stop_kind": "between",
                "between": ["7", "image"],
                "distance_mm": None,
            },
        }
    }
    got = choose_stop(
        d, labels, None, [], None, None, 1.0, drawn=reread_reading(entry, "x")
    )
    assert got == (SRC_DRAWN, ("behind", 3, CENTER_MIN_AIR_MM))


# ----- the back focal point of an objective -----
# Patent order, a chief ray parallel to the axis at the specimen. A flat face
# does not bend a parallel ray; R = +10 into n = 1.5: u = -(0.5 / 10) / 1.5 =
# -1/30; leaving the 1 mm glass through a flat face: u = -0.05, y = 29/30, so
# the ray crosses the axis 19.3333 mm behind that face.

Y_AFTER_L1 = 29.0 / 30.0
CROSS = Y_AFTER_L1 / 0.05  # 19.3333 mm behind the first lens's back face


def lens1() -> list[Surface]:
    """A convex-flat lens, then a long air gap."""
    return [
        Surface(radius=10.0, thickness=1.0, glass=N),
        Surface(radius=math.inf, thickness=30.0),  # air gap 1, long
    ]


def obj(surfaces: list[Surface]) -> Design:
    """A patent-order design from surfaces."""
    return Design(spec=triplet_design().spec, surfaces=surfaces)


def test_bfp_point_in_air_goes_into_that_gap_at_the_point():
    """The point is in the air gap after surface 1: the plane starts there."""
    d = obj(
        lens1()
        + [
            Surface(radius=math.inf, thickness=2.0, glass=N),
            Surface(radius=math.inf, thickness=5.0),
        ]
    )
    got = choose_stop(
        d, ["1", "2", "3", "4"], "microscope-dry", [], None, None, bfp=True
    )
    assert got[0] == SRC_BFP
    kind, g, dist = got[1]
    assert (kind, g) == ("gap", 1)
    assert dist == pytest.approx(CROSS, abs=1e-9)  # hand-computed 19.3333 mm


def test_bfp_point_in_glass_uses_the_nearest_gap_not_the_first():
    """The point is in thick glass: the nearest usable gap, not the first one.

    z of the faces: 0 (R10), 1 (flat, air 5 mm), 6 (flat, glass 30 mm), 36
    (flat, air 0.15 mm: too thin), 36.15 (flat, glass 2), 38.15 (flat, air 4),
    42.15 (flat, glass 2). After the 5 mm gap y = 29/30 - 0.25 = 0.68333; in
    the glass u = -0.05 / 1.5 = -1/30, so the point is 20.5 mm into the glass:
    z = 26.5. Distances: gap 1 (z 1..6) 20.5; thin gap (z 36..36.15) 9.5
    (unusable); gap 5 (z 38.15..42.15) 11.65. So gap 5, at its front (0).
    """
    d = obj(
        [
            Surface(radius=10.0, thickness=1.0, glass=N),
            Surface(radius=math.inf, thickness=5.0),
            Surface(radius=math.inf, thickness=30.0, glass=N),
            Surface(radius=math.inf, thickness=0.15),
            Surface(radius=math.inf, thickness=2.0, glass=N),
            Surface(radius=math.inf, thickness=4.0),
            Surface(radius=math.inf, thickness=2.0, glass=N),
            Surface(radius=math.inf, thickness=10.0),
        ]
    )
    assert back_focal_placement(d) == ("gap", 5, 0.0)
    got = choose_stop(
        d,
        [str(i) for i in range(1, 9)],
        "microscope-immersion",
        [],
        None,
        None,
        bfp=True,
    )
    assert got == (SRC_BFP, ("gap", 5, 0.0))


def test_bfp_point_behind_the_last_lens_is_the_external_stop_at_that_distance():
    """No crossing inside the lens: external stop, distance = the focal point's.

    A flat 10 mm air lead-in (a flat face in air does not bend the parallel ray)
    makes the lens 11 mm long, so the point 19.33 mm behind is 1.76 lens lengths
    away, inside the 10-length afocal limit.
    """
    d = obj(
        [
            Surface(radius=math.inf, thickness=10.0),
            Surface(radius=10.0, thickness=1.0, glass=N),
            Surface(radius=math.inf, thickness=12.0),
        ]
    )
    got = choose_stop(d, ["0", "1", "2"], "microscope-dry", [], None, None, bfp=True)
    assert got[0] == SRC_BFP and got[1][:2] == ("behind", 2)
    assert got[1][2] == pytest.approx(CROSS, abs=1e-9)


def test_bfp_off_or_untraceable_keeps_the_old_external_stop():
    """Without ``bfp`` (not specimen first) or with no crossing: the old rule."""
    d = obj(
        [
            Surface(radius=10.0, thickness=1.0, glass=N),
            Surface(radius=math.inf, thickness=12.0),
        ]
    )
    assert (
        choose_stop(d, ["1", "2"], "microscope-dry", [], None, None)[0] == SRC_EXTERNAL
    )
    flat = obj(
        [
            Surface(radius=math.inf, thickness=1.0, glass=N),
            Surface(radius=math.inf, thickness=12.0),
        ]
    )  # the parallel ray never crosses
    assert back_focal_placement(flat) is None
    got = choose_stop(flat, ["1", "2"], "microscope-dry", [], None, None, bfp=True)
    assert got == (SRC_EXTERNAL, ("behind", 1, CENTER_MIN_AIR_MM))
    assert choose_stop(d, ["1", "2"], "camera-prime", [], None, None, bfp=True) is None


# ----- the initial plane clear of the lens rims -----
# R = +10 with a 4 mm semi-diameter: sag 10 - sqrt(84) = 0.83485 mm.

SAG4 = 10.0 - math.sqrt(84.0)


def rim_design(gap_mm: float, back_r: float = math.inf) -> Design:
    """Flat glass, a convex R=10 face (rim 4), a gap, a face with rim 4, glass."""
    return obj(
        [
            Surface(radius=math.inf, thickness=2.0, glass=N),
            Surface(radius=10.0, thickness=gap_mm, semi_diameter=4.0),
            Surface(radius=back_r, thickness=2.0, glass=N, semi_diameter=4.0),
            Surface(radius=math.inf, thickness=10.0),
        ]
    )


def test_rim_pokes_past_the_vertex_rule_position_so_the_plane_starts_clear():
    """Front neighbour convex: its rim is 0.835 mm into the gap."""
    d = rim_design(5.0)
    dist, ok = clear_of_rims(d, 1, CENTER_MIN_AIR_MM, 0.7)
    assert ok
    assert dist == pytest.approx(SAG4 + CENTER_MIN_AIR_MM, abs=1e-9)
    # already clear: untouched
    assert clear_of_rims(d, 1, 3.0, 0.7) == (3.0, True)


def test_rear_concave_rim_limits_from_the_back():
    """Back neighbour concave (R -10, rim sag -0.835): the plane stays in front."""
    d = rim_design(5.0, back_r=-10.0)
    dist, ok = clear_of_rims(d, 1, 4.95, 0.7)
    assert ok
    assert dist == pytest.approx(5.0 - SAG4 - CENTER_MIN_AIR_MM, abs=1e-9)


def test_behind_the_last_lens_uses_the_front_rim():
    """US5798869-ex1 shaped: a stop 0.1 mm behind a lens whose rim pokes past it."""
    d = obj(
        [
            Surface(radius=math.inf, thickness=2.0, glass=N),
            Surface(radius=10.0, thickness=20.0, semi_diameter=4.0),
        ]
    )
    dist, ok = clear_of_rims(d, 1, CENTER_MIN_AIR_MM, 0.7, behind=True)
    assert ok and dist == pytest.approx(SAG4 + CENTER_MIN_AIR_MM, abs=1e-9)


def test_gap_too_thin_for_both_rims_is_flagged_not_dropped():
    """clear_of_rims reports it; the row keeps the vertex-rule plane and a flag."""
    d = rim_design(1.0)  # needs >= 0.935 in front but at most 0.9 from the vertex rule
    dist, ok = clear_of_rims(d, 1, CENTER_MIN_AIR_MM, 0.7)
    assert not ok and dist == pytest.approx(CENTER_MIN_AIR_MM)
    # in a row: the triplet's lens surface 4 (R 20.29, air 4.75 mm after it) gets
    # a 20 mm printed rim whose sag is far more than the gap; the plane stays
    # where the vertex rule puts it, the row is flagged and NOT dropped.
    row = tri_row()
    row["surfaces"][4]["semi_diameter"] = "20.0"
    row["surfaces"][5]["semi_diameter"] = "20.0"
    flags: list[str] = []
    placed = stabilise._place_stop_plane(
        row,
        row_to_design(row).design,
        "eyepiece",
        [],
        flags,
        "TEST-triplet",
        4,
        0.7,
        {
            "TEST-triplet": {
                "agreed": True,
                "A": {"stop_kind": "between", "between": ["4", "5"]},
            }
        },
    )
    assert "drop" not in placed
    assert placed["source"] == "stop reread"
    assert "stop: plane cannot clear the lens rims" in flags
    assert placed["distance"] == pytest.approx(4.75041 / 2)  # the vertex rule: midpoint


def test_a_row_with_a_rim_in_the_way_starts_the_plane_clear(fast):  # noqa: F811
    """In a row: a stated 0.1 mm start moves out to clear a printed rim."""
    row = tri_row()
    row["surfaces"][4]["semi_diameter"] = "8.0"  # R 20.29 convex: sag 1.6 mm
    sag = 20.29192 - math.sqrt(20.29192**2 - 64.0)
    rep = run(
        row,
        stop_reread={
            "TEST-triplet": {
                "agreed": True,
                "A": {
                    "stop_kind": "between",
                    "between": ["4", "5"],
                    "distance_mm": "0.1",
                    "distance_from_surface": "4",
                },
            }
        },
    )
    assert rep["kept"], rep
    assert not any("cannot clear" in f for f in rep["flags"])
    assert rep["stop_distance_mm"] == pytest.approx(sag + CENTER_MIN_AIR_MM, abs=1e-6)


# ----- plumbing -----


def test_cli_passes_the_vision_path_only_when_given(tmp_path, monkeypatch):
    """--stop-vision reaches stabilise_dir; without it nothing extra does."""
    seen = {}

    def fake(data, out, jobs, gate, rings, vignetting, **kw):
        seen.clear()
        seen.update(kw)
        return []

    monkeypatch.setattr(stabilise, "stabilise_dir", fake)
    stabilise.main([str(tmp_path), str(tmp_path / "o"), "--optimize"])
    assert "stop_vision" not in seen
    stabilise.main(
        [str(tmp_path), str(tmp_path / "o"), "--optimize", "--stop-vision", "v.json"]
    )
    assert seen["stop_vision"] == "v.json"


def test_stabilise_dir_gives_each_row_its_own_vision_entry(tmp_path, monkeypatch):
    """Each row gets only its own stop-vision entry."""
    src = tmp_path / "in" / "x"
    src.mkdir(parents=True)
    a, b = tri_row(), tri_row()
    a["id"], b["id"] = "A", "B"
    # The rows must be different designs: identical ones are deduplicated.
    b["surfaces"][1]["radius"] = "22.02"
    (src / "x.jsonl").write_text(json.dumps(a) + "\n" + json.dumps(b) + "\n")
    entry = {
        "A": {"stop_kind": "between", "between": ["2", "3"]},
        "agreed": True,
        "source": "drawn stop",
    }
    path = tmp_path / "v.json"
    path.write_text(json.dumps({"A": entry, "Z": entry}))
    got = {}

    def fake(row, *args, **kw):
        got[row["id"]] = kw
        return {"id": row["id"], "kept": False, "reason": "stub"}

    monkeypatch.setattr(stabilise, "stabilise_row", fake)
    stabilise.stabilise_dir(
        tmp_path / "in", tmp_path / "out", optimize=True, stop_vision=path
    )
    assert got["A"]["stop_vision"] == {"A": entry}
    assert got["B"].get("stop_vision") is None
