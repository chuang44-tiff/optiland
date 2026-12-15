"""Tests: the fixes for the stop-order audit of commit 9000893d (2026-12-15).

Every expected value is hand-computed (the arithmetic is in each docstring) or
taken from the brief ``briefs/2026-12-15-stop-order-audit-fixes-brief.md``.
"""

from __future__ import annotations

import math
from dataclasses import replace

import pytest
from optivibe_gym import stabilise
from optivibe_gym.design import Design, Glass, Surface
from optivibe_gym.stabilise import (
    BFP_TELECENTRIC_FLAG_DEG,
    CENTER_MIN_AIR_MM,
    SRC_BFP,
    SRC_EXTERNAL,
    SRC_REREAD,
    SRC_TEXT,
    _bfp_record,
    _sag,
    back_focal_placement,
    chief_angle_deg,
    choose_stop,
    clear_of_rims,
    parse_stop_reading,
)
from test_floating_stop import fast, run, tri_row, triplet_design  # noqa: F401

N = Glass(n=1.5, v=60.0)


def obj(surfaces: list[Surface], **spec) -> Design:
    """A patent-order design from surfaces (spec fields replaced by ``spec``)."""
    return Design(
        spec=replace(triplet_design().spec, **spec), surfaces=surfaces, flags=[]
    )


def between(a: str, b: str) -> dict:
    """A drawn-stop reading: the gap between two surfaces, no distance."""
    return {"kind": "between", "between": [a, b], "distance": None, "from": None}


# ----- fix 1: "X mm behind surface N" for the last surface -----


def four_surfaces() -> Design:
    """Glass 2 mm, a 5 mm air gap (after surface 2), glass 2 mm, air to the image."""
    return obj(
        [
            Surface(radius=math.inf, thickness=2.0, glass=N),
            Surface(radius=math.inf, thickness=5.0),
            Surface(radius=math.inf, thickness=2.0, glass=N),
            Surface(radius=math.inf, thickness=10.0),
        ]
    )


def test_behind_the_last_surface_is_read_and_beats_a_drawn_stop():
    """Brief fix 1: text "1.5 mm behind surface 4" wins over a drawn stop at 2/3."""
    labels = ["1", "2", "3", "4"]
    assert parse_stop_reading("1.5 mm behind surface 4", labels) == {
        "kind": "between",
        "between": ["4", "image"],
        "distance": 1.5,
        "from": "4",
    }
    drawn = between("2", "3")
    got = choose_stop(
        four_surfaces(),
        labels,
        None,
        [],
        None,
        "1.5 mm behind surface 4",
        1.0,
        drawn=drawn,
    )
    assert got == (SRC_TEXT, ("behind", 3, 1.5))
    # the drawn stop alone: the 5 mm gap, midpoint
    alone = choose_stop(four_surfaces(), labels, None, [], None, None, 1.0, drawn=drawn)
    assert alone[1] == ("gap", 1, 2.5)
    # a printed distance is scaled with the row
    got = choose_stop(
        four_surfaces(), labels, None, [], None, "1.5 mm behind surface 4", 2.0
    )
    assert got == (SRC_TEXT, ("behind", 3, 3.0))


def test_in_front_of_the_first_surface_stays_unread():
    """Brief fix 1: the mirror case is left alone (no front-external placement)."""
    assert parse_stop_reading("1.5 mm in front of surface 1", ["1", "2"]) is None


# ----- fix 2: afocal objective -----


def test_afocal_objective_falls_back_to_the_external_stop_with_a_flag():
    """Codex input: R +10, t 3, n 1.5, then R +9 into air.

    u1 = -(0.5 / 10) / 1.5 = -1/30, y2 = 1 - 3/30 = 0.9; at R +9:
    u2 = (1.5 * -1/30 - 0.9 * (1 - 1.5) / 9) / 1 = -0.05 + 0.05 = 0. The ray
    leaves parallel: no focal point, whatever the round-off says.
    """
    d = obj(
        [
            Surface(radius=10.0, thickness=3.0, glass=N),
            Surface(radius=9.0, thickness=12.0),
        ]
    )
    assert back_focal_placement(d) is None
    flags: list[str] = []
    got = choose_stop(
        d, ["1", "2"], "microscope-dry", [], None, None, bfp=True, flags=flags
    )
    assert got == (SRC_EXTERNAL, ("behind", 1, CENTER_MIN_AIR_MM))
    assert flags == ["stop: back focal point at infinity (afocal)"]


def test_a_near_afocal_point_over_ten_lens_lengths_away_is_afocal():
    """u = -0.05, y = 29/30 behind a 1 mm lens: 19.33 mm = 19.3 lengths: afocal.

    The same ray behind an 11 mm long lens (1.76 lengths) is a real focal point
    and sets no flag.
    """
    short = obj(
        [
            Surface(radius=10.0, thickness=1.0, glass=N),
            Surface(radius=math.inf, thickness=12.0),
        ]
    )
    assert back_focal_placement(short) is None
    long_ = obj(
        [
            Surface(radius=math.inf, thickness=10.0),
            Surface(radius=10.0, thickness=1.0, glass=N),
            Surface(radius=math.inf, thickness=12.0),
        ]
    )
    flags: list[str] = []
    got = choose_stop(
        long_, ["0", "1", "2"], "microscope-dry", [], None, None, bfp=True, flags=flags
    )
    assert got[0] == SRC_BFP and flags == []


# ----- fix 3: rim clearance after the move -----


def rim_stub(monkeypatch, rim_of_call):
    """Make the traced aperture of the last lens surface depend on the plane."""
    calls: list[float] = []

    def fake(trial, vignetting):
        calls.append(trial.surfaces[1].thickness)  # the plane's distance
        return [None, rim_of_call(len(calls) - 1, trial.surfaces[1].thickness)]

    monkeypatch.setattr(stabilise, "_apertures", fake)
    return calls


def external_design() -> Design:
    """Flat glass, then R +10 with no printed semi-diameter, then air."""
    return obj(
        [
            Surface(radius=math.inf, thickness=2.0, glass=N),
            Surface(radius=10.0, thickness=20.0),
        ]
    )


def test_rim_that_grows_with_the_plane_is_rechecked_and_settles(monkeypatch):
    """Codex input: rim 4.0 at the 0.1 mm start, 4.2 once the plane has moved.

    Pass 1: sag(4.0) = 10 - sqrt(84) = 0.834849, plane 0.934849. Pass 2 (rim
    4.2): sag = 10 - sqrt(100 - 17.64) = 0.924759, plane 1.024759. Pass 3 (rim
    4.2 again): no move: settled, True.
    """
    calls = rim_stub(monkeypatch, lambda n, v: 4.0 if v < 0.5 else 4.2)
    got = clear_of_rims(external_design(), 1, CENTER_MIN_AIR_MM, 0.7, behind=True)
    assert got[1] is True
    assert got[0] == pytest.approx(10 - math.sqrt(100 - 4.2**2) + 0.1, abs=1e-9)
    assert got[0] == pytest.approx(1.02475896, abs=1e-8)  # Codex's number
    assert len(calls) == 3


def test_rim_that_never_settles_keeps_the_last_position_and_says_so(monkeypatch):
    """Rims 4.0, 4.2, 4.4 on successive passes: 2 extra passes, then not settled.

    The last position is the one for rim 4.4: 10 - sqrt(100 - 19.36) + 0.1.
    """
    calls = rim_stub(monkeypatch, lambda n, v: 4.0 + 0.2 * n)
    got = clear_of_rims(external_design(), 1, CENTER_MIN_AIR_MM, 0.7, behind=True)
    assert got[1] is False
    assert got[0] == pytest.approx(10 - math.sqrt(100 - 4.4**2) + 0.1, abs=1e-9)
    assert len(calls) == 3  # the start and at most 2 extra passes


def test_printed_rims_need_no_second_pass(monkeypatch):
    """A printed semi-diameter is not position dependent: no aperture trace."""
    calls = rim_stub(monkeypatch, lambda n, v: 99.0)
    d = external_design()
    d.surfaces[1] = replace(d.surfaces[1], semi_diameter=4.0)
    got = clear_of_rims(d, 1, CENTER_MIN_AIR_MM, 0.7, behind=True)
    assert got == (pytest.approx(10 - math.sqrt(84.0) + 0.1), True)
    assert calls == []


# ----- fix 4: quadratic asphere in the focal trace -----


def test_quadratic_asphere_term_gives_the_surface_power():
    """R inf with A2 = 0.05: vertex curvature 2 * 0.05 = 0.1, like R +10.

    n = 1.5, 10 mm thick, flat exit: u1 = -(0.5 * 0.1) / 1.5 = -1/30, y2 = 1 -
    10/30 = 2/3; the flat exit: u = 1.5 * -1/30 = -0.05; the point is (2/3) /
    0.05 = 13.3333 mm behind it. (Brief: 19.3333 mm for a 1 mm thick lens, which
    the afocal limit of fix 2 turns into the fallback: 19.3 lengths.)
    """

    def lens(first: Surface) -> Design:
        return obj([first, Surface(radius=math.inf, thickness=30.0)])

    asph = lens(Surface(radius=math.inf, thickness=10.0, glass=N, asph={2: 0.05}))
    got = back_focal_placement(asph)
    assert got[:2] == ("behind", 1)
    assert got[2] == pytest.approx(13.333333, abs=1e-6)
    sphere = lens(Surface(radius=10.0, thickness=10.0, glass=N))
    assert back_focal_placement(sphere)[2] == pytest.approx(13.333333, abs=1e-6)


def test_a_linear_aspheric_term_has_no_paraxial_power_and_falls_back():
    """An r^1 term (a cone) has no paraxial power: None, the caller falls back."""
    d = obj(
        [
            Surface(radius=10.0, thickness=10.0, glass=N, asph={1: 0.01}),
            Surface(radius=math.inf, thickness=30.0),
        ]
    )
    assert back_focal_placement(d) is None
    assert chief_angle_deg(d, 12.0) is None


# ----- fix 5: round-off at a full hemisphere -----


def test_full_hemisphere_rim_is_not_nan():
    """R +5, k 0, semi-diameter 5: the radicand is 0 (to round-off): sag = 5.

    The plane clears it at 5 + 0.1 = 5.1 mm, not the flag.
    """
    d = obj(
        [
            Surface(radius=math.inf, thickness=2.0, glass=N),
            Surface(radius=5.0, thickness=20.0, semi_diameter=5.0),
        ]
    )
    assert _sag(d.surfaces[1], 5.0) == pytest.approx(5.0, abs=1e-9)
    got = clear_of_rims(d, 1, CENTER_MIN_AIR_MM, 0.7, behind=True)
    assert got == (pytest.approx(5.1, abs=1e-9), True)
    # a rim truly outside the sphere is still unknown
    assert math.isnan(_sag(d.surfaces[1], 5.1))


# ----- fix 6: no distances from drawings -----

READ_DISTANCE = {
    "stop_kind": "between",
    "between": ["2", "3"],
    "distance_mm": "1",
    "distance_from_surface": "2",
}


def test_drawn_and_chief_ray_planes_start_at_the_midpoint(fast):  # noqa: F811
    """A drawing is not to scale: its distance is ignored; gap 2-3 is 6.00755 mm."""
    for source in ("drawn stop", "chief ray"):
        entry = {"TEST-triplet": {"agreed": True, "source": source, "A": READ_DISTANCE}}
        rep = run(tri_row(), stop_vision=entry)
        assert rep["kept"], rep
        assert rep["stop_gap"] == ["2", "3"]
        assert rep["stop_distance_mm"] == pytest.approx(6.00755 / 2, abs=1e-6)


def test_a_text_reread_distance_is_still_used(fast):  # noqa: F811
    """The agy text re-read keeps its distance: 1 mm from surface 2."""
    entry = {"TEST-triplet": {"agreed": True, "A": READ_DISTANCE}}
    rep = run(tri_row(), stop_reread=entry)
    assert rep["kept"], rep
    assert rep["stop_source"] == SRC_REREAD
    assert rep["stop_distance_mm"] == pytest.approx(1.0, abs=1e-6)
    assert "stop_distance_printed_mm" not in rep  # not moved: nothing to record


# ----- M1: back focal point not reachable (report only) -----
# S0 R +10, 5 mm n 1.5; S1 flat into air. Parallel ray: u1 = -1/30, y(S1) = 5/6,
# u = -0.05: the point is 5/6 / 0.05 = 16.667 mm behind S1 (z = 21.667). The ray
# from the axis point (slope 1): u1 = 2/3, y(S1) = 10/3, u = 1. A plane 10 mm
# behind S1 (z = 15): B = 5/6 - 0.5 = 1/3, A = 10/3 + 10 = 40/3, so a chief ray
# from specimen height h has slope h * (1/3) / (40/3) = h / 40.


def m1_design(field: float, object_medium=None) -> Design:
    """The hand-traced lens above with the specimen field height ``field`` mm."""
    d = obj(
        [
            Surface(radius=10.0, thickness=5.0, glass=N),
            Surface(radius=math.inf, thickness=30.0),
        ],
        field_type="object_height",
        field_max=field,
    )
    d.object_medium = list(object_medium or [])
    return d


def test_chief_angle_at_the_specimen_is_the_hand_value():
    """h = 2: slope 0.05; the plane at the focal point (z 21.667): 0 degrees."""
    assert chief_angle_deg(m1_design(2.0), 15.0) == pytest.approx(
        math.degrees(math.atan(0.05)), abs=1e-9
    )
    assert chief_angle_deg(m1_design(2.0), 5.0 + 5.0 / 6.0 / 0.05) == pytest.approx(
        0.0, abs=1e-9
    )


def test_the_chief_ray_starts_at_the_specimen_behind_the_object_media():
    """h = 2 at the specimen, 10 mm of air in front: u0 = -(2/40) / (1 + 10/40).

    The ray reaches the vertex at height h + u0 * 10; the same condition with
    ratio B/A = 1/40 gives u0 = -0.04, atan = 2.2906 deg. The same 10 mm as 3 mm
    of n = 1.5 glass then 8 mm of air has reduced thickness 3 / 1.5 + 8 = 10 in
    the medium touching the lens (air): the same 0.04.
    """
    want = math.degrees(math.atan(0.04))
    air = m1_design(2.0, [(None, 10.0)])
    assert chief_angle_deg(air, 15.0) == pytest.approx(want, abs=1e-9)
    mixed = m1_design(2.0, [(N, 3.0), (None, 8.0)])
    assert chief_angle_deg(mixed, 15.0) == pytest.approx(want, abs=1e-9)
    flags: list[str] = []
    _bfp_record(air, "behind", 1, 10.0, flags)
    assert flags == ["stop: back focal point not reachable (2.3 deg off telecentric)"]


def test_over_two_degrees_off_telecentric_is_flagged_and_recorded():
    """h = 2: atan(0.05) = 2.86 deg, flagged "2.9"; the offset is 21.667 - 15."""
    flags: list[str] = []
    rec = _bfp_record(m1_design(2.0), "behind", 1, 10.0, flags)
    assert flags == ["stop: back focal point not reachable (2.9 deg off telecentric)"]
    assert rec["stop_bfp_offset_mm"] == pytest.approx(5.0 + 5.0 / 6.0 / 0.05 - 15.0)
    assert rec["stop_telecentric_deg"] == pytest.approx(2.8624, abs=1e-4)
    assert BFP_TELECENTRIC_FLAG_DEG == 2.0


def test_under_two_degrees_is_recorded_without_a_flag():
    """h = 0.1: slope 0.0025, atan = 0.1432 deg: recorded, no flag."""
    flags: list[str] = []
    rec = _bfp_record(m1_design(0.1), "behind", 1, 10.0, flags)
    assert flags == []
    assert rec["stop_telecentric_deg"] == pytest.approx(
        math.degrees(math.atan(0.0025)), abs=1e-4
    )


# ----- M3: a stated distance that the rim clearance moved -----


def test_a_stated_distance_moved_by_rim_clearance_is_recorded(fast):  # noqa: F811
    """0.1 mm from surface 4 against a printed 8 mm rim (R 20.29192 convex)."""
    row = tri_row()
    row["surfaces"][4]["semi_diameter"] = "8.0"
    sag = 20.29192 - math.sqrt(20.29192**2 - 64.0)
    entry = {
        "TEST-triplet": {
            "agreed": True,
            "A": {
                "stop_kind": "between",
                "between": ["4", "5"],
                "distance_mm": "0.1",
                "distance_from_surface": "4",
            },
        }
    }
    rep = run(row, stop_reread=entry)
    assert rep["kept"], rep
    assert rep["stop_distance_printed_mm"] == pytest.approx(0.1)
    assert rep["stop_distance_mm"] == pytest.approx(sag + 0.1, abs=1e-6)
    assert rep["row"]["stabilised"]["stop_distance_printed_mm"] == pytest.approx(0.1)
