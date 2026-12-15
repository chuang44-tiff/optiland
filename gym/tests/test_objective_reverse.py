"""Objectives traced from the infinity side: specimen last (brief 2026-12-14).

Owner, 2026-12-14: "ahhhh making specimen last."; "yes run it. this so we can
have angle for field and collindated light in"; stops: "only 2 options 1: inside
as the drawing suggests 2: if outside make it first surfae and float". Owner,
2026-12-15: "for clear stop locations with objective we put them at the stop
location base on patent"; "yes the stop gaps can float. always let the stop float
agian only exception is singlet".
"""

from __future__ import annotations

import copy
import json
import math
import os
from dataclasses import replace
from pathlib import Path

import pytest
from optivibe_gym import scoring, stabilise
from optivibe_gym.design import Glass
from optivibe_gym.patent_loader import (
    INFINITY_FIRST,
    SPECIMEN_FIRST,
    flip_objective_row,
    mark_object_row,
    row_to_design,
)
from optivibe_gym.scoring import PolishConfig
from optivibe_gym.stabilise import (
    refocus,
    scale_design,
    stabilise_row,
)
from optivibe_gym.table_parser import parse_table
from optivibe_gym.to_optiland import as_d_line, objective_efl, scalar, to_optic
from test_stabilise import AIR
from test_stabilise_optimize import BK7

MICRO = (
    "~/optivibe-pipeline/gym-pipeline/agy-tx/micro-stable/"
    "microscope-{kind}/microscope-{kind}.jsonl"
)
HAVE_ROWS = Path(MICRO.format(kind="dry")).expanduser().exists()
real = pytest.mark.skipif(not HAVE_ROWS, reason="pipeline rows not on this machine")
COVER = {"name": None, "nd": "1.5255", "vd": "56.0"}
LIQUID = {"name": None, "nd": "1.5150", "vd": "41.0"}


@pytest.fixture
def fast(monkeypatch):
    """No polish and no MTF trace: these tests are about the reversal and the stop."""
    monkeypatch.setattr(scoring, "optimize", lambda design, *a, **k: design)
    monkeypatch.setattr(
        stabilise, "camera_mtf", lambda *a, **k: {"ok": True, "focus_shift": 0.0}
    )


def real_row(kind: str, rid: str) -> dict:
    """One row of the micro-stable data, as JSON only."""
    with open(os.path.expanduser(MICRO.format(kind=kind)), encoding="utf-8") as fh:
        for line in fh:
            if line.strip() and json.loads(line)["id"] == rid:
                return json.loads(line)
    raise KeyError(rid)


def objective(
    immersion: bool = False,
    asph: bool = True,
    field: dict | None = None,
    stated: str | None = None,
) -> dict:
    """A small infinity-corrected objective, specimen first, null last thickness."""
    s2 = {"label_in_patent": "2", "radius": "-4.0", "thickness": "2.5", "material": BK7}
    if asph:
        s2["asphere"] = {"type": "even", "k": "-0.5", "coeffs": {"A4": "1e-4"}}
        s2["cemented_to_next"] = False
    row = {
        "id": "TEST-objective",
        "family_id": "TEST-objective",
        "lens_class": "microscope-immersion" if immersion else "microscope-dry",
        "orientation": SPECIMEN_FIRST,
        "index_line": "d",
        "spec": {
            "aperture": {"type": "object_NA", "value": 1.0 if immersion else 0.25},
            "field": field,
            "tube_lens_efl": 200.0,
            "last_thickness_is": "unknown",
            "efl": 14.0,
        },
        "printed": {"efl": 14.0},
        "surfaces": [
            {
                "label_in_patent": "0",
                "radius": "inf",
                "thickness": 0.17,
                "material": COVER,
                "role": "object",
            },
            {
                "label_in_patent": "1",
                "radius": "inf",
                "thickness": 1.5,
                "material": LIQUID if immersion else AIR,
                "role": "object_space",
            },
            s2,
            {
                "label_in_patent": "3",
                "radius": "-5.0",
                "thickness": "0.5",
                "material": AIR,
            },
            {
                "label_in_patent": "4",
                "radius": "15.0",
                "thickness": "3.0",
                "material": BK7,
            },
            {
                "label_in_patent": "5",
                "radius": "-15.0",
                "thickness": None,
                "material": AIR,
            },
        ],
    }
    if stated:
        row["stop_as_printed"] = stated
    return row


def patent_order(row: dict):
    """The patent-order design of a row (no reversal)."""
    return row_to_design(row, reverse=False).design


# ----- the reversal itself -----


def test_flipping_twice_returns_the_row_exactly():
    """Reversal twice restores the surfaces, radii, aspheric terms and media."""
    for immersion in (False, True):
        row = objective(immersion)
        once = flip_objective_row(row)
        assert once["orientation"] == INFINITY_FIRST
        assert flip_objective_row(once) == mark_object_row(row)


@real
def test_flipping_twice_is_exact_on_every_real_infinity_row():
    """The same, on every infinity-corrected row of the data."""
    n = 0
    for kind in ("dry", "immersion"):
        with open(os.path.expanduser(MICRO.format(kind=kind)), encoding="utf-8") as fh:
            for line in fh:
                row = json.loads(line)
                if row_to_design(row, reverse=False).design.spec.image_at_infinity:
                    assert flip_objective_row(flip_objective_row(row)) == (
                        mark_object_row(row)
                    ), row["id"]
                    n += 1
    assert n >= 60


def test_the_flip_negates_radii_and_aspheric_terms_and_shifts_the_media():
    """Order, signs, media and thicknesses of the reversed rows (the rule itself)."""
    row = objective()
    new = flip_objective_row(row)["surfaces"]
    old = row["surfaces"]
    assert [s["label_in_patent"] for s in new] == ["5", "4", "3", "2", "1"]
    # radii negated, "inf" kept
    assert [s["radius"] for s in new] == ["15.0", "-15.0", "5.0", "4.0", "inf"]
    # the sag changes sign (every coefficient), the conic does not
    block = new[3]["asphere"]
    assert block["coeffs"] == {"A4": "-1e-4"}
    assert float(block["k"]) == -0.5
    # the medium and thickness after each surface are those that were before it
    for j, p in enumerate(range(5, 0, -1)):
        assert new[j]["thickness"] == old[p - 1]["thickness"]
        assert new[j]["material"] == old[p - 1]["material"]
    # the specimen side comes last as a held flat; the specimen is the image
    assert [s.get("role") for s in new] == [None] * 4 + ["image_space"]
    assert new[-1]["material"] == COVER and new[-1]["thickness"] == 0.17
    assert new[-2]["thickness"] == 1.5  # working distance, in air
    # the patent's own last gap and spec are kept for the way back
    rec = flip_objective_row(row)["objective_reversal"]
    assert (
        rec["last_row"]["thickness"] is None and rec["object_row"]["role"] == "object"
    )


def test_the_reversed_lens_has_the_same_efl_and_no_ideal_surface():
    """EFL equal to 1e-9; no tube lens; specimen plane is the image."""
    for immersion in (False, True):
        row = objective(immersion)
        old = patent_order(row)
        new = row_to_design(row).design  # loads from the infinity side
        assert old.spec.image_at_infinity and not new.spec.image_at_infinity
        assert new.spec.tube_lens_efl is None and math.isinf(new.spec.object_distance)
        assert abs(objective_efl(new)) == pytest.approx(
            abs(objective_efl(old)), rel=1e-9
        )
        optic = to_optic(new)
        # object + lens surfaces + the specimen-side flat + image; nothing else
        assert len(optic.surfaces) == 1 + len(new.surfaces) + len(new.image_medium) + 1
        assert not any(
            type(s.geometry).__name__ == "ParaxialGeometry" for s in optic.surfaces
        )
        assert [g for g, _ in new.image_medium] == [new.image_medium[0][0]]
        assert new.image_medium[0][1] == 0.17


@real
@pytest.mark.parametrize(
    "kind, rid", [("dry", "US11067782-ex1"), ("immersion", "US7486445-ex1")]
)
def test_real_rows_keep_efl_and_reach_the_printed_na(kind, rid):
    """EFL to 1e-9; the real marginal ray at the specimen has the printed NA."""
    row = real_row(kind, rid)
    old, new = patent_order(row), row_to_design(row).design
    assert abs(objective_efl(new)) == pytest.approx(abs(objective_efl(old)), rel=1e-9)
    optic = to_optic(new)
    optic.trace_generic(0.0, 0.0, 0.0, 1.0, new.spec.primary_um)
    s = optic.surfaces
    n = scalar(s[-2].material_post.n(new.spec.primary_um))
    na = n * math.hypot(scalar(s.L[-2]), scalar(s.M[-2]))  # in the specimen medium
    assert na == pytest.approx(row["spec"]["aperture"]["value"], rel=1e-3)


@pytest.mark.parametrize("immersion", [False, True])
def test_paraxial_marginal_ray_reaches_the_printed_na(immersion):
    """n * u of the paraxial marginal ray at the specimen is the printed NA."""
    row = objective(immersion)
    new = row_to_design(row).design
    optic = to_optic(new)
    _, u = optic.paraxial.marginal_ray()
    # u is the reduced angle n * u, so u at the image is n sin(theta) of the specimen
    assert abs(scalar(u[-1])) == pytest.approx(
        row["spec"]["aperture"]["value"], rel=1e-3
    )


def test_entrance_pupil_is_two_efl_na():
    """EPD = 2 * EFL * NA, NA as printed (it already includes the index)."""
    for immersion, na in ((False, 0.25), (True, 1.0)):
        row = objective(immersion)
        new = row_to_design(row).design
        assert new.spec.aperture_type == "EPD"
        assert new.spec.aperture_value == pytest.approx(
            2.0 * abs(objective_efl(patent_order(row))) * na, rel=1e-12
        )


def test_field_is_an_angle_on_the_infinity_side():
    """No printed field: atan(FN/2 / f_tube); object height: atan(h / EFL)."""
    row = objective()  # field None: FN 22, f_tube 200 printed
    new = row_to_design(row).design
    assert new.spec.field_type == "half_angle_deg"
    assert new.spec.field_max == pytest.approx(math.degrees(math.atan(11.0 / 200.0)))
    assert flip_objective_row(row)["spec"]["field"]["rule"] == "FN/2 over f_tube"
    row = objective(field={"type": "image_height", "max": 5.5})
    assert row_to_design(row).design.spec.field_max == pytest.approx(
        math.degrees(math.atan(5.5 / 200.0))
    )
    row = objective(field={"type": "object_height", "max": 1.1})
    efl = abs(objective_efl(patent_order(row)))
    new = row_to_design(row).design
    assert new.spec.field_max == pytest.approx(math.degrees(math.atan(1.1 / efl)))
    assert flip_objective_row(row)["spec"]["field"]["rule"] == "object height over EFL"
    # the default tube lens when none is printed
    row = objective()
    row["spec"]["tube_lens_efl"] = None
    assert row_to_design(row).design.spec.field_max == pytest.approx(
        math.degrees(math.atan(11.0 / 180.0))
    )


# ----- loading -----


def test_a_reversed_row_loads_as_it_is_and_other_rows_are_left_alone():
    """The loader keys on orientation: no second reversal; no orientation: as is."""
    row = objective()
    flipped = flip_objective_row(row)
    a, b = row_to_design(row).design, row_to_design(flipped).design
    assert a.surfaces == b.surfaces and a.image_medium == b.image_medium
    assert not [f for f in row_to_design(flipped).design.flags if "not reversed" in f]
    assert row_to_design(flipped, reverse=True).design.surfaces == b.surfaces
    plain = copy.deepcopy(row)
    del plain["orientation"]
    d = row_to_design(plain).design
    assert d.spec.image_at_infinity and not d.image_medium  # patent order, as before


def test_a_finite_conjugate_objective_is_left_as_printed_and_flagged():
    """A finite-conjugate objective is left as printed and flagged."""
    row = objective()
    row["surfaces"][-1]["thickness"] = "40.0"  # a stated image distance
    d = row_to_design(row)
    assert not d.design.image_medium and d.design.object_medium
    assert any("finite-conjugate" in f for f in d.design.flags)


# ----- the stop -----


def test_no_stated_stop_makes_the_stop_the_first_surface_and_it_floats(
    fast, monkeypatch
):
    """Rule 2: the external floating plane is the first surface, at the focal point."""
    from optiland.optimization import OptimizationProblem

    rep = stabilise_row(objective(), rings=4, gate=1e9, max_rounds=1, optimize=True)
    assert rep["kept"], rep
    # 2026-12-15: no stated stop -> the back focal point; here it lies behind
    # the last lens, so the external stop sits at the focal point's distance
    # (it was 0.1 mm), and is the first surface after the flip.
    # Hand y-nu trace of the fixture (R -4 / 2.5 mm n 1.5168 / R -5 / 0.5 air /
    # R 15 / 3.0 / R -15): final height 1.139653, slope -0.077291, so the point is
    # 14.74491070 mm behind the last vertex (the optics review, by hand).
    focal = stabilise.back_focal_placement(patent_order(objective()))
    assert focal[:2] == ("behind", 3)
    assert focal[2] == pytest.approx(14.74491070, abs=1e-6)
    assert rep["stop_source"] == stabilise.SRC_BFP
    assert rep["stop_gap"] == [None, "5"]
    assert rep["stop_distance_mm"] == pytest.approx(14.74491070, abs=1e-6)
    # the plane is AT the focal point: no offset, and a telecentric chief ray
    assert rep["stop_bfp_offset_mm"] == pytest.approx(0.0, abs=1e-6)
    assert rep["stop_telecentric_deg"] == pytest.approx(0.0, abs=1e-4)
    assert not any("not reachable" in f for f in rep["flags"])
    out = rep["row"]
    assert out["orientation"] == INFINITY_FIRST
    d = row_to_design(out).design
    assert d.stop_index == 0
    plane = d.surfaces[0]
    assert math.isinf(plane.radius) and plane.glass is None
    assert plane.thickness == pytest.approx(14.74491070, abs=1e-6)
    assert out["surfaces"][0]["label_in_patent"] == "stop"
    # the stop gap is an ordinary polish variable with the 0.1 mm floor
    seen = []
    orig = OptimizationProblem.add_variable

    def spy(self, optic, kind, *a, **kw):
        seen.append((kind, kw.get("surface_number"), kw.get("min_val")))
        return orig(self, optic, kind, *a, **kw)

    monkeypatch.setattr(OptimizationProblem, "add_variable", spy)
    cfg = PolishConfig(edge_limits=True, center_min_air=0.1, vary_glass_thickness=True)
    scoring._build_problem(d, 14.0, cfg, scoring.limits_from(d, cfg))
    assert ("thickness", 1, 0.1) in seen  # optiland surface 1 is the stop plane


def test_a_stated_inside_stop_stays_inside_through_the_reversal_and_floats(
    fast, monkeypatch
):
    """Amendment 1 rule 1: a stated stop is placed where the patent puts it."""
    from optiland.optimization import OptimizationProblem

    rep = stabilise_row(
        objective(stated="between 3 and 4"),
        rings=4,
        gate=1e9,
        max_rounds=1,
        optimize=True,
    )
    assert rep["kept"], rep
    assert rep["stop_source"] == "patent text"  # not the external rule
    assert rep["stop_gap"] == ["3", "4"] or rep["stop_gap"] == ["4", "3"]
    d = row_to_design(rep["row"]).design
    k = d.stop_index
    assert 0 < k < len(d.surfaces) - 1  # inside the lens, not the first surface
    labels = [s["label_in_patent"] for s in rep["row"]["surfaces"]]
    assert labels[k - 1 : k + 2] == ["4", "stop", "3"]  # patent labels, reversed
    # in the patent's own order the plane sits in the air between 3 and 4
    back = flip_objective_row(rep["row"])
    names = [s["label_in_patent"] for s in back["surfaces"]]
    assert names.index("stop") == names.index("3") + 1
    # it floats: both parts of its gap are polish variables with the 0.1 floor
    seen = []
    orig = OptimizationProblem.add_variable

    def spy(self, optic, kind, *a, **kw):
        seen.append((kind, kw.get("surface_number"), kw.get("min_val")))
        return orig(self, optic, kind, *a, **kw)

    monkeypatch.setattr(OptimizationProblem, "add_variable", spy)
    cfg = PolishConfig(edge_limits=True, center_min_air=0.1, vary_glass_thickness=True)
    scoring._build_problem(d, 14.0, cfg, scoring.limits_from(d, cfg))
    floors = {n: m for kind, n, m in seen if kind == "thickness"}
    assert floors[k] == 0.1 and floors[k + 1] == 0.1  # plane at optiland k + 1


def test_a_stated_distance_is_kept_through_the_reversal(fast):
    """A stop stated behind the last lens keeps its distance as the front gap;
    a stated distance inside the lens keeps its distance from its surface."""
    kw = {"rings": 4, "gate": 1e9, "max_rounds": 1, "optimize": True}
    rep = stabilise_row(objective(stated="between 5 and image plane"), **kw)
    assert rep["kept"], rep
    assert rep["stop_source"] == "patent text"
    d = row_to_design(rep["row"]).design
    assert d.stop_index == 0 and d.surfaces[0].thickness == pytest.approx(0.1)
    text = "between 5 and image plane, 2.5 mm behind surface 5"
    rep = stabilise_row(objective(stated=text), **kw)
    assert rep["kept"], rep
    assert row_to_design(rep["row"]).design.surfaces[0].thickness == pytest.approx(2.5)
    rr = {"TEST-objective": {"A": {"stop_kind": "between", "between": ["3", "4"]}}}
    rr["TEST-objective"].update(agreed=True)
    rr["TEST-objective"]["A"].update(distance_mm="0.2", distance_from_surface="4")
    got = stabilise_row(objective(), stop_reread=rr, **kw)
    assert got["kept"], got
    assert got["stop_source"] == "stop reread"
    d = row_to_design(got["row"]).design
    k = d.stop_index
    # written order 4, stop, 3: the plane is 0.2 mm behind surface 4
    assert d.surfaces[k - 1].thickness == pytest.approx(0.2)
    assert got["stop_distance_mm"] == pytest.approx(0.2)


# ----- stabilise, held and free -----


def test_objectives_keep_the_wave_gate_not_the_camera_mtf_gate(monkeypatch):
    """A reversed objective is not judged as a full-frame camera."""
    monkeypatch.setattr(scoring, "optimize", lambda design, *a, **k: design)

    def boom(*a, **k):
        raise AssertionError("camera MTF gate used on an objective")

    monkeypatch.setattr(stabilise, "camera_mtf", boom)
    rep = stabilise_row(objective(), rings=4, gate=1e9, max_rounds=1, optimize=True)
    assert rep["kept"], rep


def test_the_specimen_side_is_held_and_outside_the_edge_checks(monkeypatch):
    """Cover glass / immersion: never varied, never an edge or glass-thickness limit."""
    from optiland.optimization import OptimizationProblem

    d = row_to_design(objective(immersion=True)).design
    kinds = []
    ops = []
    ov, oo = OptimizationProblem.add_variable, OptimizationProblem.add_operand
    monkeypatch.setattr(
        OptimizationProblem,
        "add_variable",
        lambda self, optic, k, *a, **kw: (
            kinds.append((k, kw.get("surface_number"))),
            ov(self, optic, k, *a, **kw),
        )[1],
    )
    monkeypatch.setattr(
        OptimizationProblem,
        "add_operand",
        lambda self, name, *a, **kw: (ops.append(name), oo(self, name, *a, **kw))[1],
    )
    cfg = PolishConfig(edge_limits=True, center_min_air=0.1, vary_glass_thickness=True)
    scoring._build_problem(d, 14.0, cfg, scoring.limits_from(d, cfg))
    first = max(len(d.object_medium), 1)
    flat = first + len(d.surfaces)  # the specimen-side flat in optiland
    assert all(n != flat for _, n in kinds)
    assert ops.count("optivibe_edge_own_rim") + ops.count("edge_thickness") == (
        len(d.surfaces) - 1
    )
    assert scoring._edge_pairs(d) == [
        ("glass" if s.glass else "air", first + j)
        for j, s in enumerate(d.surfaces[:-1])
    ]


def test_refocus_never_solves_the_specimen_stack_and_holds_it(monkeypatch):
    """image_solve would move the stack's last flat; refocus holds the stack."""
    from optiland.optic.optic_updater import OpticUpdater

    def boom(self, *a, **k):
        raise AssertionError("image_solve moved the specimen-side stack")

    monkeypatch.setattr(OpticUpdater, "image_solve", boom)
    d = row_to_design(objective()).design
    got = refocus(d, rings=4, iters=2)
    assert got.image_medium == d.image_medium
    assert got.surfaces[:-1] == d.surfaces[:-1]


@real
def test_refocus_recovers_a_defocused_working_distance_on_a_real_row():
    """US11067782-ex1 with its working distance 0.05 mm off: refocus brings it back."""
    d = row_to_design(real_row("dry", "US11067782-ex1")).design
    shifted = replace(
        d, surfaces=[*d.surfaces[:-1], replace(d.surfaces[-1], thickness=3.7115 + 0.05)]
    )
    back = refocus(shifted, rings=6)
    assert back.image_medium == d.image_medium
    assert stabilise._wfe_total(back, 6) < 0.5 * stabilise._wfe_total(shifted, 6)


def test_f2_range_target_scales_with_the_medium_after_the_last_lens(monkeypatch):
    """Immersion: the lens-range EFL is n * EFL; the operand target says so."""
    from optiland.optimization import OptimizationProblem

    seen = {}
    oo = OptimizationProblem.add_operand

    def spy(self, name, *a, **kw):
        if name == "f2_range":
            seen["target"] = kw["target"]
        return oo(self, name, *a, **kw)

    monkeypatch.setattr(OptimizationProblem, "add_operand", spy)
    for immersion, n in ((False, 1.0), (True, 1.5150)):
        d = row_to_design(objective(immersion)).design
        cfg = PolishConfig(edge_limits=False)
        scoring._build_problem(d, 14.0, cfg, scoring.limits_from(d, cfg))
        assert seen["target"] == pytest.approx(14.0 * n, rel=1e-3)


def test_held_gaps_are_not_varied_and_stay_out_of_the_cache_key(monkeypatch):
    """A held gap gets no thickness variable and no cache-key entry."""
    from optiland.optimization import OptimizationProblem

    d = stabilise.insert_stop_plane  # noqa: F841 (import check)
    base = row_to_design(objective()).design
    front = replace(
        base,
        surfaces=[
            replace(base.surfaces[0], is_stop=False),
            *base.surfaces[1:],
        ],
    )
    from optivibe_gym.design import Surface

    front.surfaces.insert(0, Surface(radius=math.inf, thickness=0.1, is_stop=True))
    seen = []
    ov = OptimizationProblem.add_variable
    monkeypatch.setattr(
        OptimizationProblem,
        "add_variable",
        lambda self, optic, k, *a, **kw: (
            seen.append((k, kw.get("surface_number"))),
            ov(self, optic, k, *a, **kw),
        )[1],
    )
    free = PolishConfig(edge_limits=True, center_min_air=0.1)
    held = PolishConfig(edge_limits=True, center_min_air=0.1, held_gaps=(0,))
    scoring._build_problem(front, 14.0, free, scoring.limits_from(front, free))
    assert ("thickness", 1) in seen
    seen.clear()
    scoring._build_problem(front, 14.0, held, scoring.limits_from(front, held))
    assert ("thickness", 1) not in seen and ("thickness", 2) in seen
    assert scoring.measure_key(free) == scoring.measure_key(
        PolishConfig(edge_limits=True, center_min_air=0.1, held_gaps=())
    )
    assert scoring.measure_key(held) != scoring.measure_key(free)


def test_hold_front_gap_reaches_the_polish(monkeypatch):
    """hold_front_gap passes the stop surface to the polish as a held gap."""
    got = []
    real_opt = stabilise._optimize_to_buildable

    def spy(*a, **k):
        got.append(a[-1] if len(a) > 6 else k.get("held_gaps"))
        return real_opt(*a, **k)

    monkeypatch.setattr(scoring, "optimize", lambda design, *a, **k: design)
    monkeypatch.setattr(stabilise, "_optimize_to_buildable", spy)
    for hold in (False, True):
        stabilise_row(
            objective(),
            rings=4,
            gate=1e9,
            max_rounds=1,
            optimize=True,
            hold_front_gap=hold,
        )
    assert got == [(), (0,)]


def test_written_objective_row_reloads_and_keeps_the_patent_order(fast):
    """as_printed is the patent's own table; the row is written infinity side first."""
    row = objective()
    printed = copy.deepcopy(row["surfaces"])
    rep = stabilise_row(row, rings=4, gate=1e9, max_rounds=1, optimize=True)
    assert rep["kept"], rep
    out = rep["row"]
    assert out["as_printed"] == printed
    assert out["orientation"] == INFINITY_FIRST
    assert out["stabilised"]["orientation"] == INFINITY_FIRST
    assert out["stabilised"]["field_rule"] == "FN/2 over f_tube"
    d = row_to_design(out).design
    assert not d.spec.image_at_infinity and d.image_medium
    assert d.image_medium[0][1] == 0.17  # the cover glass, untouched
    assert abs(objective_efl(d)) == pytest.approx(
        abs(objective_efl(patent_order(row))), rel=1e-3
    )
    # the way back is the patent order
    back = flip_objective_row(out)
    assert [s["label_in_patent"] for s in back["surfaces"]][-1] == "stop"


# ----- plumbing -----


def test_design_helpers_carry_the_specimen_side_stack():
    """scale_design, as_d_line and parse_table carry the specimen-side stack."""
    d = row_to_design(objective()).design
    assert scale_design(d, 2.0).image_medium == [(d.image_medium[0][0], 0.34)]
    e = as_d_line(d)
    assert e.image_medium == d.image_medium
    assert Glass  # noqa: B018
    table = json.dumps(
        {
            "surfaces": [
                {"radius": "inf", "thickness": 1.0, "material": "air", "stop": True}
            ]
        }
    )
    parsed = parse_table(table, d.spec, image_medium=d.image_medium)
    assert parsed.image_medium == d.image_medium


def test_the_spec_text_names_the_specimen_side_stack_of_a_reversed_objective():
    """The task text puts the held cover glass behind the last surface."""
    from optivibe_gym.env import Env

    env = Env.__new__(Env)
    env._say = lambda key, **slots: slots["object_media"]  # type: ignore[method-assign]
    text = env._spec_text(row_to_design(objective()), 14.0)
    assert "specimen side, behind the last surface and held: 0.17 mm n=1.5255" in text
    old = row_to_design(objective(), reverse=False)
    assert "specimen side" not in env._spec_text(old, 14.0)
