"""Tests for the stabilise pass (stop placement and refocus, no re-optimization)."""

from __future__ import annotations

import copy
import json

import pytest

from optivibe_gym.patent_loader import RowError, row_to_design
from optivibe_gym.stabilise import (
    parse_stop_hint,
    stabilise_dir,
    stabilise_row,
    with_stop,
)

SK16 = {"name": None, "nd": "1.62041", "vd": "60.32"}
F2 = {"name": None, "nd": "1.62004", "vd": "36.37"}
AIR = {"name": "AIR"}

# A Cooke triplet (optiland's sample prescription) written as a camera row with
# no stop and no last thickness, the way most camera patent rows arrive.
TRIPLET = {
    "id": "TEST-triplet",
    "lens_class": "camera-prime",
    "index_line": "d",
    "spec": {
        "aperture": {"type": "image_FNO", "value": 5.0},
        "field": {"type": "half_angle_deg", "max": 14.0},
        "last_thickness_is": "unknown",
    },
    "printed": {"efl": "50.0"},
    "surfaces": [
        {"radius": "inf", "thickness": "inf", "material": AIR, "role": "object"},
        {"label_in_patent": "1", "radius": "22.01359", "thickness": "3.25896", "material": SK16},
        {"label_in_patent": "2", "radius": "-435.76044", "thickness": "6.00755", "material": AIR},
        {"label_in_patent": "3", "radius": "-22.21328", "thickness": "0.99997", "material": F2},
        {"label_in_patent": "4", "radius": "20.29192", "thickness": "4.75041", "material": AIR},
        {"label_in_patent": "5", "radius": "79.68360", "thickness": "2.95208", "material": SK16},
        {"label_in_patent": "6", "radius": "-18.39533", "thickness": None, "material": AIR},
    ],
}


def test_camera_row_without_last_thickness_is_not_infinity_corrected():
    """A camera row with no last thickness focuses at a finite image."""
    d = row_to_design(TRIPLET).design
    assert not d.spec.image_at_infinity
    assert any(f.startswith("last thickness") for f in d.flags)


def test_camera_row_without_field_is_refused():
    """No field and no class default: the row is refused, not guessed."""
    row = copy.deepcopy(TRIPLET)
    row["spec"]["field"] = None
    with pytest.raises(RowError):
        row_to_design(row)


def test_stop_hint_parsing():
    """Printed stop positions map to lens-surface indices."""
    labels = ["1", "2", "3", "4", "5", "6"]
    assert parse_stop_hint("4", labels) == [3, 4]
    assert parse_stop_hint("after 3", labels) == [3]
    assert parse_stop_hint("between 4 and 5", labels) == [4]
    assert parse_stop_hint("5.2 in front of surface 5", labels) == [4]
    assert parse_stop_hint("somewhere", labels) == []
    assert parse_stop_hint(None, labels) == []


def test_triplet_is_stabilised_and_reloads(tmp_path):
    """The scan finds a stop, refocuses, keeps the row, and the row reloads."""
    rep = stabilise_row(TRIPLET, rings=4)
    assert rep["kept"], rep
    assert rep["mtf"]["ok"]
    assert rep["mtf"]["axis_mtf10"] >= 0.5
    assert 30.0 < rep["last_thickness_after"] < 60.0
    out = row_to_design(rep["row"]).design
    assert out.stop_index is not None
    # The stop is a plane of its own now; every printed lens surface is unchanged.
    lens = [s for i, s in enumerate(out.surfaces) if i != out.stop_index]
    assert [s.radius for s in lens] == [
        s.radius for s in row_to_design(TRIPLET).design.surfaces
    ]


def test_patent_text_stop_is_used_when_close():
    """A printed stop is stated: it is used, as a plane next to that surface."""
    row = copy.deepcopy(TRIPLET)
    row["stop_as_printed"] = "4"
    rep = stabilise_row(row, rings=4)
    assert rep["kept"], rep
    assert rep["stop_source"] == "patent text"
    assert rep["stop_gap"] == ["4", "5"]


def test_stabilise_dir_writes_rows_and_report(tmp_path):
    """The directory pass writes kept rows and a report."""
    src = tmp_path / "in" / "camera-prime"
    src.mkdir(parents=True)
    bad = copy.deepcopy(TRIPLET)
    bad["id"], bad["spec"]["field"] = "TEST-nofield", None
    (src / "camera-prime.jsonl").write_text(json.dumps(TRIPLET) + "\n" + json.dumps(bad) + "\n")
    reports = stabilise_dir(tmp_path / "in", tmp_path / "out", jobs=1, rings=4)
    assert [r["kept"] for r in reports] == [True, False]
    lines = (tmp_path / "out" / "camera-prime" / "camera-prime.jsonl").read_text().splitlines()
    assert len(lines) == 1
    assert (tmp_path / "out" / "stabilise_report.json").exists()


def test_unstructured_asphere_row_is_dropped():
    """A row whose notes say its aspheres are missing is not traced as spheres."""
    rep = stabilise_row(TRIPLET, notes=["aspheres present but not structured here: {}"])
    assert not rep["kept"]
    assert "aspheres" in rep["reason"]


def test_diaphragm_row_is_the_stop():
    """A flat air row labelled as the diaphragm is taken as the patent's stop."""
    row = copy.deepcopy(TRIPLET)
    row["surfaces"][2]["thickness"] = "3.0"  # split the 6.00755 mm air gap
    row["surfaces"].insert(
        3,
        {
            "label_in_patent": "3(Diaphragm)",
            "radius": "inf",
            "thickness": "3.00755",
            "material": AIR,
        },
    )
    rep = stabilise_row(row, rings=4)
    assert rep["stop_label"] == "3(Diaphragm)"
    assert rep["stop_source"] == "table plane"


def test_scaling_keeps_shape_and_scales_efl():
    """Scaling a design scales its EFL and keeps its form."""
    from optivibe_gym.stabilise import scale_design
    from optivibe_gym.to_optiland import objective_efl

    d = with_stop(row_to_design(TRIPLET).design, 3)
    assert objective_efl(scale_design(d, 2.0)) == pytest.approx(2 * objective_efl(d))


def test_bad_camera_lens_fails_the_mtf_gate():
    """Strong defocus of the middle element ruins the MTF and the row drops."""
    row = copy.deepcopy(TRIPLET)
    row["surfaces"][3]["radius"] = "-15.0"
    rep = stabilise_row(row, rings=4)
    assert not rep["kept"]
    assert "MTF" in rep["reason"]


def test_misprinted_abbe_number_is_dropped():
    """An Abbe number printed a decade off (8.16 for 81.6) is caught before tracing."""
    row = copy.deepcopy(TRIPLET)
    row["surfaces"][1]["material"] = {"name": None, "nd": "1.497", "vd": "8.16"}
    rep = stabilise_row(row, rings=4)
    assert not rep["kept"]
    assert "glass line" in rep["reason"]


def test_zero_gap_equal_radius_pair_is_merged():
    """A cemented contact written as two surfaces becomes one."""
    from optivibe_gym.stabilise import merge_contact_pairs

    row = copy.deepcopy(TRIPLET)
    row["surfaces"].insert(
        2, {"label_in_patent": "1a", "radius": "-435.76044", "thickness": "0", "material": AIR}
    )
    row["surfaces"][3]["material"] = F2
    out, merged = merge_contact_pairs(row)
    assert merged == ["1a+2"]
    assert len(out["surfaces"]) == len(TRIPLET["surfaces"])
    assert out["surfaces"][2]["material"] == F2
    assert merge_contact_pairs(TRIPLET)[1] == []


def test_row_failing_the_data_check_is_dropped():
    """A row shipped with check.pass false is dropped with the reason."""
    row = copy.deepcopy(TRIPLET)
    row["check"] = {"pass": False, "rel_error": 0.02, "reason": "EFL 2% off"}
    rep = stabilise_row(row)
    assert not rep["kept"]
    assert "EFL 2% off" in rep["reason"]


def test_eyepiece_uses_the_wave_gate():
    """An eyepiece row is judged by RMS waves, not the camera MTF gate."""
    row = copy.deepcopy(TRIPLET)
    row["lens_class"] = "eyepiece"
    rep = stabilise_row(row, rings=4)
    assert "mtf" not in rep
    assert rep["kept"] == (rep["wfe_waves"] <= 2.0)


def test_normalised_table_is_scaled_to_the_headline_efl():
    """A table printed at f=1 is scaled to the patent's stated focal length."""
    from optivibe_gym.stabilise import scale_row, to_headline
    from optivibe_gym.to_optiland import objective_efl

    efl = objective_efl(row_to_design(TRIPLET).design)
    small = scale_row(TRIPLET, 1.0 / efl, "normalise for the test")
    small["spec"]["headline_efl"] = efl
    small["spec"]["headline_basis"] = "printed f"
    out, flag = to_headline(small)
    assert flag and "scaled" in flag
    assert objective_efl(row_to_design(out).design) == pytest.approx(efl, rel=1e-6)
    rep = stabilise_row(small, rings=4)
    assert rep["kept"], rep
    assert any(f.startswith("scaled") for f in rep["flags"])


def test_row_at_headline_is_not_scaled():
    """No headline, or a table already at it, leaves the row alone."""
    from optivibe_gym.stabilise import to_headline
    from optivibe_gym.to_optiland import objective_efl

    row = copy.deepcopy(TRIPLET)
    assert to_headline(row)[1] is None
    row["spec"]["headline_efl"] = objective_efl(row_to_design(row).design)
    assert to_headline(row)[1] is None


def test_sensor_size_by_class():
    """Small-format classes keep their own sensor; others are judged full frame."""
    from optivibe_gym.stabilise import FULL_FRAME_HALF_DIAGONAL_MM, sensor_half_diagonal

    assert sensor_half_diagonal("telephoto", 3.0) == FULL_FRAME_HALF_DIAGONAL_MM
    assert sensor_half_diagonal("phone", 3.6) == 3.6
    assert sensor_half_diagonal("phone", 0.4) == 3.0  # f=1 table: class default
    # Above the class range the lens is not small-format: full frame.
    assert sensor_half_diagonal("machine-vision", 40.0) == FULL_FRAME_HALF_DIAGONAL_MM
    assert sensor_half_diagonal("phone", 20.0) == FULL_FRAME_HALF_DIAGONAL_MM
    assert sensor_half_diagonal("phone", 8.0) == 8.0  # edge of the range stays


def test_small_sensor_is_read_at_picture_height_frequencies():
    """A phone-class lens is tested at its sensor size, at full-frame-equivalent lp/mm."""
    from optivibe_gym.stabilise import camera_mtf, image_height

    d = with_stop(row_to_design(TRIPLET).design, 3)
    full = camera_mtf(d)
    small = camera_mtf(d, "phone")
    assert full["freqs_lpmm"] == [10.0, 30.0]
    # The report rounds the sensor to 3 decimals; the frequencies use it unrounded.
    k = 21.63 / image_height(d)
    assert small["freqs_lpmm"] == pytest.approx([10 * k, 30 * k], abs=0.01)
    # Same geometric blur per picture height; the small sensor adds diffraction.
    assert small["axis_mtf30"] <= full["axis_mtf30"] + 0.02


# A wide-angle front-plate lens (made up): a flat plate then a tight meniscus
# makes the pupil so aberrated that paraxial ray aiming misses the first lens.
WIDE = {
    "id": "TEST-wide",
    "lens_class": "camera-prime",
    "index_line": "d",
    "spec": {
        "aperture": {"type": "image_FNO", "value": 3.0},
        "field": {"type": "half_angle_deg", "max": 70.0},
    },
    "printed": {"efl": "1.0"},
    "surfaces": [
        {"radius": "inf", "thickness": "inf", "material": AIR, "role": "object"},
        {"label_in_patent": "1", "radius": "inf", "thickness": "0.4", "material": {"name": None, "nd": "1.88", "vd": "40.0"}},
        {"label_in_patent": "2", "radius": "1.4", "thickness": "0.8", "material": AIR},
        {"label_in_patent": "3", "radius": "inf", "thickness": "0.3", "material": AIR, "is_stop": True},
        {"label_in_patent": "4", "radius": "2.0", "thickness": "1.2", "material": SK16},
        {"label_in_patent": "5", "radius": "-3.0", "thickness": None, "material": AIR},
    ],
}


def test_robust_aiming_is_always_on():
    """Every lens is aimed by solving for the real stop, wide field or not."""
    import numpy as np

    from optivibe_gym.to_optiland import to_optic

    wide = to_optic(row_to_design(WIDE).design)
    assert wide.ray_tracer.ray_aiming_config["mode"] == "robust"
    wide.trace_generic(0.0, 1.0, 0.0, 0.0, 0.5876)
    assert np.all(np.isfinite(np.asarray(wide.surfaces.y[-1])))
    # A design whose paraxial chief ray traces is aimed the same way (owner,
    # 2026-12-14): its scores move to the real beam.
    triplet = to_optic(row_to_design(TRIPLET).design)
    assert triplet.ray_tracer.ray_aiming_config["mode"] == "robust"


def _odd_row():
    row = copy.deepcopy(TRIPLET)
    row["surfaces"][1]["asphere"] = {
        "type": "odd",
        "k": 0.0,
        "coeffs": {"A3": "0.002", "A4": "0.001", "A5": "-0.0005"},
    }
    return row


def test_odd_asphere_terms_load_and_trace_as_odd_asphere():
    """Odd powers load, reach optiland's odd asphere at index power-1, and scale."""
    from optivibe_gym.stabilise import scale_design
    from optivibe_gym.to_optiland import to_optic

    d = row_to_design(_odd_row()).design
    assert d.surfaces[0].asph == {3: 0.002, 4: 0.001, 5: -0.0005}
    geom = to_optic(d).surfaces.surfaces[1].geometry
    assert geom.coefficients[:5] == [0.0, 0.0, 0.002, 0.001, -0.0005]
    r, R = 3.0, 22.01359
    base = r**2 / (R * (1 + (1 - r**2 / R**2) ** 0.5))
    expected = base + 0.002 * r**3 + 0.001 * r**4 - 0.0005 * r**5
    assert float(geom.sag(0.0, r)) == pytest.approx(expected, rel=1e-9)
    big = scale_design(d, 2.0)
    assert big.surfaces[0].asph[3] == pytest.approx(0.002 / 4)
    # An even-type table may not carry odd terms.
    bad = _odd_row()
    bad["surfaces"][1]["asphere"]["type"] = "even"
    with pytest.raises(RowError):
        row_to_design(bad)


def test_even_aspheres_still_use_the_even_asphere():
    """No odd power: the surface stays an even asphere (scores do not move)."""
    from optivibe_gym.to_optiland import to_optic

    row = _odd_row()
    row["surfaces"][1]["asphere"]["coeffs"] = {"A4": "0.001"}
    geom = to_optic(row_to_design(row).design).surfaces.surfaces[1].geometry
    assert type(geom).__name__ == "EvenAsphere"


def test_object_row_with_null_thickness_is_an_object_at_infinity():
    """Null thickness on the object row only means infinity; mid-lens still refused."""
    import math

    for tag in ({"label_in_patent": "0"}, {"label_in_patent": "Object"}, {"label_in_patent": "1"}):
        row = copy.deepcopy(TRIPLET)
        row["surfaces"][0] = {**tag, "radius": "inf", "thickness": None, "material": AIR}
        d = row_to_design(row).design
        assert math.isinf(d.spec.object_distance)
        assert len(d.surfaces) == 6
    mid = copy.deepcopy(TRIPLET)
    mid["surfaces"][3]["thickness"] = None
    with pytest.raises(RowError, match="thickness missing"):
        row_to_design(mid)
    # A first row that is a real lens surface (glass, own radius) is not an object.
    lens_first = copy.deepcopy(TRIPLET)
    lens_first["surfaces"][0] = {"label_in_patent": "1", "radius": "22.0", "thickness": None, "material": SK16}
    with pytest.raises(RowError, match="thickness missing"):
        row_to_design(lens_first)


def test_stabilise_labels_stay_aligned_with_an_unmarked_object_row():
    """The object row is dropped from the labels the same way as the loader does."""
    row = copy.deepcopy(TRIPLET)
    row["surfaces"][0] = {"label_in_patent": "0", "radius": "inf", "thickness": None, "material": AIR}
    rep = stabilise_row(row, rings=4)
    assert rep["kept"], rep
    assert rep["stop_label"] == "stop"  # no stated stop: the plane scan's plane
    assert rep["row"]["surfaces"][0]["role"] == "object"
    assert sum(bool(s.get("is_stop")) for s in rep["row"]["surfaces"]) == 1
    assert rep["row"]["surfaces"][-1]["thickness"] > 30.0
