"""Tests for the patent loader and the optiland converter."""

from __future__ import annotations

import copy
import math
import os
from pathlib import Path

import pytest

from optivibe_gym.design import Glass
from optivibe_gym.patent_loader import (
    COVER_GLASS,
    RowError,
    load_dataset,
    num,
    row_to_design,
)
from optivibe_gym.to_optiland import _coefficients, objective_efl, to_optic

# A cemented achromat, written the way the data side writes rows.
DOUBLET = {
    "id": "TEST-doublet",
    "lens_class": "singlet-doublet",
    "index_line": "d",
    "spec": {
        "aperture": {"type": "EPD", "value": "10"},
        "field": {"type": "half_angle_deg", "max": "1.0"},
        "object_distance": "inf",
    },
    "printed": {"efl": "100.0"},
    "stop": {"stated": True},
    "surfaces": [
        {
            "radius": "inf",
            "thickness": "inf",
            "material": {"name": "AIR"},
            "role": "object",
        },
        {
            "radius": "61.47",
            "thickness": "6.0",
            "material": {"name": None, "nd": "1.5168", "vd": "64.17"},
            "is_stop": True,
        },
        {
            "radius": "-44.64",
            "thickness": "2.5",
            "material": {"name": None, "nd": "1.6727", "vd": "32.21"},
        },
        {"radius": "-129.94", "thickness": "95.0", "material": {"name": "AIR"}},
    ],
}


def test_num_parses_printed_values():
    """Printed strings parse to floats, infinity or None."""
    assert num("1.5") == 1.5
    assert num("inf") == math.inf
    assert num("−1.0") == -1.0
    assert num("NOT STATED") is None
    assert num(None) is None


def test_doublet_matches_direct_optiland_build():
    """A loaded row has the same EFL as the lens built by hand in optiland."""
    from optiland.materials import AbbeMaterial
    from optiland.optic import Optic

    row = row_to_design(DOUBLET)
    assert row.design.flags == ["wavelengths: default d-line set"]
    ref = Optic()
    ref.surfaces.add(index=0, radius=math.inf, thickness=math.inf)
    ref.surfaces.add(
        index=1,
        radius=61.47,
        thickness=6.0,
        is_stop=True,
        material=AbbeMaterial(1.5168, 64.17, model="buchdahl"),
    )
    ref.surfaces.add(
        index=2,
        radius=-44.64,
        thickness=2.5,
        material=AbbeMaterial(1.6727, 32.21, model="buchdahl"),
    )
    ref.surfaces.add(index=3, radius=-129.94, thickness=95.0)
    ref.surfaces.add(index=4)
    ref.set_aperture("EPD", 10.0)
    ref.fields.set_type("angle")
    ref.fields.add(y=0)
    ref.wavelengths.add(0.5876, is_primary=True)
    assert objective_efl(row.design) == pytest.approx(float(ref.paraxial.f2()))


def test_e_line_rows_use_e_line_glass():
    """An e-line row keeps its glass at the e-line and an e-line primary."""
    row = copy.deepcopy(DOUBLET)
    row["index_line"] = "e"
    design = row_to_design(row).design
    assert design.surfaces[0].glass == Glass(1.5168, 64.17, "e")
    assert design.spec.primary_um == pytest.approx(0.54607)
    to_optic(design)  # builds with AbbeMaterialE


def test_aspheric_terms_map_to_optiland_list_from_r2():
    """A4, A6, ... land at the right index of optiland's list."""
    assert _coefficients({4: 1e-5, 8: 3e-9}) == [0.0, 1e-5, 0.0, 3e-9]
    row = copy.deepcopy(DOUBLET)
    row["surfaces"][1]["asphere"] = {
        "type": "even",
        "k": "-1.0",
        "coeffs": {"A4": "2.0E-06", "A6": "0"},
    }
    surf = row_to_design(row).design.surfaces[0]
    assert surf.conic == -1.0
    assert surf.asph == {4: 2.0e-6}


def test_missing_stop_gets_flagged_placeholder():
    """No stated stop gives a flagged placeholder; an explicit index wins."""
    row = copy.deepcopy(DOUBLET)
    row["surfaces"][1]["is_stop"] = False
    design = row_to_design(row).design
    assert design.stop_index == 0
    assert any("PLACEHOLDER" in f for f in design.flags)
    assert row_to_design(row, stop_index=2).design.stop_index == 2


def test_cover_glass_without_index_uses_iso_default():
    """An unstated cover glass becomes the ISO 8255 glass, flagged."""
    row = copy.deepcopy(DOUBLET)
    row["surfaces"][0] = {
        "radius": "inf",
        "thickness": "0.17",
        "role": "object",
        "material": {"name": "COVER GLASS (index not stated)"},
    }
    design = row_to_design(row).design
    assert design.object_medium[0] == (COVER_GLASS, 0.17)
    assert any("ISO 8255" in f for f in design.flags)


def test_bad_rows_raise():
    """Rows that cannot describe a lens raise RowError."""
    row = copy.deepcopy(DOUBLET)
    row["surfaces"][2]["radius"] = "0"
    with pytest.raises(RowError):
        row_to_design(row)
    row = copy.deepcopy(DOUBLET)
    row["spec"]["aperture"] = None
    with pytest.raises(RowError):
        row_to_design(row)


# The 11-row microscope pilot ships with the tests; PATENT_GYM_DATA overrides it.
PILOT = os.environ.get("PATENT_GYM_DATA") or str(
    Path(__file__).parent / "data" / "patent_gym_pilot"
)


@pytest.mark.skipif(not PILOT, reason="set PATENT_GYM_DATA to the patent_gym folder")
def test_every_row_matches_its_printed_efl():
    """Every pilot row's paraxial EFL matches the printed value to 1e-3."""
    rows = load_dataset(Path(PILOT))
    assert rows
    for row in rows:
        printed = num(row.printed.get("efl"))
        if printed:
            assert abs(objective_efl(row.design)) == pytest.approx(printed, rel=1e-3), (
                row.id
            )
