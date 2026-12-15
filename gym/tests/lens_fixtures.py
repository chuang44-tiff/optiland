"""Lens rows shared by the run-6 task-start tests (rows as the data side writes them)."""

from __future__ import annotations

import copy

from test_loader import DOUBLET
from test_stabilise import TRIPLET

from optivibe_gym.patent_loader import row_to_design

CROWN = {"name": None, "nd": "1.62041", "vd": "60.32"}
FLINT = {"name": None, "nd": "1.62004", "vd": "36.37"}
AIR = {"name": "AIR"}

# A six-glass gauss-like lens: a singlet, a cemented pair, a flat stop plane, a
# cemented pair that ends in air, a singlet. Every structural kind applies.
GAUSS = {
    "id": "TEST-gauss",
    "lens_class": "camera-prime",
    "index_line": "d",
    "spec": {
        "aperture": {"type": "image_FNO", "value": 4.0},
        "field": {"type": "half_angle_deg", "max": 10.0},
        "last_thickness_is": "unknown",
    },
    "printed": {"efl": "60.0"},
    "surfaces": [
        {"radius": "inf", "thickness": "inf", "material": AIR, "role": "object"},
        {"radius": "40.0", "thickness": "5.0", "material": CROWN},
        {"radius": "200.0", "thickness": "1.0", "material": AIR},
        {"radius": "25.0", "thickness": "6.0", "material": CROWN},
        {"radius": "-60.0", "thickness": "2.0", "material": FLINT},
        {"radius": "18.0", "thickness": "4.0", "material": AIR},
        {"radius": "inf", "thickness": "4.0", "material": AIR, "is_stop": True},
        {"radius": "-20.0", "thickness": "2.0", "material": FLINT},
        {"radius": "30.0", "thickness": "5.0", "material": CROWN},
        {"radius": "-25.0", "thickness": "1.0", "material": AIR},
        {"radius": "60.0", "thickness": "4.0", "material": CROWN},
        {"radius": "-80.0", "thickness": "40.0", "material": AIR},
    ],
}

ROWS = {"doublet": DOUBLET, "triplet": TRIPLET, "gauss": GAUSS}


def design_of(name: str):
    """The fixture row ``name`` as a Design (a fresh copy every call)."""
    return row_to_design(copy.deepcopy(ROWS[name])).design
