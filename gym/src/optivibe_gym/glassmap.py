"""The glass map: which (nd, vd) pairs a real optical glass can have.

The model writes free nd/vd numbers, so a range check alone lets it pick a glass
that does not exist (nd 1.90 with vd 90) and get colour correction for free.
This module holds the feasibility region, a table of the lowest and highest nd
per 1-unit vd bin, frozen in ``text/glass_map.json`` by
``gym/scripts/build_glass_map.py`` from optiland's bundled glass catalogues. It
assigns no glass name to anything. Dataset (patent) rows are never checked here:
patents hold real glasses.

This module imports nothing from the rest of the gym, so ``table_parser`` and
``edits`` can both use it.
"""

from __future__ import annotations

import json
import math
from importlib import resources
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable

_DATA = json.loads(
    resources.files("optivibe_gym").joinpath("text/glass_map.json").read_text()
)

GLASS_MAP_VERSION: int = _DATA["version"]
_VD_MIN: int = _DATA["vd_min"]
_BINS: list[list[float]] = _DATA["bins"]
_VD_LO, _VD_HI = _DATA["vd_range"]

# A glass the task itself uses counts as the same glass within these.
ALLOW_ND = 1e-4
ALLOW_VD = 0.05


def on_glass_map(nd: float, vd: float) -> bool:
    """Whether (nd, vd) lies inside the region spanned by real optical glasses.

    Args:
        nd: Refractive index at the d-line.
        vd: Abbe number (nd - 1) / (nF - nC).

    Returns:
        True when the pair is on the map; False when it is off the map or not a
        finite number.
    """
    if not (math.isfinite(nd) and math.isfinite(vd)):
        return False
    if not _VD_LO <= vd <= _VD_HI:
        return False
    k = math.floor(vd) - _VD_MIN
    if not 0 <= k < len(_BINS):
        return False
    lo, hi = _BINS[k]
    return lo <= nd <= hi


def is_task_glass(
    nd: float, vd: float, allowed: Iterable[tuple[float, float]] = ()
) -> bool:
    """Whether (nd, vd) matches one of the task's own glasses.

    Args:
        nd: Refractive index at the d-line.
        vd: Abbe number.
        allowed: ``(nd, vd)`` pairs of the task's reference glasses.

    Returns:
        True within ``ALLOW_ND`` and ``ALLOW_VD`` of any pair.
    """
    return any(abs(nd - a) <= ALLOW_ND and abs(vd - b) <= ALLOW_VD for a, b in allowed)


def glass_allowed(
    nd: float, vd: float, allowed: Iterable[tuple[float, float]] = ()
) -> bool:
    """Whether a model-written glass may be used.

    It may be used when it is on the glass map, or when it matches one of the
    task's own glasses (``allowed``), so a patent's real glass stays reachable
    in its own episode.

    Args:
        nd: Refractive index at the d-line.
        vd: Abbe number.
        allowed: ``(nd, vd)`` pairs of the task's reference glasses.

    Returns:
        True when the glass is acceptable.
    """
    return on_glass_map(nd, vd) or is_task_glass(nd, vd, allowed)
