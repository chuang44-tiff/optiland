"""Per-surface real-ray data, for the optional report block.

One row per lens surface, numbered as the model sees them: the marginal ray
(on axis, edge of the pupil) and the chief ray (full field, centre of the
pupil), each with its height on the surface and its real angle of incidence
in degrees, signed. A large marginal-ray angle marks a surface that makes
spherical aberration; a large chief-ray angle, one that makes the field
aberrations.

Column codes are data headers; the words that explain them live in
``phrases.json`` (``report_raydata``), written by agy.
"""

from __future__ import annotations

import math
import warnings
from typing import TYPE_CHECKING, Any

from optivibe_gym.to_optiland import scalar, to_optic

if TYPE_CHECKING:
    from optivibe_gym.design import Design

COLUMNS = ("surf", "y_mar", "aoi_mar", "y_chf", "aoi_chf")


def _flat(values: Any) -> list[float]:
    """A backend array as a flat list of floats."""
    import numpy as np

    return [float(v) for v in np.ravel(np.asarray(values, dtype=float))]


def _aoi_deg(optic: Any, k: int, y: float, m_in: float, n_in: float) -> float:
    """Signed angle of incidence (degrees) of a meridional ray at surface k."""
    import numpy as np

    geom = optic.surfaces[k].geometry
    h = 1e-6 * max(1.0, abs(y))
    dz = (
        scalar(geom.sag(np.array([0.0]), np.array([y + h])))
        - scalar(geom.sag(np.array([0.0]), np.array([y - h])))
    ) / (2 * h)
    # surface normal in the (y, z) plane, pointing along +z
    ny, nz = -dz, 1.0
    norm = math.hypot(ny, nz)
    ny, nz = ny / norm, nz / norm
    dot = m_in * ny + n_in * nz
    cross = m_in * nz - n_in * ny
    return math.degrees(math.atan2(cross, dot))


def _ray(
    optic: Any, hy: float, py: float
) -> tuple[list[float], list[float], list[float]]:
    """Trace one meridional ray; heights and directions after each surface."""
    optic.trace_generic(0.0, hy, 0.0, py, optic.primary_wavelength)
    s = optic.surfaces
    return _flat(s.y), _flat(s.M), _flat(s.N)


def surface_rows(design: Design) -> list[dict[str, float]]:
    """Marginal and chief ray height and angle of incidence, per lens surface.

    Args:
        design: The design to describe (normally the one the report shows).

    Returns:
        One dict per lens surface, keyed by ``COLUMNS``.
    """
    optic = to_optic(design)
    first = max(len(design.object_medium), 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ym, mm, nm = _ray(optic, 0.0, 1.0)
        yc, mc, nc = _ray(optic, 1.0, 0.0)
    rows = []
    for j in range(len(design.surfaces)):
        k = first + j
        rows.append(
            {
                "surf": j + 1,
                "y_mar": ym[k],
                "aoi_mar": _aoi_deg(optic, k, ym[k], mm[k - 1], nm[k - 1]),
                "y_chf": yc[k],
                "aoi_chf": _aoi_deg(optic, k, yc[k], mc[k - 1], nc[k - 1]),
            }
        )
    return rows


def _fmt(value: float) -> str:
    """Compact number: 3 significant figures, plain zero."""
    if not math.isfinite(value):
        return "nan"
    if abs(value) < 1e-12:
        return "0"
    return f"{value:.3g}"


def surface_table(design: Design) -> str:
    """The rows of ``surface_rows`` as a compact text table.

    Args:
        design: The design to describe.

    Returns:
        A header line of column codes, then one line per surface.
    """
    rows = surface_rows(design)
    lines = [" ".join(COLUMNS)]
    for row in rows:
        lines.append(" ".join([str(row["surf"])] + [_fmt(row[c]) for c in COLUMNS[1:]]))
    return "\n".join(lines)
