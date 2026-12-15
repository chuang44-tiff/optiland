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

import logging
import math
import warnings
from typing import TYPE_CHECKING, Any

from optivibe_gym.to_optiland import FIELD_POINTS, scalar, to_optic

if TYPE_CHECKING:
    from optivibe_gym.design import Design

log = logging.getLogger(__name__)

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
    """Trace one meridional ray; heights and directions after each surface.

    A ray the robust aimer cannot place (it raises ``ValueError``) does not
    exist in the real lens: it is vignetted, and every value is NaN.
    """
    try:
        optic.trace_generic(0.0, hy, 0.0, py, optic.primary_wavelength)
    except ValueError:
        log.debug("ray (hy=%s, py=%s) cannot be aimed: vignetted", hy, py)
        nan = [math.nan] * len(optic.surfaces.surfaces)
        return list(nan), list(nan), list(nan)
    s = optic.surfaces
    return _flat(s.y), _flat(s.M), _flat(s.N)


def _max_heights(rays: list[list[float]], missing: float) -> list[float]:
    """Per-surface largest |y| over the rays that traced to it.

    A NaN or infinite height (a vignetted ray, or one that missed the surface)
    is skipped; ``missing`` stands for a surface no ray traced to.
    """
    out = []
    for column in zip(*rays, strict=True):
        vals = [abs(v) for v in column if math.isfinite(v)]
        out.append(max(vals) if vals else missing)
    return out


def rim_heights(optic: Any) -> list[float]:
    """Largest ray height |y| on every surface of an optic, from real rays.

    Three meridional rays are traced: the on-axis marginal ray and the upper
    and lower rim rays at full field. The heights are the clear semi-apertures
    of the beam (no vignetting is applied). A rim ray the robust aimer cannot
    place does not exist in the lens: it is vignetted, and the heights come
    from the rays that trace.

    Args:
        optic: An optiland optic built by ``to_optic``.

    Returns:
        One height per optic surface, object surface first.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rays = [
            _ray(optic, hy, py)[0] for hy, py in ((0.0, 1.0), (1.0, 1.0), (1.0, -1.0))
        ]
    return _max_heights(rays, math.inf)


def clear_apertures(
    design: Design, vignetting: float = 1.0, optic: Any = None
) -> list[float | None]:
    """The clear semi-aperture of every lens surface, from real rays.

    Per surface, the largest height of the on-axis marginal rays (pupil +1 and
    -1) and, at every scored field point (``FIELD_POINTS``, the axis aside),
    of the rim rays at pupil ``+vignetting`` and ``-vignetting`` (upper and
    lower, meridional) and of the chief ray. ``vignetting = 1.0`` gives the
    unvignetted rim of every field; a ray the aimer cannot place is vignetted
    (the heights come from the rays that trace); a smaller value lets each
    field's beam be clipped, as on a real lens. Under real aiming the lower rim
    ray of the full field often cannot be aimed, so the smaller fields set the
    rim the beam they carry needs. A printed ``semi_diameter`` replaces the
    derived value for its surface.

    Args:
        design: The design (normally with the stop placed).
        vignetting: Pupil fraction of the rim rays of each field, in (0, 1].
        optic: The optic of ``design`` without apertures; built when None.

    Returns:
        One entry per ``design.surfaces``: the semi-aperture, or None when
        no height could be traced (and none is printed).

    Raises:
        ValueError: If ``vignetting`` is outside (0, 1].
    """
    if not 0.0 < vignetting <= 1.0:
        raise ValueError(f"vignetting must be in (0, 1], got {vignetting}")
    first = max(len(design.object_medium), 1)
    n = len(design.surfaces)
    derived: list[float | None] = [None] * n
    try:
        optic = optic if optic is not None else to_optic(design)
        rays = [(0.0, 1.0), (0.0, -1.0)]
        for hy in FIELD_POINTS:
            if hy > 0.0:
                rays += [(hy, vignetting), (hy, -vignetting), (hy, 0.0)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            traced = [_ray(optic, hy, py)[0] for hy, py in rays]
        heights = _max_heights(traced, math.nan)
        span = heights[first : first + n]
        if len(span) == n:
            derived = [h if math.isfinite(h) and h > 0 else None for h in span]
    except Exception:  # noqa: BLE001 - no derivable apertures; printed ones remain
        log.debug("clear-aperture trace failed", exc_info=True)
    return [
        s.semi_diameter if s.semi_diameter is not None and s.semi_diameter > 0 else d
        for s, d in zip(design.surfaces, derived, strict=True)
    ]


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


def _refracting(design: Design) -> list[bool]:
    """Per lens surface, whether the medium changes across it.

    A surface with the same medium on both sides (air to air, such as a
    separate stop plane) does not refract, so it carries no angle-of-incidence
    load.
    """
    before = design.object_medium[-1][0] if design.object_medium else None
    out = []
    for s in design.surfaces:
        same = (before is None and s.glass is None) or (
            before is not None
            and s.glass is not None
            and (before.n, before.v) == (s.glass.n, s.glass.v)
        )
        out.append(not same)
        before = s.glass
    return out


def aoi_load(design: Design) -> dict[str, float]:
    """How hard the lens works its rays: rim angles of incidence.

    Per surface the rim angle is ``|aoi_mar| + |aoi_chf|`` (degrees), the
    on-axis marginal ray plus the full-field chief ray from ``surface_rows``,
    a first-order stand-in for the upper rim ray at full field. Only refracting
    surfaces count (not an air-to-air stop plane).

    Args:
        design: The design (normally the polished one).

    Returns:
        ``aoi_rms_deg`` (RMS of the rim angle over the lens surfaces) and
        ``aoi_max_deg``; both nan when a ray fails to trace.
    """
    bad = {"aoi_rms_deg": math.nan, "aoi_max_deg": math.nan}
    try:
        rows = surface_rows(design)
    except Exception:  # noqa: BLE001 - an untraceable lens has no AOI load
        log.debug("aoi trace failed", exc_info=True)
        return bad
    angles = [
        abs(r["aoi_mar"]) + abs(r["aoi_chf"])
        for r, refracts in zip(rows, _refracting(design), strict=True)
        if refracts
    ]
    if not angles or not all(math.isfinite(a) for a in angles):
        return bad
    rms = math.sqrt(sum(a * a for a in angles) / len(angles))
    return {"aoi_rms_deg": rms, "aoi_max_deg": max(angles)}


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
