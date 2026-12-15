"""Convert a tool-neutral Design into an optiland Optic.

This is the only module that knows optiland's conventions: even-asphere
coefficient lists start at r^2 (odd-asphere lists at r^1), aperture and field
type names, and the ideal (paraxial) surface used as a tube lens for
infinity-corrected designs.
"""

from __future__ import annotations

import math
from dataclasses import replace

from optiland.materials import AbbeMaterial, AbbeMaterialE
from optiland.optic import Optic
from optiland.physical_apertures.radial import RadialAperture
from optivibe_gym.design import Design, Glass

_APERTURE = {"EPD": "EPD", "image_FNO": "imageFNO", "object_NA": "objectNA"}
_FIELD = {
    "half_angle_deg": "angle",
    "object_height": "object_height",
    "image_height": "paraxial_image_height",
}
FIELD_POINTS = (0.0, 0.7, 1.0)


def scalar(value) -> float:
    """A Python float from an optiland result (number, 0-d or 1-element array).

    NumPy 2.5 refuses ``float()`` on 1-element arrays, which optiland returns
    in several places, so every conversion goes through here.

    Args:
        value: A number, array or tensor holding exactly one value.

    Returns:
        The value as a float.
    """
    import numpy as np

    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    arr = np.asarray(value, dtype=float).reshape(-1)
    if arr.size != 1:
        raise ValueError(f"expected one value, got {arr.size}")
    return float(arr[0])


def material(glass: Glass | None):
    """Optiland material for a Glass, or ``"air"`` for None.

    Args:
        glass: The glass, or None for air.

    Returns:
        An optiland material or the string ``"air"``.
    """
    if glass is None:
        return "air"
    if glass.line == "e":
        return AbbeMaterialE(glass.n, glass.v)
    return AbbeMaterial(glass.n, glass.v, model="buchdahl")


def _coefficients(asph: dict[int, float]) -> list[float]:
    """Power-keyed terms to optiland's list, whose index 0 is the r^2 term."""
    if not asph:
        return []
    coeffs = [0.0] * (max(asph) // 2)
    for power, value in asph.items():
        coeffs[power // 2 - 1] = value
    return coeffs


def _odd_coefficients(asph: dict[int, float]) -> list[float]:
    """Power-keyed terms to optiland's odd-asphere list, index 0 = the r^1 term."""
    coeffs = [0.0] * max(asph)
    for power, value in asph.items():
        coeffs[power - 1] = value
    return coeffs


# Relative slack on a clear aperture: rays that sit on the stop edge by
# construction (the pupil rim) must not be clipped by rounding.
APERTURE_MARGIN = 1e-6


def set_clear_apertures(
    lens: Optic, design: Design, apertures: list[float | None]
) -> None:
    """Make each lens surface clip rays beyond its clear semi-aperture.

    ``Surface.set_semi_aperture`` only records a number (the edge-thickness
    operand reads it); a ray is clipped (intensity 0) only by a physical
    aperture, so both are set.

    Args:
        lens: The optic built from ``design`` (modified in place).
        design: The design.
        apertures: One semi-aperture per ``design.surfaces``; None leaves a
            surface open.

    Raises:
        ValueError: If ``apertures`` has the wrong length.
    """
    if len(apertures) != len(design.surfaces):
        raise ValueError("one aperture per lens surface is needed")
    first = max(len(design.object_medium), 1)
    for j, h in enumerate(apertures):
        if h is None:
            continue
        surf = lens.surfaces[first + j]
        surf.set_semi_aperture(r_max=h)
        surf.aperture = RadialAperture(r_max=h * (1.0 + APERTURE_MARGIN))


def to_optic(
    design: Design,
    field_points: tuple[float, ...] = FIELD_POINTS,
    apertures: list[float | None] | None = None,
) -> Optic:
    """Build an optiland Optic from a Design.

    Args:
        design: The design to convert.
        field_points: Field positions as fractions of the maximum field.
        apertures: Clear semi-aperture per lens surface (see
            ``raydata.clear_apertures``); rays beyond it are clipped. None
            leaves every surface open.

    Returns:
        The optic. For ``image_at_infinity`` designs an ideal lens of focal
        length ``tube_lens_efl`` follows the last surface and the image lies
        at its focus.

    Raises:
        ValueError: If the design has no stop or an infinite-output design
            has no tube lens focal length.
    """
    spec = design.spec
    if design.stop_index is None:
        raise ValueError("design has no stop")
    lens = Optic()
    media = design.object_medium or [(None, spec.object_distance)]
    first_glass, first_t = media[0]
    lens.surfaces.add(
        index=0, radius=math.inf, thickness=first_t, material=material(first_glass)
    )
    idx = 1
    for glass, t in media[1:]:
        lens.surfaces.add(
            index=idx, radius=math.inf, thickness=t, material=material(glass)
        )
        idx += 1
    for s in design.surfaces:
        kwargs = {
            "index": idx,
            "radius": s.radius,
            "thickness": s.thickness,
            "material": material(s.glass),
            "is_stop": s.is_stop,
            "conic": s.conic,
        }
        if s.asph:
            if any(p % 2 for p in s.asph):
                kwargs["surface_type"] = "odd_asphere"
                kwargs["coefficients"] = _odd_coefficients(s.asph)
            else:
                kwargs["surface_type"] = "even_asphere"
                kwargs["coefficients"] = _coefficients(s.asph)
        lens.surfaces.add(**kwargs)
        idx += 1
    for glass, t in design.image_medium:
        lens.surfaces.add(
            index=idx, radius=math.inf, thickness=t, material=material(glass)
        )
        idx += 1
    if spec.image_at_infinity:
        if not spec.tube_lens_efl:
            raise ValueError("image_at_infinity needs tube_lens_efl")
        lens.surfaces.add(
            index=idx,
            surface_type="paraxial",
            f=spec.tube_lens_efl,
            thickness=spec.tube_lens_efl,
        )
        idx += 1
    lens.surfaces.add(index=idx)

    lens.set_aperture(_APERTURE[spec.aperture_type], spec.aperture_value)
    lens.fields.set_type(_FIELD[spec.field_type])
    for frac in field_points:
        lens.fields.add(y=frac * spec.field_max)
    for w in spec.wavelengths_um:
        lens.wavelengths.add(w, is_primary=math.isclose(w, spec.primary_um))
    # Real (robust) ray aiming on every lens (owner, 2026-12-14: "no use ray
    # aiming for all this is the only proper way"). Paraxial aiming misses the
    # real stop on a wide-field lens even when the chief ray traces.
    lens.ray_tracer.set_aiming("robust")
    if apertures is not None:
        # After the aiming choice: aiming must see the unclipped lens.
        set_clear_apertures(lens, design, apertures)
    return lens


def unaimable_chief_field(
    optic: Optic,
    field_points: tuple[float, ...] = FIELD_POINTS,
    wavelength: float | None = None,
) -> float | None:
    """The first field point whose chief ray cannot be aimed, or None.

    A chief ray (centre of the pupil) that cannot be aimed through the stop, or
    that does not reach the image with finite coordinates, means the lens has
    no real beam at that field; the design is then not traceable.

    Args:
        optic: An optic built by ``to_optic``.
        field_points: Field positions as fractions of the maximum field.
        wavelength: Wavelength in micrometres; the primary one when None.

    Returns:
        The failing field fraction, or None when every chief ray aims.
    """
    import warnings

    import numpy as np

    wl = optic.primary_wavelength if wavelength is None else wavelength
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for hy in field_points:
            try:
                optic.trace_generic(0.0, hy, 0.0, 0.0, wl)
                if not np.all(np.isfinite(np.asarray(optic.surfaces.y[-1]))):
                    return hy
            except Exception:  # noqa: BLE001 - any aiming failure means "no"
                return hy
    return None


def chief_rays_aim(
    optic: Optic,
    field_points: tuple[float, ...] = FIELD_POINTS,
    wavelength: float | None = None,
) -> bool:
    """Whether the chief ray can be aimed at every field point."""
    return unaimable_chief_field(optic, field_points, wavelength) is None


def objective_efl(design: Design) -> float:
    """Paraxial focal length of the lens surfaces alone, without a tube lens.

    Args:
        design: The design.

    Returns:
        The effective focal length at the primary wavelength.
    """
    spec = design.spec
    bare = Design(
        spec=type(spec)(**{**spec.__dict__, "image_at_infinity": False}),
        surfaces=design.surfaces,
        object_medium=design.object_medium,
        image_medium=design.image_medium,
    )
    return scalar(to_optic(bare).paraxial.f2())


def as_d_line(design: Design) -> Design:
    """A copy of the design with every glass restated at the d-line.

    The model reads and writes nd/vd only, so e-line patent glasses are
    converted through optiland's e-line Abbe model before they are shown.

    Args:
        design: The design, with glasses at any supported line.

    Returns:
        A new design; glasses already at the d-line are kept as they are.
    """

    def convert(glass: Glass | None) -> Glass | None:
        if glass is None or glass.line == "d":
            return glass
        mat = material(glass)
        nd, nf, nc = (scalar(mat.n(w)) for w in (0.5876, 0.4861, 0.6563))
        return Glass(n=nd, v=(nd - 1) / (nf - nc), line="d", assumed=glass.assumed)

    surfaces = [replace(s, glass=convert(s.glass)) for s in design.surfaces]
    media = [(convert(g), t) for g, t in design.object_medium]
    tail = [(convert(g), t) for g, t in design.image_medium]
    return replace(design, surfaces=surfaces, object_medium=media, image_medium=tail)
