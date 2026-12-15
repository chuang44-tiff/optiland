"""Tool-neutral lens design: the one object every adapter converts to and from.

The patent loader, the model-text parser and the optiland converter all meet
here, so the gym never depends on optiland conventions outside ``to_optiland``.
Lengths are in millimetres and wavelengths in micrometres.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

IndexLine = Literal["d", "e"]
ApertureType = Literal["EPD", "image_FNO", "object_NA"]
FieldType = Literal["half_angle_deg", "object_height", "image_height"]

INF = math.inf


@dataclass(frozen=True)
class Glass:
    """A glass given by its index and Abbe number at one reference line.

    Attributes:
        n: Refractive index at the reference line.
        v: Abbe number at the reference line.
        line: Reference line, ``"d"`` (587.6 nm) or ``"e"`` (546.1 nm).
        assumed: True when the value is a documented default, not data.
    """

    n: float
    v: float
    line: IndexLine = "d"
    assumed: bool = False


@dataclass
class Surface:
    """One surface and the medium that follows it.

    Attributes:
        radius: Radius of curvature; ``math.inf`` for a flat surface.
        thickness: Axial distance to the next surface.
        glass: Medium after the surface; ``None`` means air.
        conic: Conic constant.
        asph: Even aspheric terms keyed by power, e.g. ``{4: 1e-5, 6: -2e-7}``.
        semi_diameter: Clear semi-aperture, if known.
        is_stop: True for the aperture stop.
    """

    radius: float
    thickness: float
    glass: Glass | None = None
    conic: float = 0.0
    asph: dict[int, float] = field(default_factory=dict)
    semi_diameter: float | None = None
    is_stop: bool = False


@dataclass
class SystemSpec:
    """First-order specification of the system.

    Attributes:
        aperture_type: How the aperture is given.
        aperture_value: Aperture value in the units of ``aperture_type``.
        field_type: How the field is given.
        field_max: Maximum field (degrees for angles, mm for heights).
        wavelengths_um: Wavelengths in micrometres.
        primary_um: Primary wavelength in micrometres.
        object_distance: Object to first surface distance; ``math.inf`` if
            the object is at infinity.
        image_at_infinity: True for afocal-output designs such as
            infinity-corrected objectives; the converter adds an ideal tube lens.
        tube_lens_efl: Focal length of that ideal tube lens.
    """

    aperture_type: ApertureType
    aperture_value: float
    field_type: FieldType
    field_max: float
    wavelengths_um: list[float]
    primary_um: float
    object_distance: float = INF
    image_at_infinity: bool = False
    tube_lens_efl: float | None = None


@dataclass
class Design:
    """A complete lens: system spec, object-space media and lens surfaces.

    Attributes:
        spec: First-order specification.
        surfaces: Lens surfaces in order; the last thickness is the distance
            to the image (or to the tube lens when ``image_at_infinity``).
        object_medium: Media between the object and the first lens surface,
            as ``(glass, thickness)`` pairs; ``glass`` None means air. The
            first pair starts at the object.
        flags: Placeholder or assumption notes collected while building.
        image_medium: Fixed flat media between the last lens surface's gap and
            the image, as ``(glass, thickness)`` pairs: each pair is one flat
            surface followed by that medium for that thickness. Used by an
            objective traced from the infinity side, whose specimen side
            (cover glass, immersion layers) lies behind the last lens; the
            last lens surface's own thickness is then the working distance.
            Never varied, never part of the edge or rim checks.
    """

    spec: SystemSpec
    surfaces: list[Surface]
    object_medium: list[tuple[Glass | None, float]] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    image_medium: list[tuple[Glass | None, float]] = field(default_factory=list)

    @property
    def stop_index(self) -> int | None:
        """Index of the stop surface in ``surfaces``, or None if unset."""
        for i, s in enumerate(self.surfaces):
            if s.is_stop:
                return i
        return None

    def elements(self) -> list[list[int]]:
        """Group surface indices into elements.

        Returns:
            One list per element of the surface indices bounding its glass.
            A cemented group yields one list per glass, sharing the interface
            surface.
        """
        out: list[list[int]] = []
        for i, s in enumerate(self.surfaces[:-1]):
            if s.glass is not None:
                out.append([i, i + 1])
        return out
