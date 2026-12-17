"""Stabilise patent lenses before they become reward targets.

By default this fixes the setup only and never re-optimizes the patent lens:
the aperture stop is placed, and the last air space (the image distance) is
refocused. The patent's radii, glass thicknesses and glasses are left as
printed. ``optimize=True`` (``--optimize``) is a separate mode that goes on to
make the lens buildable (see :func:`stabilise_row`).

Stop (both modes): the stop is always a flat plane in air of its own, never a
lens surface. A stop the patent states wins: its own table row (a flat air-air
row), the agy re-read, the printed text. Otherwise ``microscope-dry`` and
``-immersion`` get an external plane behind the last lens, ``double-gauss`` the
midpoint of the largest air gap, other lenses a scan over the air gaps
(flagged), and a lens with no gap keeps the stop on its first lens surface.
See :func:`_place_stop_plane`.

Quality gate. Camera lenses (object at infinity, field as a half-angle) are
judged by MTF, the way photographic lenses are: each is scaled so its image
circle is full-frame 35 mm, focused for the best MTF on-axis and at 0.7 field
(the edge is left out: with no semi-diameters it would be traced unvignetted),
and kept when the on-axis MTF at 10 lp/mm is at least 0.5 and the 0.7-field
mean of tangential and sagittal MTF at 10 lp/mm is at least 0.4 (owner, direct,
2026-12-10). The MTF is the mean over the design's wavelengths, an
approximation of the polychromatic MTF. Other lenses keep the RMS wavefront
gate (2 waves by default). Every decision is written to ``stabilise_report.json``.

Usage::

    python -m optivibe_gym.stabilise <data_dir> <out_dir> [--jobs N] [--gate W]
    python -m optivibe_gym.stabilise <data_dir> <new_out_dir> --optimize \
        [--vignetting 0.7] [--max-rounds 8] [--jobs N]
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import re
import shutil
import sys
import threading
import time
import warnings
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from optivibe_gym.patent_loader import (
    INFINITY_FIRST,
    NON_LENS_ROLES,
    OBJECTIVE_CLASSES,
    SPECIMEN_FIRST,
    RowError,
    flip_objective_row,
    mark_object_row,
    num,
    objective_reversal_blocker,
    row_to_design,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from optivibe_gym.design import Design

GATE_WAVES = 2.0

# Camera MTF gate (owner, direct, 2026-12-10).
FULL_FRAME_HALF_DIAGONAL_MM = 21.63
CAMERA_AXIS_MTF10 = 0.5
CAMERA_FIELD07_MTF10 = 0.4
# Small-format classes are judged at their own sensor size (owner, direct,
# 2026-12-11): (default half-diagonal mm, plausible own-size range mm). The
# lens's own image height is used when it is in range (the row is at physical
# scale). Below the range the row is a normalised table and takes the class
# default; above it the lens is not small-format (the crawler classes every
# "imaging lens" patent as phone) and is judged at full frame. Other camera
# classes use full frame.
SMALL_SENSORS = {
    "phone": (3.0, (1.0, 8.0)),
    "machine-vision": (5.5, (1.0, 12.0)),
    "automotive": (5.5, (1.0, 12.0)),
}


def off_glass_line(nd: float, vd: float) -> bool:
    """Whether an nd/vd pair lies far off the optical-glass map.

    Catches misprints such as an Abbe number printed as 8.16 for 81.6. No
    catalogue glass has vd below 15 or above 96, and glasses below nd 1.6
    have vd above 30.

    Args:
        nd: Refractive index at the d-line.
        vd: Abbe number.

    Returns:
        True when the pair is implausible.
    """
    return vd < 15.0 or vd > 96.0 or (nd < 1.6 and vd < 30.0)


def is_camera(design: Design) -> bool:
    """Whether a design is judged as a camera lens (MTF gate)."""
    spec = design.spec
    return (
        spec.field_type == "half_angle_deg"
        and not spec.image_at_infinity
        and math.isinf(spec.object_distance)
    )


def scale_design(design: Design, factor: float) -> Design:
    """The design scaled in size by ``factor`` (aspheric terms included)."""
    surfaces = [
        replace(
            s,
            radius=s.radius * factor,
            thickness=s.thickness * factor,
            asph={p: v * factor ** (1 - p) for p, v in s.asph.items()},
            semi_diameter=None if s.semi_diameter is None else s.semi_diameter * factor,
        )
        for s in design.surfaces
    ]
    media = [(g, t * factor) for g, t in design.object_medium]
    tail = [(g, t * factor) for g, t in design.image_medium]
    return replace(
        design,
        surfaces=surfaces,
        object_medium=media,
        image_medium=tail,
        flags=list(design.flags),
    )


def _mtf(optic, wavelength: float, fields, freqs) -> list[list[tuple[float, float]]]:
    """Tangential and sagittal FFT MTF per field at each frequency (lp/mm)."""
    import numpy as np

    from optiland.mtf import FFTMTF

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            m = FFTMTF(optic, fields=fields, wavelength=wavelength, num_rays=64)
        except ValueError as exc:
            # Exit pupil at infinity (e.g. fisheyes): no chief-ray reference.
            if "exit pupil" not in str(exc):
                raise
            m = FFTMTF(
                optic,
                fields=fields,
                wavelength=wavelength,
                num_rays=64,
                strategy="best_fit",
            )
    out = []
    for k in range(len(fields)):
        ft, fs = np.asarray(m.freq_tang[k]), np.asarray(m.freq_sag[k])
        if max(freqs) > min(ft[-1], fs[-1]):
            raise ValueError("MTF frequency beyond the computed range")
        tan, sag = (np.asarray(a) for a in m.mtf[k])
        out.append(
            [
                (float(np.interp(f, ft, tan)), float(np.interp(f, fs, sag)))
                for f in freqs
            ]
        )
    return out


def _with_last(design: Design, thickness: float) -> Design:
    surfaces = list(design.surfaces)
    surfaces[-1] = replace(surfaces[-1], thickness=thickness)
    return replace(design, surfaces=surfaces, flags=list(design.flags))


def image_height(design: Design) -> float:
    """Image height of the full field, from the real chief ray.

    The real ray handles any projection (a fisheye at 90 degrees has no
    f*tan(theta) height). Falls back to f*tan(theta) if the ray fails.

    Args:
        design: The design, stop placed.

    Returns:
        The image height in the design's units (positive).
    """
    from optivibe_gym.to_optiland import objective_efl, scalar, to_optic

    try:
        optic = to_optic(design)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            optic.trace_generic(0.0, 1.0, 0.0, 0.0, design.spec.primary_um)
        h = abs(scalar(optic.surfaces.y[-1]))
        if math.isfinite(h) and h > 0:
            return h
    except Exception:  # noqa: BLE001 - fall back to the paraxial height
        pass
    return abs(objective_efl(design)) * math.tan(math.radians(design.spec.field_max))


def sensor_half_diagonal(lens_class: str | None, own_height: float) -> float:
    """Sensor half-diagonal (mm) a camera lens is judged at.

    Args:
        lens_class: The row's lens class.
        own_height: The lens's own full-field image height at the row's scale.

    Returns:
        Full frame for most classes. For small-format classes, the lens's own
        image height when it is plausible for the class; the class default
        below that range (a normalised table); full frame above it (not a
        small-format lens).
    """
    if lens_class not in SMALL_SENSORS:
        return FULL_FRAME_HALF_DIAGONAL_MM
    default, (lo, hi) = SMALL_SENSORS[lens_class]
    if own_height > hi:
        return FULL_FRAME_HALF_DIAGONAL_MM
    return own_height if own_height >= lo else default


def camera_scale(design: Design, lens_class: str | None) -> tuple[float, float, float]:
    """The size factor that takes a camera lens to its sensor.

    Args:
        design: The design (its own image height is read from it).
        lens_class: The row's lens class (picks the sensor size).

    Returns:
        ``(own, sensor, factor)``: the lens's own full-field image height, the
        sensor half-diagonal it is judged at, and ``sensor / own`` (the MTF
        gate's ``scale``).
    """
    own = image_height(design)
    sensor = sensor_half_diagonal(lens_class, own)
    return own, sensor, sensor / own


def limit_scale_of(
    design: Design, lens_class: str | None, flags: list[str] | None = None
) -> float:
    """``limit_scale = max(1, s)``: how far the mm limits are relaxed.

    Owner 2026-12-16, "Only relax, never stricter". Camera classes (the MTF
    gate's: a camera, not an eyepiece, not an objective) use the MTF gate's
    scale ``s`` (``camera_scale``, with ``own`` the image height of
    ``design``); a table printed below real size has ``s > 1``. Objectives and
    every other class use 1.

    Args:
        design: The design being stabilised.
        lens_class: The row's lens class.
        flags: When given, a note is appended if ``own`` cannot be computed
            (the scale is then 1).

    Returns:
        ``max(1.0, s)``.
    """
    if (
        not is_camera(design)
        or lens_class == "eyepiece"
        or lens_class in OBJECTIVE_CLASSES
    ):
        return 1.0
    try:
        factor = camera_scale(design, lens_class)[2]
    except Exception:  # noqa: BLE001 - an unmeasurable lens keeps today's limits
        factor = math.nan
    if not math.isfinite(factor) or factor <= 0:
        if flags is not None:
            flags.append("limit_scale: image height unknown, limits not scaled")
        return 1.0
    return max(1.0, factor)


def _apertures(design: Design, vignetting: float | None) -> list[float | None] | None:
    """Clear apertures of a design at ``vignetting``; None when that is off."""
    if vignetting is None:
        return None
    from optivibe_gym.raydata import clear_apertures

    return clear_apertures(design, vignetting)


def camera_mtf(
    design: Design,
    lens_class: str | None = None,
    vignetting: float | None = None,
    refocus: bool = True,
) -> dict[str, Any]:
    """Sensor-aware MTF check of a camera lens.

    The lens is scaled to its sensor (:func:`sensor_half_diagonal`) and its MTF
    is read at 10 and 30 lp/mm full-frame equivalent: the same line pairs per
    picture height, so a small sensor is tested at proportionally higher lp/mm
    and keeps its real diffraction.

    Args:
        design: The stabilised design (stop placed), at the patent's scale.
        lens_class: The row's lens class (picks the sensor size).
        vignetting: Pupil fraction of the full-field rim rays that set the
            clear apertures the trace is clipped to (``clear_apertures``);
            None traces the lens with nothing clipped.
        refocus: Search a focus shift for the best MTF merit (the default).
            False measures the lens as given, at shift 0 only.

    Returns:
        ``scale``, ``sensor_half_diagonal_mm``, ``freqs_lpmm``, ``efl_mm`` (at
        sensor scale), ``focus_shift`` (at the patent's scale; 0.0 without
        ``refocus``), the MTF values,
        and ``ok`` when both thresholds are met; ``error`` if the MTF could not
        be traced. With ``vignetting``, also ``vignetting`` and
        ``clear_apertures`` (at the patent's scale, None where untraceable).
    """
    import numpy as np

    from optivibe_gym.to_optiland import objective_efl, to_optic

    efl = objective_efl(design)
    own, sensor, factor = camera_scale(design, lens_class)
    k = FULL_FRAME_HALF_DIAGONAL_MM / sensor
    f10, f30 = 10.0 * k, 30.0 * k
    big = scale_design(design, factor)
    t0 = big.surfaces[-1].thickness
    clear = _apertures(big, vignetting)
    fields = [(0.0, 0.0), (0.0, 0.7)]
    primary = design.spec.primary_um

    def merit(dz: float) -> float:
        try:
            m = _mtf(
                to_optic(_with_last(big, t0 + dz), apertures=clear),
                primary,
                fields,
                [f30],
            )
        except Exception:  # noqa: BLE001 - an untraceable focus is the worst
            return -1.0
        return m[0][0][0] + 0.5 * (m[1][0][0] + m[1][0][1])

    best = 0.0
    if refocus:
        reach = max(0.5 / k, 0.01 * abs(efl) * factor)
        coarse = np.linspace(-reach, reach, 41)
        best = float(coarse[int(np.argmax([merit(z) for z in coarse]))])
        step = coarse[1] - coarse[0]
        fine = np.linspace(best - step, best + step, 11)
        best = float(fine[int(np.argmax([merit(z) for z in fine]))])

    report: dict[str, Any] = {
        "scale": round(factor, 6),
        "sensor_half_diagonal_mm": round(sensor, 3),
        "freqs_lpmm": [round(f10, 2), round(f30, 2)],
        "efl_mm": round(abs(efl) * factor, 3),
        "focus_shift": best / factor,
    }
    if clear is not None:
        report["vignetting"] = vignetting
        report["clear_apertures"] = [
            None if a is None else round(a / factor, 4) for a in clear
        ]
    try:
        optic = to_optic(_with_last(big, t0 + best), apertures=clear)
        per_wl = [
            _mtf(optic, w, fields, [f10, f30]) for w in design.spec.wavelengths_um
        ]
    except Exception as exc:  # noqa: BLE001 - reported as a failed gate
        report.update(ok=False, error=f"MTF trace failed: {type(exc).__name__}")
        return report
    mean = np.mean(np.asarray(per_wl), axis=0)  # field x freq x (tan, sag)
    report.update(
        axis_mtf10=round(float(mean[0, 0, 0]), 3),
        axis_mtf30=round(float(mean[0, 1, 0]), 3),
        field07_mtf10=[round(float(v), 3) for v in mean[1, 0]],
        field07_mtf30=[round(float(v), 3) for v in mean[1, 1]],
    )
    report["ok"] = (
        report["axis_mtf10"] >= CAMERA_AXIS_MTF10
        and float(np.mean(mean[1, 0])) >= CAMERA_FIELD07_MTF10
    )
    return report


def _wfe_total(design: Design, rings: int, vignetting: float | None = None) -> float:
    """RMS over fields and wavelengths of the RMS wavefront error, in waves.

    ``vignetting`` clips the trace to the design's clear apertures (None: no
    clipping); a trace with no ray left counts as infinite.
    """
    from optivibe_gym.scoring import _wfe
    from optivibe_gym.to_optiland import to_optic

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            values = _wfe(
                to_optic(design, apertures=_apertures(design, vignetting)), rings
            )
        except ValueError:
            if vignetting is None:
                raise
            return math.inf
    if not values or not all(math.isfinite(v) for v in values):
        return math.inf
    return math.sqrt(sum(v * v for v in values) / len(values))


def refocus(
    design: Design, rings: int = 6, iters: int = 15, vignetting: float | None = None
) -> Design:
    """Set the last air space to best focus.

    Starts from the paraxial focus, then minimizes the RMS wavefront error over
    that single thickness. Nothing else changes.

    Args:
        design: The design; not modified.
        rings: Rays (rings) per wavefront evaluation.
        iters: Least-squares evaluation cap.
        vignetting: Clip the trace to the design's clear apertures at this
            pupil fraction (``clear_apertures``); None clips nothing.

    Returns:
        A copy with the last surface's thickness refocused. Infinity-output
        designs (with a tube lens) are returned unchanged. With a specimen-side
        stack (``Design.image_medium``) the last lens gap is the working
        distance: it is refocused from its printed value and the stack is held.
    """
    if design.spec.image_at_infinity:
        return design
    from optiland.optimization import LeastSquares, OptimizationProblem
    from optivibe_gym.to_optiland import scalar, to_optic

    optic = to_optic(design, apertures=_apertures(design, vignetting))
    last = max(len(design.object_medium), 1) + len(design.surfaces) - 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if design.image_medium:
            # A specimen-side stack (cover glass, immersion) is held as printed:
            # image_solve would move the surface before the image, the stack's
            # last flat. The working distance starts from its printed value.
            paraxial = scalar(optic.surfaces.get_thickness(last))
        else:
            optic.updater.image_solve()
            paraxial = scalar(optic.surfaces.get_thickness(last))
        best = max(paraxial, 0.0)
        try:
            problem = OptimizationProblem()
            problem.add_variable(
                optic,
                "thickness",
                surface_number=last,
                min_val=0.0,
                max_val=max(2.0 * abs(paraxial), 1.0),
            )
            for hy in (0.0, 0.7, 1.0):
                for wl in optic.wavelengths.get_wavelengths():
                    problem.add_operand(
                        "rms_wavefront",
                        target=0.0,
                        weight=1.0,
                        input_data={
                            "optic": optic,
                            "Hx": 0.0,
                            "Hy": hy,
                            "wavelength": wl,
                            "num_rays": rings,
                        },
                    )
            LeastSquares(problem).optimize(maxiter=iters, method_choice="trf")
            best = scalar(optic.surfaces.get_thickness(last))
        except Exception:  # noqa: BLE001 - keep the paraxial focus
            pass
    surfaces = list(design.surfaces)
    surfaces[-1] = replace(surfaces[-1], thickness=best)
    return replace(design, surfaces=surfaces, flags=list(design.flags))


def with_stop(design: Design, index: int) -> Design:
    """A copy of the design with the stop on lens surface ``index``."""
    surfaces = [replace(s, is_stop=(k == index)) for k, s in enumerate(design.surfaces)]
    return replace(design, surfaces=surfaces, flags=list(design.flags))


def parse_stop_hint(text: str | None, labels: list[str]) -> list[int]:
    """Lens-surface indices a printed stop position could mean.

    The patent numbers surfaces with its own labels (1-based, matching
    ``label_in_patent``). A bare number may mean the surface or the gap after
    it, so both are returned. A stop inside a gap is represented by the
    surface that closes the gap.

    Args:
        text: The printed stop position, e.g. ``"7"``, ``"after 6"``,
            ``"between 5 and 6"``, ``"5.2 in front of surface 7"``.
        labels: ``label_in_patent`` of each lens surface, in order.

    Returns:
        Candidate indices, best guess first; empty when unreadable.
    """
    if not text:
        return []
    lookup = {str(lab).strip(): k for k, lab in enumerate(labels)}

    def at(label: str, offset: int = 0) -> list[int]:
        k = lookup.get(label.strip())
        if k is None:
            return []
        k += offset
        return [k] if 0 <= k < len(labels) else []

    t = text.strip().lower()
    if m := re.fullmatch(r"(?:surface\s*)?(\d+)", t):
        return at(m[1]) + at(m[1], 1)
    if m := re.search(r"after\s*(?:surface\s*)?(\d+)", t):
        return at(m[1], 1)
    if m := re.search(r"between\s*(?:surfaces?\s*)?(\d+)\s*and\s*(\d+)", t):
        return at(m[2])
    if m := re.search(r"(?:in front of|before)\s*(?:surface\s*)?(\d+)", t):
        return at(m[1])
    return []


def _stop_hint_text(row: dict[str, Any]) -> str | None:
    """The printed stop position, wherever the row keeps it."""
    hint = row.get("stop_as_printed")
    if hint is None:
        hint = (row.get("stop") or {}).get("stop_as_printed")
    if hint is None:
        hint = (row.get("stop") or {}).get("as_printed")
    return None if hint is None else str(hint)


HEADLINE_TOLERANCE = 1e-3


def scale_row(row: dict[str, Any], factor: float, reason: str) -> dict[str, Any]:
    """A copy of a JSON row with every length multiplied by ``factor``.

    Radii, spacings (object space included), semi-diameters, aspheric terms
    (A_n scales as factor**(1 - n)), length-valued spec entries (EFL, track,
    BFD, EPD, object or image height, finite object distance) and the printed
    lengths. Angles, f-numbers, NA, magnification and the tube lens (part of
    the instrument, not the lens) are unchanged.

    Args:
        row: The JSON row; not modified.
        factor: The scale factor.
        reason: Why, recorded in ``row["scaled"]``.

    Returns:
        The scaled row.
    """
    from optivibe_gym.patent_loader import num

    def mul(v: Any) -> Any:
        x = num(v)
        return v if x is None or not math.isfinite(x) else x * factor

    out = copy.deepcopy(row)
    for srf in out["surfaces"]:
        r = num(srf.get("radius"))
        if r is not None and math.isfinite(r):
            srf["radius"] = r * factor
        srf["thickness"] = mul(srf.get("thickness"))
        if srf.get("semi_diameter") is not None:
            srf["semi_diameter"] = mul(srf["semi_diameter"])
        asph = srf.get("asphere") or {}
        if asph.get("coeffs"):
            asph["coeffs"] = {
                k: num(v) * factor ** (1 - int(str(k).lstrip("Aa")))
                for k, v in asph["coeffs"].items()
            }
    spec = out.get("spec") or {}
    for key in ("efl", "total_track", "bfd_or_image_clearance", "object_distance"):
        if key in spec:
            spec[key] = mul(spec[key])
    ap = spec.get("aperture") or {}
    if ap.get("type") == "EPD":
        ap["value"] = mul(ap.get("value"))
    fld = spec.get("field") or {}
    if fld.get("type") in ("object_height", "image_height"):
        fld["max"] = mul(fld.get("max"))
    printed = out.get("printed") or {}
    for key in ("efl", "track", "bfd"):
        if key in printed:
            printed[key] = mul(printed[key])
    out["scaled"] = {"factor": factor, "reason": reason}
    return out


def to_headline(row: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
    """Scale a row whose table is normalised to the patent's headline EFL.

    ``spec.headline_efl`` is the lens's real focal length as the patent states
    it (for an infinity objective: tube lens f / magnification), set by the
    converter with ``spec.headline_basis``. When the table's traced EFL
    differs by more than ``HEADLINE_TOLERANCE``, the row is scaled to it.

    Args:
        row: The JSON row; not modified.

    Returns:
        The (possibly) scaled row and a flag describing the scaling, or None.
    """
    from optivibe_gym.patent_loader import num
    from optivibe_gym.to_optiland import objective_efl

    spec = row.get("spec") or {}
    target = num(spec.get("headline_efl"))
    if not target or not math.isfinite(target):
        return row, None
    efl = abs(objective_efl(row_to_design(row).design))
    if abs(efl / abs(target) - 1.0) <= HEADLINE_TOLERANCE:
        return row, None
    factor = abs(target) / efl
    basis = spec.get("headline_basis") or "headline EFL"
    why = f"table EFL {efl:.6g} scaled x{factor:.6g} to {abs(target):.6g} ({basis})"
    return scale_row(row, factor, why), f"scaled: {why}"


def merge_contact_pairs(row: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Merge cemented surfaces written as two equal radii with a zero air gap.

    Some tables print a cemented contact as surface ``a`` (air, thickness 0)
    followed by surface ``b`` of the same radius. Traced literally, off-axis
    rays fail at the grazing double surface. The pair becomes one surface
    carrying ``b``'s glass and thickness and ``a``'s label.

    Args:
        row: The JSON row; not modified.

    Returns:
        The (possibly) merged row and the merged label pairs.
    """
    from optivibe_gym.patent_loader import num

    out = copy.deepcopy(row)
    rows = out["surfaces"]
    merged: list[str] = []
    k = 0
    while k < len(rows) - 1:
        a, b = rows[k], rows[k + 1]
        ra, rb, ta = num(a.get("radius")), num(b.get("radius")), num(a.get("thickness"))
        air = ((a.get("material") or {}).get("name") or "").upper() == "AIR"
        if (
            a.get("role") not in ("object", "object_space")
            and air
            and ta == 0
            and ra is not None
            and rb is not None
            and math.isfinite(ra)
            and math.isclose(ra, rb, rel_tol=1e-6)
        ):
            merged.append(f"{a.get('label_in_patent')}+{b.get('label_in_patent')}")
            a["material"], a["thickness"] = b["material"], b.get("thickness")
            a["is_stop"] = bool(a.get("is_stop")) or bool(b.get("is_stop"))
            del rows[k + 1]
        k += 1
    return out, merged


OPT_VIGNETTING = 0.7
# Deprecated: the old 8 rounds x 20 iterations, now STAB_MAX_CYCLES = 160.
OPT_MAX_ROUNDS = 8
# Polish loop (owner 2026-12-16, "Settle rule, keep 160 cap"): rounds of
# ``STAB_ROUND_CYCLES`` optimizer cycles, at most ``STAB_MAX_CYCLES`` in all
# (today's 8 rounds x 20 iterations). Settled once a buildable candidate exists
# and two consecutive rounds' wavefront errors differ by under
# ``STAB_SETTLE_TOL``, relative to ``max(prev, STAB_REL_FLOOR)`` (waves). Each
# round runs under a ``STAB_HANG_S`` second hang guard (15 minutes).
STAB_ROUND_CYCLES = 10
STAB_MAX_CYCLES = 160
STAB_SETTLE_TOL = 1e-3
STAB_REL_FLOOR = 0.05
STAB_HANG_S = 900.0
# Owner 2026-12-17: while nothing is buildable, a lens that makes no progress
# for this many rounds in a row stops (``_round_progress``); the backstop is a
# per-lens wall-clock cap checked between rounds, keeping the best so far.
STAB_STALL_ROUNDS = 5
STAB_LENS_MAX_S = 6 * 3600

# The timing fields every report row carries, with the values of a row that
# never polished.
TIMING_DEFAULTS: dict[str, Any] = {
    "wall_s": 0.0,
    "polish_s": 0.0,
    "cycles": 0,
    "s_per_cycle": None,
    "stop": None,
}
# Per call (per thread): the polish timing of the row being stabilised, set as
# soon as the polish returns, so an exception later in the row keeps it.
_CALL = threading.local()
STALL_SHORTFALL_MM = 1e-4
# Cycles a round of the old ``max_rounds`` setting stood for.
OLD_ROUND_CYCLES = 20
EFL_TOLERANCE = 1e-3
EDGE_TOLERANCE_MM = 1e-3
# Optimize-mode minimums (mm, lens units) at the clear rim; owner 2026-12-14:
# "2: yes we can do that this is a good choice".
EDGE_MIN_GLASS_MM = 0.5
EDGE_MIN_AIR_MM = 0.1
CENTER_MIN_AIR_MM = 0.1


def table_limits(limit_scale: float = 1.0) -> dict[str, float]:
    """The buildable limits in table units for a given ``limit_scale``.

    Owner 2026-12-16, "Only relax, never stricter": a table printed smaller than
    real size (camera scale > 1) has its mm limits divided by that scale; a
    table at or above real size keeps them (scale 1).

    Args:
        limit_scale: ``max(1, camera scale)``; 1.0 keeps today's limits.

    Returns:
        ``edge_min_glass``, ``edge_min_air``, ``center_min_air`` and
        ``edge_tol``, each the mm constant divided by ``limit_scale``.

    Raises:
        ValueError: If ``limit_scale`` is below 1 or not finite.
    """
    if not math.isfinite(limit_scale) or limit_scale < 1.0:
        raise ValueError(f"limit_scale must be >= 1 and finite, got {limit_scale!r}")
    return {
        "edge_min_glass": EDGE_MIN_GLASS_MM / limit_scale,
        "edge_min_air": EDGE_MIN_AIR_MM / limit_scale,
        "center_min_air": CENTER_MIN_AIR_MM / limit_scale,
        "edge_tol": EDGE_TOLERANCE_MM / limit_scale,
    }


def _violation(
    cand: dict[str, Any],
    t_min: float,
    edge_min_glass: float = 0.0,
    edge_min_air: float = 0.0,
    center_min_air: float = 0.0,
    tol: float = EDGE_TOLERANCE_MM,
) -> float:
    """How far a candidate is from buildable (0 = buildable, inf = unknown).

    Args:
        cand: The candidate (``wfe``, ``efl_rel``, ``edges``).
        t_min: Thinnest glass centre.
        edge_min_glass: Least glass rim thickness.
        edge_min_air: Least internal air rim thickness.
        center_min_air: Least internal air centre thickness.
        tol: Slack on the rim and air-centre limits (``EDGE_TOLERANCE_MM`` over
            the limit scale).
    """
    if not math.isfinite(cand["wfe"]) or not math.isfinite(cand["efl_rel"]):
        return math.inf
    total = max(0.0, abs(cand["efl_rel"]) - EFL_TOLERANCE)
    edges = cand["edges"]
    for kind in ("glass", "air"):
        if math.isnan(edges[f"min_center_{kind}"]):
            continue  # no gap of this kind
        edge = edges[f"min_edge_{kind}"]
        if not math.isfinite(edge):  # nan or +-inf: the rim is unknown
            return math.inf
        floor = edge_min_glass if kind == "glass" else edge_min_air
        total += max(0.0, floor - tol - edge)
    centre = edges["min_center_glass"]
    if not math.isnan(centre):
        total += max(0.0, t_min - centre)
    air = edges["min_center_air"]
    if not math.isnan(air):
        total += max(0.0, center_min_air - tol - air)
    return total


def _shortfall(
    cand: dict[str, Any],
    t_min: float,
    edge_min_glass: float = 0.0,
    edge_min_air: float = 0.0,
    center_min_air: float = 0.0,
    tol: float = EDGE_TOLERANCE_MM,
) -> float:
    """``_violation`` without the WFE test: how far the limits are from met.

    Sums the same EFL, edge-glass, edge-air, centre-glass and centre-air terms
    as ``_violation`` but does not return inf because the WFE is not finite (a
    lens that does not trace can still have its rims move).

    Args:
        cand: The candidate (``efl_rel``, ``edges``; ``wfe`` is not read).
        t_min: Thinnest glass centre.
        edge_min_glass: Least glass rim thickness.
        edge_min_air: Least internal air rim thickness.
        center_min_air: Least internal air centre thickness.
        tol: Slack on the rim and air-centre limits.

    Returns:
        The summed shortfall; inf only when ``efl_rel`` or an edge of a kind
        the lens has is not finite.
    """
    if not math.isfinite(cand["efl_rel"]):
        return math.inf
    total = max(0.0, abs(cand["efl_rel"]) - EFL_TOLERANCE)
    edges = cand["edges"]
    for kind in ("glass", "air"):
        if math.isnan(edges[f"min_center_{kind}"]):
            continue  # no gap of this kind
        edge = edges[f"min_edge_{kind}"]
        if not math.isfinite(edge):
            return math.inf
        floor = edge_min_glass if kind == "glass" else edge_min_air
        total += max(0.0, floor - tol - edge)
    centre = edges["min_center_glass"]
    if not math.isnan(centre):
        total += max(0.0, t_min - centre)
    air = edges["min_center_air"]
    if not math.isnan(air):
        total += max(0.0, center_min_air - tol - air)
    return total


def failed_limits(
    cand: dict[str, Any],
    t_min: float,
    edge_min_glass: float = 0.0,
    edge_min_air: float = 0.0,
    center_min_air: float = 0.0,
    tol: float = EDGE_TOLERANCE_MM,
) -> list[str]:
    """Names of the buildable limits a candidate misses.

    Args:
        cand: The candidate (``wfe``, ``efl_rel``, ``edges``).
        t_min: Thinnest glass centre.
        edge_min_glass: Least glass rim thickness.
        edge_min_air: Least internal air rim thickness.
        center_min_air: Least internal air centre thickness.
        tol: Slack on the rim and air-centre limits.

    Returns:
        A subset of ``efl``, ``edge_glass``, ``edge_air``, ``center_glass``,
        ``center_air``, plus ``unknown`` when the WFE, the EFL or an edge of a
        kind the lens has is not finite (as ``_violation`` treats it).
    """
    e = cand["edges"]
    out = []
    if not math.isfinite(cand["wfe"]) or not math.isfinite(cand["efl_rel"]):
        out.append("unknown")
    elif abs(cand["efl_rel"]) > EFL_TOLERANCE:
        out.append("efl")
    if "unknown" not in out and any(
        not math.isnan(e[f"min_center_{kind}"])
        and not math.isfinite(e[f"min_edge_{kind}"])
        for kind in ("glass", "air")
    ):
        out.append("unknown")
    for name, value, floor in (
        ("edge_glass", e["min_edge_glass"], edge_min_glass),
        ("edge_air", e["min_edge_air"], edge_min_air),
        ("center_glass", e["min_center_glass"], t_min),
        ("center_air", e["min_center_air"], center_min_air),
    ):
        slack = 0.0 if name == "center_glass" else tol
        if math.isfinite(value) and value < floor - slack:
            out.append(name)
    return out


def _candidate(
    design: Design,
    target: float,
    cfg: Any,
    t_min: float,
    rings: int,
    v: float,
    tol: float = EDGE_TOLERANCE_MM,
) -> dict[str, Any]:
    """A design with the numbers the buildable test needs.

    ``tol`` is the slack on the rim and air-centre limits (see ``_violation``).
    """
    from optivibe_gym.scoring import edge_thicknesses
    from optivibe_gym.to_optiland import objective_efl

    try:
        wfe = _wfe_total(design, rings, v)
    except Exception:  # noqa: BLE001 - an untraceable design is not buildable
        wfe = math.inf
    try:
        efl = abs(objective_efl(design))
    except Exception:  # noqa: BLE001
        efl = math.nan
    cand = {
        "design": design,
        "wfe": wfe,
        "efl": efl,
        "efl_rel": efl / abs(target) - 1.0 if math.isfinite(efl) else math.nan,
        "edges": edge_thicknesses(design, cfg),
    }
    mins = (
        getattr(cfg, "edge_min_glass", 0.0),
        getattr(cfg, "edge_min_air", 0.0),
        getattr(cfg, "center_min_air", 0.0),
    )
    cand["violation"] = _violation(cand, t_min, *mins, tol=tol)
    cand["failed"] = failed_limits(cand, t_min, *mins, tol=tol)
    cand["buildable"] = cand["violation"] == 0.0
    return cand


def _settled(prev: float, new: float) -> bool:
    """Whether two consecutive rounds' wavefront errors have settled.

    ``abs(new - prev) / max(prev, STAB_REL_FLOOR) < STAB_SETTLE_TOL``; a round
    that is not finite never settles. A worse round is not settled by itself.
    """
    if not (math.isfinite(prev) and math.isfinite(new)):
        return False
    return abs(new - prev) / max(prev, STAB_REL_FLOOR) < STAB_SETTLE_TOL


def _limits_progress(
    prev: dict[str, Any],
    new: dict[str, Any],
    t_min: float,
    edge_min_glass: float = 0.0,
    edge_min_air: float = 0.0,
    center_min_air: float = 0.0,
    tol: float = EDGE_TOLERANCE_MM,
) -> bool:
    """Whether the buildable limits got closer between two rounds.

    True when the shortfall (``_shortfall``) shrank by more than
    ``STALL_SHORTFALL_MM``, or fewer limits fail (``failed_limits``). It does not
    read the wavefront error, so rims that move under an untraceable lens count.

    Args:
        prev: The earlier round's candidate.
        new: The later round's candidate.
        t_min: Thinnest glass centre.
        edge_min_glass: Least glass rim thickness.
        edge_min_air: Least internal air rim thickness.
        center_min_air: Least internal air centre thickness.
        tol: Slack on the rim and air-centre limits.

    Returns:
        True when either limit arm shows progress.
    """
    mins = (edge_min_glass, edge_min_air, center_min_air)
    p_sf = _shortfall(prev, t_min, *mins, tol=tol)
    n_sf = _shortfall(new, t_min, *mins, tol=tol)
    if p_sf - n_sf > STALL_SHORTFALL_MM:  # inf - finite is progress; inf - inf is nan
        return True
    return len(failed_limits(new, t_min, *mins, tol=tol)) < len(
        failed_limits(prev, t_min, *mins, tol=tol)
    )


def _round_progress(
    prev: dict[str, Any],
    new: dict[str, Any],
    t_min: float,
    edge_min_glass: float = 0.0,
    edge_min_air: float = 0.0,
    center_min_air: float = 0.0,
    tol: float = EDGE_TOLERANCE_MM,
) -> bool:
    """Whether a polish round made progress over the round before it.

    Progress is any of: the wavefront error improved (the new one is finite and
    the previous was not, or it fell by more than ``STAB_SETTLE_TOL`` of
    ``max(prev, STAB_REL_FLOOR)``); the shortfall shrank by more than
    ``STALL_SHORTFALL_MM``; fewer limits fail (``_limits_progress``).

    Args:
        prev: The earlier round's candidate.
        new: The later round's candidate.
        t_min: Thinnest glass centre.
        edge_min_glass: Least glass rim thickness.
        edge_min_air: Least internal air rim thickness.
        center_min_air: Least internal air centre thickness.
        tol: Slack on the rim and air-centre limits.

    Returns:
        True when the round counts as progress.
    """
    p_wfe, n_wfe = prev["wfe"], new["wfe"]
    if math.isfinite(n_wfe) and (
        not math.isfinite(p_wfe)
        or (p_wfe - n_wfe) / max(p_wfe, STAB_REL_FLOOR) > STAB_SETTLE_TOL
    ):
        return True
    return _limits_progress(
        prev, new, t_min, edge_min_glass, edge_min_air, center_min_air, tol
    )


def _optimize_to_buildable(
    start: Design,
    target: float,
    rings: int,
    v: float,
    max_cycles: int,
    has_asph: bool,
    held_gaps: tuple[int, ...] = (),
    limit_scale: float = 1.0,
    max_s: float | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> tuple[list[dict[str, Any]], Any, list[str], dict[str, Any]]:
    """Chain polish rounds from ``start``; every round is a candidate.

    One round is one ``scoring.optimize`` call of ``STAB_ROUND_CYCLES`` cycles
    (a last round is shortened to fit ``max_cycles``). The loop ends when it
    has settled (a buildable candidate exists and two consecutive rounds'
    wavefront errors differ by under ``STAB_SETTLE_TOL``, see ``_settled``),
    at ``max_cycles``, or when a round hangs. While nothing is buildable it
    keeps going, but ``STAB_STALL_ROUNDS`` rounds in a row without progress
    (``_round_progress``) end it (``stop == "stalled"``); once any round after
    the start is buildable the stall count no longer matters. A worse round does
    not end it. After each round the checks run in this order: settled, stalled,
    time (``max_s`` seconds of ``clock`` since the call began), cap.

    Args:
        start: The design to polish.
        target: EFL to hold.
        rings: Rays (rings) per wavefront evaluation.
        v: Vignetting of the clear apertures.
        max_cycles: Most optimizer cycles in all.
        has_asph: Whether aspheric terms vary.
        held_gaps: Indices (into ``start.surfaces``) of the surfaces whose
            thickness the polish keeps at its start.
        limit_scale: The buildable limits are divided by this (``table_limits``).
        max_s: Per-lens time backstop in seconds; None means
            ``STAB_LENS_MAX_S`` (read at call time).
        clock: Monotonic clock in seconds (tests pass a fake).

    Returns:
        The candidates (index 0 is ``start``), the limits that applied, the
        variable kinds the polish problem installed (empty when no round ran),
        and ``{"settled": bool, "cycles": int, "hang": int | None, "stop": str,
        "stall_rounds": int}``: cycles counted as requested,
        ``hang`` the index the hung round would have had, ``stop`` one of
        ``settled``, ``stalled``, ``cap``, ``hang``, ``time``, ``error``.
        A round that raises any other exception ends the loop as ``error``
        (``info["error"]``, present only then, is the exception type name); the earlier
        rounds' candidates are kept. After every completed round the clock is
        read first: elapsed time at or over the backstop is ``time`` whatever
        else would also stop that round (the ``settled`` flag is still set
        when the settle rule fired). Settling needs a buildable candidate
        among the polished ones (``cands[1:]``), as the stall rule does.
        A hang (``scoring.MeasureHang`` or the time limit's own timeout, each
        round under ``scoring.time_limit(STAB_HANG_S)``) only ends the loop; it
        is never scored. Which surfaces vary their conic is decided once, by
        the conic of ``start`` (the printed lens), and holds for every round.
    """
    from optivibe_gym import scoring

    t_start = clock()
    backstop = STAB_LENS_MAX_S if max_s is None else max_s
    lim = table_limits(limit_scale)
    cfg = scoring.PolishConfig(
        edge_limits=True,
        clear_apertures=True,
        vignetting=v,
        vary_glass_thickness=True,
        vary_asphere=has_asph,
        edge_own_rim=True,
        edge_min_glass=lim["edge_min_glass"],
        edge_min_air=lim["edge_min_air"],
        center_min_air=lim["center_min_air"],
        opt_rings=rings,
        conic_surfaces=tuple(
            k
            for k, s in enumerate(start.surfaces)
            if s.conic != 0 and math.isfinite(s.radius)
        ),
        held_gaps=tuple(held_gaps),
    )
    limits = scoring.limits_from(start, cfg)
    # The slack is passed only when it differs from the default, so a scale of 1
    # calls ``_candidate`` exactly as before.
    tol_kw = {} if limit_scale == 1.0 else {"tol": lim["edge_tol"]}
    cands = [_candidate(start, target, cfg, limits.glass_t_min, rings, v, **tol_kw)]
    cur = start
    varied: list[str] = []
    cycles = 0
    settled = False
    hang: int | None = None
    stop = "cap"
    error: str | None = None
    stalled = 0
    mins = (lim["edge_min_glass"], lim["edge_min_air"], lim["center_min_air"])
    while cycles < max_cycles:
        n = min(STAB_ROUND_CYCLES, max_cycles - cycles)
        try:
            with scoring.time_limit(STAB_HANG_S):
                cur = scoring.optimize(cur, target, replace(cfg, opt_iters=n), limits)
        except (scoring.MeasureHang, scoring._Timeout):
            hang = len(cands)
            stop = "hang"
            break
        except Exception as exc:  # noqa: BLE001 - keep what the earlier rounds found
            error = type(exc).__name__
            stop = "error"
            break
        cycles += n
        if not varied:
            try:
                varied = scoring.variable_kinds(start, target, cfg, limits)
            except Exception:  # noqa: BLE001 - the report is not worth the row
                varied = []
        cands.append(
            _candidate(cur, target, cfg, limits.glass_t_min, rings, v, **tol_kw)
        )
        # Until a polished round (not the start) is buildable, a round is not
        # convergence: the rim is still being fixed. One expression serves the
        # settle and the stall branch.
        polished_ok = any(c["buildable"] for c in cands[1:])
        hit_settled = polished_ok and _settled(cands[-2]["wfe"], cands[-1]["wfe"])
        if hit_settled:
            settled = True
        # Time first: whatever else stops this round, the lens is a time row.
        if clock() - t_start >= backstop:
            stop = "time"
            break
        if hit_settled:
            stop = "settled"
            break
        if not polished_ok:
            if _round_progress(
                cands[-2], cands[-1], limits.glass_t_min, *mins, **tol_kw
            ):
                stalled = 0
            else:
                stalled += 1
                if stalled >= STAB_STALL_ROUNDS:
                    stop = "stalled"
                    break
    return (
        cands,
        limits,
        varied,
        {
            "settled": settled,
            "cycles": cycles,
            "hang": hang,
            "stop": stop,
            "stall_rounds": STAB_STALL_ROUNDS,
            **({"error": error} if error else {}),
        },
    )


def stop_fraction(design: Design, stop: int) -> float | None:
    """The floating stop plane's place in its air gap, as a fraction.

    Args:
        design: The design as shipped (traced order).
        stop: Index of the stop surface.

    Returns:
        The plane's distance from the surface before it over the gap total
        (0 at the front surface, 1 at the rear), or None when the stop is not a
        flat plane between two air gaps (first surface, external, a lens
        surface).
    """
    surfaces = design.surfaces
    if not 0 < stop < len(surfaces) - 1:
        return None
    plane = surfaces[stop]
    if not (math.isinf(plane.radius) and plane.glass is None):
        return None
    if surfaces[stop - 1].glass is not None:
        return None
    total = surfaces[stop - 1].thickness + plane.thickness
    return surfaces[stop - 1].thickness / total if total > 0 else None


def _round_detail(cand: dict[str, Any], stop: int) -> dict[str, Any]:
    """One polish round as a table row: WFE, EFL error, rims, buildable, stop gap.

    The stop gap is the stop's distance to the first lens when the stop is the
    first surface, else its distance from the surface before it.
    ``stop_fraction_final`` is the stop's place in its gap (``stop_fraction``),
    None when the stop is not a floating plane between two air gaps.
    """
    e = cand["edges"]
    surfaces = cand["design"].surfaces
    gap = surfaces[stop].thickness if stop == 0 else surfaces[stop - 1].thickness
    return {
        "wfe": cand["wfe"] if math.isfinite(cand["wfe"]) else None,
        "efl_rel": None if math.isnan(cand["efl_rel"]) else cand["efl_rel"],
        "min_edge_glass": _jsonable(e)["min_edge_glass"],
        "min_edge_air": _jsonable(e)["min_edge_air"],
        "buildable": cand["buildable"],
        "failed": cand.get("failed", []),
        "stop_gap_mm": gap,
        "stop_fraction_final": stop_fraction(cand["design"], stop),
    }


def _pick_buildable(cands: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The buildable candidate with the lowest wavefront error, or None."""
    good = [c for c in cands if c["buildable"]]
    return min(good, key=lambda c: c["wfe"]) if good else None


def _jsonable(d: dict[str, float]) -> dict[str, float | None]:
    return {k: (None if math.isnan(v) else v) for k, v in d.items()}


def _write_back(
    out: dict[str, Any],
    lens_rows: list[int],
    chosen: Design,
    printed: Design,
) -> None:
    """Put the chosen radii, thicknesses and aspheric terms into ``out``.

    The last lens surface's thickness is left as it is for an image-at-infinity
    design (its row holds a null the loader reads as "to the tube lens"). The
    conic is written on every surface whose printed conic (``printed``) is not
    0, even when the polish brought it to 0.
    """
    last = len(chosen.surfaces) - 1
    for n, (k, s) in enumerate(zip(lens_rows, chosen.surfaces, strict=True)):
        srf = out["surfaces"][k]
        if math.isfinite(s.radius):
            srf["radius"] = s.radius
        if not (n == last and printed.spec.image_at_infinity):
            srf["thickness"] = s.thickness
        block = srf.get("asphere") or {}
        if block and printed.surfaces[n].conic != 0:
            block["k"] = s.conic
        coeffs = block.get("coeffs")
        if coeffs and s.asph:
            for key in list(coeffs):
                power = int(str(key).lstrip("Aa"))
                if power in s.asph:
                    coeffs[key] = s.asph[power]


def _max_changes(
    before: Design, after: Design, varied: list[str] | None = None
) -> dict[str, float]:
    """Largest changes from ``before`` to ``after``.

    ``varied`` limits the asphere and conic entries to the kinds actually
    installed (None: every kind the surfaces carry). The last thickness of an
    image-at-infinity design is not written back, so it is not counted.
    """
    rel_r, dt, rel_a, rel_k = 0.0, 0.0, 0.0, 0.0
    asph = conic = False
    last = len(before.surfaces) - 1
    for n, (a, b) in enumerate(zip(before.surfaces, after.surfaces, strict=True)):
        if math.isfinite(a.radius) and a.radius != 0:
            rel_r = max(rel_r, abs(b.radius - a.radius) / abs(a.radius))
        if not (n == last and before.spec.image_at_infinity):
            dt = max(dt, abs(b.thickness - a.thickness))
        if a.conic != 0 and (varied is None or "conic" in varied):
            conic = True
            rel_k = max(rel_k, abs(b.conic - a.conic) / abs(a.conic))
        for p, v in a.asph.items():
            if varied is not None and "asphere" not in varied:
                break
            asph = True
            if v:
                rel_a = max(rel_a, abs(b.asph.get(p, v) - v) / abs(v))
    out = {"max_rel_radius_change": rel_r, "max_thickness_change": dt}
    if asph:
        out["max_rel_asph_change"] = rel_a
    if conic:
        out["max_rel_conic_change"] = rel_k
    return out


# --- the stop is a floating plane (optimize mode) --------------------------------
# Owner, 2026-12-14: "ah i know stop location is wrong it should be at the
# center!!!"; "make sure stop is a flaoting surface by itself just like a real
# lense"; "objective is the same"; "riris gets clearance becuase this is
# mechncial". The stop is its own flat surface in air, never a lens surface.

STOP_PLANE_LABEL = "stop"
# Labels a table uses for its stop row: "4(Diaphragm)", "13(St)", "15絞".
STOP_LABEL_PATTERN = r"diaphragm|stop|\bst\b|絞|iris"
SRC_TABLE = "table plane"
SRC_REREAD = "stop reread"
SRC_TEXT = "patent text"
# The patent drawing, read by the agy vision pass (patent-stop-finder): a stop
# the drawing shows, else the axis crossing of the drawn chief ray.
SRC_DRAWN = "patent drawing (stop)"
SRC_CHIEF = "patent drawing (chief ray)"
SRC_CLASS = "class rule"
SRC_SCAN = "plane scan"
SRC_EXTERNAL = "class rule (external, behind last lens)"
# The same rule once the objective is traced from the infinity side: the
# external stop is the first surface.
SRC_EXTERNAL_FIRST = "class rule (external, first surface)"
SRC_FIRST = "first lens surface (no gap)"
# An objective with no stated, drawn or chief-ray stop: the paraxial focal point
# on the tube side (owner, 2026-12-15).
SRC_BFP = "class rule (back focal point)"
# The ``source`` strings of a stop-vision entry and the label each one gets.
VISION_SOURCES = {"drawn stop": SRC_DRAWN, "chief ray": SRC_CHIEF}
# The placements that have no printed distance: a plane in a gap from one of
# these starts at the gap midpoint, and the in-gap scan may move it (owner
# 2026-12-16). Table-plane, stated-distance and external stops are not here.
SCAN_SOURCES = (SRC_DRAWN, SRC_CHIEF, SRC_CLASS, SRC_SCAN)
STOP_SCAN_FRACTIONS = (0.1, 0.3, 0.5, 0.7, 0.9)
STOP_SCAN_MIN_GAIN = 0.01
# Objectives with no stated stop get an external stop behind the last lens
# (owner, 2026-12-14: "put a a stop at the back not on the glass. the diea is
# that external stop (input hole of objective body)").
EXTERNAL_STOP_CLASSES = ("microscope-dry", "microscope-immersion")


def insert_stop_plane(
    design: Design, gap: int, distance: float, min_air: float = CENTER_MIN_AIR_MM
) -> Design:
    """Split an internal air gap with a flat stop surface.

    The total track, the EFL and every other surface are unchanged: the plane
    is flat with air on both sides.

    Args:
        design: The design; not modified.
        gap: The air after lens surface ``gap`` (0-based). The last surface's
            thickness is the image distance, not an internal gap.
        distance: Distance of the plane from lens surface ``gap``, clamped so
            both parts are at least ``min_air``.
        min_air: The least air centre thickness, in table units
            (``CENTER_MIN_AIR_MM`` over the limit scale).

    Returns:
        A copy with the stop plane as lens surface ``gap + 1`` (the only
        ``is_stop``).

    Raises:
        ValueError: If ``gap`` is not an internal air gap, or is thinner than
            twice ``min_air`` and cannot hold the stop.
    """
    from optivibe_gym.design import Surface

    surfaces = design.surfaces
    if not 0 <= gap < len(surfaces) - 1 or surfaces[gap].glass is not None:
        raise ValueError(f"surface {gap} is not followed by an internal air gap")
    total = surfaces[gap].thickness
    if total < 2.0 * min_air:
        raise ValueError(f"air gap {total:g} mm is too thin to hold the stop")
    front = min(max(distance, min_air), total - min_air)
    out = [replace(s, is_stop=False) for s in surfaces]
    out[gap] = replace(out[gap], thickness=front)
    plane = Surface(radius=math.inf, thickness=total - front, glass=None, is_stop=True)
    out.insert(gap + 1, plane)
    return replace(design, surfaces=out, flags=list(design.flags))


def insert_external_stop(
    design: Design,
    distance: float = CENTER_MIN_AIR_MM,
    min_air: float = CENTER_MIN_AIR_MM,
) -> Design:
    """Put a flat stop plane in the image-side space, behind the last lens.

    Args:
        design: The design; not modified. Its last lens surface must be
            followed by air.
        distance: Distance of the plane from the last lens vertex, floored at
            ``min_air`` (no rear limit: the space is open).
        min_air: The least air centre thickness, in table units.

    Returns:
        A copy with the plane as the new last surface. The old image distance
        becomes the plane's (less ``distance``, not below 0); every lens surface
        and the EFL are unchanged.

    Raises:
        ValueError: If the last lens surface is followed by glass.
    """
    from optivibe_gym.design import Surface

    last = len(design.surfaces) - 1
    if design.surfaces[last].glass is not None:
        raise ValueError("the last lens surface is not followed by air")
    front = max(distance, min_air)
    out = [replace(s, is_stop=False) for s in design.surfaces]
    rest = out[last].thickness
    out[last] = replace(out[last], thickness=front)
    out.append(
        Surface(
            radius=math.inf, thickness=max(rest - front, 0.0), glass=None, is_stop=True
        )
    )
    return replace(design, surfaces=out, flags=list(design.flags))


def air_gaps(design: Design) -> list[int]:
    """Lens surfaces followed by an internal air gap (not the image distance)."""
    return [
        g for g in range(len(design.surfaces) - 1) if design.surfaces[g].glass is None
    ]


def is_plane_stop_row(design: Design, k: int) -> bool:
    """Whether lens surface ``k`` is a flat surface with air on both sides."""
    if k > 0:
        before = design.surfaces[k - 1].glass
    else:
        before = design.object_medium[-1][0] if design.object_medium else None
    s = design.surfaces[k]
    return math.isinf(s.radius) and s.glass is None and before is None


def _digits(text: Any) -> str | None:
    """The first number in a printed surface name ("S8" -> "8"), else None."""
    found = re.findall(r"\d+(?:\.\d+)?", str(text or ""))
    return found[0] if found else None


def parse_stop_reading(text: str | None, labels: list[str]) -> dict[str, Any] | None:
    """What a printed stop position says, as a surface or a gap.

    Args:
        text: The printed position, e.g. ``"7"``, ``"after 6"``,
            ``"between 5 and 6"``, ``"5.2 in front of surface 7"``.
        labels: ``label_in_patent`` of each lens surface, in order.

    Returns:
        ``{"kind": "surface", "surface": label}`` for a bare number or
        "at surface k"; ``{"kind": "between", "between": [a, b], "distance":
        mm or None, "from": label or None}`` for a gap; None when unreadable.
        A distance is as printed (the patent's units).
    """
    if not text:
        return None
    lookup = {str(lab).strip(): k for k, lab in enumerate(labels)}
    t = text.strip().lower()

    def gap(a: int, b: int, d: float | None = None, origin: str | None = None):
        if not (0 <= a < len(labels) and 0 <= b < len(labels)):
            return None
        return {
            "kind": "between",
            "between": [labels[a], labels[b]],
            "distance": d,
            "from": origin,
        }

    near = re.search(
        r"(\d+(?:\.\d+)?)\s*(?:mm\s*)?(in front of|ahead of|before|behind|after)\s*"
        r"(?:surface\s*)?(?:no\.?\s*)?(\d+)",
        t,
    )
    if m := re.fullmatch(r"(?:surface\s*)?(\d+)", t):
        return {"kind": "surface", "surface": m[1]} if m[1] in lookup else None
    if m := re.search(r"between\s*(?:surfaces?\s*)?(\d+)\s*and\s*(image|img)", t):
        if m[1] not in lookup:
            return None
        d = near and float(near[1])
        return {
            "kind": "between",
            "between": [labels[lookup[m[1]]], "image"],
            "distance": d or None,
            "from": labels[lookup[m[1]]] if d else None,
        }
    if m := re.search(r"between\s*(?:surfaces?\s*)?(\d+)\s*and\s*(\d+)", t):
        if m[1] not in lookup or m[2] not in lookup:
            return None
        if near and near[3] in lookup:
            return gap(
                lookup[m[1]], lookup[m[2]], float(near[1]), labels[lookup[near[3]]]
            )
        return gap(lookup[m[1]], lookup[m[2]])
    if near and near[3] in lookup:
        k = lookup[near[3]]
        if near[2] in ("in front of", "ahead of", "before"):
            return gap(k - 1, k, float(near[1]), labels[k])
        if k == len(labels) - 1:
            # "X mm behind the last surface": the external space after the last
            # lens, read like "between <last> and image" with the distance.
            return {
                "kind": "between",
                "between": [labels[k], "image"],
                "distance": float(near[1]),
                "from": labels[k],
            }
        return gap(k, k + 1, float(near[1]), labels[k])
    if m := re.search(r"after\s*(?:surface\s*)?(\d+)", t):
        return gap(lookup[m[1]], lookup[m[1]] + 1) if m[1] in lookup else None
    if m := re.search(r"(?:in front of|before)\s*(?:surface\s*)?(\d+)", t):
        return gap(lookup[m[1]] - 1, lookup[m[1]]) if m[1] in lookup else None
    if m := re.search(r"\b(?:at|on)\s*(?:surface\s*)?(\d+)", t):
        return {"kind": "surface", "surface": m[1]} if m[1] in lookup else None
    return None


def reread_reading(
    stop_reread: dict[str, Any] | None, rid: str
) -> dict[str, Any] | None:
    """The agreed agy stop re-read of a row (reading A), as a stop reading.

    Args:
        stop_reread: The JSON of ``stop_reread.py``: ``{id: {"A": ..., "B": ...,
            "agreed": bool}}``.
        rid: The row id.

    Returns:
        A reading as ``parse_stop_reading`` returns it, or None when the row has
        no entry, the two readings did not agree, or reading A names no
        position.
    """
    entry = (stop_reread or {}).get(rid)
    if not isinstance(entry, dict) or entry.get("agreed") is not True:
        return None
    a = entry.get("A") or {}
    kind = a.get("stop_kind")
    if kind in ("table_row", "at_surface"):
        return {"kind": "surface", "surface": a.get("surface")}
    if kind == "between":
        pair = a.get("between") or []
        if len(pair) != 2:
            return None
        d = _digits(a.get("distance_mm"))
        return {
            "kind": "between",
            "between": list(pair),
            "distance": None if d is None else float(d),
            "from": a.get("distance_from_surface") or None,
        }
    return None


def resolve_stop_reading(
    design: Design,
    labels: list[str],
    reading: dict[str, Any],
    scale: float = 1.0,
    min_air: float = CENTER_MIN_AIR_MM,
) -> tuple[str, int, float] | None:
    """Where a stop reading puts the stop in a design.

    Args:
        design: The design, before any plane is inserted.
        labels: ``label_in_patent`` of each lens surface.
        reading: From ``parse_stop_reading`` or ``reread_reading``.
        scale: Factor the row was scaled by (printed distances are multiplied).
        min_air: The least air centre thickness, in table units.

    Returns:
        ``("plane", k, 0.0)`` when the reading is a surface that is itself a
        flat air-air row; ``("behind", n - 1, d)`` for a stop stated behind the
        last lens (``d`` from the last vertex, at least 0.1 mm); ``("gap", g,
        d)`` with the air after surface ``g`` and the distance ``d`` of the
        plane from surface ``g`` (clamped); None when no usable gap results
        (none, several, or too thin).
    """
    lookup: dict[str, int] = {}
    for k, lab in enumerate(labels):
        lookup.setdefault(_digits(lab) or str(lab).strip(), k)

    n = len(design.surfaces)

    def index(name: Any) -> int | None:
        if re.search(r"image|img|像", str(name), re.I):
            return n  # the image-side space after the last lens surface
        return lookup.get(_digits(name) or str(name).strip())

    def usable(g: int) -> bool:
        return design.surfaces[g].thickness >= 2.0 * min_air

    if reading["kind"] == "surface":
        k = index(reading["surface"])
        if k is None or k >= n:
            return None
        if is_plane_stop_row(design, k):
            return "plane", k, 0.0
        if k < n - 1 and design.surfaces[k].glass is None:
            g, d = k, min_air
        elif k >= 1 and design.surfaces[k - 1].glass is None:
            g = k - 1
            d = design.surfaces[g].thickness - min_air
        else:
            return None
        return ("gap", g, d) if usable(g) else None
    pair = [index(x) for x in reading["between"]]
    if None in pair:
        return None
    lo, hi = sorted(pair)  # type: ignore[type-var]
    # The space behind the last lens counts as a gap here: a stated stop there
    # ("between 7 and image plane") is an external plane.
    between = [g for g in range(lo, hi) if design.surfaces[g].glass is None]
    if len(between) != 1:
        return None
    g = between[0]
    if g == n - 1:
        printed = reading.get("distance")
        d = min_air if printed is None else printed * scale
        return "behind", g, max(d, min_air)
    if not usable(g):
        return None
    total = design.surfaces[g].thickness
    if reading.get("distance") is None:
        return "gap", g, total / 2.0
    d = reading["distance"] * scale
    origin = index(reading["from"]) if reading.get("from") else None
    if origin is not None and origin == hi and origin != lo:
        d = total - d
    return "gap", g, d


def _row_with_plane(
    row: dict[str, Any], row_index: int, front: float, rest: Any
) -> dict[str, Any]:
    """A copy of the JSON row with a stop plane after surface row ``row_index``.

    The surface keeps ``front`` of the gap; the plane carries ``rest`` (a null
    stays null: the loader reads it as "to the tube lens").
    """
    out = copy.deepcopy(row)
    for s in out["surfaces"]:
        s["is_stop"] = False
    out["surfaces"][row_index]["thickness"] = front
    out["surfaces"].insert(
        row_index + 1,
        {
            "label_in_patent": STOP_PLANE_LABEL,
            "radius": "inf",
            "thickness": rest,
            "material": {"name": "AIR"},
            "is_stop": True,
        },
    )
    return out


def _lens_row_labels(row: dict[str, Any]) -> tuple[list[int], list[str]]:
    """Row indices of the lens surfaces and their patent labels."""
    lens_rows = [
        k for k, s in enumerate(row["surfaces"]) if s.get("role") not in NON_LENS_ROLES
    ]
    labels = [
        str(row["surfaces"][k].get("label_in_patent", n + 1))
        for n, k in enumerate(lens_rows)
    ]
    return lens_rows, labels


def _surface_starts(design: Design) -> list[float]:
    """Axial position of each lens surface vertex, the first at 0."""
    start = [0.0]
    for s in design.surfaces[:-1]:
        start.append(start[-1] + s.thickness)
    return start


def _vertex_curvature(s: Any) -> float | None:
    """Paraxial vertex curvature of a surface, or None with no paraxial power.

    ``1/R + 2*A2``: the r^2 aspheric term adds ``A2 * h^2`` to the sag, as
    ``_sag`` and the even asphere of ``to_optiland`` have it (the conic does not
    change it). An r^1 term is a cone: no paraxial power, so None.
    """
    if s.asph.get(1, 0.0) != 0.0:
        return None
    c = 0.0 if not math.isfinite(s.radius) else 1.0 / s.radius
    return c + 2.0 * s.asph.get(2, 0.0)


def _object_index(design: Design) -> float:
    """Index of the medium the first lens surface is in contact with."""
    if design.object_medium and design.object_medium[-1][0] is not None:
        return design.object_medium[-1][0].n
    return 1.0


def _back_focal(
    design: Design, min_air: float = CENTER_MIN_AIR_MM
) -> tuple[tuple[str, int, float] | None, float | None, bool]:
    """The back focal point trace behind ``back_focal_placement``.

    Returns:
        ``(placement, z, afocal)``: the placement as ``back_focal_placement``
        returns it, ``z`` the focal point's axial position from the first
        vertex (None when the ray never crosses), and ``afocal`` True when the
        ray leaves the last surface so nearly parallel that the point lies more
        than 10 lens lengths behind it (or nowhere).
    """
    surfaces = design.surfaces
    n_obj = _object_index(design)
    y, u, z = 1.0, 0.0, 0.0
    start = _surface_starts(design)
    length = start[-1]  # first to last lens vertex
    cross: tuple[int, float] | None = None  # (surface after which, z)
    last = len(surfaces) - 1
    for i, s in enumerate(surfaces):
        n2 = s.glass.n if s.glass is not None else 1.0
        c = _vertex_curvature(s)
        if c is None:
            return None, None, False
        u = (n_obj * u - y * (n2 - n_obj) * c) / n2
        n_obj = n2
        # |u| * L < 0.1 * |y|: the crossing lies over 10 lens lengths away, a
        # round-off residual or a lens that is nearly afocal: it never crosses.
        far = length > 0.0 and abs(u) * length < 0.1 * abs(y)
        if i == last and (u == 0.0 or far):
            return None, None, True
        if u != 0.0 and not far:
            dz = -y / u
            if i == last and dz >= 0.0:
                if s.glass is None:
                    return ("behind", last, dz), z + dz, False
                return None, None, False
            if i < last and 0.0 <= dz <= surfaces[i].thickness:
                cross = (i, z + dz)
                break
        if i < last:
            y += u * surfaces[i].thickness
            z += surfaces[i].thickness
    if cross is None:
        return None, None, False
    g, zc = cross
    usable = [
        k for k in air_gaps(design) if design.surfaces[k].thickness >= 2.0 * min_air
    ]
    if g in usable:
        return ("gap", g, zc - start[g]), zc, False

    def apart(k: int) -> float:
        lo, hi = start[k], start[k] + surfaces[k].thickness
        return max(lo - zc, zc - hi, 0.0)

    if not usable:
        return None, zc, False
    k = min(usable, key=apart)  # ties: the front-most gap
    return ("gap", k, min(max(zc - start[k], 0.0), surfaces[k].thickness)), zc, False


def back_focal_placement(
    design: Design, min_air: float = CENTER_MIN_AIR_MM
) -> tuple[str, int, float] | None:
    """Where the tube-side focal point of an objective falls, as a placement.

    The point is where a chief ray that is parallel to the axis at the specimen
    first crosses the axis (paraxial y-nu trace, patent order: specimen first).
    Surface power is ``1/R + 2*A2`` (the quadratic aspheric term counts).

    Args:
        design: The objective in patent order, no plane inserted yet.
        min_air: The least air centre thickness, in table units.

    Returns:
        ``("gap", g, d)`` with the air gap ``g`` that holds the point (or, when
        the point lies in glass or in a gap too thin for a plane, the nearest
        air gap that holds a plane, by axial distance) and the distance ``d``
        of the point from surface ``g``, clamped into the gap; ``("behind", n -
        1, d)`` when the point is behind the last lens; None when the ray never
        crosses the axis (so the caller keeps the old external stop), when it
        crosses more than 10 lens lengths behind the last vertex (afocal), when
        a surface has an r^1 term, or when no air gap holds a plane.
    """
    return _back_focal(design, min_air)[0]


def chief_angle_deg(design: Design, z_plane: float) -> float | None:
    """Paraxial chief-ray angle at the specimen for a stop plane at ``z_plane``.

    Two paraxial rays from the first vertex (one on the axis with slope 1, one
    at height 1 with slope 0) are traced to the plane and to the output. The
    chief ray starts at the specimen, behind the flat object media (their
    reduced thickness is added), and crosses the axis at the plane, for the
    field the spec gives: ``object_height`` (mm at the specimen), or
    ``half_angle_deg`` of an infinity-output objective in air. The angle is the
    slope in the medium that touches the first lens surface, as ``atan``.

    Args:
        design: The objective in patent order, no plane inserted yet.
        z_plane: Axial position of the plane from the first vertex.

    Returns:
        The angle in degrees (slope in the object medium, as ``atan``), 0 for a
        plane at the focal point; None when the field is of another kind or the
        trace is degenerate.
    """
    spec, surfaces = design.spec, design.surfaces
    start = _surface_starts(design)
    last = len(surfaces) - 1
    rays = [[0.0, 1.0], [1.0, 0.0]]  # [height, slope]: A (on axis), B (parallel)
    n1 = _object_index(design)
    at_plane: list[float] | None = None
    for i, s in enumerate(surfaces):
        n2 = s.glass.n if s.glass is not None else 1.0
        c = _vertex_curvature(s)
        if c is None:
            return None
        for r in rays:
            r[1] = (n1 * r[1] - r[0] * (n2 - n1) * c) / n2
        n1 = n2
        end = math.inf if i == last else start[i] + s.thickness
        if at_plane is None and z_plane <= end:
            at_plane = [r[0] + r[1] * (z_plane - start[i]) for r in rays]
        if i < last:
            for r in rays:
                r[0] += r[1] * s.thickness
    if at_plane is None or abs(at_plane[0]) < 1e-12:
        return None
    ay, by = at_plane
    # The rays above start at the first vertex; the specimen lies behind the
    # object media. Flat layers conserve n * u, so a ray from the specimen
    # (height h, slope u0 in the medium touching the first lens) reaches the
    # vertex at height h + u0 * reduced, reduced = sum(t_i * n_last / n_i).
    n_last = _object_index(design)
    reduced = sum(
        t * n_last / (g.n if g is not None else 1.0) for g, t in design.object_medium
    )
    ratio = by / ay
    denom = 1.0 + reduced * ratio
    if abs(denom) < 1e-12:
        return None
    k_slope = -ratio / denom  # u0 = k_slope * h for the ray through the plane centre
    if spec.field_type == "object_height":
        h = spec.field_max
    elif (
        spec.field_type == "half_angle_deg"
        and spec.image_at_infinity
        and surfaces[last].glass is None
    ):
        # output slope per unit h: height h + u0 * reduced at the vertex
        a_slope, b_slope = rays[0][1], rays[1][1]
        slope_out = b_slope + k_slope * (reduced * b_slope + a_slope)
        if abs(slope_out) < 1e-12:
            return None
        h = math.tan(math.radians(spec.field_max)) / slope_out
    else:
        return None
    return math.degrees(math.atan(abs(h * k_slope)))


BFP_TELECENTRIC_FLAG_DEG = 2.0


def _bfp_record(
    design: Design, kind: str, k: int, distance: float, flags: list[str]
) -> dict[str, Any]:
    """Report-only numbers for a plane placed from the back focal point.

    Args:
        design: The design, no plane inserted yet (patent order).
        kind: ``"gap"`` or ``"behind"``.
        k: The surface the plane's distance is measured from.
        distance: The plane's final distance from surface ``k``.
        flags: The row's flags; one is added over 2 degrees off telecentric.

    Returns:
        ``stop_bfp_offset_mm`` (axial distance from the plane to the paraxial
        focal point) and ``stop_telecentric_deg`` (paraxial chief-ray angle at
        the specimen with the plane where it is; None when the field kind
        has no rule); empty when no focal point exists.
    """
    zc = _back_focal(design)[1]
    if zc is None:
        return {}
    zp = _surface_starts(design)[k] + distance
    angle = chief_angle_deg(design, zp)
    if angle is not None and angle > BFP_TELECENTRIC_FLAG_DEG:
        flags.append(
            f"stop: back focal point not reachable ({angle:.1f} deg off telecentric)"
        )
    return {
        "stop_bfp_offset_mm": round(abs(zp - zc), 6),
        "stop_telecentric_deg": None if angle is None else round(angle, 4),
    }


def choose_stop(
    design: Design,
    labels: list[str],
    lens_class: str | None,
    table_planes: list[int],
    reread: dict[str, Any] | None,
    hint_text: str | None,
    scale: float = 1.0,
    *,
    drawn: dict[str, Any] | None = None,
    chief: dict[str, Any] | None = None,
    bfp: bool = False,
    flags: list[str] | None = None,
    min_air: float = CENTER_MIN_AIR_MM,
) -> tuple[str, tuple[str, int, float]] | None:
    """The stop's source and place from the patent, first usable source wins.

    Order: the table's own flat air-air stop row; the agy re-read; the patent
    text; the stop drawn in the patent figure; the axis crossing of the drawn
    chief ray; the class rule (``double-gauss``: midpoint of the largest air
    gap; objectives: the back focal point when ``bfp``, else behind the last
    lens).

    Args:
        design: The design, no plane inserted yet.
        labels: ``label_in_patent`` of each lens surface.
        lens_class: The row's lens class.
        table_planes: Lens-surface indices of the table's flat air-air stop rows.
        reread: Agreed re-read reading (``reread_reading``) or None.
        hint_text: The printed stop position, or None.
        scale: Factor the row was scaled by.
        drawn: Reading of a stop the drawing shows (``reread_reading`` of a
            stop-vision entry) or None.
        chief: Reading of the drawn chief ray's axis crossing, or None.
        bfp: The row is an objective in patent order (specimen first): with no
            stop stated, drawn or chief-ray, use the back focal point.
        min_air: The least air centre thickness, in table units.

    Returns:
        ``(source, placement)`` as ``resolve_stop_reading`` returns the
        placement, or None when no source gives a usable gap.
    """
    if table_planes:
        return SRC_TABLE, ("plane", table_planes[0], 0.0)
    for source, reading in (
        (SRC_REREAD, reread),
        (SRC_TEXT, parse_stop_reading(hint_text, labels)),
        (SRC_DRAWN, drawn),
        (SRC_CHIEF, chief),
    ):
        if reading is None:
            continue
        placed = resolve_stop_reading(design, labels, reading, scale, min_air)
        if placed is not None:
            return (SRC_TABLE if placed[0] == "plane" else source), placed
    if lens_class == "double-gauss":
        gaps = air_gaps(design)
        if gaps:
            g = max(gaps, key=lambda i: design.surfaces[i].thickness)
            total = design.surfaces[g].thickness
            if total >= 2.0 * min_air:
                return SRC_CLASS, ("gap", g, total / 2.0)
    if lens_class in EXTERNAL_STOP_CLASSES and bfp:
        at, _, afocal = _back_focal(design, min_air)
        if at is not None:
            return SRC_BFP, at
        if afocal and flags is not None:
            flags.append("stop: back focal point at infinity (afocal)")
    if lens_class in EXTERNAL_STOP_CLASSES and design.surfaces[-1].glass is None:
        return SRC_EXTERNAL, ("behind", len(design.surfaces) - 1, min_air)
    return None


def _sag(s: Any, h: float) -> float:
    """Sag of a lens surface at height ``h`` (conic and even/odd aspheric terms).

    Returns nan when the height lies outside the surface's sphere.
    """
    c = 0.0 if not math.isfinite(s.radius) else 1.0 / s.radius
    root = 1.0 - (1.0 + s.conic) * c * c * h * h
    if root < 0.0:
        if root < -1e-12:
            return math.nan
        root = 0.0  # round-off at a full hemisphere (R = h)
    z = c * h * h / (1.0 + math.sqrt(root))
    return z + sum(a * h**p for p, a in s.asph.items())


RIM_EXTRA_PASSES = 2  # re-checks of a traced rim after the plane moved
RIM_SETTLE_MM = 1e-3  # a move under this is settled


def clear_of_rims(
    design: Design,
    gap: int | None,
    distance: float,
    vignetting: float | None,
    behind: bool = False,
    min_air: float = CENTER_MIN_AIR_MM,
) -> tuple[float, bool]:
    """Move a stop plane's start position clear of the neighbouring rims.

    The plane keeps at least ``min_air`` from each neighbouring
    surface's sag at that surface's clear rim, not only from its vertex (a
    concave neighbour's rim reaches past a plane that is clear of the vertex).

    Args:
        design: The design, no plane inserted yet.
        gap: The lens surface the air follows (the front neighbour); for
            ``behind`` the last lens surface.
        distance: Wanted distance of the plane from surface ``gap``.
        vignetting: Pupil fraction for derived clear apertures (None: 0.7; a
            printed ``semi_diameter`` is used as printed).
        behind: The plane goes behind the last lens (only the front rim counts,
            there is no rear limit).
        min_air: The least air centre thickness, in table units.

    Returns:
        ``(distance, ok)``: the distance, moved only as far as needed; ``ok``
        False when the gap cannot clear both rims (or a rim is unknown): the
        distance is then the vertex rule's and the caller flags the row. Rims
        that are traced (no printed semi-diameter) are traced again with the
        plane at its new place, at most 2 more times, until a move is under
        1e-3 mm; not settled then: ``(last position, False)``.
    """
    assert gap is not None
    cma = min_air
    front = design.surfaces[gap]
    total = front.thickness
    printed = [front.semi_diameter]
    if not behind:
        printed.append(design.surfaces[gap + 1].semi_diameter)
    traced = any(sd is None or sd <= 0 for sd in printed)

    def limits(vertex: float) -> tuple[float, float] | None:
        """The ``(lo, hi)`` the plane at ``vertex`` must stay in, None: rim unknown."""
        if behind:
            trial = insert_external_stop(design, vertex, min_air)
        else:
            trial = insert_stop_plane(design, gap, vertex, min_air)
        sds = list(printed)
        if traced:
            derived = _apertures(trial, vignetting or OPT_VIGNETTING) or []
            ap = [derived[gap] if len(derived) > gap else None]
            if not behind:
                ap.append(derived[gap + 2] if len(derived) > gap + 2 else None)
            sds = [
                sd if sd is not None and sd > 0 else a
                for sd, a in zip(sds, ap, strict=True)
            ]
        rims = [None if sds[0] is None else _sag(front, sds[0])]
        if not behind:
            rims.append(
                None if sds[1] is None else _sag(design.surfaces[gap + 1], sds[1])
            )
        if any(r is None or math.isnan(r) for r in rims):
            return None
        lo = max(cma, rims[0] + cma)
        hi = math.inf if behind else min(total - cma, total + rims[1] - cma)
        return lo, hi

    vertex = max(distance, cma) if behind else min(max(distance, cma), total - cma)
    found = limits(vertex)
    if found is None or found[0] > found[1]:
        return vertex, False
    pos = min(max(vertex, found[0]), found[1])
    if not traced:
        return pos, True
    # Derived rims were traced with the plane at ``vertex``; they move with it.
    # Re-derive at the new place, at most twice more, until a move is under
    # 1e-3 mm. Not settled: keep the last position and say so.
    for n_pass in range(RIM_EXTRA_PASSES + 1):
        if abs(pos - vertex) < RIM_SETTLE_MM:
            return pos, True
        if n_pass == RIM_EXTRA_PASSES:
            return pos, False
        vertex = pos
        found = limits(vertex)
        if found is None or found[0] > found[1]:
            return pos, False
        pos = min(max(vertex, found[0]), found[1])
    return pos, False


def _aims(design: Design) -> float | None:
    """The first field whose chief ray cannot be aimed, or None when all aim.

    Looked up at call time, so a patched ``to_optiland.unaimable_chief_field``
    still reaches it.
    """
    from optivibe_gym.to_optiland import to_optic, unaimable_chief_field

    return unaimable_chief_field(to_optic(design))


def _plane_scan(
    design: Design,
    rings: int,
    vignetting: float | None,
    min_air: float = CENTER_MIN_AIR_MM,
) -> tuple[dict[int, float], dict[int, float], str]:
    """Wavefront error with a plane at the midpoint of each air gap that fits it.

    Args:
        design: The design, no plane inserted yet.
        rings: Rays (rings) per wavefront evaluation.
        vignetting: Pupil fraction of the clear apertures (None: no clipping).
        min_air: The least air centre thickness, in table units.

    Returns:
        The RMS wavefront error per gap (inf where it fails), the failing
        chief-ray field per gap, and the first trace error text.
    """
    from optivibe_gym.to_optiland import to_optic, unaimable_chief_field

    scan: dict[int, float] = {}
    chief_bad: dict[int, float] = {}
    error = ""
    for g in air_gaps(design):
        total = design.surfaces[g].thickness
        if total < 2.0 * min_air:
            continue
        try:
            stopped = insert_stop_plane(design, g, total / 2.0, min_air)
            bad_hy = unaimable_chief_field(to_optic(stopped))
            if bad_hy is not None:
                chief_bad[g] = bad_hy
                scan[g] = math.inf
                continue
            scan[g] = _wfe_total(
                refocus(stopped, rings, vignetting=vignetting), rings, vignetting
            )
        except Exception as exc:  # noqa: BLE001 - this plane position fails to trace
            scan[g] = math.inf
            error = error or f"{type(exc).__name__}: {exc}"
    return scan, chief_bad, error


def _place_stop_plane(
    row: dict[str, Any],
    base: Design,
    lens_class: str | None,
    table_stop: list[int],
    flags: list[str],
    rid: str,
    rings: int,
    vignetting: float | None,
    stop_reread: dict[str, Any] | None,
    stop_vision: dict[str, Any] | None = None,
    min_air: float = CENTER_MIN_AIR_MM,
    defer_aim: bool = False,
) -> dict[str, Any]:
    """Optimize mode: put the stop on a flat air plane and rebuild the row.

    ``defer_aim`` (the in-gap scan will run): a plane that started at the gap
    midpoint is not dropped here when its chief ray cannot be aimed; the scan
    tries the other fractions first and the caller checks the chosen place.

    ``min_air`` is the least air centre thickness in table units (the
    ``CENTER_MIN_AIR_MM`` over the row's limit scale); it sets every plane
    clearance and gap-fit check here.

    Returns:
        Either ``{"drop": report}`` or ``row`` (with the plane inserted),
        ``base``, ``lens_rows``, ``labels``, ``stop``, ``source``, ``scan``
        (by the labels of the gap's front surface), ``gap`` (the labels either
        side of the plane), ``distance`` (from the front surface, or None) and
        ``midpoint_default``: True when the plane sits in an internal air gap
        at the gap midpoint by default (no printed distance), the one case the
        in-gap stop scan (``scan_stop_fraction``) may move.
    """

    lens_rows, labels = _lens_row_labels(row)
    scale = float((row.get("scaled") or {}).get("factor") or 1.0)
    planes = [k for k in table_stop if is_plane_stop_row(base, k)]
    hint_text = _stop_hint_text(row)
    seen = reread_reading(stop_vision, rid)
    if seen is not None and seen.get("kind") == "between":
        # A patent drawing is not to scale: it names the gap, never a distance.
        seen = {**seen, "distance": None, "from": None}
    vision = VISION_SOURCES.get(((stop_vision or {}).get(rid) or {}).get("source"))
    picked = choose_stop(
        base,
        labels,
        lens_class,
        planes,
        reread_reading(stop_reread, rid),
        hint_text,
        scale,
        drawn=seen if vision == SRC_DRAWN else None,
        chief=seen if vision == SRC_CHIEF else None,
        bfp=row.get("orientation") == SPECIMEN_FIRST,
        flags=flags,
        min_air=min_air,
    )
    scan: dict[int, float] = {}
    if picked is None:
        scan, chief_bad, error = _plane_scan(base, rings, vignetting, min_air)
        finite = {g: v for g, v in scan.items() if math.isfinite(v)}
        if not scan:
            # Nothing stated and no gap can hold a plane (singlet, cemented):
            # the stop stays on the first lens surface, the lens rim is the
            # aperture; no plane, no stop gap (owner, 2026-12-15: "For signle
            # lens we dont need to do this.").
            picked = SRC_FIRST, ("first", 0, 0.0)
        elif not finite and chief_bad:
            why = f"chief ray cannot be aimed at field {chief_bad[min(chief_bad)]:g}"
        elif not finite:
            why = f"trace: no stop position traces ({error or 'non-finite'})"
        else:
            g = min(finite, key=lambda i: finite[i])
            picked = SRC_SCAN, ("gap", g, base.surfaces[g].thickness / 2.0)
            flags.append("stop: uncertain (plane scan)")
        if picked is None:
            return {"drop": {"id": rid, "kept": False, "reason": why}}
    source, (kind, k, distance) = picked
    extra: dict[str, Any] = {}  # report-only numbers about the placement
    midpoint_default = False
    scan_out = {
        labels[g]: (round(v, 4) if math.isfinite(v) else None) for g, v in scan.items()
    }
    if kind == "first":
        gap: list[str | None] | None = None
        stop, dist = 0, None
    elif kind in ("gap", "behind"):
        start_distance = distance
        midpoint_default = (
            kind == "gap"
            and source in SCAN_SOURCES
            and abs(start_distance - base.surfaces[k].thickness / 2.0) < 1e-9
        )
        distance, clear = clear_of_rims(
            base, k, distance, vignetting, kind == "behind", min_air
        )
        if not clear:
            flags.append("stop: plane cannot clear the lens rims")
        # A stated distance that the rim clearance moved: keep the printed one.
        stated = (
            reread_reading(stop_reread, rid)
            if source == SRC_REREAD
            else parse_stop_reading(hint_text, labels)
            if source == SRC_TEXT
            else None
        )
        if (
            stated is not None
            and stated.get("distance") is not None
            and abs(distance - start_distance) > 1e-9
        ):
            extra["stop_distance_printed_mm"] = start_distance
        if source == SRC_BFP:
            extra.update(_bfp_record(base, kind, k, distance, flags))
        if kind == "gap":
            total = base.surfaces[k].thickness
            front = insert_stop_plane(base, k, distance, min_air).surfaces[k].thickness
            rest: Any = total - front
            gap = [labels[k], labels[k + 1]]
        else:
            front = insert_external_stop(base, distance, min_air).surfaces[k].thickness
            printed = row["surfaces"][lens_rows[k]].get("thickness")
            t = num(printed)
            # A null or negative last thickness means "to the tube lens"; it
            # moves to the plane untouched. Otherwise the image distance shrinks.
            rest = printed if t is None or t < 0 else max(t - front, 0.0)
            gap = [labels[k], "image"]
        row = _row_with_plane(row, lens_rows[k], front, rest)
        # Patent order: the plane's index is in this order, so no auto-reversal.
        base = row_to_design(row, reverse=False).design
        lens_rows, labels = _lens_row_labels(row)
        stop, dist = k + 1, front
    else:
        stop = k
        gap = [
            labels[k - 1] if k > 0 else None,
            labels[k + 1] if k + 1 < len(labels) else None,
        ]
        dist = base.surfaces[k - 1].thickness if k > 0 else None
    bad_hy = None if defer_aim and midpoint_default else _aims(with_stop(base, stop))
    if bad_hy is not None:
        return {
            "drop": {
                "id": rid,
                "kept": False,
                "reason": f"chief ray cannot be aimed at field {bad_hy:g}",
                "stop_label": labels[stop],
                "stop_source": source,
            }
        }
    return {
        "row": row,
        "base": base,
        "lens_rows": lens_rows,
        "labels": labels,
        "stop": stop,
        "source": source,
        "scan": scan_out,
        "gap": gap,
        "distance": dist,
        "extra": extra,
        "midpoint_default": midpoint_default,
    }


def _without_stop_plane(design: Design, stop: int) -> Design:
    """The design with the flat stop plane at ``stop`` removed: its two air
    thicknesses merge into one gap after surface ``stop - 1``."""
    surfaces = [replace(sf, is_stop=False) for sf in design.surfaces]
    total = surfaces[stop - 1].thickness + surfaces[stop].thickness
    surfaces[stop - 1] = replace(surfaces[stop - 1], thickness=total)
    del surfaces[stop]
    return replace(design, surfaces=surfaces, flags=list(design.flags))


def _stop_at_fraction(
    design: Design,
    stop: int,
    fraction: float,
    vignetting: float | None,
    min_air: float,
) -> tuple[Design, bool]:
    """The stop plane moved to ``fraction`` of its gap, clear of the rims.

    The same clearance step as the first placement (``clear_of_rims``, in this
    design's own order): the plane keeps at least ``min_air`` from each
    neighbouring surface at its clear rim. The total, and so the track, is
    unchanged.

    Returns:
        The design and whether the plane clears both rims.
    """
    bare = _without_stop_plane(design, stop)
    total = bare.surfaces[stop - 1].thickness
    distance, clear = clear_of_rims(
        bare, stop - 1, fraction * total, vignetting, False, min_air
    )
    return insert_stop_plane(bare, stop - 1, distance, min_air), clear


def scan_stop_fraction(
    design: Design,
    stop: int,
    rings: int,
    vignetting: float | None,
    min_air: float = CENTER_MIN_AIR_MM,
) -> tuple[Design, list[dict[str, Any]]]:
    """Choose the start place of a floating stop inside its air gap.

    Owner 2026-12-16: the stop's place inside a drawn gap moves the wavefront
    error a lot in a long gap (JP7690997: 0.053-0.119 waves over 19 mm). The
    plane is put at each of ``STOP_SCAN_FRACTIONS`` of the gap, every trial
    (the midpoint too) through the same rim clearance as the first placement
    (``_stop_at_fraction``). A trial whose plane cannot clear the rims, whose
    chief rays cannot be aimed, or that does not trace is skipped and recorded
    with ``wfe`` None. The lens is refocused and ``_wfe_total`` read. The
    midpoint wins unless another fraction beats it by more than
    ``STOP_SCAN_MIN_GAIN`` (relative); ties go to the fraction nearer 0.5. With
    no traced midpoint the best traced fraction is taken.

    Args:
        design: The traced design (after any objective flip), the stop on a
            flat air plane between two air gaps.
        stop: Index of the stop plane.
        rings: Rays (rings) per wavefront evaluation.
        vignetting: Pupil fraction of the clear apertures.
        min_air: The least air centre thickness, in table units.

    Returns:
        The design the scan evaluated and chose (before refocus), or
        ``design`` itself when no trial passed; and the scan as
        ``[{"fraction": measured, "requested": f, "wfe": w | None}]`` (empty
        when the gap cannot hold the plane or the stop is not a floating plane
        in an internal gap). ``fraction`` is the plane's measured place
        (``stop_fraction`` of the trial; the request when no trial was built).
    """
    if stop_fraction(design, stop) is None:
        return design, []
    total = design.surfaces[stop - 1].thickness + design.surfaces[stop].thickness
    if total < 2.0 * min_air:
        return design, []
    scan: list[dict[str, Any]] = []
    trials: dict[float, Design] = {}
    for f in STOP_SCAN_FRACTIONS:
        measured: float | None = None
        try:
            trial, clear = _stop_at_fraction(design, stop, f, vignetting, min_air)
            measured = stop_fraction(trial, stop)
            stopped = with_stop(trial, stop)
            if not clear or _aims(stopped) is not None:
                w = math.inf
            else:
                w = _wfe_total(
                    refocus(stopped, rings, vignetting=vignetting), rings, vignetting
                )
                trials[f] = trial
        except Exception:  # noqa: BLE001 - this place does not trace: skipped
            w = math.inf
        scan.append(
            {
                "fraction": f if measured is None else measured,
                "requested": f,
                "wfe": w if math.isfinite(w) else None,
            }
        )
    traced = [e for e in scan if e["wfe"] is not None]
    if not traced:
        return design, scan
    best = min(traced, key=lambda e: (e["wfe"], abs(e["requested"] - 0.5)))
    mid = next(e for e in scan if e["requested"] == 0.5)
    if mid["wfe"] is not None and not best["wfe"] < mid["wfe"] * (
        1.0 - STOP_SCAN_MIN_GAIN
    ):
        return trials[0.5], scan
    return trials[best["requested"]], scan


def _stabilise_row(
    row: dict[str, Any],
    rings: int = 6,
    gate: float = GATE_WAVES,
    notes: list[str] | None = None,
    vignetting: float | None = None,
    optimize: bool = False,
    max_rounds: int | None = None,
    stop_reread: dict[str, Any] | None = None,
    hold_front_gap: bool = False,
    stop_vision: dict[str, Any] | None = None,
    max_cycles: int = STAB_MAX_CYCLES,
    lens_max_s: float | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """Stabilise one row (the body of ``stabilise_row``, without its timing).

    Args:
        row: The parsed JSON row.
        rings: Rays (rings) per wavefront evaluation.
        gate: Highest RMS wavefront error kept, in waves.
        notes: The row's entries from the class's ``notes.jsonl``. A row whose
            notes say its aspheres are not structured is dropped: traced as
            spheres it is a different lens.
        vignetting: Pupil fraction of the full-field rim rays that set the
            clear apertures every trace is clipped to (``clear_apertures``);
            None (the default) traces with nothing clipped.
        optimize: Also optimize the lens to buildable (owner, 2026-12-14:
            vary radii, air gaps and glass thicknesses, and every aspheric
            order a surface already has, never the conic; then polish with
            edge limits at the vignetted clear apertures). The stop is always
            a flat plane in air of its own (an iris), never a lens surface:
            the table's own plane row, else the agy stop re-read, else the
            patent text, else the stop the patent drawing shows, else the
            axis crossing of the drawn chief ray, else the class rule
            (double-gauss: midpoint of the largest air gap; objectives: the
            back focal point), else a scan over the air gaps (flagged).
            Polish rounds of ``STAB_ROUND_CYCLES`` cycles repeat until the
            wavefront error settles (a buildable candidate exists and two
            consecutive rounds differ by under ``STAB_SETTLE_TOL``, relative to
            ``max(prev, STAB_REL_FLOOR)``) or ``max_cycles``; the buildable
            candidate with the lowest error is kept, else the row is dropped.
            An unsettled row is kept and flagged ``polish: not settled within
            N cycles``; a round that hangs (``STAB_HANG_S``) ends the loop, the
            earlier rounds are kept and the row is flagged ``polish: hang in
            round k``. ``vignetting`` None means 0.7 here. The edge and air
            minimums are divided by ``limit_scale`` (camera tables printed below
            real size, ``limit_scale_of``), written to ``stabilised``. A stop
            that starts at the midpoint of an internal air gap with no printed
            distance is scanned inside the gap (``scan_stop_fraction``).
        max_rounds: Deprecated: ``max_cycles = 20 * max_rounds`` (its old
            meaning, 20 iterations a round). None uses ``max_cycles``.
        stop_reread: The JSON of ``stop_reread.py`` (``{id: {"A": ..., "B":
            ..., "agreed": bool}}``); only an agreed entry is used (reading
            A). Optimize mode only.
        hold_front_gap: Optimize mode, an objective traced from the infinity
            side whose stop is its first surface: keep the stop's gap to the
            first lens at its start instead of letting it float (a comparison
            run; the shipped lens always floats the stop).
        stop_vision: The patent-drawing stop reading, ``{id: {"agreed": bool,
            "A": ..., "source": "drawn stop" | "chief ray"}}`` (the
            ``stop_reread.py`` format); only an agreed entry is used. Optimize
            mode only.
        max_cycles: Most polish cycles in optimize mode, 10 a round (default
            160 = 16 rounds).

    Returns:
        A report with ``id``, ``kept``, ``reason``, the chosen stop and focus,
        the scan, flags, and (when kept) ``row``: the stabilised JSON row.
    """

    rid = row.get("id", "?")
    if optimize and vignetting is None:
        vignetting = OPT_VIGNETTING
    # The surfaces exactly as the input row has them, before anything rewrites
    # them (object marking, contact merge, headline scaling).
    printed_surfaces = copy.deepcopy(row.get("surfaces")) if optimize else None
    row = mark_object_row(row)
    row, merged = merge_contact_pairs(row)
    try:
        row, scaled = to_headline(row)
    except (RowError, KeyError, ValueError) as exc:
        return {"id": rid, "kept": False, "reason": f"load: {exc}"}
    check = row.get("check") or {}
    if check.get("pass") is False:
        why = check.get("reason") or f"rel_error {check.get('rel_error')}"
        return {"id": rid, "kept": False, "reason": f"load: data check failed: {why}"}
    if any("not structured" in n and "asphere" in n for n in notes or []):
        return {"id": rid, "kept": False, "reason": "load: aspheres not structured"}
    try:
        loaded = row_to_design(row, reverse=False)
    except (RowError, KeyError, ValueError) as exc:
        return {"id": rid, "kept": False, "reason": f"load: {exc}"}
    base = loaded.design
    odd = [
        f"{k + 1}: {s.glass.n}/{s.glass.v}"
        for k, s in enumerate(base.surfaces)
        if s.glass is not None
        and s.glass.line == "d"
        and off_glass_line(s.glass.n, s.glass.v)
    ]
    if odd:
        return {
            "id": rid,
            "kept": False,
            "reason": f"load: glass off the glass line (surface: nd/vd) {odd}",
        }
    lens_rows, labels = _lens_row_labels(row)
    flags = [f for f in base.flags if not f.startswith("stop:")]
    flags += [f"contact pair merged: surfaces {m}" for m in merged]
    if scaled:
        flags.append(scaled)
    table_stop = [k for k, s in enumerate(base.surfaces) if s.is_stop]
    table_stop = table_stop if "stop: PLACEHOLDER" not in " ".join(base.flags) else []
    # A table row labelled as the diaphragm is the patent's own stop.
    named = [
        k for k, lab in enumerate(labels) if re.search(STOP_LABEL_PATTERN, lab, re.I)
    ]
    table_stop = table_stop + [k for k in named if k not in table_stop]

    limit_scale = limit_scale_of(base, loaded.lens_class, flags)
    lim = table_limits(limit_scale)
    placed = _place_stop_plane(
        row,
        base,
        loaded.lens_class,
        table_stop,
        flags,
        rid,
        rings,
        vignetting,
        stop_reread,
        stop_vision,
        lim["center_min_air"],
        defer_aim=optimize,
    )
    if "drop" in placed:
        return placed["drop"]
    row, base, lens_rows = placed["row"], placed["base"], placed["lens_rows"]
    labels, stop, source = placed["labels"], placed["stop"], placed["source"]
    scan_out = placed["scan"]
    stop_gap, stop_distance = placed["gap"], placed["distance"]
    hint_text = _stop_hint_text(row)
    flags.append(f"stop: plane {labels[stop]} from {source}")

    # Objectives are traced from the infinity side (specimen last). The stop was
    # placed in the patent order, where the stated distances and labels mean
    # what the patent says; the reversal carries it along.
    reversed_row = False
    if loaded.lens_class in OBJECTIVE_CLASSES and row.get("orientation") == (
        SPECIMEN_FIRST
    ):
        why = objective_reversal_blocker(row)
        if why is not None:
            flags.append(why)
        else:
            row = copy.deepcopy(row)
            for n, k in enumerate(lens_rows):
                row["surfaces"][k]["is_stop"] = n == stop
            row = flip_objective_row(row)
            base = row_to_design(row).design
            lens_rows, labels = _lens_row_labels(row)
            stop = next(i for i, sf in enumerate(base.surfaces) if sf.is_stop)
            before = stop - 1
            stop_gap = [
                labels[before] if before >= 0 else None,
                labels[stop + 1] if stop + 1 < len(labels) else None,
            ]
            stop_distance = (
                base.surfaces[stop].thickness
                if before < 0
                else base.surfaces[before].thickness
            )
            if source == SRC_EXTERNAL:
                source = SRC_EXTERNAL_FIRST
            reversed_row = True
            flags.append(f"objective traced from the infinity side: {INFINITY_FIRST}")
            # A scan-eligible row is checked after the scan, once, at the
            # chosen place (an unaimable midpoint is a failed fraction).
            bad_hy = None if optimize and placed["midpoint_default"] else _aims(base)
            if bad_hy is not None:
                return {
                    "id": rid,
                    "kept": False,
                    "reason": f"chief ray cannot be aimed at field {bad_hy:g}",
                    "stop_label": labels[stop],
                    "stop_source": source,
                }

    # The stop's place inside its gap: scanned only for a plane that started at
    # the gap midpoint by default (no printed distance), optimize mode.
    start_design = base
    stop_scan: list[dict[str, Any]] | None = None
    if optimize and placed["midpoint_default"]:
        start_design, stop_scan = scan_stop_fraction(
            base, stop, rings, vignetting, lim["center_min_air"]
        )
        if start_design is not base:
            stop_distance = start_design.surfaces[stop - 1].thickness
        bad_hy = _aims(with_stop(start_design, stop))
        if bad_hy is not None:
            return {
                "id": rid,
                "kept": False,
                "reason": f"chief ray cannot be aimed at field {bad_hy:g}",
                "stop_label": labels[stop],
                "stop_source": source,
                "stop_scan": stop_scan,
                "limit_scale": limit_scale,
                "flags": flags,
            }
    scan_record: dict[str, Any] = {}
    if stop_scan is not None:
        scan_record = {
            "stop_scan": stop_scan,
            "stop_fraction_start": stop_fraction(start_design, stop),
        }
    final = refocus(with_stop(start_design, stop), rings, vignetting=vignetting)
    wfe = _wfe_total(final, rings, vignetting)
    opt_info: dict[str, Any] | None = None
    timing: dict[str, Any] = {}
    if optimize:
        from optivibe_gym.to_optiland import objective_efl

        target = abs(objective_efl(base))
        has_asph = any(sf.asph or sf.conic != 0 for sf in base.surfaces)
        held = (stop,) if hold_front_gap and reversed_row and stop == 0 else ()
        cycle_cap = (
            OLD_ROUND_CYCLES * max_rounds if max_rounds is not None else max_cycles
        )
        t_polish = clock()
        cands, limits, varied, loop = _optimize_to_buildable(
            final,
            target,
            rings,
            vignetting,
            cycle_cap,
            has_asph,
            held,
            limit_scale,
            lens_max_s,
            clock,
        )
        # Timing fields go in the report only, never in the written row.
        polish_s = clock() - t_polish
        timing = {
            "polish_s": polish_s,
            "cycles": loop["cycles"],
            "s_per_cycle": polish_s / loop["cycles"] if loop["cycles"] else None,
            "stop": loop["stop"],
        }
        _CALL.timing = timing
        if loop["hang"] is not None:
            flags.append(f"polish: hang in round {loop['hang']}")
        elif loop["stop"] == "error":
            flags.append(f"polish: optimizer error {loop['error']}")
        elif loop["stop"] == "time":
            flags.append("polish: time backstop reached")
        elif loop["stop"] == "stalled":
            flags.append(f"polish: no progress in {STAB_STALL_ROUNDS} rounds")
        elif not loop["settled"]:
            flags.append(f"polish: not settled within {cycle_cap} cycles")
        by_round = [_round_detail(c, stop) for c in cands]
        picked = _pick_buildable(cands)
        if picked is None:
            close_c = min(cands, key=lambda c: (c["violation"], c["wfe"]))
            return {
                "id": rid,
                "kept": False,
                "reason": "not buildable after stabilise",
                "stop_label": labels[stop],
                "stop_source": source,
                "rounds": len(cands) - 1,
                "settled": loop["settled"],
                "cycles": loop["cycles"],
                "hang": loop["hang"] is not None,
                **timing,
                "limit_scale": limit_scale,
                **({**scan_record, "stop_fraction_final": None} if scan_record else {}),
                "by_round": by_round,
                "closest": {
                    "wfe_waves": close_c["wfe"]
                    if math.isfinite(close_c["wfe"])
                    else None,
                    "efl_rel_error": None
                    if math.isnan(close_c["efl_rel"])
                    else close_c["efl_rel"],
                    "edges": _jsonable(close_c["edges"]),
                    "glass_t_min": limits.glass_t_min,
                    "failed_limits": close_c.get("failed", []),
                    "limits": {
                        "edge_min_glass": lim["edge_min_glass"],
                        "edge_min_air": lim["edge_min_air"],
                        "center_min_air": lim["center_min_air"],
                    },
                },
                "flags": flags,
            }
        final, wfe = picked["design"], picked["wfe"]
        first = cands[0]
        opt_info = {
            "rounds": len(cands) - 1,
            "settled": loop["settled"],
            "cycles": loop["cycles"],
            "hang": loop["hang"] is not None,
            "limit_scale": limit_scale,
            "chosen_round": cands.index(picked),
            "vignetting": vignetting,
            "varied": varied,
            "wfe_before": first["wfe"] if math.isfinite(first["wfe"]) else None,
            "wfe_chosen": wfe,
            "wfe_after": wfe,
            "efl_before": first["efl"],
            "efl_after": picked["efl"],
            "edges_before": _jsonable(first["edges"]),
            "edges_after": _jsonable(picked["edges"]),
            "wfe_by_round": [
                c["wfe"] if math.isfinite(c["wfe"]) else None for c in cands
            ],
            "by_round": by_round,
            "front_gap_held": bool(held),
            **_max_changes(base, final, varied),
        }
    last_before = base.surfaces[-1].thickness
    last_after = final.surfaces[-1].thickness
    report: dict[str, Any] = {
        "id": rid,
        "lens_class": loaded.lens_class,
        "stop_label": labels[stop],
        "stop_source": source,
        "stop_hint": hint_text,
        "wfe_waves": round(wfe, 4) if math.isfinite(wfe) else None,
        "scan": scan_out,
        "last_thickness_before": last_before,
        "last_thickness_after": round(last_after, 6),
        "flags": flags,
    }
    # Timing first: both quality gates below return this report.
    report.update(timing)
    report["stop_gap"] = stop_gap
    report["stop_distance_mm"] = stop_distance
    report.update(placed["extra"])
    if scan_record:
        scan_record["stop_fraction_final"] = stop_fraction(final, stop)
        report.update(scan_record)
    report["limit_scale"] = limit_scale
    if vignetting is not None:
        report["vignetting"] = vignetting
        report["clear_apertures"] = [
            None if h is None else round(h, 4) for h in _apertures(final, vignetting)
        ]
    # Eyepieces are traced from the eye like a camera lens but keep the wave gate
    # (owner, 2026-12-10): the full-frame scaling means nothing for them.
    if (
        is_camera(base)
        and loaded.lens_class != "eyepiece"
        and loaded.lens_class not in OBJECTIVE_CLASSES
    ):
        # Optimize mode keeps the chosen lens at its own focus: the MTF gate
        # judges it as is, with no focus search (owner 2026-12-14: "yeah MTF
        # refocusing is not really need.").
        mtf = camera_mtf(final, loaded.lens_class, vignetting, refocus=not optimize)
        report["mtf"] = mtf
        if not mtf["ok"]:
            why = mtf.get("error") or (
                f"MTF10 axis {mtf['axis_mtf10']}, 0.7 field {mtf['field07_mtf10']}"
            )
            report.update(kept=False, reason=f"camera MTF gate: {why}")
            return report
        if not optimize:
            last_after += mtf["focus_shift"]
            report["last_thickness_after"] = round(last_after, 6)
    elif not math.isfinite(wfe) or wfe > gate:
        report.update(kept=False, reason=f"gate: {wfe:.2f} waves > {gate}")
        return report

    out = copy.deepcopy(row)
    for n, k in enumerate(lens_rows):
        out["surfaces"][k]["is_stop"] = n == stop
    if optimize:
        out["as_printed"] = printed_surfaces
        _write_back(out, lens_rows, final, base)
        if not base.spec.image_at_infinity:
            out["surfaces"][lens_rows[-1]]["thickness"] = round(last_after, 6)
        # Report the lens actually written (rounded thicknesses, and an
        # image-at-infinity row its own last thickness); it should equal the
        # chosen candidate, and this re-trace is the check.
        written = row_to_design(out).design
        wfe_written = _wfe_total(written, rings, vignetting)
        opt_info["wfe_after"] = wfe_written if math.isfinite(wfe_written) else None
        opt_info.update(_max_changes(base, written, varied))
    elif not base.spec.image_at_infinity:
        out["surfaces"][lens_rows[-1]]["thickness"] = round(last_after, 6)
    out["stabilised"] = {
        "stop_label": labels[stop],
        "stop_source": source,
        "wfe_waves": round(wfe, 4),
        "last_thickness_before": last_before,
        "flags": flags,
    }
    out["stabilised"]["stop_gap"] = stop_gap
    out["stabilised"]["stop_distance_mm"] = stop_distance
    out["stabilised"].update(placed["extra"])
    out["stabilised"].update(scan_record)
    out["stabilised"]["limit_scale"] = limit_scale
    if reversed_row:
        out["stabilised"]["orientation"] = INFINITY_FIRST
        out["stabilised"]["field_rule"] = out["spec"]["field"]["rule"]
    if vignetting is not None:
        out["stabilised"]["vignetting"] = vignetting
        out["stabilised"]["clear_apertures"] = report["clear_apertures"]
    if "mtf" in report:
        out["stabilised"]["mtf"] = report["mtf"]
    if opt_info is not None:
        out["stabilised"]["optimize"] = opt_info
        report["optimize"] = opt_info
    report.update(kept=True, reason="ok", row=out)
    return report


def stabilise_row(
    row: dict[str, Any],
    rings: int = 6,
    gate: float = GATE_WAVES,
    notes: list[str] | None = None,
    vignetting: float | None = None,
    optimize: bool = False,
    max_rounds: int | None = None,
    stop_reread: dict[str, Any] | None = None,
    hold_front_gap: bool = False,
    stop_vision: dict[str, Any] | None = None,
    max_cycles: int = STAB_MAX_CYCLES,
    lens_max_s: float | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """Stabilise one row, and time it.

    Every argument but the last two is the one ``_stabilise_row`` documents
    (the same meaning, the same defaults).

    Args:
        row: The parsed JSON row.
        rings: Rays (rings) per wavefront evaluation.
        gate: Highest RMS wavefront error kept, in waves.
        notes: The row's entries from the class's ``notes.jsonl``.
        vignetting: Pupil fraction of the clear apertures; None traces unclipped.
        optimize: Also optimize the lens to buildable.
        max_rounds: Deprecated: ``max_cycles = 20 * max_rounds``.
        stop_reread: The agreed stop re-read entry (optimize mode).
        hold_front_gap: Keep the stop's gap to the first lens (comparison run).
        stop_vision: The agreed patent-drawing stop entry (optimize mode).
        max_cycles: Most polish cycles in optimize mode.
        lens_max_s: Per-lens time backstop in seconds, checked between polish
            rounds; None means ``STAB_LENS_MAX_S`` (6 hours).
        clock: Monotonic clock (tests pass a fake).

    Returns:
        The row's report (see ``_stabilise_row``) plus ``wall_s`` (the whole
        call), ``polish_s`` (time inside the polish loop, 0.0 when none ran),
        ``cycles``, ``s_per_cycle`` (None when no cycle ran) and ``stop`` (None
        when no polish ran, else ``settled``, ``stalled``, ``cap``, ``hang``,
        ``time`` or ``error``). The polish timing is on every report of a row
        that polished, kept or dropped at any gate.
    """
    t0 = clock()
    _CALL.timing = None
    rep = _stabilise_row(
        row,
        rings,
        gate,
        notes,
        vignetting,
        optimize,
        max_rounds,
        stop_reread,
        hold_front_gap,
        stop_vision,
        max_cycles,
        lens_max_s,
        clock,
    )
    rep["wall_s"] = clock() - t0
    for key, val in TIMING_DEFAULTS.items():
        rep.setdefault(key, val)
    return rep


def _work(
    args: tuple[Any, ...],
) -> dict[str, Any]:
    row, rings, gate, notes, vignetting, optimize, max_rounds, vision, reread = args[:9]
    kw: dict[str, Any] = {} if vision is None else {"stop_vision": vision}
    if len(args) > 9 and args[9] != STAB_MAX_CYCLES:
        kw["max_cycles"] = args[9]
    t0 = time.monotonic()
    _CALL.timing = None
    try:
        return stabilise_row(
            row,
            rings,
            gate,
            notes,
            vignetting,
            optimize,
            max_rounds,
            reread,
            **kw,
        )
    except Exception as exc:  # noqa: BLE001 - one bad row must not stop the run
        rid = args[0].get("id", "?")
        return {
            **TIMING_DEFAULTS,
            # An exception after the polish keeps the real polish timing.
            **(getattr(_CALL, "timing", None) or {}),
            "id": rid,
            "kept": False,
            "reason": f"error: {type(exc).__name__}: {exc}",
            "wall_s": time.monotonic() - t0,
        }


def _patent_number(rid: str) -> str:
    """The patent number of a row id: the part before ``-ex``."""
    return rid.split("-ex")[0]


_KEY_ID = "KEY-ex1"  # the fixed identity every row has while its key is made


def design_key(row: dict[str, Any]) -> str | None:
    """sha256 dedup key of a row's printed design; None if the row does not build.

    The key is ``task_start.reference_sha256`` of ``row_to_design(row).design``
    where the row is first copied with its ``id`` and ``family_id`` set to a
    fixed placeholder, so two rows that differ only in id, patent number or
    family get the same key and the loader's own text is left as it is.

    Args:
        row: The parsed JSON row, as printed (nothing re-marked or rescaled).

    Returns:
        64 hex characters, or None when the row does not load.
    """
    from optivibe_gym.task_start import reference_sha256

    # Identity is cleared on a row copy before loading, so loader-made text
    # (flags and the like) is never touched.
    # A row without an id, or one whose original form does not load, has no
    # key, so it can never become the canonical row of a group.
    if "id" not in row:
        return None
    anon = {**row, "id": _KEY_ID}
    if "family_id" in anon:
        anon["family_id"] = _KEY_ID
    try:
        row_to_design(row)
        design = row_to_design(anon).design
    except Exception:  # noqa: BLE001 - a row that does not build has no key
        return None
    return reference_sha256(design)


def _dedup(
    work: list[tuple[Path, dict[str, Any]]],
    aliases: dict[str, str] | None = None,
) -> dict[int, str]:
    """Which rows of ``work`` are duplicates of another, and of whom.

    Rows with the same ``design_key`` form a group; one canonical row stays:
    with ``aliases`` (publication number -> granted number) the rows whose
    patent number is an alias target are preferred, then the smallest id.
    Rows without a key (they do not build) are never duplicates.

    Args:
        work: ``(path, row)`` pairs in input order.
        aliases: The ``patent_aliases.json`` mapping, or None.

    Returns:
        ``{index in work: id of the canonical row}`` for every duplicate.
    """
    granted = set((aliases or {}).values())
    groups: dict[str, list[int]] = {}
    for i, (_, row) in enumerate(work):
        key = design_key(row)
        if key is not None:
            groups.setdefault(key, []).append(i)
    dup: dict[int, str] = {}
    for members in groups.values():
        if len(members) < 2:
            continue
        ids = {i: str(work[i][1].get("id", "?")) for i in members}
        canon = min(
            members,
            key=lambda i: (_patent_number(ids[i]) not in granted, ids[i]),
        )
        for i in members:
            if i != canon:
                dup[i] = ids[canon]
    return dup


def _progress_line(k: int, total: int, rep: dict[str, Any]) -> str:
    """``[k/N] <id> KEEP|DROP <wall_s>s <cycles>cyc <stop> <reason>``.

    A wall time of exactly 0 (a duplicate) prints as ``0s``; the stop prints
    ``-`` when there is none.
    """
    wall = rep.get("wall_s") or 0.0
    return (
        f"[{k}/{total}] {rep.get('id', '?')} "
        f"{'KEEP' if rep.get('kept') else 'DROP'} "
        f"{'0s' if wall == 0 else f'{wall:.1f}s'} {rep.get('cycles') or 0}cyc "
        f"{rep.get('stop') or '-'} {rep.get('reason', '')}"
    )


def _gather_in_order(
    results: Any,
    total: int,
    out: Any = None,
    printed: int = 0,
) -> list[dict[str, Any]]:
    """Collect ``(index, report)`` pairs in any order; print a line per report.

    The line is ``[k/N] <id> KEEP|DROP <wall_s>s <cycles>cyc <stop> <reason>``,
    flushed, as each report arrives.

    Args:
        results: Iterable of ``(index, report)``, in completion order. The
            indices need not be dense (a duplicate's place is empty).
        total: How many reports there are in all (the ``N`` of the line).
        out: Stream for the lines (default ``sys.stdout``).
        printed: Lines already printed for this ``N`` (``k`` goes on from it).

    Returns:
        The reports in index order.
    """
    stream = sys.stdout if out is None else out
    got: dict[int, dict[str, Any]] = {}
    for k, (i, rep) in enumerate(results, start=printed + 1):
        got[i] = rep
        print(_progress_line(k, total, rep), file=stream, flush=True)
    return [got[i] for i in sorted(got)]


def _work_indexed(item: tuple[int, tuple[Any, ...]]) -> tuple[int, dict[str, Any]]:
    """``_work`` that carries its input index (for ``imap_unordered``)."""
    i, args = item
    return i, _work(args)


def stabilise_dir(
    data_dir: str | Path,
    out_dir: str | Path,
    jobs: int = 1,
    gate: float = GATE_WAVES,
    rings: int = 6,
    vignetting: float | None = None,
    optimize: bool = False,
    max_rounds: int | None = None,
    stop_reread: str | Path | None = None,
    stop_vision: str | Path | None = None,
    max_cycles: int = STAB_MAX_CYCLES,
    aliases: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Stabilise every class file under ``data_dir`` into ``out_dir``.

    Rows whose printed design is the same (``design_key``) are stabilised once
    (the canonical row, see ``_dedup``); the others get a ``duplicate of``
    report and no output row. A line per finished lens is printed. A summary
    ``stabilise_summary.json`` (counts, the ids stopped by the time backstop)
    is written beside ``stabilise_report.json``, which stays a list.

    Args:
        data_dir: Dataset root (one folder per class, ``<class>.jsonl`` inside).
        out_dir: Where the kept rows go, in the same layout, with
            ``stabilise_report.json``.
        jobs: Worker processes.
        gate: Highest RMS wavefront error kept, in waves.
        rings: Rays (rings) per wavefront evaluation.
        vignetting: Clip every trace to the clear apertures at this pupil
            fraction (``clear_apertures``); None clips nothing (0.7 with
            ``optimize``).
        optimize: Optimize each row to buildable (see ``stabilise_row``).
            ``out_dir`` must then be new (absent or empty).
        max_rounds: Deprecated: ``max_cycles = 20 * max_rounds``. None uses
            ``max_cycles``.
        max_cycles: Most polish cycles per row in optimize mode (10 a round).
        stop_reread: Path of the JSON written by ``stop_reread.py``; its agreed
            entries place the stop (optimize mode only).
        stop_vision: Path of the JSON of the patent-drawing stop readings
            (``stop_reread.py`` format plus ``source``); its agreed entries
            place the stop after the stated sources (optimize mode only).
        aliases: Path of a ``patent_aliases.json`` (publication number ->
            granted number); a duplicate group keeps the granted row. The
            file is copied verbatim to ``<out_dir>/patent_aliases.json``.

    Returns:
        The per-row reports in input order, without the rows themselves; a
        duplicate's report has ``duplicate_of`` and the default timing fields.
    """
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    if optimize and out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"optimize mode writes to a new directory: {out_dir}")
    work: list[tuple[Path, dict[str, Any]]] = []
    notes: dict[str, list[str]] = {}
    for path in sorted(data_dir.glob("*/*.jsonl")):
        with open(path, encoding="utf-8") as fh:
            rows = [json.loads(line) for line in fh if line.strip()]
        if path.name == "notes.jsonl":
            for n in rows:
                notes.setdefault(n.get("id", ""), []).extend(
                    map(str, n.get("notes", []))
                )
        else:
            work += [(path, row) for row in rows]
    reread: dict[str, Any] = {}
    if stop_reread is not None:
        with open(stop_reread, encoding="utf-8") as fh:
            reread = json.load(fh)
    vision: dict[str, Any] = {}
    if stop_vision is not None:
        with open(stop_vision, encoding="utf-8") as fh:
            vision = json.load(fh)
    alias_map: dict[str, str] | None = None
    if aliases is not None:
        with open(aliases, encoding="utf-8") as fh:
            alias_map = json.load(fh)
    dup = _dedup(work, alias_map)
    print(f"dedup: {len(dup)} duplicate rows skipped", flush=True)
    todo = [i for i in range(len(work)) if i not in dup]
    dup_reports = {
        i: {
            **TIMING_DEFAULTS,
            "id": work[i][1].get("id", "?"),
            "kept": False,
            "reason": f"duplicate of {dup[i]}",
            "duplicate_of": dup[i],
        }
        for i in sorted(dup)
    }
    for k, i in enumerate(dup_reports, start=1):
        print(_progress_line(k, len(work), dup_reports[i]), flush=True)
    args = [
        (
            work[i][1],
            rings,
            gate,
            notes.get(work[i][1].get("id", ""), []),
            vignetting,
            optimize,
            max_rounds,
            {work[i][1]["id"]: vision[work[i][1]["id"]]}
            if work[i][1].get("id") in vision
            else None,
            {work[i][1]["id"]: reread[work[i][1]["id"]]}
            if work[i][1].get("id") in reread
            else None,
            max_cycles,
        )
        for i in todo
    ]
    if jobs > 1:
        import multiprocessing as mp

        with mp.get_context("spawn").Pool(jobs) as pool:
            done = _gather_in_order(
                (
                    (todo[k], r)
                    for k, r in pool.imap_unordered(
                        _work_indexed, enumerate(args), chunksize=1
                    )
                ),
                len(work),
                printed=len(dup),
            )
    else:
        done = _gather_in_order(
            ((todo[k], _work(a)) for k, a in enumerate(args)),
            len(work),
            printed=len(dup),
        )
    reports: list[dict[str, Any]] = []
    fresh = iter(done)
    for i in range(len(work)):
        if i in dup:
            reports.append(dup_reports[i])
        else:
            reports.append(next(fresh))

    by_file: dict[Path, list[dict[str, Any]]] = {}
    for (path, _), rep in zip(work, reports, strict=True):
        by_file.setdefault(path.relative_to(data_dir), [])
        if rep.get("kept"):
            by_file[path.relative_to(data_dir)].append(rep.pop("row"))
    for rel, rows in by_file.items():
        target = out_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "stabilise_report.json", "w", encoding="utf-8") as fh:
        json.dump(reports, fh, indent=1)
    time_ids = [r["id"] for r in reports if r.get("stop") == "time"]
    summary = {
        "rows": len(reports),
        "kept": sum(bool(r.get("kept")) for r in reports),
        "duplicates_skipped": len(dup),
        "time_backstop_ids": time_ids,
    }
    with open(out_dir / "stabilise_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1)
    if time_ids:
        print(f"time backstop ({len(time_ids)}): {', '.join(time_ids)}", flush=True)
    if aliases is not None:
        shutil.copyfile(aliases, out_dir / "patent_aliases.json")
    return reports


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("data_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--gate", type=float, default=GATE_WAVES)
    ap.add_argument("--rings", type=int, default=6)
    ap.add_argument(
        "--vignetting",
        type=float,
        default=None,
        help="clip traces to the clear apertures at this pupil fraction in "
        "(0, 1] (default: nothing clipped)",
    )
    ap.add_argument(
        "--optimize",
        action="store_true",
        help="also optimize each lens to buildable (writes to a NEW directory; "
        "--vignetting defaults to 0.7)",
    )
    ap.add_argument(
        "--max-rounds",
        type=int,
        default=None,
        help="deprecated: same as --max-cycles 20*N",
    )
    ap.add_argument(
        "--max-cycles",
        type=int,
        default=STAB_MAX_CYCLES,
        help="most polish cycles per row, 10 a round (default %(default)s)",
    )
    ap.add_argument(
        "--stop-reread",
        metavar="PATH",
        default=None,
        help="JSON of the agy stop re-read (stop_reread.py); its agreed entries "
        "place the stop plane",
    )
    ap.add_argument(
        "--stop-vision",
        metavar="PATH",
        default=None,
        help="JSON of the patent-drawing stop readings (stop_reread.py format, "
        "each entry with a source: 'drawn stop' or 'chief ray'); its agreed "
        "entries place the stop after the table, the re-read and the text",
    )
    ap.add_argument(
        "--aliases",
        metavar="FILE",
        default=None,
        help="patent_aliases.json (publication -> granted number): a duplicate "
        "design keeps the granted row; the file is copied to the output dir",
    )
    a = ap.parse_args(argv)
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    extra: dict[str, Any] = {}
    if a.optimize:
        extra = {"optimize": True, "max_cycles": a.max_cycles}
        if a.max_rounds is not None:
            extra["max_rounds"] = a.max_rounds
    if a.stop_reread:
        extra["stop_reread"] = a.stop_reread
    if a.stop_vision:
        extra["stop_vision"] = a.stop_vision
    if a.aliases:
        extra["aliases"] = a.aliases
    reports = stabilise_dir(
        a.data_dir, a.out_dir, a.jobs, a.gate, a.rings, a.vignetting, **extra
    )
    kept = sum(r["kept"] for r in reports)
    print(f"kept {kept}/{len(reports)}")
    for r in reports:
        status = "KEEP" if r["kept"] else "DROP"
        why = "" if r["kept"] else r["reason"]
        print(
            f"{status} {r['id']}: {r.get('wfe_waves')} waves, "
            f"stop {r.get('stop_label')} ({r.get('stop_source')}) {why}"
        )


if __name__ == "__main__":
    main()
