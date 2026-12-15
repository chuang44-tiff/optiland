"""Stabilise patent lenses before they become reward targets.

By default this fixes the setup only and never re-optimizes the patent lens:
the aperture stop is placed, and the last air space (the image distance) is
refocused. The patent's radii, glass thicknesses and glasses are left as
printed. ``optimize=True`` (``--optimize``) is a separate mode that goes on to
make the lens buildable (see :func:`stabilise_row`).

Stop: a stop marked in the patent's own table wins. Otherwise every lens
surface is tried as the stop and the one with the lowest RMS wavefront error is
kept. A stop position stated in the patent's text (``stop_as_printed``) is a
hint, checked against the scan: it is used when it is nearly as good as the
best surface, and the disagreement is flagged otherwise.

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
import warnings
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from optivibe_gym.patent_loader import RowError, mark_object_row, row_to_design

if TYPE_CHECKING:
    from optivibe_gym.design import Design

GATE_WAVES = 2.0
# The patent's stop is used when its error is within this of the scan's best.
HINT_TOLERANCE = 1.25
HINT_SLACK_WAVES = 0.1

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
    return replace(
        design, surfaces=surfaces, object_medium=media, flags=list(design.flags)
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
    own = image_height(design)
    sensor = sensor_half_diagonal(lens_class, own)
    factor = sensor / own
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
        designs (with a tube lens) are returned unchanged.
    """
    if design.spec.image_at_infinity:
        return design
    from optiland.optimization import LeastSquares, OptimizationProblem
    from optivibe_gym.to_optiland import scalar, to_optic

    optic = to_optic(design, apertures=_apertures(design, vignetting))
    last = max(len(design.object_medium), 1) + len(design.surfaces) - 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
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
OPT_MAX_ROUNDS = 8
# A round that improves the RMS wavefront error by less than this fraction ends
# the optimize loop.
OPT_MIN_IMPROVEMENT = 0.01
EFL_TOLERANCE = 1e-3
EDGE_TOLERANCE_MM = 1e-3
# Optimize-mode minimums (mm, lens units) at the clear rim; owner 2026-12-14:
# "2: yes we can do that this is a good choice".
EDGE_MIN_GLASS_MM = 0.5
EDGE_MIN_AIR_MM = 0.1
CENTER_MIN_AIR_MM = 0.1


def _violation(
    cand: dict[str, Any],
    t_min: float,
    edge_min_glass: float = 0.0,
    edge_min_air: float = 0.0,
    center_min_air: float = 0.0,
) -> float:
    """How far a candidate is from buildable (0 = buildable, inf = unknown).

    Args:
        cand: The candidate (``wfe``, ``efl_rel``, ``edges``).
        t_min: Thinnest glass centre.
        edge_min_glass: Least glass rim thickness.
        edge_min_air: Least internal air rim thickness.
        center_min_air: Least internal air centre thickness.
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
        total += max(0.0, floor - EDGE_TOLERANCE_MM - edge)
    centre = edges["min_center_glass"]
    if not math.isnan(centre):
        total += max(0.0, t_min - centre)
    air = edges["min_center_air"]
    if not math.isnan(air):
        total += max(0.0, center_min_air - EDGE_TOLERANCE_MM - air)
    return total


def failed_limits(
    cand: dict[str, Any],
    t_min: float,
    edge_min_glass: float = 0.0,
    edge_min_air: float = 0.0,
    center_min_air: float = 0.0,
) -> list[str]:
    """Names of the buildable limits a candidate misses.

    Args:
        cand: The candidate (``wfe``, ``efl_rel``, ``edges``).
        t_min: Thinnest glass centre.
        edge_min_glass: Least glass rim thickness.
        edge_min_air: Least internal air rim thickness.
        center_min_air: Least internal air centre thickness.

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
        tol = 0.0 if name == "center_glass" else EDGE_TOLERANCE_MM
        if math.isfinite(value) and value < floor - tol:
            out.append(name)
    return out


def _candidate(
    design: Design, target: float, cfg: Any, t_min: float, rings: int, v: float
) -> dict[str, Any]:
    """A design with the numbers the buildable test needs."""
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
    cand["violation"] = _violation(cand, t_min, *mins)
    cand["failed"] = failed_limits(cand, t_min, *mins)
    cand["buildable"] = cand["violation"] == 0.0
    return cand


def _optimize_to_buildable(
    start: Design,
    target: float,
    rings: int,
    v: float,
    max_rounds: int,
    has_asph: bool,
) -> tuple[list[dict[str, Any]], Any, list[str]]:
    """Chain polish rounds from ``start``; every round is a candidate.

    Returns:
        The candidates (index 0 is ``start``), the limits that applied and the
        variable kinds the polish problem installed (empty when no round ran).
        Which surfaces vary their conic is decided once, by the conic of
        ``start`` (the printed lens), and holds for every round.
    """
    from optivibe_gym import scoring

    cfg = scoring.PolishConfig(
        edge_limits=True,
        clear_apertures=True,
        vignetting=v,
        vary_glass_thickness=True,
        vary_asphere=has_asph,
        edge_own_rim=True,
        edge_min_glass=EDGE_MIN_GLASS_MM,
        edge_min_air=EDGE_MIN_AIR_MM,
        center_min_air=CENTER_MIN_AIR_MM,
        opt_rings=rings,
        conic_surfaces=tuple(
            k
            for k, s in enumerate(start.surfaces)
            if s.conic != 0 and math.isfinite(s.radius)
        ),
    )
    limits = scoring.limits_from(start, cfg)
    cands = [_candidate(start, target, cfg, limits.glass_t_min, rings, v)]
    cur = start
    varied: list[str] = []
    for _ in range(max_rounds):
        try:
            cur = scoring.optimize(cur, target, cfg, limits)
        except Exception:  # noqa: BLE001 - keep what the earlier rounds found
            break
        if not varied:
            try:
                varied = scoring.variable_kinds(start, target, cfg, limits)
            except Exception:  # noqa: BLE001 - the report is not worth the row
                varied = []
        cands.append(_candidate(cur, target, cfg, limits.glass_t_min, rings, v))
        prev, new = cands[-2]["wfe"], cands[-1]["wfe"]
        # Until one candidate is buildable, a round that scores worse than the
        # (unbuildable) start is not convergence: the rim is still being fixed.
        if (
            _pick_buildable(cands) is not None
            and math.isfinite(prev)
            and prev > 0
            and (prev - new) < OPT_MIN_IMPROVEMENT * prev
        ):
            break
    return cands, limits, varied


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


def stabilise_row(
    row: dict[str, Any],
    rings: int = 6,
    gate: float = GATE_WAVES,
    notes: list[str] | None = None,
    vignetting: float | None = None,
    optimize: bool = False,
    max_rounds: int = OPT_MAX_ROUNDS,
) -> dict[str, Any]:
    """Stabilise one row.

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
            edge limits at the vignetted clear apertures). The stop is the one
            the patent states (table, else text) and is never moved off a
            floating plane surface; the scan only runs the choice when the
            patent states none. Rounds repeat until the wavefront error
            improves by under 1 percent or ``max_rounds``; the buildable
            candidate with the lowest error is kept, else the row is dropped.
            ``vignetting`` None means 0.7 here.
        max_rounds: Most polish rounds in optimize mode.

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
        loaded = row_to_design(row)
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
    lens_rows = [
        k
        for k, s in enumerate(row["surfaces"])
        if s.get("role") not in ("object", "object_space")
    ]
    labels = [
        str(row["surfaces"][k].get("label_in_patent", n + 1))
        for n, k in enumerate(lens_rows)
    ]
    flags = [f for f in base.flags if not f.startswith("stop:")]
    flags += [f"contact pair merged: surfaces {m}" for m in merged]
    if scaled:
        flags.append(scaled)
    table_stop = [k for k, s in enumerate(base.surfaces) if s.is_stop]
    table_stop = table_stop if "stop: PLACEHOLDER" not in " ".join(base.flags) else []
    if optimize and (row.get("stabilised") or {}).get("stop_source") not in (
        None,
        "patent table",
    ):
        # The row was stabilised before: its marked stop is that run's choice
        # (scan or text), not the patent's own table.
        table_stop = []
    # A table row labelled as the diaphragm is the patent's own stop.
    table_stop = table_stop or [
        k for k, lab in enumerate(labels) if re.search(r"diaphragm|stop", lab, re.I)
    ]

    scan: dict[int, float] = {}
    scan_error = ""
    for k in range(len(base.surfaces)):
        try:
            d = refocus(with_stop(base, k), rings, vignetting=vignetting)
            scan[k] = _wfe_total(d, rings, vignetting)
        except Exception as exc:  # noqa: BLE001 - this stop position fails to trace
            scan[k] = math.inf
            scan_error = scan_error or f"{type(exc).__name__}: {exc}"
    best = min(scan, key=lambda k: scan[k])
    if not math.isfinite(scan[best]):
        why = (
            "exit pupil at infinity: the wavefront scorer cannot score it "
            "(the chief ray of an edge field fails at every stop)"
            if "exit pupil" in scan_error
            else f"no stop position traces ({scan_error or 'non-finite'})"
        )
        return {"id": rid, "kept": False, "reason": f"trace: {why}"}
    hint_text = _stop_hint_text(row)
    hints = parse_stop_hint(hint_text, labels)

    def close(k: int) -> bool:
        return scan[k] <= max(
            HINT_TOLERANCE * scan[best], scan[best] + HINT_SLACK_WAVES
        )

    if table_stop:
        stop, source = table_stop[0], "patent table"
        if not close(stop):
            flags.append(
                f"stop: table stop {labels[stop]} gives {scan[stop]:.2f} waves, "
                f"scan best {labels[best]} gives {scan[best]:.2f}"
            )
    elif optimize and hints:
        # The patent states the stop: use it as is, never by scan, and never
        # move it off a floating plane surface onto a lens surface.
        stop = hints[0]
        source = f"patent text ({hint_text!r})"
        if not close(stop):
            flags.append(
                f"stop: patent text {hint_text!r} gives {scan[stop]:.2f} waves, "
                f"scan best {labels[best]} gives {scan[best]:.2f}; kept"
            )
    elif hints and close(min(hints, key=lambda k: scan[k])):
        stop = min(hints, key=lambda k: scan[k])
        source = f"patent text ({hint_text!r})"
    else:
        stop, source = best, "scan"
        if hint_text:
            flags.append(
                f"stop: patent text {hint_text!r} not used "
                f"({'unreadable' if not hints else 'scan disagrees'})"
            )
    flags.append(f"stop: surface {labels[stop]} from {source}")

    final = refocus(with_stop(base, stop), rings, vignetting=vignetting)
    wfe = _wfe_total(final, rings, vignetting)
    opt_info: dict[str, Any] | None = None
    if optimize:
        from optivibe_gym.to_optiland import objective_efl

        target = abs(objective_efl(base))
        has_asph = any(sf.asph or sf.conic != 0 for sf in base.surfaces)
        cands, limits, varied = _optimize_to_buildable(
            final, target, rings, vignetting, max_rounds, has_asph
        )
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
                        "edge_min_glass": EDGE_MIN_GLASS_MM,
                        "edge_min_air": EDGE_MIN_AIR_MM,
                        "center_min_air": CENTER_MIN_AIR_MM,
                    },
                },
                "flags": flags,
            }
        final, wfe = picked["design"], picked["wfe"]
        first = cands[0]
        opt_info = {
            "rounds": len(cands) - 1,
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
        "scan": {
            labels[k]: (round(v, 4) if math.isfinite(v) else None)
            for k, v in scan.items()
        },
        "last_thickness_before": last_before,
        "last_thickness_after": round(last_after, 6),
        "flags": flags,
    }
    if vignetting is not None:
        report["vignetting"] = vignetting
        report["clear_apertures"] = [
            None if h is None else round(h, 4) for h in _apertures(final, vignetting)
        ]
    # Eyepieces are traced from the eye like a camera lens but keep the wave gate
    # (owner, 2026-12-10): the full-frame scaling means nothing for them.
    if is_camera(base) and loaded.lens_class != "eyepiece":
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


def _work(
    args: tuple[Any, ...],
) -> dict[str, Any]:
    try:
        return stabilise_row(*args)
    except Exception as exc:  # noqa: BLE001 - one bad row must not stop the run
        rid = args[0].get("id", "?")
        return {
            "id": rid,
            "kept": False,
            "reason": f"error: {type(exc).__name__}: {exc}",
        }


def stabilise_dir(
    data_dir: str | Path,
    out_dir: str | Path,
    jobs: int = 1,
    gate: float = GATE_WAVES,
    rings: int = 6,
    vignetting: float | None = None,
    optimize: bool = False,
    max_rounds: int = OPT_MAX_ROUNDS,
) -> list[dict[str, Any]]:
    """Stabilise every class file under ``data_dir`` into ``out_dir``.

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
        max_rounds: Most polish rounds per row in optimize mode.

    Returns:
        The per-row reports, without the rows themselves.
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
    extra = (optimize, max_rounds) if optimize else ()
    args = [
        (row, rings, gate, notes.get(row.get("id", ""), []), vignetting, *extra)
        for _, row in work
    ]
    if jobs > 1:
        import multiprocessing as mp

        with mp.get_context("spawn").Pool(jobs) as pool:
            reports = pool.map(_work, args, chunksize=1)
    else:
        reports = [_work(a) for a in args]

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
    with open(out_dir / "stabilise_report.json", "w", encoding="utf-8") as fh:
        json.dump(reports, fh, indent=1)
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
    ap.add_argument("--max-rounds", type=int, default=OPT_MAX_ROUNDS)
    a = ap.parse_args(argv)
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    extra = {"optimize": True, "max_rounds": a.max_rounds} if a.optimize else {}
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
