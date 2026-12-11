"""Load patent-gym JSONL rows (format: the data side's SCHEMA.md) into Designs.

Numbers arrive as printed strings. Anything the row leaves out is filled from a
documented per-class default and recorded in ``Design.flags``, so a score built
on an assumption can be told apart on the dashboard.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from optivibe_gym.design import INF, Design, Glass, Surface, SystemSpec

# ISO 8255-1 standard cover glass, stated at the e-line.
COVER_GLASS = Glass(n=1.5255, v=56.0, line="e", assumed=True)
DEFAULT_ABBE = 56.0

WAVELENGTHS_D = [0.4861, 0.5876, 0.6563]
WAVELENGTHS_E = [0.47999, 0.54607, 0.64385]

# Per-class defaults for fields the pilot rows leave out.
CLASS_DEFAULTS: dict[str, dict[str, Any]] = {
    "microscope-dry": {"tube_lens_efl": 180.0, "field_number": 22.0},
    "microscope-immersion": {"tube_lens_efl": 180.0, "field_number": 22.0},
    "tube-lens": {"field_number": 22.0},
}


class RowError(ValueError):
    """A row cannot be turned into a Design."""


@dataclass
class PatentRow:
    """A loaded patent embodiment.

    Attributes:
        id: Embodiment id, e.g. ``"US1234567-ex2"``.
        family_id: Patent family, for the train/test split.
        lens_class: Class folder name.
        design: The lens as a Design.
        printed: Values exactly as printed (strings), for cross-checks.
        stop_stated: Whether the patent states the stop.
        raw: The original JSON row.
    """

    id: str
    family_id: str
    lens_class: str
    design: Design
    printed: dict[str, Any]
    stop_stated: bool
    raw: dict[str, Any] = field(repr=False)


def num(value: Any) -> float | None:
    """Parse a printed number.

    Args:
        value: A number, a numeric string, ``"inf"``, or None.

    Returns:
        The float, ``math.inf`` for infinity, or None when the value is
        missing or not a number (e.g. ``"NOT STATED"``).
    """
    if value is None:
        return None
    if isinstance(value, int | float):
        return float(value)
    text = str(value).strip().lower().replace("−", "-")
    if text in {"inf", "+inf", "infinity", "∞"}:
        return INF
    if text in {"-inf", "-infinity"}:
        return -INF
    try:
        return float(text)
    except ValueError:
        return None


def _glass(material: dict[str, Any], line: str, flags: list[str], where: str):
    """Build the medium after a surface, or None for air."""
    name = (material.get("name") or "").strip().upper()
    if name == "AIR":
        return None
    n, v = num(material.get("nd")), num(material.get("vd"))
    if n is None:
        if "COVER" in name:
            flags.append(f"{where}: cover glass index not stated, ISO 8255 used")
            return COVER_GLASS
        raise RowError(f"{where}: glass without an index: {material}")
    if v is None:
        flags.append(f"{where}: Abbe number not stated, {DEFAULT_ABBE} used")
        return Glass(n=n, v=DEFAULT_ABBE, line=line, assumed=True)  # type: ignore[arg-type]
    return Glass(n=n, v=v, line=line)  # type: ignore[arg-type]


def _asph(spec: dict[str, Any] | None) -> tuple[float, dict[int, float]]:
    """Conic and power-keyed aspheric terms from a row's asphere block.

    Type ``even`` allows only even powers; type ``odd`` (an odd-asphere table,
    terms ``A_n r^n`` for every n from 3) allows odd powers too.
    """
    if not spec:
        return 0.0, {}
    kind = spec.get("type", "even")
    if kind not in ("even", "odd"):
        raise RowError(f"unsupported asphere type: {kind}")
    if num(spec.get("norm_radius")) not in (None, 1.0):
        raise RowError("normalised aspheres are not supported yet")
    terms: dict[int, float] = {}
    for key, val in (spec.get("coeffs") or {}).items():
        power = int(str(key).lstrip("Aa"))
        value = num(val)
        if value is None or (power % 2 and kind != "odd"):
            raise RowError(f"bad aspheric term {key}={val}")
        if value:
            terms[power] = value
    return num(spec.get("k")) or 0.0, terms


def mark_object_row(row: dict[str, Any]) -> dict[str, Any]:
    """The row with an unmarked object row given ``role: "object"``.

    The converter emits the object row of a table with a null thickness when
    the patent prints "Infinity", sometimes without a role. Only the first
    row, only with a null thickness, and only when it is marked as the object
    (label ``0`` / ``Object``) or is a flat air surface (an air surface with no
    radius of its own cannot be a lens) is read as an object at infinity. A
    null thickness anywhere else is left for the loader to refuse.

    Args:
        row: The parsed JSON row; not modified.

    Returns:
        The row itself when nothing changes, else a copy with the role set.
    """
    rows = row.get("surfaces") or []
    if not rows or rows[0].get("role") in ("object", "object_space"):
        return row
    first = rows[0]
    if num(first.get("thickness")) is not None:
        return row
    label = str(first.get("label_in_patent", "")).strip().lower()
    air = ((first.get("material") or {}).get("name") or "").strip().upper() == "AIR"
    flat = num(first.get("radius")) in (None, INF, -INF)
    if label in ("0", "object", "obj") or (air and flat and not first.get("asphere")):
        return {**row, "surfaces": [dict(first, role="object"), *rows[1:]]}
    return row


def row_to_design(row: dict[str, Any], stop_index: int | None = None) -> PatentRow:
    """Convert one JSONL row to a PatentRow.

    Args:
        row: The parsed JSON row.
        stop_index: Stop position among the lens surfaces (0 = first lens
            surface). Overrides the row; required when the patent states none
            unless a placeholder is acceptable, in which case pass None and
            the first lens surface is used and flagged.

    Returns:
        The loaded row.

    Raises:
        RowError: If the row cannot describe a lens.
    """
    flags: list[str] = []
    line = row.get("index_line") or "d"
    if line not in ("d", "e"):
        raise RowError(f"unsupported index line {line!r}")
    lens_class = row.get("lens_class", "")
    defaults = CLASS_DEFAULTS.get(lens_class, {})
    rows = mark_object_row(row)["surfaces"]

    object_medium: list[tuple[Glass | None, float]] = []
    lens_rows = []
    for i, s in enumerate(rows):
        role = s.get("role")
        if role in ("object", "object_space"):
            t = num(s.get("thickness"))
            if t is None or not math.isfinite(t):
                if role == "object":
                    t = INF
                else:
                    raise RowError(f"surface {i}: object-space thickness missing")
            object_medium.append((_glass(s["material"], line, flags, f"s{i}"), t))
        else:
            lens_rows.append((i, s))
    if not lens_rows:
        raise RowError("no lens surfaces")

    surfaces: list[Surface] = []
    for k, (i, s) in enumerate(lens_rows):
        r = num(s.get("radius"))
        if r is None or r == 0:
            raise RowError(f"surface {i}: bad radius {s.get('radius')!r}")
        t = num(s.get("thickness"))
        last = k == len(lens_rows) - 1
        if t is None or (last and t < 0):
            if not last:
                raise RowError(f"surface {i}: thickness missing")
            t = 0.0
        conic, asph = _asph(s.get("asphere"))
        surfaces.append(
            Surface(
                radius=r,
                thickness=t,
                glass=_glass(s["material"], line, flags, f"s{i}"),
                conic=conic,
                asph=asph,
                semi_diameter=num(s.get("semi_diameter")),
                is_stop=bool(s.get("is_stop")),
            )
        )

    stated = bool((row.get("stop") or {}).get("stated"))
    if stop_index is not None:
        for s in surfaces:
            s.is_stop = False
        surfaces[stop_index].is_stop = True
    elif not any(s.is_stop for s in surfaces):
        surfaces[0].is_stop = True
        flags.append("stop: PLACEHOLDER at first lens surface")

    spec_row = row.get("spec") or {}
    last_t = num(rows[-1].get("thickness")) if rows else None
    # A missing or negative last thickness means "to the tube lens" only for
    # classes that have one (microscope objectives). Elsewhere it is unknown
    # and the stabilise pass refocuses it.
    infinity_out = (last_t is None or last_t < 0) and "tube_lens_efl" in defaults
    if (last_t is None or last_t < 0) and not infinity_out:
        flags.append("last thickness: not stated, refocus needed")
    if spec_row.get("last_thickness_is") == "image_at_infinity":
        infinity_out = True
    obj_dist = object_medium[0][1] if object_medium else INF
    if lens_class == "tube-lens":
        infinity_out = False
        obj_dist = INF
        object_medium = []

    efl_printed = num((row.get("printed") or {}).get("efl"))
    tube = num(spec_row.get("tube_lens_efl")) or defaults.get("tube_lens_efl")
    if infinity_out:
        if num(spec_row.get("tube_lens_efl")) is None:
            flags.append(f"tube lens: default f={tube} mm")
        surfaces[-1].thickness = 10.0

    aperture = spec_row.get("aperture") or {}
    ap_type, ap_val = aperture.get("type"), num(aperture.get("value"))
    if ap_type is None or ap_val is None:
        if lens_class == "tube-lens":
            ap_type, ap_val = "EPD", 10.0
            flags.append("aperture: default EPD 10 mm")
        else:
            raise RowError("aperture not stated")

    fld = spec_row.get("field") or {}
    fld_max = num(fld.get("max"))
    fld_type = fld.get("type")
    if fld_max is None:
        if "field_number" not in defaults:
            raise RowError("field not stated")
        fld_max = defaults.get("field_number", 22.0) / 2.0
        fld_type = "image_height"
        flags.append(f"field: default image height {fld_max} mm")
    if fld_type == "image_height" and infinity_out and obj_dist != INF:
        # A field number is measured behind the tube lens; refer it to the
        # specimen through the objective's magnification f_tube / f_objective.
        if not (tube and efl_printed):
            raise RowError("field number needs a tube lens and a printed EFL")
        fld_max, fld_type = fld_max * efl_printed / tube, "object_height"

    wl = [num(w) for w in (spec_row.get("wavelengths_um") or [])]
    if wl and all(w is not None for w in wl):
        primary = num(spec_row.get("primary_um")) or wl[len(wl) // 2]
    else:
        wl = WAVELENGTHS_E if line == "e" else WAVELENGTHS_D
        primary = wl[1]
        flags.append(f"wavelengths: default {line}-line set")

    spec = SystemSpec(
        aperture_type=ap_type,
        aperture_value=ap_val,
        field_type=fld_type,
        field_max=fld_max,
        wavelengths_um=wl,  # type: ignore[arg-type]
        primary_um=primary,  # type: ignore[arg-type]
        object_distance=obj_dist,
        image_at_infinity=infinity_out,
        tube_lens_efl=tube if infinity_out else None,
    )
    design = Design(
        spec=spec, surfaces=surfaces, object_medium=object_medium, flags=flags
    )
    return PatentRow(
        id=row["id"],
        family_id=row.get("family_id") or row["id"],
        lens_class=lens_class,
        design=design,
        printed=row.get("printed") or {},
        stop_stated=stated,
        raw=row,
    )


def load_jsonl(path: str | Path) -> list[PatentRow]:
    """Load every row of one class file.

    Args:
        path: Path to a ``<class>.jsonl`` file.

    Returns:
        The loaded rows, in file order.
    """
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                out.append(row_to_design(json.loads(line)))
    return out


def load_dataset(root: str | Path) -> list[PatentRow]:
    """Load every class file under a ``patent_gym`` folder.

    Args:
        root: The dataset root (the folder holding one folder per class).

    Returns:
        All loaded rows, sorted by class then file order.
    """
    rows: list[PatentRow] = []
    for path in sorted(Path(root).glob("*/*.jsonl")):
        if path.name != "notes.jsonl":
            rows.extend(load_jsonl(path))
    return rows
