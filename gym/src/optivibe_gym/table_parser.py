"""Parse the model's prescription table into a Design.

The model writes one JSON object with a ``surfaces`` list. The system block
(aperture, field, wavelengths, object) always comes from the task, never from
the model, so a policy cannot ease its own spec. Errors are returned as codes
with numeric slots; the wording the model reads comes from the phrase file.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from optivibe_gym.design import Design, Glass, Surface, SystemSpec
from optivibe_gym.glassmap import glass_allowed, is_task_glass

if TYPE_CHECKING:
    from collections.abc import Iterable

MAX_SURFACES = 64
N_RANGE = (1.3, 2.3)
V_RANGE = (10.0, 110.0)
MAX_ASPH_POWER = 20


@dataclass
class ParseIssue:
    """One problem found in the model's table.

    Attributes:
        code: Stable key, e.g. ``"bad_radius"``; the phrase file words it.
        slots: Values to put in the wording, e.g. ``{"surface": 3}``.
    """

    code: str
    slots: dict[str, Any] = field(default_factory=dict)


class TableError(ValueError):
    """The text holds no usable table; ``issues`` says why."""

    def __init__(self, issues: list[ParseIssue]):
        """Store the issues.

        Args:
            issues: Everything found wrong, in surface order.
        """
        super().__init__("; ".join(i.code for i in issues))
        self.issues = issues


_FENCE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def extract_json(text: str) -> dict[str, Any]:
    """Find the table object in free text.

    The last fenced ``json`` block wins; without a fence, the outermost braces.

    Args:
        text: The model's turn after its reasoning.

    Returns:
        The decoded object.

    Raises:
        TableError: If there is no decodable JSON object.
    """
    if not text or not text.strip():
        raise TableError([ParseIssue("empty_output")])
    blocks = _FENCE.findall(text)
    candidates = blocks[::-1] if blocks else []
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start : end + 1])
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    raise TableError([ParseIssue("no_json")])


def _number(value: Any) -> float | None:
    """A finite or infinite float from a JSON value, else None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        try:
            return float(value)
        except OverflowError:  # a JSON integer too large for a float
            return None
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"inf", "infinity", "+inf"}:
            return math.inf
        if text in {"-inf", "-infinity"}:
            return -math.inf
        try:
            return float(text)
        except ValueError:
            return None
    return None


def _surface(
    i: int,
    raw: Any,
    issues: list[ParseIssue],
    check_glass_map: bool = True,
    allowed: tuple[tuple[float, float], ...] = (),
) -> Surface | None:
    """Validate and convert one surface row; record issues instead of raising."""
    if not isinstance(raw, dict):
        issues.append(ParseIssue("surface_not_object", {"surface": i}))
        return None
    r = _number(raw.get("radius"))
    t = _number(raw.get("thickness"))
    ok = True
    if r is None or r == 0 or math.isnan(r):
        issues.append(ParseIssue("bad_radius", {"surface": i}))
        ok = False
    if t is None or not math.isfinite(t) or t < 0:
        issues.append(ParseIssue("bad_thickness", {"surface": i}))
        ok = False

    glass = None
    material = str(raw.get("material", "")).strip().lower()
    if "nd" in raw or "vd" in raw:
        n, v = _number(raw.get("nd")), _number(raw.get("vd"))
        own = n is not None and v is not None and is_task_glass(n, v, allowed)
        n_ok = own or (n is not None and N_RANGE[0] <= n <= N_RANGE[1])
        v_ok = own or (v is not None and V_RANGE[0] <= v <= V_RANGE[1])
        if not n_ok:
            issues.append(ParseIssue("bad_index", {"surface": i}))
            ok = False
        if not v_ok:
            issues.append(ParseIssue("bad_abbe", {"surface": i}))
            ok = False
        if check_glass_map and n_ok and v_ok and not glass_allowed(n, v, allowed):  # type: ignore[arg-type]
            issues.append(ParseIssue("off_glass_map"))
            ok = False
        if ok:
            glass = Glass(n=n, v=v, line="d")  # type: ignore[arg-type]
            if t == 0:
                issues.append(ParseIssue("zero_glass_thickness", {"surface": i}))
                ok = False
    elif material not in ("", "air"):
        issues.append(ParseIssue("unknown_material", {"surface": i}))
        ok = False

    conic = _number(raw.get("conic", 0.0))
    if conic is None or not math.isfinite(conic):
        issues.append(ParseIssue("bad_conic", {"surface": i}))
        ok = False
    asph: dict[int, float] = {}
    raw_asph = raw.get("asph") or {}
    if not isinstance(raw_asph, dict):
        issues.append(ParseIssue("bad_asphere", {"surface": i}))
        ok = False
        raw_asph = {}
    for key, val in raw_asph.items():
        m = re.fullmatch(r"[Aa](\d+)", str(key))
        value = _number(val)
        power = int(m.group(1)) if m else 0
        if (
            not m
            or power % 2
            or not 4 <= power <= MAX_ASPH_POWER
            or value is None
            or not math.isfinite(value)
        ):
            issues.append(ParseIssue("bad_asphere_term", {"surface": i}))
            ok = False
        elif value:
            asph[power] = value
    if not ok:
        return None
    return Surface(
        radius=r,  # type: ignore[arg-type]
        thickness=t,  # type: ignore[arg-type]
        glass=glass,
        conic=conic or 0.0,
        asph=asph,
        is_stop=raw.get("stop") is True,
    )


def parse_table(
    text: str,
    spec: SystemSpec,
    object_medium: list[tuple[Glass | None, float]] | None = None,
    check_glass_map: bool = True,
    allowed_glasses: Iterable[tuple[float, float]] = (),
    image_medium: list[tuple[Glass | None, float]] | None = None,
) -> Design:
    """Turn the model's text into a Design under the task's spec.

    Args:
        text: The model's turn after its reasoning; ``""`` (a turn cut off by
            the token cap) is malformed.
        spec: The task's system specification.
        object_medium: The task's fixed object-space media (cover glass,
            immersion), which the model does not write.
        check_glass_map: Refuse glasses off the glass map. Pass False only for a
            table the gym itself wrote from a dataset design, which may hold
            real glasses the map leaves out.
        allowed_glasses: ``(nd, vd)`` of the task's own glasses, accepted even
            when off the glass map.
        image_medium: The task's fixed specimen-side media behind the last lens
            (an objective traced from the infinity side), which the model does
            not write.

    Returns:
        The parsed design.

    Raises:
        TableError: With every issue found, when the table is unusable.
    """
    obj = extract_json(text)
    rows = obj.get("surfaces")
    if not isinstance(rows, list) or not rows:
        raise TableError([ParseIssue("no_surfaces")])
    if len(rows) > MAX_SURFACES:
        raise TableError([ParseIssue("too_many_surfaces", {"max": MAX_SURFACES})])
    allowed = tuple(allowed_glasses)
    issues: list[ParseIssue] = []
    surfaces = [
        _surface(i + 1, raw, issues, check_glass_map, allowed)
        for i, raw in enumerate(rows)
    ]
    stops = [
        i
        for i, raw in enumerate(rows)
        if isinstance(raw, dict) and raw.get("stop") is True
    ]
    if len(stops) != 1:
        issues.append(ParseIssue("stop_count", {"count": len(stops)}))
    if issues:
        raise TableError(issues)
    return Design(
        spec=spec,
        surfaces=surfaces,  # type: ignore[arg-type]
        object_medium=list(object_medium or []),
        image_medium=list(image_medium or []),
    )


def design_to_table(design: Design) -> dict[str, Any]:
    """The JSON table for a design, in the same shape the model writes.

    Args:
        design: A design whose glasses are given at the d-line.

    Returns:
        A JSON-ready dict with a ``surfaces`` list.
    """
    rows = []
    for s in design.surfaces:
        row: dict[str, Any] = {
            "radius": "inf" if math.isinf(s.radius) else round(s.radius, 6),
            "thickness": round(s.thickness, 6),
        }
        if s.glass is not None:
            row["nd"] = round(s.glass.n, 6)
            row["vd"] = round(s.glass.v, 4)
        else:
            row["material"] = "air"
        if s.conic:
            row["conic"] = s.conic
        if s.asph:
            row["asph"] = {f"A{p}": v for p, v in sorted(s.asph.items())}
        if s.is_stop:
            row["stop"] = True
        rows.append(row)
    return {"surfaces": rows}
