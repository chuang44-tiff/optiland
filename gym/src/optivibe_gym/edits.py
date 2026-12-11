"""Limited edit lists for revision rounds.

After round 1 the model changes its design with at most K edit operations per
round, so a revision is a deliberate change rather than a fresh draw. Each op
maps onto one call of a lens-design tool (set a radius, insert an element,
move the stop). Surface numbers are 1-based, as the model sees them.

Grammar, one op per line::

    SET R<i> <value>
    SET T<i> <value>
    GLASS <i> <nd>/<vd>
    INSERT ELEMENT AFTER <i> <R1> <T> <nd>/<vd> <R2>
    REMOVE ELEMENT <i>
    MOVE STOP <i>
    CEMENT <i>

``CEMENT <i>`` closes the air gap after surface ``i`` (the back of one
element, followed by another element) and cements the two elements there:
surface ``i`` becomes the cemented interface, keeping its own radius.
"""

from __future__ import annotations

import copy
import math
import re
from typing import TYPE_CHECKING

from optivibe_gym.design import Glass, Surface
from optivibe_gym.glassmap import glass_allowed, is_task_glass
from optivibe_gym.table_parser import N_RANGE, V_RANGE, ParseIssue, TableError

if TYPE_CHECKING:
    from collections.abc import Iterable

    from optivibe_gym.design import Design

STRUCTURAL_COST = 2

_NUM = r"([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|inf)"
_OPS = [
    ("set_r", re.compile(rf"SET\s+R(\d+)\s+{_NUM}$", re.I), 1),
    ("set_t", re.compile(rf"SET\s+T(\d+)\s+{_NUM}$", re.I), 1),
    ("glass", re.compile(rf"GLASS\s+(\d+)\s+{_NUM}\s*/\s*{_NUM}$", re.I), 1),
    (
        "insert",
        re.compile(
            rf"INSERT\s+ELEMENT\s+AFTER\s+(\d+)\s+{_NUM}\s+{_NUM}\s+{_NUM}\s*/\s*{_NUM}"
            rf"\s+{_NUM}$",
            re.I,
        ),
        STRUCTURAL_COST,
    ),
    ("remove", re.compile(r"REMOVE\s+ELEMENT\s+(\d+)$", re.I), STRUCTURAL_COST),
    ("stop", re.compile(r"MOVE\s+STOP\s+(\d+)$", re.I), STRUCTURAL_COST),
    ("cement", re.compile(r"CEMENT\s+(\d+)$", re.I), STRUCTURAL_COST),
]
_START = re.compile(r"^(SET|GLASS|INSERT|REMOVE|MOVE|CEMENT)\b", re.I)


def _f(text: str) -> float:
    """Parse a number token, allowing ``inf``."""
    return math.inf if text.lower() == "inf" else float(text)


def parse_edits(text: str) -> list[tuple[str, tuple[str, ...], int]]:
    """Read the edit lines out of the model's turn.

    Lines that do not start with an op keyword are ignored, so the model may
    write a short note around its edits.

    Args:
        text: The model's turn after its reasoning.

    Returns:
        ``(op, args, cost)`` per edit line, in order.

    Raises:
        TableError: On an empty turn, no edits, or an unreadable edit line.
    """
    if not text or not text.strip():
        raise TableError([ParseIssue("empty_output")])
    out, issues = [], []
    for n, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip().strip("`").strip()
        if not _START.match(line):
            continue
        for name, pattern, cost in _OPS:
            m = pattern.match(line)
            if m:
                out.append((name, m.groups(), cost))
                break
        else:
            issues.append(ParseIssue("bad_edit", {"line": n}))
    if issues:
        raise TableError(issues)
    if not out:
        raise TableError([ParseIssue("no_edits")])
    return out


def _surface(design: Design, i: int) -> int:
    """0-based index of 1-based surface ``i``, or raise."""
    if not 1 <= i <= len(design.surfaces):
        raise TableError([ParseIssue("no_such_surface", {"surface": i})])
    return i - 1


def _glass(n: float, v: float, allowed: Iterable[tuple[float, float]] = ()) -> Glass:
    """A d-line glass: a task glass, or inside the ranges and on the glass map."""
    if is_task_glass(n, v, allowed):
        return Glass(n=n, v=v, line="d")
    if not (N_RANGE[0] <= n <= N_RANGE[1] and V_RANGE[0] <= v <= V_RANGE[1]):
        raise TableError([ParseIssue("bad_glass")])
    if not glass_allowed(n, v, allowed):
        raise TableError([ParseIssue("off_glass_map")])
    return Glass(n=n, v=v, line="d")


def apply_edits(
    design: Design,
    text: str,
    max_cost: int,
    allowed_glasses: Iterable[tuple[float, float]] = (),
) -> tuple[Design, list[str]]:
    """Apply the model's edit list to a design.

    Args:
        design: The design being revised; it is not modified.
        text: The model's turn.
        max_cost: Most edit cost allowed this round (structural ops cost 2).
        allowed_glasses: ``(nd, vd)`` of the task's own glasses, accepted even
            when off the glass map.

    Returns:
        The edited design and the op names applied, for logging.

    Raises:
        TableError: If the list is unreadable, over budget, or an op does
            not fit the design. Nothing is applied in that case.
    """
    allowed = tuple(allowed_glasses)
    ops = parse_edits(text)
    cost = sum(c for _, _, c in ops)
    if cost > max_cost:
        raise TableError([ParseIssue("over_budget", {"cost": cost, "max": max_cost})])
    new = copy.deepcopy(design)
    for name, args, _ in ops:
        s = new.surfaces
        if name == "set_r":
            k, r = _surface(new, int(args[0])), _f(args[1])
            if r == 0:
                raise TableError([ParseIssue("bad_radius", {"surface": k + 1})])
            s[k].radius = r
        elif name == "set_t":
            k, t = _surface(new, int(args[0])), _f(args[1])
            if not math.isfinite(t) or t < 0:
                raise TableError([ParseIssue("bad_thickness", {"surface": k + 1})])
            s[k].thickness = t
        elif name == "glass":
            k = _surface(new, int(args[0]))
            if s[k].glass is None:
                raise TableError([ParseIssue("not_glass", {"surface": k + 1})])
            s[k].glass = _glass(_f(args[1]), _f(args[2]), allowed)
        elif name == "insert":
            k = _surface(new, int(args[0]))
            if s[k].glass is not None:
                raise TableError([ParseIssue("inside_element", {"surface": k + 1})])
            r1, t, n, v, r2 = (_f(a) for a in args[1:])
            if r1 == 0 or r2 == 0 or not 0 < t < 1e4:
                raise TableError([ParseIssue("bad_insert", {"surface": k + 1})])
            gap = max((s[k].thickness - t) / 2.0, 0.0)
            s[k].thickness = gap
            s[k + 1 : k + 1] = [
                Surface(radius=r1, thickness=t, glass=_glass(n, v, allowed)),
                Surface(radius=r2, thickness=gap),
            ]
        elif name == "remove":
            k = _surface(new, int(args[0]))
            if s[k].glass is None or k + 1 >= len(s) or s[k + 1].glass is not None:
                raise TableError([ParseIssue("not_element", {"surface": k + 1})])
            if k > 0 and s[k - 1].glass is not None:
                raise TableError([ParseIssue("not_element", {"surface": k + 1})])
            if len(new.elements()) <= 1:
                raise TableError([ParseIssue("last_element")])
            was_stop = s[k].is_stop or s[k + 1].is_stop
            if k > 0:
                s[k - 1].thickness += s[k].thickness + s[k + 1].thickness
            del s[k : k + 2]
            if was_stop:
                s[min(k, len(s) - 1)].is_stop = True
        elif name == "stop":
            k = _surface(new, int(args[0]))
            for surf in s:
                surf.is_stop = False
            s[k].is_stop = True
        elif name == "cement":
            k = _surface(new, int(args[0]))
            ok = (
                0 < k < len(s) - 1
                and s[k].glass is None
                and s[k - 1].glass is not None
                and s[k + 1].glass is not None
            )
            if not ok:
                raise TableError([ParseIssue("not_cementable", {"surface": k + 1})])
            nxt = s[k + 1]
            s[k].glass, s[k].thickness = nxt.glass, nxt.thickness
            s[k].is_stop = s[k].is_stop or nxt.is_stop
            del s[k + 1]
    return new, [name for name, _, _ in ops]
