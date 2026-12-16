"""Break a reference lens for fix-mode tasks, deterministically per seed.

Breakages are deliberately large (the owner asked for structural changes such
as removing an element or moving the stop), and each one is described in a
log record so the dashboard can show which kinds the model learns to repair.
"""

from __future__ import annotations

import copy
import hashlib
import random
from typing import TYPE_CHECKING, Any

from optivibe_gym.design import Glass, Surface

if TYPE_CHECKING:
    from optivibe_gym.design import Design

KINDS = (
    "remove_element",
    "move_stop",
    "split_cemented",
    "merge_doublet",
    "insert_element",
    "scale_radii",
    "swap_glass",
    "scale_air_gap",
)
# insert_element stays a kind (and a registry entry) but is no longer a
# structural breakage (owner 2026-12-15, trainer commit 0160d728).
STRUCTURAL = (
    "remove_element",
    "move_stop",
    "split_cemented",
    "merge_doublet",
)
# Replacement glasses for swap_glass: a spread, so no single value can be
# learned as "the broken one".
CROWNS = (
    (1.4875, 70.4),
    (1.5168, 64.2),
    (1.5891, 61.3),
    (1.6204, 60.3),
    (1.5638, 60.8),
)
FLINTS = (
    (1.6200, 36.4),
    (1.6727, 32.2),
    (1.7174, 29.5),
    (1.7552, 27.6),
    (1.8052, 25.4),
)


def rng_for(task_id: str, seed: int) -> random.Random:
    """A random generator fixed by (task_id, seed), stable across processes.

    Args:
        task_id: The task id.
        seed: The rollout-group seed.

    Returns:
        The generator.
    """
    digest = hashlib.sha256(f"{task_id}|{seed}".encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def _singlets(design: Design) -> list[int]:
    """Indices of glass surfaces that start an uncemented element."""
    out = []
    for i, s in enumerate(design.surfaces[:-1]):
        prev_glass = i > 0 and design.surfaces[i - 1].glass is not None
        next_glass = design.surfaces[i + 1].glass is not None
        if s.glass is not None and not prev_glass and not next_glass:
            out.append(i)
    return out


def remove_element(design: Design, rng: random.Random) -> dict[str, Any] | None:
    """Take one uncemented element out, keeping the axial length.

    Args:
        design: Modified in place.
        rng: Random generator.

    Returns:
        A log record, or None if no element can be removed.
    """
    candidates = [i for i in _singlets(design) if len(design.elements()) > 1]
    if not candidates:
        return None
    i = rng.choice(candidates)
    front, back = design.surfaces[i], design.surfaces[i + 1]
    gap = front.thickness + back.thickness
    if i > 0:
        design.surfaces[i - 1].thickness += gap
    stop_moved = front.is_stop or back.is_stop
    del design.surfaces[i : i + 2]
    if stop_moved:
        design.surfaces[min(i, len(design.surfaces) - 1)].is_stop = True
    return {"kind": "remove_element", "surface": i + 1}


def move_stop(design: Design, rng: random.Random) -> dict[str, Any] | None:
    """Move the stop at least a quarter of the lens away.

    Args:
        design: Modified in place.
        rng: Random generator.

    Returns:
        A log record, or None if the lens is too short.
    """
    n = len(design.surfaces)
    old = design.stop_index or 0
    far = [i for i in range(n) if abs(i - old) >= max(2, n // 4)]
    if not far:
        return None
    new = rng.choice(far)
    for s in design.surfaces:
        s.is_stop = False
    design.surfaces[new].is_stop = True
    return {"kind": "move_stop", "from": old + 1, "to": new + 1}


def scale_radii(design: Design, rng: random.Random) -> dict[str, Any] | None:
    """Change two or three radii by 40-100 percent, up or down.

    Args:
        design: Modified in place.
        rng: Random generator.

    Returns:
        A log record, or None if there are too few curved surfaces.
    """
    curved = [i for i, s in enumerate(design.surfaces) if abs(s.radius) < 1e12]
    if len(curved) < 2:
        return None
    picked = rng.sample(curved, k=min(len(curved), rng.choice((2, 3))))
    factors = []
    for i in picked:
        f = 1.0 + rng.uniform(0.4, 1.0)
        f = f if rng.random() < 0.5 else 1.0 / f
        design.surfaces[i].radius *= f
        factors.append(round(f, 3))
    return {
        "kind": "scale_radii",
        "surfaces": [i + 1 for i in picked],
        "factors": factors,
    }


def swap_glass(design: Design, rng: random.Random) -> dict[str, Any] | None:
    """Swap one element between crown-like and flint-like glass, drawn from
    a small spread of common glasses.

    Args:
        design: Modified in place.
        rng: Random generator.

    Returns:
        A log record, or None if the lens has no glass.
    """
    glassy = [i for i, s in enumerate(design.surfaces) if s.glass is not None]
    if not glassy:
        return None
    i = rng.choice(glassy)
    g = design.surfaces[i].glass
    n, v = rng.choice(FLINTS if g.v >= 50 else CROWNS)
    new = Glass(n, v, g.line)
    design.surfaces[i].glass = new
    return {
        "kind": "swap_glass",
        "surface": i + 1,
        "from": [g.n, g.v],
        "to": [new.n, new.v],
    }


def _cemented(design: Design) -> list[int]:
    """Indices of cemented interfaces (glass on both sides)."""
    s = design.surfaces
    return [k for k in range(1, len(s) - 1) if s[k - 1].glass and s[k].glass]


def split_cemented(design: Design, rng: random.Random) -> dict[str, Any] | None:
    """Break a cemented doublet into two singlets with a small air gap.

    The fix is ``CEMENT`` on the new air surface.

    Args:
        design: Modified in place.
        rng: Random generator.

    Returns:
        A log record, or None if the lens has no cemented interface.
    """
    picks = _cemented(design)
    if not picks:
        return None
    k = rng.choice(picks)
    s = design.surfaces
    thinner = min(s[k - 1].thickness, s[k].thickness)
    gap = rng.uniform(0.2, 1.0) * thinner
    s.insert(k, Surface(radius=s[k].radius, thickness=gap))
    return {"kind": "split_cemented", "surface": k + 1}


def merge_doublet(design: Design, rng: random.Random) -> dict[str, Any] | None:
    """Turn a cemented doublet into one singlet of its first glass.

    The fix is ``INSERT ELEMENT`` behind it, then ``CEMENT``.

    Args:
        design: Modified in place.
        rng: Random generator.

    Returns:
        A log record, or None if the lens has no cemented interface.
    """
    picks = [k for k in _cemented(design) if not design.surfaces[k + 1].glass]
    if not picks:
        return None
    k = rng.choice(picks)
    s = design.surfaces
    s[k - 1].thickness += s[k].thickness
    s[k + 1].is_stop = s[k + 1].is_stop or s[k].is_stop
    del s[k]
    return {"kind": "merge_doublet", "surface": k + 1}


def insert_element(design: Design, rng: random.Random) -> dict[str, Any] | None:
    """Put a weak stray singlet into an air gap.

    The fix is ``REMOVE ELEMENT``.

    Args:
        design: Modified in place.
        rng: Random generator.

    Returns:
        A log record, or None if no air gap is wide enough.
    """
    s = design.surfaces
    gaps = [i for i in range(len(s) - 1) if s[i].glass is None and s[i].thickness > 0]
    if not gaps:
        return None
    i = rng.choice(gaps)
    scale = sum(abs(x.thickness) for x in s) or 1.0
    t = min(0.4 * s[i].thickness, 0.05 * scale)
    gap = (s[i].thickness - t) / 2.0
    n, v = rng.choice(CROWNS + FLINTS)
    r1 = rng.choice((-1, 1)) * scale * rng.uniform(1.5, 4.0)
    r2 = rng.choice((-1, 1)) * scale * rng.uniform(1.5, 4.0)
    s[i].thickness = gap
    s[i + 1 : i + 1] = [
        Surface(radius=r1, thickness=t, glass=Glass(n, v)),
        Surface(radius=r2, thickness=gap),
    ]
    return {"kind": "insert_element", "after": i + 1, "glass": [n, v]}


def scale_air_gap(design: Design, rng: random.Random) -> dict[str, Any] | None:
    """Stretch or shrink one inner air gap by 1.5-3x.

    Args:
        design: Modified in place.
        rng: Random generator.

    Returns:
        A log record, or None if the lens has no inner air gap.
    """
    s = design.surfaces
    gaps = [i for i in range(len(s) - 1) if s[i].glass is None and s[i].thickness > 0]
    if not gaps:
        return None
    i = rng.choice(gaps)
    f = rng.uniform(1.5, 3.0)
    f = f if rng.random() < 0.5 else 1.0 / f
    s[i].thickness *= f
    return {"kind": "scale_air_gap", "surface": i + 1, "factor": round(f, 3)}


_FUNCS = {
    "remove_element": remove_element,
    "move_stop": move_stop,
    "scale_radii": scale_radii,
    "swap_glass": swap_glass,
    "split_cemented": split_cemented,
    "merge_doublet": merge_doublet,
    "insert_element": insert_element,
    "scale_air_gap": scale_air_gap,
}


class NotApplicable(ValueError):
    """A forced structural kind cannot be applied to this design.

    Attributes:
        kind: The structural kind that did not apply.
    """

    def __init__(self, kind: str):
        """Record the kind that did not apply."""
        super().__init__(kind)
        self.kind = kind


def applicable_structural_kinds(design: Design) -> list[str]:
    """The structural kinds that can break ``design``, in ``STRUCTURAL`` order.

    Each kind is tried on its own deep copy with a throwaway
    ``random.Random(0)``: neither the caller's design nor any caller rng is
    touched. Whether a kind applies never depends on the draw (each returns
    None only for a design property such as no cemented interface).

    Args:
        design: The reference design; it is not modified.

    Returns:
        The kinds that apply.
    """
    out = []
    for kind in STRUCTURAL:
        if _FUNCS[kind](copy.deepcopy(design), random.Random(0)):
            out.append(kind)
    return out


def perturb(
    design: Design,
    rng: random.Random,
    n_changes: int = 2,
    first_kind: str | None = None,
) -> tuple[Design, list[dict[str, Any]]]:
    """Apply ``n_changes`` different breakages, one of them structural.

    Args:
        design: The reference design; it is not modified.
        rng: Random generator, from ``rng_for``.
        n_changes: How many breakages to stack.
        first_kind: When set, the structural kind to apply first (one of
            ``STRUCTURAL``); it becomes the log's first record and the second
            change and every amount stay random from ``rng``. None keeps the
            random structural draw, byte-identical to the old behaviour.

    Returns:
        The broken design and the log of what was applied.

    Raises:
        ValueError: If ``first_kind`` is not a structural kind.
        NotApplicable: If ``first_kind`` does not apply to ``design``.
    """
    if first_kind is not None and first_kind not in STRUCTURAL:
        raise ValueError(f"first_kind {first_kind!r} is not one of {STRUCTURAL}")
    broken = copy.deepcopy(design)
    log: list[dict[str, Any]] = []
    if first_kind is not None:
        record = _FUNCS[first_kind](broken, rng)
        if not record:
            raise NotApplicable(first_kind)
        log.append(record)
    else:
        first = list(STRUCTURAL)
        rng.shuffle(first)
        for kind in first:
            record = _FUNCS[kind](broken, rng)
            if record:
                log.append(record)
                break
    rest = [k for k in KINDS if not log or k != log[0]["kind"]]
    rng.shuffle(rest)
    for kind in rest:
        if len(log) >= n_changes:
            break
        record = _FUNCS[kind](broken, rng)
        if record:
            log.append(record)
    return broken, log
