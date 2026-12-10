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

from optivibe_gym.design import Glass

if TYPE_CHECKING:
    from optivibe_gym.design import Design

KINDS = ("remove_element", "move_stop", "scale_radii", "swap_glass")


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
    """Swap one element between crown-like and flint-like glass.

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
    new = Glass(1.72, 29.5, g.line) if g.v >= 50 else Glass(1.52, 64.0, g.line)
    design.surfaces[i].glass = new
    return {
        "kind": "swap_glass",
        "surface": i + 1,
        "from": [g.n, g.v],
        "to": [new.n, new.v],
    }


_FUNCS = {
    "remove_element": remove_element,
    "move_stop": move_stop,
    "scale_radii": scale_radii,
    "swap_glass": swap_glass,
}


def perturb(
    design: Design, rng: random.Random, n_changes: int = 2
) -> tuple[Design, list[dict[str, Any]]]:
    """Apply ``n_changes`` different breakages, one of them structural.

    Args:
        design: The reference design; it is not modified.
        rng: Random generator, from ``rng_for``.
        n_changes: How many breakages to stack.

    Returns:
        The broken design and the log of what was applied.
    """
    broken = copy.deepcopy(design)
    log: list[dict[str, Any]] = []
    structural = ["remove_element", "move_stop"]
    rng.shuffle(structural)
    others = [k for k in KINDS if k not in structural]
    rng.shuffle(others)
    for kind in structural + others:
        if len(log) >= n_changes:
            break
        if len(log) == 0 and kind not in ("remove_element", "move_stop"):
            continue
        record = _FUNCS[kind](broken, rng)
        if record:
            log.append(record)
    return broken, log
