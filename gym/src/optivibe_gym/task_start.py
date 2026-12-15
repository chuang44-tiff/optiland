"""One fix task's start, built offline: a forced first breakage, polished with the
stop held, redrawn when it does not trace (run 6, owner 2026-12-15).

``build_task_start`` returns a ``TaskStart``; ``TaskStart.to_entry`` turns it
into the JSON entry the trainer caches and ``Env(task_starts=...)`` reads at
``reset()``. The env key of an entry is ``"{task_id}:{seed}"``.

Redraws: attempt ``a = 0`` draws from ``rng_for(task_id, seed)`` (the same
generator the env's own fix start uses); attempt ``a >= 1`` draws from
``rng_for(f"{task_id}#redraw{a}", seed)``. Both are fixed by (task_id, seed, a),
so the same call gives the same start in any process.
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from optivibe_gym import scoring
from optivibe_gym.perturb import NotApplicable, perturb, rng_for
from optivibe_gym.stabilise import (
    CENTER_MIN_AIR_MM,
    EDGE_MIN_AIR_MM,
    EDGE_MIN_GLASS_MM,
    OPT_MAX_ROUNDS,
    OPT_VIGNETTING,
    _candidate,
    _pick_buildable,
    _round_detail,
)
from optivibe_gym.table_parser import design_to_table, parse_table
from optivibe_gym.to_optiland import (
    as_d_line,
    objective_efl,
    to_optic,
    unaimable_chief_field,
)

if TYPE_CHECKING:
    from optivibe_gym.design import Design

SCHEMA_VERSION = 1
CONVERGE_TOL = 1e-4
MAX_REDRAWS = 8


class TaskStartFailed(RuntimeError):
    """No attempt produced a lens that traces.

    Attributes:
        attempts: One dict per attempt: ``attempt`` (index), ``reason`` and
            ``perturbation`` (that attempt's log; ``[]`` when the breakage
            itself raised).
    """

    def __init__(self, attempts: list[dict[str, Any]]):
        """Keep every attempt's reason and log."""
        self.attempts = attempts
        why = "; ".join(f"#{a['attempt']}: {a['reason']}" for a in attempts)
        super().__init__(f"no attempt traced: {why}")


@dataclass
class TaskStart:
    """A fix task's start.

    Attributes:
        design: The polished broken design, as the model reads it (rebuilt
            from its own table, so ``design_sha256(design)`` matches the entry).
        perturbation: The accepted attempt's breakage log.
        redraws: The accepted attempt's index (0 = the first draw).
        start_total: Score total of ``design`` on the env's scale:
            ``score(measure(design))`` against the reference, the same number
            ``Env.reset`` computes for a start.
        measurement: ``measure(design)``, the env's start measurement.
        buildable: Whether the polish reached a buildable round.
        by_round: The polish's rounds (``stabilise._round_detail`` plus the
            round's ``total``); index 0 is the unpolished breakage.
        broken_unpolished: The breakage before the polish (as a table-rebuilt
            design, for the seed sheet's middle panel).
        broken_unpolished_total: Its score total, measured the way the env
            measures any start (one short polish, then scored). None when it
            does not trace.
        converged: True when a round improved the total by less than
            ``converge_tol`` (relative) before the round cap.
        last_rel_change: The last round's relative change of the total.
        chosen_round: Index into ``by_round`` of the round kept.
        first_kind: The forced structural kind, or None.
        task_id: The task.
        seed: The seed.
        reference_id: The reference's id.
        reference_sha256: ``reference_sha256(reference)``.
    """

    design: Design
    perturbation: list[dict[str, Any]]
    redraws: int
    start_total: float
    measurement: scoring.Measurement
    buildable: bool
    by_round: list[dict[str, Any]]
    broken_unpolished: Design
    broken_unpolished_total: float | None
    converged: bool
    last_rel_change: float | None
    chosen_round: int
    first_kind: str | None
    task_id: str
    seed: int
    reference_id: str
    reference_sha256: str
    extra: dict[str, Any] = field(default_factory=dict)

    def to_entry(self, gym_git_sha: str | None = None) -> dict[str, Any]:
        """The JSON-safe cache entry ``Env(task_starts=...)`` reads.

        Args:
            gym_git_sha: Commit of the gym that built it; looked up with git
                when None (None in the entry if git is unavailable).

        Returns:
            The entry: ``schema_version``, ``task_id``, ``seed``,
            ``first_kind``, ``redraws``, ``perturbation``, ``reference_id``,
            ``reference_sha256``, ``gym_git_sha``, ``broken_unpolished`` (a
            table) and ``broken_unpolished_total``, ``design`` (a table),
            ``design_sha256`` and ``start_total``, ``measurement`` (a summary),
            ``buildable``, ``by_round``, ``converged``, ``last_rel_change``,
            ``chosen_round``.
        """
        m = self.measurement
        return {
            "schema_version": SCHEMA_VERSION,
            "task_id": self.task_id,
            "seed": self.seed,
            "first_kind": self.first_kind,
            "redraws": self.redraws,
            "perturbation": self.perturbation,
            "reference_id": self.reference_id,
            "reference_sha256": self.reference_sha256,
            "gym_git_sha": gym_git_sha if gym_git_sha is not None else _git_sha(),
            "broken_unpolished": design_to_table(as_d_line(self.broken_unpolished)),
            "broken_unpolished_total": self.broken_unpolished_total,
            "design": design_to_table(as_d_line(self.design)),
            "design_sha256": design_sha256(self.design),
            "start_total": self.start_total,
            "measurement": {
                "ok": m.ok,
                "wfe_total": _finite(m.wfe_total),
                "efl": _finite(m.efl),
                "achromat": _finite(m.achromat),
                "petzval": _finite(m.petzval),
                "seidel_peak": _finite(m.seidel_peak),
                "min_edge_glass": _finite(m.min_edge_glass),
                "min_edge_air": _finite(m.min_edge_air),
                "min_center_glass": _finite(m.min_center_glass),
                "min_center_air": _finite(m.min_center_air),
                "transmitted_frac": _finite(m.transmitted_frac),
            },
            "buildable": self.buildable,
            "by_round": self.by_round,
            "converged": self.converged,
            "last_rel_change": self.last_rel_change,
            "chosen_round": self.chosen_round,
        }


def _finite(value: float | None) -> float | None:
    """``value`` if finite, else None (strict JSON has no nan or inf)."""
    if value is None or not math.isfinite(value):
        return None
    return float(value)


def _git_sha() -> str | None:
    """The gym checkout's HEAD commit, or None when git cannot say."""
    try:
        out = subprocess.run(  # noqa: S603 - fixed argv, no shell
            ["git", "rev-parse", "HEAD"],  # noqa: S607
            cwd=Path(__file__).parent,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def design_sha256(design: Design) -> str:
    """sha256 of a design's table (the text the model reads and writes).

    Args:
        design: The design; glasses are restated at the d-line, as the table
            shows them.

    Returns:
        64 hex characters, over the table as sorted-key JSON.
    """
    table = design_to_table(as_d_line(design))
    return hashlib.sha256(
        json.dumps(table, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def reference_sha256(reference: Design) -> str:
    """sha256 of the whole reference design, spec and media included.

    A re-stabilised reference changes it, which invalidates every entry built
    on the old one. Unlike the start's table (rounded for the model) this
    hashes ``repr`` at full precision, the text the env's measurement cache
    key is also built from.

    Args:
        reference: The task's reference design.

    Returns:
        64 hex characters.
    """
    return hashlib.sha256(repr(reference).encode()).hexdigest()


def design_from_table(table: dict[str, Any], reference: Design) -> Design:
    """Rebuild a design from its table under the reference's spec and media.

    Args:
        table: ``design_to_table`` output.
        reference: The task's reference design (its spec and fixed media).

    Returns:
        The design; the same rebuild the env uses for an entry.
    """
    glasses = tuple(
        (s.glass.n, s.glass.v)
        for s in as_d_line(reference).surfaces
        if s.glass is not None
    )
    return parse_table(
        json.dumps(table),
        reference.spec,
        reference.object_medium,
        check_glass_map=False,
        allowed_glasses=glasses,
        image_medium=reference.image_medium,
    )


def _redraw_rng(task_id: str, seed: int, attempt: int):
    """The attempt's generator: the env's own for 0, a derived one after."""
    if attempt == 0:
        return rng_for(task_id, seed)
    return rng_for(f"{task_id}#redraw{attempt}", seed)


def _rel_change(prev: float, new: float) -> float:
    """Signed relative change ``(new - prev) / max(|prev|, 1e-6)``.

    The score total can be 0 or negative, so the denominator is floored.
    """
    return (new - prev) / max(abs(prev), 1e-6)


def _polish_cfg(
    reference: Design, vignetting: float, rings: int, polish_iters: int | None
) -> scoring.PolishConfig:
    """The stabilise polish settings (``_optimize_to_buildable``), field by field.

    ``conic_surfaces`` is left to the caller: it is set once from the design
    being polished.
    """
    extra = {} if polish_iters is None else {"opt_iters": polish_iters}
    return scoring.PolishConfig(
        edge_limits=True,
        clear_apertures=True,
        vignetting=vignetting,
        vary_glass_thickness=True,
        vary_asphere=any(s.asph or s.conic != 0 for s in reference.surfaces),
        edge_own_rim=True,
        edge_min_glass=EDGE_MIN_GLASS_MM,
        edge_min_air=EDGE_MIN_AIR_MM,
        center_min_air=CENTER_MIN_AIR_MM,
        opt_rings=rings,
        held_gaps=(),
        **extra,
    )


def polish_held_stop(
    broken: Design,
    reference: Design,
    *,
    score_total: Any,
    rings: int = 6,
    vignetting: float = OPT_VIGNETTING,
    max_rounds: int = OPT_MAX_ROUNDS,
    converge_tol: float = CONVERGE_TOL,
    polish_iters: int | None = None,
) -> dict[str, Any]:
    """Polish a broken lens round by round, with its stop held.

    Same optimizer, limits and buildable test as the reference's stabilise
    (``stabilise._candidate`` / ``_pick_buildable``): the EFL target, rings,
    vignetting and round cap are the reference's. The stop is never
    re-chosen, rescaled or re-read: it stays on the surface the breakage
    left it on. The track and glass limits come from ``reference`` once, and
    the conic set from ``broken`` once, so every round has the same limits.

    Args:
        broken: The breakage, not modified.
        reference: The task's reference design.
        score_total: ``design -> float | None``, the env-scale score total
            (None when it does not trace); the convergence test reads it.
        rings: Rays (rings) per wavefront evaluation.
        vignetting: Pupil fraction setting the clear apertures.
        max_rounds: Round cap.
        converge_tol: Rounds stop once one changes the total by less than
            this, relative (``(new - prev) / max(|prev|, 1e-6)``), while a
            buildable round exists.
        polish_iters: Iterations per round (stabilise's default when None).

    Returns:
        ``cands`` (index 0 is ``broken``), ``totals`` (per candidate, or None),
        ``picked`` (the kept candidate, or None when none is buildable),
        ``converged`` and ``last_rel_change``.
    """
    cfg = _polish_cfg(reference, vignetting, rings, polish_iters)
    cfg.conic_surfaces = tuple(
        k
        for k, s in enumerate(broken.surfaces)
        if s.conic != 0 and math.isfinite(s.radius)
    )
    limits = scoring.limits_from(reference, cfg)
    target = abs(objective_efl(reference))
    cands = [_candidate(broken, target, cfg, limits.glass_t_min, rings, vignetting)]
    totals: list[float | None] = [score_total(broken)]
    converged, last = False, None
    cur = broken
    for _ in range(max_rounds):
        try:
            cur = scoring.optimize(cur, target, cfg, limits)
        except Exception:  # noqa: BLE001 - keep what the earlier rounds found
            break
        cands.append(
            _candidate(cur, target, cfg, limits.glass_t_min, rings, vignetting)
        )
        totals.append(score_total(cur))
        prev, new = totals[-2], totals[-1]
        if prev is None or new is None:
            continue
        last = _rel_change(prev, new)
        if _pick_buildable(cands) is not None and last < converge_tol:
            converged = True
            break
    return {
        "cands": cands,
        "totals": totals,
        "picked": _pick_buildable(cands),
        "converged": converged,
        "last_rel_change": last,
    }


def build_task_start(
    reference: Design,
    task_id: str,
    seed: int,
    first_kind: str | None,
    *,
    max_redraws: int = MAX_REDRAWS,
    score_config: scoring.ScoreConfig | None = None,
    reference_measurement: scoring.Measurement | None = None,
    reference_id: str | None = None,
    n_changes: int = 2,
    rings: int = 6,
    vignetting: float = OPT_VIGNETTING,
    max_rounds: int = OPT_MAX_ROUNDS,
    converge_tol: float = CONVERGE_TOL,
    polish_iters: int | None = None,
) -> TaskStart:
    """Build one task's polished broken start, offline.

    Attempts ``0..max_redraws``: break the reference (``perturb`` with the
    forced ``first_kind``), polish it to convergence with the stop held, and
    accept it when it traces. A breakage that does not apply raises at once.

    Args:
        reference: The task's reference (stabilised) design.
        task_id: The task id.
        seed: The rollout-group seed.
        first_kind: The structural kind to force first (one of
            ``perturb.STRUCTURAL``), or None for the random draw.
        max_redraws: Redraws allowed after the first attempt.
        score_config: The env's ``ScoreConfig``; the start's total is measured
            and scored with it, so it matches ``Env.reset``.
        reference_measurement: ``measure`` of the reference under
            ``score_config``, to skip measuring it again.
        reference_id: The reference's id for the entry (``task_id`` by
            default).
        n_changes: Breakages stacked (``EnvConfig.fix_changes``).
        rings: Rays (rings) per wavefront evaluation while polishing.
        vignetting: Pupil fraction setting the clear apertures.
        max_rounds: Polish round cap.
        converge_tol: See ``polish_held_stop``.
        polish_iters: Iterations per polish round; stabilise's default if None.

    Returns:
        The ``TaskStart``.

    Raises:
        NotApplicable: ``first_kind`` does not apply to ``reference``.
        TaskStartFailed: No attempt traced; it lists every attempt's reason.
    """
    cfg = score_config or scoring.ScoreConfig()
    efl = objective_efl(reference)
    limits = scoring.limits_from(reference, cfg)
    ref_m = reference_measurement or scoring.measure(reference, efl, cfg, limits)
    ref_sha = reference_sha256(reference)

    def measure_total(design: Design) -> tuple[scoring.Measurement, float | None]:
        m = scoring.measure(design, efl, cfg, limits)
        total = scoring.score(m, ref_m, efl, cfg)["total"] if m.ok else None
        return m, total

    def total_of(design: Design) -> float | None:
        return measure_total(design)[1]

    attempts: list[dict[str, Any]] = []
    for attempt in range(max_redraws + 1):
        rng = _redraw_rng(task_id, seed, attempt)
        broken, log = perturb(reference, rng, n_changes, first_kind=first_kind)
        # NotApplicable propagates: no redraw can make a kind apply.
        try:
            polish = polish_held_stop(
                broken,
                reference,
                score_total=total_of,
                rings=rings,
                vignetting=vignetting,
                max_rounds=max_rounds,
                converge_tol=converge_tol,
                polish_iters=polish_iters,
            )
        except Exception as exc:  # noqa: BLE001 - an attempt that breaks is redrawn
            attempts.append(
                {
                    "attempt": attempt,
                    "reason": f"polish raised {type(exc).__name__}: {exc}",
                    "perturbation": log,
                }
            )
            continue
        cands, totals = polish["cands"], polish["totals"]
        if len(cands) < 2:
            attempts.append(
                {
                    "attempt": attempt,
                    "reason": "polish ran no round",
                    "perturbation": log,
                }
            )
            continue
        picked = polish["picked"]
        buildable = picked is not None
        chosen = cands.index(picked) if buildable else len(cands) - 1
        kept = cands[chosen]["design"]
        # The start is what the model reads: the polished design as its own
        # table, so the entry's sha and the env's rebuild agree exactly.
        design = design_from_table(design_to_table(as_d_line(kept)), reference)
        try:
            bad_hy = unaimable_chief_field(to_optic(design))
            why = None if bad_hy is None else f"chief ray cannot be aimed at {bad_hy:g}"
        except Exception as exc:  # noqa: BLE001 - an untraceable lens is redrawn
            why = f"does not trace: {type(exc).__name__}"
        if why is not None:
            attempts.append({"attempt": attempt, "reason": why, "perturbation": log})
            continue
        m, total = measure_total(design)
        if not m.ok or total is None or not math.isfinite(total):
            attempts.append(
                {
                    "attempt": attempt,
                    "reason": f"measurement failed: {m.issue}",
                    "perturbation": log,
                }
            )
            continue
        raw = broken.stop_index or 0
        by_round = []
        for c, t in zip(cands, totals, strict=True):
            row = _round_detail(c, raw)
            row["total"] = _finite(t)
            by_round.append(row)
        unpolished = design_from_table(design_to_table(as_d_line(broken)), reference)
        return TaskStart(
            design=design,
            perturbation=log,
            redraws=attempt,
            start_total=total,
            measurement=m,
            buildable=buildable,
            by_round=by_round,
            broken_unpolished=unpolished,
            broken_unpolished_total=_finite(totals[0]),
            converged=polish["converged"],
            last_rel_change=polish["last_rel_change"],
            chosen_round=chosen,
            first_kind=first_kind,
            task_id=task_id,
            seed=seed,
            reference_id=reference_id or task_id,
            reference_sha256=ref_sha,
        )
    raise TaskStartFailed(attempts)


__all__ = [
    "CONVERGE_TOL",
    "MAX_REDRAWS",
    "SCHEMA_VERSION",
    "NotApplicable",
    "TaskStart",
    "TaskStartFailed",
    "build_task_start",
    "design_from_table",
    "design_sha256",
    "polish_held_stop",
    "reference_sha256",
]
