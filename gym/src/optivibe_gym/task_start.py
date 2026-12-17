"""One fix task's start, built offline: a forced first breakage, polished with the
stop held, redrawn when it does not trace (run 6, owner 2026-12-15).

``build_task_start`` returns a ``TaskStart``; ``TaskStart.to_entry`` turns it
into the JSON entry the trainer caches and ``Env(task_starts=...)`` reads at
``reset()``. The env key of an entry is ``"{task_id}:{seed}"``.

Rejected attempts are redrawn with the SAME first kind (the gym never changes
the kind; the trainer tries other seeds). A returned start is always a
polished, converged, buildable local minimum whose total is above the
floor and not below the unpolished breakage's. A reference that does not
measure raises ``ReferenceMeasureFailed`` before any draw.

Redraws: attempt ``a = 0`` draws from ``rng_for(task_id, seed)`` (the same
generator the env's own fix start uses); attempt ``a >= 1`` draws from
``rng_for(f"{task_id}#redraw{a}", seed)``. Both are fixed by (task_id, seed, a),
so the same call gives the same start in any process.

Same breakage (owner 2026-12-16): before an attempt is polished, its broken
lens is compared with the broken lenses of the earlier REJECTED attempts (exact
``repr`` hash; the log is not the key, it omits random draws). One equal to a
rejection whose reason was not
``"hang"`` is rejected at once as ``"same breakage as attempt k"``, without
polishing or measuring it. A hang depends on the load, not the breakage, so a
hang rejection never blocks the same breakage again.

Camera tables printed below real size cannot meet the edge and air minimums in
mm: ``limit_scale`` (``stabilise.limit_scale_of``, 1.0 for objectives and for
tables at or above real size) divides the same minimums, and the tolerance,
so the gym applies the limits the reference was stabilised with.
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from optivibe_gym import scoring
from optivibe_gym.perturb import STRUCTURAL, NotApplicable, perturb, rng_for
from optivibe_gym.stabilise import (
    OPT_VIGNETTING,
    _candidate,
    _limits_progress,
    _round_detail,
    table_limits,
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
CONVERGE_TOL = 1e-3
MAX_REDRAWS = 8
POLISH_ROUND_CYCLES = 10
POLISH_MAX_CYCLES = 500
# While no polished round is buildable, this many rounds in a row without
# progress (``_total_progress`` or ``stabilise._limits_progress``) end the
# polish (owner 2026-12-17).
POLISH_STALL_ROUNDS = 5
REL_FLOOR = 0.05
FLOOR_TOTAL = -1.0


class ReferenceMeasureFailed(RuntimeError):
    """The task's reference does not measure, so no start can be scored.

    Final for the task: redrawing the breakage cannot help.

    Attributes:
        task_id: The task.
        issue: ``Measurement.issue`` of the failed reference measurement
            (``"hang"`` when ``MeasureHang`` fired).
    """

    def __init__(self, task_id: str, issue: str | None):
        """Keep the task and the issue."""
        super().__init__(task_id, issue)  # args round-trip through pickle
        self.task_id = task_id
        self.issue = issue

    def __str__(self) -> str:
        """The message."""
        return f"reference of {self.task_id} does not measure: {self.issue}"


class TaskStartFailed(RuntimeError):
    """No attempt produced an acceptable start.

    Attributes:
        attempts: One dict per attempt: ``attempt`` (index), ``reason`` and
            ``perturbation`` (that attempt's log; ``[]`` when the breakage
            itself raised).
    """

    def __init__(self, attempts: list[dict[str, Any]]):
        """Keep every attempt's reason and log."""
        self.attempts = attempts
        why = "; ".join(f"#{a['attempt']}: {a['reason']}" for a in attempts)
        super().__init__(f"no attempt accepted: {why}")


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
        buildable: Always True on a returned start (a buildable round is
            required).
        by_round: The polish's rounds (``stabilise._round_detail`` plus the
            round's ``total``); index 0 is the unpolished breakage.
        broken_unpolished: The breakage before the polish (as a table-rebuilt
            design, for the seed sheet's middle panel).
        broken_unpolished_total: Its score total, measured the way the env
            measures any start (one short polish, then scored). None when it
            does not trace.
        converged: Always True on a returned start: two consecutive
            checkpoints differed by less than ``converge_tol`` before the
            cycle cap.
        last_rel_change: The last round's relative change of the total.
        chosen_round: Index into ``by_round`` of the round kept (>= 1: the
            buildable polished round with the highest total).
        first_kind: The forced structural kind, or None.
        task_id: The task.
        seed: The seed.
        reference_id: The reference's id.
        reference_sha256: ``reference_sha256(reference)``.
    limit_scale: The factor the edge and air minimums were divided by (1.0:
        today's limits).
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
    limit_scale: float = 1.0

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
            ``chosen_round``, ``limit_scale``.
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
            "limit_scale": self.limit_scale,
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
    """Signed relative change ``(new - prev) / max(|prev|, REL_FLOOR)``.

    The score total can be 0 or negative, and a total near 0 would make any
    change look large, so the denominator is floored at ``REL_FLOOR``.
    """
    return (new - prev) / max(abs(prev), REL_FLOOR)


def _alias_cycles(
    max_cycles: int,
    round_cycles: int,
    max_rounds: int | None,
    polish_iters: int | None,
) -> tuple[int, int]:
    """Map the old ``max_rounds`` / ``polish_iters`` onto the cycle settings.

    Deprecated aliases, kept because ``builder_kw`` in the trainer's cache
    builder forwards arbitrary keywords: ``polish_iters`` is ``round_cycles``
    and ``max_rounds`` is ``max_rounds * round_cycles`` cycles in total.
    """
    if polish_iters is not None:
        round_cycles = polish_iters
    if max_rounds is not None:
        max_cycles = max_rounds * round_cycles
    return max_cycles, round_cycles


def pick_polished(
    cands: list[dict[str, Any]], totals: list[float | None]
) -> int | None:
    """Index of the round to keep: the buildable POLISHED round (index >= 1)
    with the highest finite total; ties go to the lower index.

    Args:
        cands: The polish's candidates (index 0 is the unpolished breakage).
        totals: Each candidate's score total, or None.

    Returns:
        The index, or None when no polished round is buildable with a finite
        total.
    """
    best: int | None = None
    for k in range(1, len(cands)):
        t = totals[k]
        if not cands[k]["buildable"] or t is None or not math.isfinite(t):
            continue
        if best is None or t > totals[best]:  # type: ignore[operator]
            best = k
    return best


def scaled_score_config(cfg: scoring.ScoreConfig, limit_scale: float = 1.0):
    """``cfg`` with its edge and air minimums divided by ``limit_scale``.

    The one place the score config is scaled, shared by ``build_task_start``
    (reference and start measurements) and ``Env._measure``, so a start's
    ``start_total`` is the number ``Env.reset`` computes for it.

    Args:
        cfg: The scoring configuration.
        limit_scale: The reference's ``stabilised.limit_scale`` (1.0: ``cfg``
            itself is returned).

    Returns:
        The (possibly) scaled configuration.

    Raises:
        ValueError: If ``limit_scale`` is below 1.
    """
    table_limits(limit_scale)
    if limit_scale == 1.0:
        return cfg
    return replace(
        cfg,
        edge_min_glass=cfg.edge_min_glass / limit_scale,
        edge_min_air=cfg.edge_min_air / limit_scale,
        center_min_air=cfg.center_min_air / limit_scale,
    )


def _breakage_key(broken: Design) -> str:
    """Exact identity of a broken lens: sha256 of its full-precision ``repr``.

    The de-dup keys on the lens, not on the log: the log omits random draws
    (``split_cemented`` logs only its surface, not the gap it drew) and rounds
    the factors it keeps, so two different breakages can share a log. The text
    is the one ``reference_sha256`` hashes.
    """
    return hashlib.sha256(repr(broken).encode()).hexdigest()


def _polish_cfg(
    reference: Design,
    vignetting: float,
    rings: int,
    round_cycles: int,
    *,
    limit_scale: float = 1.0,
) -> scoring.PolishConfig:
    """The stabilise polish settings (``_optimize_to_buildable``), field by field.

    ``conic_surfaces`` is left to the caller: it is set once from the design
    being polished. The edge and air minimums are divided by ``limit_scale``
    (``stabilise.table_limits``).

    Raises:
        ValueError: If ``limit_scale`` is below 1.
    """
    lim = table_limits(limit_scale)
    return scoring.PolishConfig(
        edge_limits=True,
        clear_apertures=True,
        vignetting=vignetting,
        vary_glass_thickness=True,
        vary_asphere=any(s.asph or s.conic != 0 for s in reference.surfaces),
        edge_own_rim=True,
        edge_min_glass=lim["edge_min_glass"],
        edge_min_air=lim["edge_min_air"],
        center_min_air=lim["center_min_air"],
        opt_rings=rings,
        held_gaps=(),
        opt_iters=round_cycles,
    )


def _total_progress(prev: float | None, new: float | None, tol: float) -> bool:
    """Whether the score total rose between two rounds (this loop's arm 1).

    The same comparison as ``_rel_change`` but one-sided: the total is better
    when higher, so ``(new - prev) / max(abs(prev), REL_FLOOR) > tol``.

    Args:
        prev: The earlier round's total, or None when it did not measure.
        new: The later round's total, or None.
        tol: The converge tolerance.

    Returns:
        True when ``new`` is finite and ``prev`` is not, or ``new`` is more
        than ``tol`` (relative, floored) above ``prev``.
    """
    if new is None or not math.isfinite(new):
        return False
    if prev is None or not math.isfinite(prev):
        return True
    return _rel_change(prev, new) > tol


def polish_held_stop(
    broken: Design,
    reference: Design,
    *,
    score_total: Any,
    rings: int = 6,
    vignetting: float = OPT_VIGNETTING,
    max_cycles: int = POLISH_MAX_CYCLES,
    round_cycles: int = POLISH_ROUND_CYCLES,
    converge_tol: float = CONVERGE_TOL,
    max_rounds: int | None = None,
    polish_iters: int | None = None,
    limit_scale: float = 1.0,
) -> dict[str, Any]:
    """Polish a broken lens in blocks of cycles, with its stop held.

    Same optimizer, limits and buildable test as the reference's stabilise
    (``stabilise._candidate``): the EFL target, rings and vignetting are the
    reference's. The stop is never re-chosen, rescaled or re-read: it stays on
    the surface the breakage left it on. The track and glass limits come from
    ``reference`` once, and the conic set from ``broken`` once, so every round
    has the same limits.

    A cycle is one optimizer iteration (one ``LeastSquares`` callback in
    ``scoring.optimize``). Rounds of ``round_cycles`` cycles run, at most
    ``max_cycles`` in total (a last round is shortened to fit), and the total
    is checked after every round. ``scoring.optimize`` runs with ``tol=1e-12``,
    so the optimizer almost never stops on its own: the checkpoint rule, not
    an early stop, decides convergence.

    Args:
        broken: The breakage, not modified.
        reference: The task's reference design.
        score_total: ``design -> float | None``, the env-scale score total
            (None when it does not trace); the convergence test reads it.
        rings: Rays (rings) per wavefront evaluation.
        vignetting: Pupil fraction setting the clear apertures.
        max_cycles: Most optimizer cycles in total.
        round_cycles: Cycles per round.
        converge_tol: Converged once two consecutive checkpoints differ by
            less than this, ``abs(t_k - t_{k-1}) / max(abs(t_{k-1}),
            REL_FLOOR)``, while a buildable polished round exists. The
            ``abs`` matters: a round that lowers the total is not converged.
        max_rounds: Deprecated alias: ``max_rounds * round_cycles`` cycles.
        polish_iters: Deprecated alias of ``round_cycles``.
        limit_scale: The edge and air minimums (and their tolerance) are divided
            by this; 1.0 keeps today's. The reference's own
            ``stabilised.limit_scale``.

    Returns:
        ``cands`` (index 0 is ``broken``), ``totals`` (per candidate, or None),
        ``converged``, ``last_rel_change`` (signed, floored), ``cycles``
        (cycles run), ``stop`` (``settled``, ``stalled``, ``cap``, ``hang`` or
        ``error``) and ``stall_rounds``. While no polished round is buildable,
        ``POLISH_STALL_ROUNDS`` rounds in a row without progress
        (``_total_progress``: the total rose; ``stabilise._limits_progress``)
        end the loop as ``stalled``; once one is buildable only the converge
        rule applies. A round whose optimizer raises a hang ends the loop as
        ``hang``; any other exception ends it as ``error`` (the earlier rounds'
        candidates are kept).
    """
    max_cycles, round_cycles = _alias_cycles(
        max_cycles, round_cycles, max_rounds, polish_iters
    )
    cfg = _polish_cfg(
        reference, vignetting, rings, round_cycles, limit_scale=limit_scale
    )
    # Passed only when it differs from the default (a scale of 1 calls
    # ``_candidate`` exactly as before).
    tol_kw = (
        {} if limit_scale == 1.0 else {"tol": table_limits(limit_scale)["edge_tol"]}
    )
    cfg.conic_surfaces = tuple(
        k
        for k, s in enumerate(broken.surfaces)
        if s.conic != 0 and math.isfinite(s.radius)
    )
    limits = scoring.limits_from(reference, cfg)
    target = abs(objective_efl(reference))
    cands = [
        _candidate(broken, target, cfg, limits.glass_t_min, rings, vignetting, **tol_kw)
    ]
    totals: list[float | None] = [score_total(broken)]
    converged, last = False, None
    stop = "cap"
    stalled = 0
    mins = (cfg.edge_min_glass, cfg.edge_min_air, cfg.center_min_air)
    cur = broken
    cycles = 0
    while cycles < max_cycles:
        n = min(round_cycles, max_cycles - cycles)
        try:
            cur = scoring.optimize(cur, target, replace(cfg, opt_iters=n), limits)
        except scoring.MeasureHang:
            stop = "hang"
            break
        except Exception:  # noqa: BLE001 - keep what the earlier rounds found
            stop = "error"
            break
        cycles += n
        cands.append(
            _candidate(
                cur, target, cfg, limits.glass_t_min, rings, vignetting, **tol_kw
            )
        )
        totals.append(score_total(cur))
        buildable = any(c["buildable"] for c in cands[1:])
        prev, new = totals[-2], totals[-1]
        if prev is not None and new is not None:
            last = _rel_change(prev, new)
            if buildable and abs(last) < converge_tol:
                converged = True
                stop = "settled"
                break
        # Stall rule: only while no polished round is buildable (a round whose
        # total is None still counts: its candidate is compared all the same).
        if not buildable:
            if _total_progress(totals[-2], totals[-1], converge_tol) or (
                _limits_progress(
                    cands[-2], cands[-1], limits.glass_t_min, *mins, **tol_kw
                )
            ):
                stalled = 0
            else:
                stalled += 1
                if stalled >= POLISH_STALL_ROUNDS:
                    stop = "stalled"
                    break
    return {
        "cands": cands,
        "totals": totals,
        "converged": converged,
        "last_rel_change": last,
        "cycles": cycles,
        "stop": stop,
        "stall_rounds": POLISH_STALL_ROUNDS,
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
    max_cycles: int = POLISH_MAX_CYCLES,
    round_cycles: int = POLISH_ROUND_CYCLES,
    converge_tol: float = CONVERGE_TOL,
    max_rounds: int | None = None,
    polish_iters: int | None = None,
    limit_scale: float = 1.0,
) -> TaskStart:
    """Build one task's polished broken start, offline.

    Attempts ``0..max_redraws``: break the reference (``perturb`` with the
    forced ``first_kind``), polish it with the stop held, and accept it only
    when it is a polished, converged, buildable local minimum. An attempt is
    rejected, and the next redraw (same kind) tried, when: it does not trace;
    no polished round is buildable; the polish did not converge within
    ``max_cycles``; the kept round's total is at the floor (``<= -1``) or not
    finite; a measurement hung; or the polish lowered the total below the
    unpolished breakage's. Each reason is recorded in ``attempts``. An attempt
    whose broken lens (exact repr hash, not the log) equals an earlier rejected
    one (any reason but ``"hang"``) is rejected as ``"same breakage as attempt
    k"`` before any polish or measurement.

    The reference is measured once and must measure: pass the warmed one
    (``Env.warm_reference``) as ``reference_measurement`` when a cache builder
    has it.

    Args:
        reference: The task's reference (stabilised) design.
        task_id: The task id.
        seed: The rollout-group seed.
        first_kind: The structural kind to force first (one of
            ``perturb.STRUCTURAL``), or None: the kind is then drawn once on
            attempt 0 and reused for every redraw (the entry keeps None).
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
        max_cycles: Most optimizer cycles of one attempt's polish.
        round_cycles: Cycles per polish round (the convergence checkpoint).
        converge_tol: See ``polish_held_stop``.
        max_rounds: Deprecated alias: ``max_rounds * round_cycles`` cycles.
        polish_iters: Deprecated alias of ``round_cycles``.
        limit_scale: The reference's ``stabilised.limit_scale`` (1.0 when it
            has none): the polish's edge and air minimums are divided by it.

    Returns:
        The ``TaskStart``.

    Raises:
        ValueError: ``limit_scale`` is below 1.
        NotApplicable: ``first_kind`` does not apply to ``reference``.
        ReferenceMeasureFailed: The reference does not measure (not ok, or a
            hang); raised before any draw, no redraws.
        TaskStartFailed: No attempt was accepted; it lists every attempt's
            reason.
    """
    table_limits(limit_scale)  # fail fast on a scale below 1
    max_cycles, round_cycles = _alias_cycles(
        max_cycles, round_cycles, max_rounds, polish_iters
    )
    cfg = scaled_score_config(score_config or scoring.ScoreConfig(), limit_scale)
    efl = objective_efl(reference)
    limits = scoring.limits_from(reference, cfg)
    if reference_measurement is None:
        try:
            ref_m = scoring.measure(reference, efl, cfg, limits)
        except scoring.MeasureHang:
            raise ReferenceMeasureFailed(task_id, "hang") from None
    else:
        ref_m = reference_measurement
    if not ref_m.ok:
        raise ReferenceMeasureFailed(task_id, ref_m.issue)
    ref_sha = reference_sha256(reference)

    def measure_total(design: Design) -> tuple[scoring.Measurement, float | None]:
        m = scoring.measure(design, efl, cfg, limits)
        total = scoring.score(m, ref_m, efl, cfg)["total"] if m.ok else None
        return m, total

    def total_of(design: Design) -> float | None:
        return measure_total(design)[1]

    attempts: list[dict[str, Any]] = []
    seen_logs: list[tuple[int, str]] = []  # (attempt, lens key) of non-hang rejections

    def reject(attempt: int, reason: str, log: list[dict[str, Any]]) -> None:
        attempts.append({"attempt": attempt, "reason": reason, "perturbation": log})
        if reason != "hang":
            seen_logs.append((attempt, breakage))

    kind = first_kind  # first_kind=None: attempt 0's drawn kind, reused below
    for attempt in range(max_redraws + 1):
        rng = _redraw_rng(task_id, seed, attempt)
        broken, log = perturb(reference, rng, n_changes, first_kind=kind)
        if kind is None and log and log[0]["kind"] in STRUCTURAL:
            kind = log[0]["kind"]
        # NotApplicable propagates: no redraw can make a kind apply.
        breakage = _breakage_key(broken)
        twin = next((k for k, other in seen_logs if other == breakage), None)
        if twin is not None:
            reject(attempt, f"same breakage as attempt {twin}", log)
            continue
        try:
            polish = polish_held_stop(
                broken,
                reference,
                score_total=total_of,
                rings=rings,
                vignetting=vignetting,
                max_cycles=max_cycles,
                round_cycles=round_cycles,
                converge_tol=converge_tol,
                limit_scale=limit_scale,
            )
        except scoring.MeasureHang:
            reject(attempt, "hang", log)
            continue
        except Exception as exc:  # noqa: BLE001 - an attempt that breaks is redrawn
            reject(attempt, f"polish raised {type(exc).__name__}: {exc}", log)
            continue
        cands, totals = polish["cands"], polish["totals"]
        if len(cands) < 2:
            note = " (stop: error)" if polish.get("stop") == "error" else ""
            reject(attempt, f"polish ran no round{note}", log)
            continue
        if not any(c["buildable"] for c in cands[1:]):
            # A stalled polish takes the cap path (same reason, same redraw);
            # only the stop text tells them apart.
            stop = polish.get("stop")
            reject(
                attempt,
                "no buildable round"
                if stop is None
                else f"no buildable round (stop: {stop})",
                log,
            )
            continue
        if not polish["converged"]:
            # An optimizer error is not a cap hit: say so.
            tail = " (stop: error)" if polish.get("stop") == "error" else ""
            reject(attempt, f"not converged within {max_cycles} cycles{tail}", log)
            continue
        chosen = pick_polished(cands, totals)
        if chosen is None:
            reject(attempt, "total not finite", log)
            continue
        if totals[chosen] <= FLOOR_TOTAL:
            reject(attempt, f"total {totals[chosen]:g} at the floor", log)
            continue
        first = totals[0]
        if first is not None and math.isfinite(first) and totals[chosen] < first:
            reject(attempt, "polish lowered the total", log)
            continue
        kept = cands[chosen]["design"]
        # The start is what the model reads: the polished design as its own
        # table, so the entry's sha and the env's rebuild agree exactly.
        try:
            design = design_from_table(design_to_table(as_d_line(kept)), reference)
            unpolished = design_from_table(
                design_to_table(as_d_line(broken)), reference
            )
        except Exception as exc:  # noqa: BLE001 - a table that cannot rebuild is redrawn
            reject(attempt, f"table rebuild failed: {type(exc).__name__}", log)
            continue
        try:
            bad_hy = unaimable_chief_field(to_optic(design))
            why = None if bad_hy is None else f"chief ray cannot be aimed at {bad_hy:g}"
        except Exception as exc:  # noqa: BLE001 - an untraceable lens is redrawn
            why = f"does not trace: {type(exc).__name__}"
        if why is not None:
            reject(attempt, why, log)
            continue
        try:
            m, total = measure_total(design)
        except scoring.MeasureHang:
            reject(attempt, "hang", log)
            continue
        if not m.ok or total is None or not math.isfinite(total):
            reject(attempt, f"measurement failed: {m.issue}", log)
            continue
        if total <= FLOOR_TOTAL:
            reject(attempt, f"total {total:g} at the floor", log)
            continue
        if first is not None and math.isfinite(first) and total < first:
            reject(attempt, "polish lowered the total", log)
            continue
        raw = broken.stop_index or 0
        by_round = []
        for c, t in zip(cands, totals, strict=True):
            row = _round_detail(c, raw)
            row["total"] = _finite(t)
            by_round.append(row)
        return TaskStart(
            design=design,
            perturbation=log,
            redraws=attempt,
            start_total=total,
            measurement=m,
            buildable=True,
            by_round=by_round,
            broken_unpolished=unpolished,
            broken_unpolished_total=_finite(totals[0]),
            converged=True,
            last_rel_change=polish["last_rel_change"],
            chosen_round=chosen,
            first_kind=first_kind,
            task_id=task_id,
            seed=seed,
            reference_id=reference_id or task_id,
            reference_sha256=ref_sha,
            limit_scale=limit_scale,
        )
    raise TaskStartFailed(attempts)


__all__ = [
    "CONVERGE_TOL",
    "MAX_REDRAWS",
    "POLISH_MAX_CYCLES",
    "POLISH_ROUND_CYCLES",
    "POLISH_STALL_ROUNDS",
    "REL_FLOOR",
    "SCHEMA_VERSION",
    "NotApplicable",
    "ReferenceMeasureFailed",
    "TaskStart",
    "TaskStartFailed",
    "build_task_start",
    "design_from_table",
    "design_sha256",
    "pick_polished",
    "polish_held_stop",
    "reference_sha256",
    "scaled_score_config",
]
