"""The RL environment: reset(task_id, mode, seed) / step(text) / final_reward().

One ``Env`` runs one episode at a time and keeps no global state, so worker
processes can each own one. Every sentence the model reads comes from
``text/phrases.json``; with an empty phrase the env falls back to bare
``key: slot=value`` lines.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import pickle
import re
import string
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING, Any

from optivibe_gym.edits import STRUCTURAL_COST, apply_edits
from optivibe_gym.patent_loader import PatentRow, load_dataset
from optivibe_gym.perturb import perturb, rng_for
from optivibe_gym.raydata import surface_table
from optivibe_gym.scoring import (
    Limits,
    MeasureHang,  # noqa: F401 - re-exported: the trainer catches env.MeasureHang
    Measurement,
    ScoreConfig,
    _track,
    cemented_layout_matches,
    limits_from,
    measure,
    measure_key,
    score,
)
from optivibe_gym.stabilise import table_limits
from optivibe_gym.table_parser import (
    ParseIssue,
    TableError,
    design_to_table,
    parse_table,
)
from optivibe_gym.task_start import (
    SCHEMA_VERSION as TASK_START_SCHEMA,
)
from optivibe_gym.task_start import (
    ReferenceMeasureFailed,
    design_from_table,
    design_sha256,
    reference_sha256,
    scaled_score_config,
)
from optivibe_gym.to_optiland import FIELD_POINTS, as_d_line, objective_efl, to_optic

if TYPE_CHECKING:
    from collections.abc import Mapping

    from optivibe_gym.design import Design

log = logging.getLogger(__name__)
_DONE = re.compile(r"^\s*DONE\s*$", re.M)


@dataclass
class EnvConfig:
    """Episode settings.

    Attributes:
        max_edit_rounds: Edit rounds per episode (5 baseline, up to 10).
            Design episodes add one first round for the full table.
        max_edit_cost: Edit points per revision round; structural ops cost 2.
        round_cost: Reward cost of each round after the first.
        improvement_bonus: Weight of the design-mode improvement bonus.
        edits_on_optimized: Revisions edit the optimized result of the last
            round (shown in the report) rather than the model's own table.
        fix_changes: Breakages stacked on a fix-mode starting lens.
        fix_min_gap: A breakage must leave the optimized start at least this
            far below the reference score, or it is redrawn; so is one that
            leaves a lens that does not trace.
        fix_tries: Redraws allowed before the last breakage is kept anyway.
        design_no_edit_baseline: In design mode, pay the improvement bonus
            only for gains beyond re-optimizing the previous design without
            edits (one extra optimization per round). Fix mode always uses
            its no-edit baseline.
        cement_bonus: Fix-mode reward added when the start's cemented
            layout differed from the patent's and the final lens has the
            patent's cemented pairs again; paid only if the final lens traces
            and scores no lower than the no-edit baseline.
        ray_report: Add the per-surface real-ray block (marginal and chief
            ray height and angle of incidence) after every table the model
            is shown. Off for the stock baseline.
        optimizer_report: State the optimizer's settings for the task after
            the spec: iterations per polish, merit (RMS wavefront at the
            field points), and the task's limits (EFL, image clearance,
            track, thinnest glass). Off for the stock baseline.
        converged_runs: Most short optimizations chained, one after another,
            in the evaluation-only converged comparison (``converged_score``);
            never used in the training reward. Chained short runs polish
            further than one long run of the same total length.
        converged_tol: The chain stops once a run improves the score by less
            than this.
        reward_min_gain: A precomputed start's fix reward counts a gain only
            when the fraction of the gap closed (``_closed``) exceeds this;
            below it the improvement term is 0. Losses are never thresholded.
            It applies only to an episode that starts from a ``task_starts``
            entry (run 6); every other episode is unchanged.
    """

    max_edit_rounds: int = 5
    max_edit_cost: int = 3
    round_cost: float = 0.02
    improvement_bonus: float = 0.1
    edits_on_optimized: bool = True
    fix_changes: int = 2
    fix_min_gap: float = 0.1
    fix_tries: int = 5
    design_no_edit_baseline: bool = False
    ray_report: bool = False
    cement_bonus: float = 0.3
    optimizer_report: bool = False
    converged_runs: int = 10
    converged_tol: float = 1e-3
    reward_min_gain: float = 0.01


def _finite_or_none(value: float | None) -> float | None:
    """``value`` if it is a finite number, else None (strict JSON has no inf)."""
    if value is None or not math.isfinite(value):
        return None
    return value


def load_phrases(path: str | Path | None = None) -> dict[str, str]:
    """Load the phrase file and check every template's slots.

    Args:
        path: A phrases JSON file; the packaged one by default.

    Returns:
        Phrase key to template, without the ``_brief`` and ``_slots`` blocks.

    Raises:
        ValueError: If a key is unknown or a template uses a slot its key
            does not provide, which would otherwise fail on every round.
    """
    if path is None:
        text = resources.files("optivibe_gym").joinpath("text/phrases.json").read_text()
    else:
        text = Path(path).read_text(encoding="utf-8")
    data = json.loads(text)
    allowed: dict[str, list[str]] = data.get("_slots", {})
    phrases = {k: v for k, v in data.items() if not k.startswith("_")}
    for key, template in phrases.items():
        if key not in allowed:
            raise ValueError(f"phrase {key!r} has no _slots entry")
        try:
            used = {f for _, f, _, _ in string.Formatter().parse(template) if f}
        except ValueError as exc:
            raise ValueError(f"phrase {key!r}: {exc}") from exc
        extra = used - set(allowed[key])
        if extra:
            raise ValueError(f"phrase {key!r} uses unknown slots {sorted(extra)}")
    return phrases


def _task_glasses(row: PatentRow) -> tuple[tuple[float, float], ...]:
    """The (nd, vd) of every lens glass in the task's reference row, at the d-line.

    The model may write these even when they are off the glass map, so the
    patent's own glass stays reachable in its own episode only.
    """
    return tuple(
        (s.glass.n, s.glass.v)
        for s in as_d_line(row.design).surfaces
        if s.glass is not None
    )


def row_limit_scale(row: PatentRow) -> float:
    """The reference row's ``stabilised.limit_scale`` (1.0 when it has none).

    Args:
        row: The task's loaded row.

    Returns:
        The factor the row's edge and air minimums are divided by.

    Raises:
        ValueError: If the recorded scale is below 1 or not a number.
    """
    value = (row.raw.get("stabilised") or {}).get("limit_scale", 1.0)
    try:
        scale = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{row.id}: limit_scale {value!r} is not a number") from None
    table_limits(scale)  # ValueError below 1
    return scale


@dataclass
class _Episode:
    """State of the running episode."""

    row: PatentRow
    mode: str
    seed: int
    ref: Measurement
    ref_total: float
    target_efl: float
    limits: Limits | None = None
    limit_scale: float = 1.0
    start: Design | None = None
    base: Design | None = None
    current_total: float = -1.0
    n_opt: int = 0
    chain: list[Measurement] = field(default_factory=list)
    gains: list[float] = field(default_factory=list)
    round: int = 0
    scores: list[float] = field(default_factory=list)
    breakdowns: list[dict[str, float]] = field(default_factory=list)
    start_total: float | None = None
    perturbation: list[dict[str, Any]] = field(default_factory=list)
    done: bool = False
    precomputed: dict[str, Any] | None = None


class Env:
    """Lens-design environment over a set of patent tasks."""

    def __init__(
        self,
        tasks: list[PatentRow] | None = None,
        data_dir: str | Path | None = None,
        score_config: ScoreConfig | None = None,
        config: EnvConfig | None = None,
        phrases: str | Path | None = None,
        cache_dir: str | Path | None = None,
        task_starts: Mapping[str, dict[str, Any]] | None = None,
    ):
        """Create the environment.

        Args:
            tasks: Loaded (stabilised) tasks; if None, loaded from
                ``data_dir`` or the ``PATENT_GYM_DATA`` variable.
            data_dir: Dataset folder, when ``tasks`` is None.
            score_config: Scoring settings (``ScoreConfig.smoke()`` for smoke
                tests).
            config: Episode settings.
            phrases: Phrase file path; the packaged file by default.
            cache_dir: Where reference measurements are cached across
                processes; no disk cache when None.
            task_starts: Precomputed fix-mode starts, ``{"{task_id}:{seed}":
                entry}`` with entries from ``task_start.TaskStart.to_entry``.
                A fix ``reset`` whose key is here starts from the entry's
                design with no perturbation (``perturbation`` and
                ``start_total`` come from the entry), and its baseline is
                floored at the entry's ``start_total``. None (the default)
                leaves every episode as it was.
        """
        if tasks is None:
            data_dir = data_dir or os.environ.get("PATENT_GYM_DATA")
            if not data_dir:
                raise ValueError("pass tasks, data_dir, or set PATENT_GYM_DATA")
            tasks = load_dataset(data_dir)
        self.tasks = {t.id: t for t in tasks}
        self.scfg = score_config or ScoreConfig()
        self.cfg = config or EnvConfig()
        self.phrases = load_phrases(phrases)
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self._memo: dict[str, Measurement] = {}
        self.task_starts = task_starts
        self._ep: _Episode | None = None
        self.info: dict[str, Any] = {}

    # ----- text -----

    def _max_rounds(self, mode: str) -> int:
        """Total rounds: the edit rounds, plus the table round in design mode."""
        return self.cfg.max_edit_rounds + (1 if mode == "design" else 0)

    def _say(self, key: str, **slots: Any) -> str:
        """Render one phrase, or ``key: slot=value`` when it is empty."""
        template = self.phrases.get(key, "")
        if template:
            return template.format(**slots)
        args = " ".join(f"{k}={v}" for k, v in slots.items())
        return f"{key}: {args}".rstrip(": ").rstrip()

    def _table_text(self, design: Design) -> str:
        """The design as the JSON table the model reads and writes."""
        return json.dumps(design_to_table(as_d_line(design)))

    def _spec_text(self, row: PatentRow, efl: float) -> str:
        """The task spec in the spec phrase."""
        spec = row.design.spec

        def describe(layers: list[tuple[Any, float]]) -> str:
            return ", ".join(
                f"{t} mm " + (f"n={g.n:.4f} v={g.v:.1f}" if g else "air")
                for g, t in layers
            )

        media = describe(row.design.object_medium[1:])
        if row.design.image_medium:
            # An objective traced from the infinity side: the cover glass or
            # immersion layers lie behind the last surface, before the specimen.
            tail = describe(row.design.image_medium)
            media = f"{media}; " if media else ""
            media += f"specimen side, behind the last surface and held: {tail}"
        obj = spec.object_distance
        return self._say(
            "spec",
            efl=round(efl, 4),
            aperture_type=spec.aperture_type,
            aperture_value=spec.aperture_value,
            field_type=spec.field_type,
            field_max=round(spec.field_max, 4),
            wavelengths=", ".join(str(w) for w in spec.wavelengths_um),
            object_distance="inf" if math.isinf(obj) else round(obj, 4),
            object_media=media,
        )

    # ----- references -----

    def _measure(
        self,
        design: Design,
        efl: float,
        limits: Limits | None = None,
        cfg: ScoreConfig | None = None,
        limit_scale: float = 1.0,
    ) -> Measurement:
        """Polish and measure a design, cached by its content and the
        optimizer settings.

        ``limit_scale`` (the reference row's ``stabilised.limit_scale``) divides
        the config's edge and air minimums, so a camera table printed below
        real size is polished with the limits it was stabilised with. It is
        added to the key only when it is not 1.0, so every key built before it
        existed stays valid.

        The key is a hash of the design itself, so a re-stabilised lens never
        reuses a stale entry, and GRPO rollouts sharing a fix-mode start share
        its measurement through ``cache_dir``. Score weights are not in the
        key (``measure_key``): the measurement holds no score, so re-scoring
        under new weights reuses every polished lens.
        """
        cfg = scaled_score_config(cfg or self.scfg, limit_scale)
        suffix = "" if limit_scale == 1.0 else f"|limit_scale={limit_scale!r}"
        key = hashlib.sha256(
            f"{design!r}|{efl!r}|{measure_key(cfg)}|{limits!r}{suffix}".encode()
        ).hexdigest()
        key = key[:24]
        if key in self._memo:
            return self._memo[key]
        path = self.cache_dir / f"m-{key}.pkl" if self.cache_dir else None
        if path is not None and path.exists():
            with open(path, "rb") as fh:
                cached = pickle.load(fh)
            if cached.issue != "timeout":  # a legacy cached timeout is never trusted
                self._memo[key] = cached
                return cached
        # A hang raises MeasureHang out of here: it never returns, so it is
        # never memoized or written to disk.
        m = measure(design, efl, cfg, limits)
        self._memo[key] = m
        if path and m.error is None:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(f".{os.getpid()}.tmp")
            with open(tmp, "wb") as fh:
                pickle.dump(m, fh)
            tmp.replace(path)
        return m

    def warm_reference(self, task_id: str) -> Measurement:
        """Measure a task's reference through the cache, once, offline.

        Goes through ``_measure``, so with a ``cache_dir`` the measurement is
        written to ``m-<key>.pkl`` and every later Env on that directory (and
        ``reset``) reads it without measuring. The cache builder passes the
        returned measurement to ``build_task_start(reference_measurement=...)``.
        The key is built from the same EFL, limits and ``measure_key`` as
        ``reset``'s own reference measurement.

        Args:
            task_id: The task.

        Returns:
            The reference's ``Measurement`` (``ok`` is True).

        Raises:
            ReferenceMeasureFailed: The reference does not measure.
            MeasureHang: The measurement ran past ``opt_timeout_s``.
        """
        row = self.tasks[task_id]
        efl = objective_efl(row.design)
        m = self._measure(
            row.design,
            efl,
            limits_from(row.design, self.scfg),
            limit_scale=row_limit_scale(row),
        )
        if not m.ok:
            raise ReferenceMeasureFailed(task_id, m.issue)
        return m

    # ----- the contract -----

    def reset(self, task_id: str, mode: str = "design", seed: int = 0) -> str:
        """Start an episode.

        Args:
            task_id: Task (embodiment) id.
            mode: ``"design"`` (from spec) or ``"fix"`` (repair a broken lens).
            seed: Fixes the fix-mode breakage; the same (task_id, seed) always
                gives the same episode.

        Returns:
            The first user message. ``self.info`` then holds task features
            for the trainer (class, element count, reference score, and the
            breakage for fix mode).
        """
        if mode not in ("design", "fix"):
            raise ValueError(f"unknown mode {mode!r}")
        row = self.tasks[task_id]
        efl = objective_efl(row.design)
        limits = limits_from(row.design, self.scfg)
        scale = row_limit_scale(row)
        ref = self._measure(row.design, efl, limits, limit_scale=scale)
        if not ref.ok:
            raise ReferenceMeasureFailed(task_id, ref.issue)
        ref_total = score(ref, ref, efl, self.scfg)["total"]
        ep = _Episode(row, mode, seed, ref, ref_total, efl, limits, scale)
        parts = [
            self._say(
                f"instructions_{mode}",
                max_rounds=self._max_rounds(mode),
                max_edit_cost=self.cfg.max_edit_cost,
            ),
            self._say(
                "edit_grammar",
                structural_cost=STRUCTURAL_COST,
                max_edit_cost=self.cfg.max_edit_cost,
            ),
            self._spec_text(row, efl),
            *self._optimizer_block(efl, limits),
        ]
        if mode == "fix":
            broken, log, start, start_total, ep.precomputed = self._select_start(
                row, seed, efl, limits, ref, ref_total
            )
            ep.base, ep.perturbation, ep.start_total = broken, log, start_total
            ep.start = broken
            ep.chain, ep.current_total = [start], start_total
            parts += [self._say("start_table"), self._table_text(broken)]
            parts += self._ray_block(broken)
        self._ep = ep
        self.info = {
            "task_id": task_id,
            "mode": mode,
            "seed": seed,
            "lens_class": row.lens_class,
            "family_id": row.family_id,
            "element_count": len(row.design.elements()),
            "ref_wfe_waves": _finite_or_none(ref.wfe_total),
            "ref_total": _finite_or_none(ref_total),
            "flags": list(row.design.flags),
            "perturbation": ep.perturbation,
            "start_total": _finite_or_none(ep.start_total),
        }
        if ep.precomputed is not None:
            self.info["task_start"] = {
                k: ep.precomputed.get(k)
                for k in ("first_kind", "redraws", "converged", "buildable")
            }
        return "\n\n".join(p for p in parts if p)

    def step(self, text: str) -> dict[str, Any]:
        """Play one round.

        Args:
            text: The model's turn after its reasoning; ``""`` (cut off by the
                token cap) is a malformed round.

        Returns:
            ``report_text`` (the next user message), ``done``, and
            ``score_breakdown`` (raw terms for the dashboard).
        """
        ep = self._ep
        if ep is None or ep.done:
            raise RuntimeError("call reset() first")
        ep.round += 1
        lines = [
            self._say(
                "report_header",
                round=ep.round,
                max_rounds=self._max_rounds(ep.mode),
            )
        ]
        quit_now = bool(_DONE.search(text or "")) and ep.base is not None
        breakdown: dict[str, float] = {}
        if not quit_now:
            try:
                if ep.base is None:
                    design = parse_table(
                        text,
                        ep.row.design.spec,
                        ep.row.design.object_medium,
                        allowed_glasses=_task_glasses(ep.row),
                        image_medium=ep.row.design.image_medium,
                    )
                else:
                    design, _ = apply_edits(
                        ep.base,
                        text,
                        self.cfg.max_edit_cost,
                        allowed_glasses=_task_glasses(ep.row),
                    )
                    if design_to_table(design) == design_to_table(ep.base):
                        raise TableError([ParseIssue("no_change")])
            except TableError as err:
                lines += [self._say(f"issue_{i.code}", **i.slots) for i in err.issues]
                breakdown = {"total": ep.current_total, "malformed": 1.0}
            else:
                previous = ep.base
                m = self._measure(
                    design, ep.target_efl, ep.limits, limit_scale=ep.limit_scale
                )
                breakdown = score(
                    m,
                    ep.ref,
                    ep.target_efl,
                    self.scfg,
                    ref_track=_track(ep.row.design),
                )
                if m.ok:
                    if (
                        ep.mode == "design"
                        and previous is not None
                        and self.cfg.design_no_edit_baseline
                    ):
                        still = self._measure(
                            previous,
                            ep.target_efl,
                            ep.limits,
                            limit_scale=ep.limit_scale,
                        )
                        still_total = score(still, ep.ref, ep.target_efl, self.scfg)
                        gain = breakdown["total"] - still_total["total"]
                        breakdown["no_edit_total"] = still_total["total"]
                        ep.gains.append(max(0.0, gain))
                    ep.current_total = breakdown["total"]
                    ep.n_opt += 1
                    if ep.mode == "fix":
                        base_total = self._baseline_total(ep, breakdown)
                        breakdown["baseline_total"] = base_total
                        breakdown["engineering"] = self._gap_closed_reward(
                            ep, base_total, breakdown
                        )
                    ep.base = m.design if self.cfg.edits_on_optimized else design
                    lines.append(
                        self._say(
                            "report_metrics",
                            wfe_waves=round(m.wfe_total, 4),
                            efl=round(m.efl, 4),
                            efl_target=round(ep.target_efl, 4),
                            efl_err_pct=round(
                                100
                                * abs(abs(m.efl) - abs(ep.target_efl))
                                / abs(ep.target_efl),
                                3,
                            ),
                        )
                    )
                    lines.append(
                        self._say(
                            "report_principles",
                            achromat=round(m.achromat, 5),
                            petzval=f"{m.petzval:.3g}",
                            seidel_peak=f"{m.seidel_peak:.3g}",
                        )
                    )
                    if self.cfg.edits_on_optimized:
                        lines += [
                            self._say("report_current_table"),
                            self._table_text(ep.base),
                            *self._ray_block(ep.base),
                        ]
                else:
                    lines.append(self._say(f"issue_{m.issue}"))
                    if ep.base is None:
                        ep.base = design
                    breakdown["total"] = ep.current_total
            ep.scores.append(breakdown["total"])
            ep.breakdowns.append(breakdown)
        if ep.mode == "fix":
            ratio = self._baseline_track_ratio(ep)
            if not math.isnan(ratio):
                breakdown["baseline_track_ratio"] = ratio
        ep.done = quit_now or ep.round >= self._max_rounds(ep.mode)
        if ep.done:
            lines.append(self._say("report_done", round=ep.round))
        return {
            "report_text": "\n".join(p for p in lines if p),
            "done": ep.done,
            "score_breakdown": breakdown,
        }

    def final_reward(self) -> float:
        """The episode reward (unclipped; the trainer clips).

        Design mode: final score plus a small bonus for improvement over the
        first round, minus a cost per extra round. Fix mode: the fraction of
        the gap closed between the optimized broken start and the reference,
        minus the same round cost.

        Returns:
            The reward.
        """
        ep = self._ep
        if ep is None:
            raise RuntimeError("no episode")
        cost = self.cfg.round_cost * max(0, ep.round - 1)
        if ep.mode == "fix":
            base_total = self._baseline_total(ep)
            return (
                self._gap_closed_reward(ep, base_total)
                + self._cement_bonus(ep, base_total)
                - cost
            )
        if not ep.scores:
            return -1.0 - cost
        final = ep.current_total
        if self.cfg.design_no_edit_baseline:
            gain = sum(ep.gains)
        else:
            gain = max(0.0, final - ep.scores[0])
        return final + self.cfg.improvement_bonus * gain - cost

    def _cement_bonus(self, ep: _Episode, base_total: float) -> float:
        """Re-cementing credit: the start's cemented layout was broken and the
        final lens has the patent's cemented pairs again, without ending below
        the no-edit baseline.
        """
        if (
            not self.cfg.cement_bonus
            or ep.n_opt == 0
            or ep.start is None
            or ep.base is None
            or ep.current_total <= -1.0
            or ep.current_total < base_total
        ):
            return 0.0
        ref = ep.row.design
        if cemented_layout_matches(ep.start, ref):
            return 0.0
        if not cemented_layout_matches(ep.base, ref):
            return 0.0
        return self.cfg.cement_bonus

    def _fix_baseline(self, ep: _Episode) -> float:
        """Score of the broken start after as many optimizations as the model's
        design has had, with no edits: what the optimizer alone would reach.
        """
        k = max(1, ep.n_opt) if self.cfg.edits_on_optimized else 1
        while len(ep.chain) < k:
            ep.chain.append(
                self._measure(
                    ep.chain[-1].design,
                    ep.target_efl,
                    ep.limits,
                    limit_scale=ep.limit_scale,
                )
            )
        m = ep.chain[k - 1]
        return score(m, ep.ref, ep.target_efl, self.scfg)["total"]

    def _baseline_total(
        self, ep: _Episode, log: dict[str, float] | None = None
    ) -> float:
        """The baseline a fix reward is measured from.

        A precomputed start takes rule B: ``max(start_total, _fix_baseline)``,
        so optimizer drift below the start never pays a no-edit try; both
        values go into ``log`` (``start_total``, ``fix_baseline_total``). Any
        other episode uses ``_fix_baseline`` alone.
        """
        fixed = self._fix_baseline(ep)
        if ep.precomputed is None:
            return fixed
        floor = ep.start_total
        if log is not None:
            log["start_total"] = floor
            log["fix_baseline_total"] = fixed
        return max(floor, fixed)

    def _gap_closed_reward(
        self,
        ep: _Episode,
        base_total: float,
        log: dict[str, float] | None = None,
    ) -> float:
        """The gap-closed term of a fix reward.

        For a precomputed start a gain counts only when the fraction of the gap
        closed exceeds ``reward_min_gain``; a smaller gain gives 0, a loss is
        kept as it is. The raw fraction, the threshold and whether the gain
        counted go into ``log``. Other episodes return ``_closed`` as before.
        """
        closed = self._closed(ep, base_total)
        if ep.precomputed is None:
            return closed
        threshold = self.cfg.reward_min_gain
        counted = closed > threshold
        if log is not None:
            log["closed_raw"] = closed
            log["reward_min_gain"] = threshold
            log["gain_counted"] = 1.0 if counted else 0.0
        return closed if (counted or closed <= 0) else 0.0

    def _baseline_track_ratio(self, ep: _Episode) -> float:
        """Track of the polished no-edit baseline over the raw patent's track
        (``_track``, the number the track cap is built from).

        Returns:
            The ratio, or nan when it is not known yet (the baseline is not
            measured, or its polish failed). This never measures anything.
        """
        k = max(1, ep.n_opt) if self.cfg.edits_on_optimized else 1
        ref_track = _track(ep.row.design)
        if ref_track <= 0 or len(ep.chain) < k or not ep.chain[k - 1].ok:
            return math.nan
        return _track(ep.chain[k - 1].design) / ref_track

    def _closed(self, ep: _Episode, base_total: float) -> float:
        """Fraction of the gap from the no-edit baseline to the reference that
        the current design closes; 0 for no change.
        """
        if ep.n_opt == 0:
            return 0.0
        gap = max(ep.ref_total - base_total, 1e-6)
        return (ep.current_total - base_total) / gap

    def _select_start(
        self,
        row: PatentRow,
        seed: int,
        efl: float,
        limits: Limits,
        ref: Measurement,
        ref_total: float,
    ) -> tuple[
        Design, list[dict[str, Any]], Measurement, float, Mapping[str, Any] | None
    ]:
        """The start of a fix task: the saved ``task_starts`` entry for
        ``task:seed`` when there is one (``_precomputed_start`` validates it,
        including its ``limit_scale``), else ``_fix_start``.

        The one selection ``reset`` and ``converged_score_for`` both use, so an
        offline score is measured against the lens the episode started from.

        Returns:
            The broken design, its log, its measurement, its total and the
            entry used (None when the start was drawn).
        """
        entry = (self.task_starts or {}).get(f"{row.id}:{seed}")
        if entry is not None:
            return (*self._precomputed_start(row, entry, efl, limits), entry)
        return (*self._fix_start(row, seed, efl, limits, ref, ref_total), None)

    def _fix_start(
        self,
        row: PatentRow,
        seed: int,
        efl: float,
        limits: Limits,
        ref: Measurement,
        ref_total: float,
    ) -> tuple[Design, list[dict[str, Any]], Measurement, float]:
        """The broken starting lens of a fix task, fixed by (task, seed).

        Breakages the optimizer alone nearly repairs, or that leave a lens
        that does not trace, are redrawn, up to ``fix_tries`` times.
        """
        rng = rng_for(row.id, seed)
        for _ in range(self.cfg.fix_tries):
            broken, log = perturb(row.design, rng, self.cfg.fix_changes)
            start = self._measure(broken, efl, limits, limit_scale=row_limit_scale(row))
            start_total = score(start, ref, efl, self.scfg)["total"]
            if start.ok and start_total <= ref_total - self.cfg.fix_min_gap:
                break
        return broken, log, start, start_total

    def _precomputed_start(
        self,
        row: PatentRow,
        entry: Mapping[str, Any],
        efl: float,
        limits: Limits,
    ) -> tuple[Design, list[dict[str, Any]], Measurement, float]:
        """The broken start of a fix task from a ``task_starts`` entry.

        Nothing is perturbed. The start is measured here like any start, so the
        no-edit baseline chain begins from it.

        Raises:
            ValueError: If the entry's schema version is not known, its design
                does not match its ``design_sha256``, or its reference is not
                this env's (``reference_sha256``), e.g. after a re-stabilise,
                or its ``limit_scale`` (1.0 when missing) is not the row's.
        """
        if entry.get("schema_version") != TASK_START_SCHEMA:
            raise ValueError(
                f"task start for {row.id}: schema_version "
                f"{entry.get('schema_version')!r}, expected {TASK_START_SCHEMA}"
            )
        if entry.get("reference_sha256") != reference_sha256(row.design):
            raise ValueError(
                f"task start for {row.id} was built on another reference "
                "(reference_sha256 differs): rebuild it"
            )
        built = float(entry.get("limit_scale", 1.0))  # a missing scale is 1.0
        if built != row_limit_scale(row):
            raise ValueError(
                f"task start for {row.id} was built at limit_scale {built:g}, the "
                f"row says {row_limit_scale(row):g} (stale): rebuild it"
            )
        design = design_from_table(entry["design"], row.design)
        if design_sha256(design) != entry.get("design_sha256"):
            raise ValueError(
                f"task start for {row.id}: design does not match its design_sha256"
            )
        start = self._measure(design, efl, limits, limit_scale=row_limit_scale(row))
        return design, list(entry["perturbation"]), start, entry["start_total"]

    def _optimizer_block(self, efl: float, limits: Limits) -> list[str]:
        """The optional statement of the optimizer's settings, or nothing."""
        if not self.cfg.optimizer_report:
            return []

        def num(value: float | None) -> str:
            return "none" if value is None else f"{value:.4g}"

        return [
            self._say(
                "optimizer_settings",
                iters=self.scfg.opt_iters,
                fields=", ".join(f"{f:g}" for f in FIELD_POINTS),
                efl_target=num(efl),
                bfd_min=num(limits.bfd_min),
                track_max=num(limits.track_max),
                glass_t_min=num(limits.glass_t_min),
            )
        ]

    def _ray_block(self, design: Design) -> list[str]:
        """The optional per-surface ray block for a table, or nothing."""
        if not self.cfg.ray_report:
            return []
        try:
            table = surface_table(design)
        except Exception:  # noqa: BLE001 - an untraceable lens has no ray data
            log.debug("ray block failed", exc_info=True)
            return []
        return [self._say("report_raydata"), table]

    def final_table(self) -> dict[str, Any]:
        """The current design of the running episode as a JSON table.

        Log it at the end of an episode to score it later with
        ``converged_score_for``.

        Returns:
            The table, in the shape the model writes.

        Raises:
            RuntimeError: Without an episode that has a design.
        """
        if self._ep is None or self._ep.base is None:
            raise RuntimeError("no design yet")
        return design_to_table(as_d_line(self._ep.base))

    def episode_lenses(self) -> dict[str, Any]:
        """The lenses behind the running episode's reward, as JSON tables.

        Log them per episode to re-grade later under a different score
        without polishing again: the reference (the polished patent lens),
        the broken start, the no-edit baseline polished as many times as the
        model's design, and the model's current polished design.

        Returns:
            ``reference``, ``start``, ``baseline`` and ``final`` tables (a
            value is None when the episode has none yet), plus ``n_opt``.

        Raises:
            RuntimeError: Without an episode.
        """
        ep = self._ep
        if ep is None:
            raise RuntimeError("no episode")
        baseline = None
        if ep.mode == "fix" and ep.n_opt > 0:
            self._fix_baseline(ep)
            k = max(1, ep.n_opt) if self.cfg.edits_on_optimized else 1
            baseline = design_to_table(ep.chain[k - 1].design)
        return {
            "reference": design_to_table(ep.ref.design),
            "start": None if ep.start is None else design_to_table(ep.start),
            "baseline": baseline,
            "final": None if ep.base is None else design_to_table(ep.base),
            "n_opt": ep.n_opt,
        }

    def _polished(
        self,
        design: Design,
        ref: Measurement,
        efl: float,
        limits: Limits,
        limit_scale: float = 1.0,
    ) -> tuple[Measurement, float]:
        """Chain short optimizations until the score stops improving."""
        m = self._measure(design, efl, limits, limit_scale=limit_scale)
        best = score(m, ref, efl, self.scfg)["total"] if m.ok else -math.inf
        for _ in range(self.cfg.converged_runs - 1):
            if not m.ok:
                break
            nxt = self._measure(m.design, efl, limits, limit_scale=limit_scale)
            total = score(nxt, ref, efl, self.scfg)["total"] if nxt.ok else -math.inf
            if total < best + self.cfg.converged_tol:
                break
            m, best = nxt, total
        return m, best

    def _converged(
        self,
        row: PatentRow,
        efl: float,
        limits: Limits,
        start: Design,
        final: Design | None,
    ) -> dict[str, Any]:
        """Polish reference, start and final design to convergence; gap closed.

        The reference is polished the same way, and every total is scored
        against that converged reference. A ``final`` of None is a final table
        the gym could not parse back: the model side scores as a failed
        evaluation (``ok`` False, total -1), the other two are still computed.
        """
        scale = row_limit_scale(row)
        ref0 = self._measure(row.design, efl, limits, limit_scale=scale)
        ref, _ = self._polished(row.design, ref0, efl, limits, scale)
        totals = {}
        oks = [ref.ok]
        for name, design in (
            ("ref", row.design),
            ("baseline", start),
            ("model", final),
        ):
            if design is None:
                oks.append(False)
                totals[name] = -1.0
                continue
            m, _ = self._polished(design, ref, efl, limits, scale)
            oks.append(m.ok)
            totals[name] = score(m, ref, efl, self.scfg)["total"] if m.ok else -1.0
        gap = max(totals["ref"] - totals["baseline"], 1e-6)
        return {
            "closed": (totals["model"] - totals["baseline"]) / gap,
            "ref_total": totals["ref"],
            "baseline_total": totals["baseline"],
            "model_total": totals["model"],
            "ok": all(oks),
        }

    @staticmethod
    def _parse_final(row: PatentRow, text: str) -> Design | None:
        """A logged final table as a design.

        The logged table is the gym's own output and keeps the patent's
        glasses. It is rounded to the table's 6 decimals, so the live converged
        score parses its final design the same way (``converged_score``) and
        both start from identical geometry. A table that does not parse back
        (a glass thickness that rounds to 0, say) gives None: the converged
        score then treats the model as a failed evaluation.
        """
        try:
            return parse_table(
                text,
                row.design.spec,
                row.design.object_medium,
                check_glass_map=False,
                allowed_glasses=_task_glasses(row),
                image_medium=row.design.image_medium,
            )
        except TableError:
            log.debug("final table does not parse back", exc_info=True)
            return None

    def converged_score_for(
        self, task_id: str, seed: int, final_table: str | dict[str, Any]
    ) -> dict[str, Any]:
        """Offline ``converged_score`` for a logged fix episode.

        Rebuilds the broken start from (task, seed), so it needs no live
        episode and can run on CPU after the GPU is released.

        Args:
            task_id: The episode's task.
            seed: The episode's seed.
            final_table: The episode's final design, as ``final_table()``
                returned it (a dict or its JSON text).

        Returns:
            The same dictionary as ``converged_score``.
        """
        row = self.tasks[task_id]
        efl = objective_efl(row.design)
        limits = limits_from(row.design, self.scfg)
        ref = self._measure(row.design, efl, limits, limit_scale=row_limit_scale(row))
        ref_total = score(ref, ref, efl, self.scfg)["total"]
        broken, *_ = self._select_start(row, seed, efl, limits, ref, ref_total)
        text = final_table if isinstance(final_table, str) else json.dumps(final_table)
        final = self._parse_final(row, text)
        return self._converged(row, efl, limits, broken, final)

    def converged_score(self) -> dict[str, Any]:
        """Evaluation only: the fix result with both sides fully polished.

        The training reward gives the no-edit baseline the same number of
        short optimizations as the model's episode. This check removes
        optimizer time from the comparison altogether: the reference, the
        unedited broken start and the model's final design are each polished
        by chained short runs until the score stops improving (at most
        ``converged_runs``), under the task's limits, and the
        gap closed is computed from those. What survives is the effect of the
        model's decisions alone. It is slow, so it is never part of the
        reward.

        Returns:
            ``closed`` (fraction of the gap closed, converged), the three
            totals, and ``ok`` (False when any side failed to trace).

        Raises:
            RuntimeError: Without a fix episode that has run a round.
        """
        ep = self._ep
        if ep is None or ep.mode != "fix" or ep.start is None or ep.n_opt == 0:
            raise RuntimeError("converged_score needs a fix episode after a round")
        # Round-trip through the logged table, as the offline path parses it.
        final = self._parse_final(ep.row, json.dumps(self.final_table()))
        return self._converged(ep.row, ep.target_efl, ep.limits, ep.start, final)

    def render(self, path: str | Path) -> None:
        """Save the current design beside the reference lens as a PNG.

        Args:
            path: Output PNG path.
        """
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        ep = self._ep
        if ep is None or ep.base is None:
            raise RuntimeError("nothing to render")
        fig, axes = plt.subplots(2, 1, figsize=(10, 8))
        for ax, design, title in (
            (axes[0], ep.base, f"model ({ep.mode}, round {ep.round})"),
            (axes[1], ep.ref.design, f"reference {ep.row.id}"),
        ):
            to_optic(design).draw(ax=ax, show=False, title=title)
        fig.tight_layout()
        fig.savefig(path, dpi=110)
        plt.close(fig)


def split_tasks(
    rows: list[PatentRow], test_fraction: float = 0.2
) -> dict[str, list[str]]:
    """Split task ids by patent family, so no family is in both halves.

    Args:
        rows: The tasks.
        test_fraction: Share of families held out.

    Returns:
        ``{"train": [...], "test": [...]}`` task ids.
    """
    out: dict[str, list[str]] = {"train": [], "test": []}
    for row in rows:
        h = int(hashlib.sha256(row.family_id.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        out["test" if h < test_fraction else "train"].append(row.id)
    return out
