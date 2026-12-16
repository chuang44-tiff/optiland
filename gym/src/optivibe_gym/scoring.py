"""Score a design against a reference lens: optimize briefly, then measure.

Every design, the model's and the reference alike, gets the same short
optimization before it is measured, so scores reflect the starting point the
model chose rather than numeric polish. Weights live in ``ScoreConfig``
because the reward is still being tuned.
"""

from __future__ import annotations

import contextlib
import difflib
import logging
import math
import signal
import threading
import warnings
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from optiland.optimization import LeastSquares, OptimizationProblem
from optivibe_gym.to_optiland import (
    FIELD_POINTS,
    scalar,
    set_clear_apertures,
    to_optic,
    unaimable_chief_field,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from optivibe_gym.design import Design

CROWN_ABBE = 50.0
log = logging.getLogger(__name__)


@dataclass
class ScoreConfig:
    """Knobs for scoring.

    Attributes:
        opt_iters: Iteration budget of the short optimization (Jacobian
            evaluations, the owner's "20 steps").
        opt_evals: Safety cap on function evaluations; None means
            ``10 * opt_iters``.
        opt_timeout_s: Hang guard for one ``measure``, in wall-clock seconds
            (15 minutes). When it fires ``measure`` raises ``MeasureHang``;
            it is never a score. Not part of ``measure_key``.
        rings: Pupil rings for wavefront sampling when measuring.
        opt_rings: Pupil rings while optimizing (fewer is faster).
        efl_weight: Weight of the EFL target during optimization, per
            0.1 percent of EFL error, so it holds whatever the lens scale and
            however large the wavefront residuals are.
        efl_tol: Relative EFL error allowed before the gate penalty starts.
        bfd_frac: Image clearance kept during optimization, as a fraction of
            the reference lens's own back focal distance.
        track_frac: Total track allowed during optimization, as a multiple of
            the reference lens's own track; None means no track limit.
        glass_t_floor: Thinnest glass the optimizer may make, in lens units;
            lowered to half the reference's thinnest glass for lenses printed
            at a small scale, and never above a glass's starting value.
        vary_glass_thickness: Whether glass thicknesses are variables; False
            varies only radii and air gaps (the faster smoke-test setting).
        w_agreement: Weight of the agreement with the patent lens
            (``agreement_score``).
        w_principles: Weight of the design-principle checks.
        w_performance: Weight of the wavefront performance term.
        w_aoi: Weight of the AOI-load term (rim angles of incidence relative
            to the patent); 0 switches the term and its computation off.
        w_sensitivity: Weight of the tolerance-sensitivity term; 0 switches
            the term and its computation off.
        aoi_span: AOI RMS, as a multiple of the patent's, at which the AOI
            term reaches 0 (1 at equal, linear in log).
        sens_span: Sensitivity RSS, as a multiple of the patent's, at which
            the sensitivity term reaches 0.
        edge_limits: Hold the rim thickness of every glass and internal air
            gap at >= 0 during optimization; off by
            default for run 4 (the measurement logs it either
            way). Part of the polish, so it is in the cache key.
        clear_apertures: Measure each polished design's wavefront with its rays
            clipped to its real clear apertures (``raydata.clear_apertures``,
            derived from that polished design), and take the edge-thickness
            apertures from the same rule. Off by default: scores are then
            exactly as before.
        vignetting: Pupil fraction of the full-field rim rays that set the
            clear apertures, in (0, 1]; 1.0 is the unvignetted rim. Read only
            when ``clear_apertures`` is on.
        w_transmit: Weight of the transmitted-fraction penalty: with
            ``clear_apertures`` on, a model that transmits a smaller share of
            the pupil than the reference loses ``w_transmit`` times the
            relative shortfall. Clipping the worst outer rays would otherwise
            lower the (renormalised) wavefront error for free. Unused when
            ``clear_apertures`` is off.
        vary_asphere: Also vary the aspheric coefficients each surface already
            has (the orders in its ``asph``), never a new order. A surface
            whose printed conic is not 0 also varies its conic, with A4 held
            (both are r^4); a printed conic of 0 is never varied. In the
            cache key only when True, so a config that leaves it off keeps
            its old key.
        edge_own_rim: Measure and constrain each rim thickness with every face
            at its own clear rim (a flat land carries it outward) instead of
            both faces at the larger of the two rims, where the smaller face
            may not exist (its sag is nan). In the cache key only when True.
        edge_min_glass: Least rim thickness of a glass element the polish
            holds, in lens units (0.0 is the old ">= 0"). In the cache key
            only when not 0.0.
        edge_min_air: Least rim thickness of an internal air gap the polish
            holds. In the cache key only when not 0.0.
        center_min_air: Least centre thickness of an internal air gap: each
            air thickness variable may not go below it (a gap that starts
            lower may stay but not shrink). The image distance is not an
            internal gap and is not limited. In the cache key only when not
            0.0.
    """

    opt_iters: int = 20
    opt_evals: int | None = None
    opt_timeout_s: float = 900.0
    rings: int = 6
    opt_rings: int = 6
    efl_weight: float = 10.0
    efl_tol: float = 0.02
    bfd_frac: float = 0.95
    track_frac: float | None = 1.10
    glass_t_floor: float = 0.3
    vary_glass_thickness: bool = True
    w_agreement: float = 0.35
    w_principles: float = 0.15
    w_performance: float = 0.50
    w_aoi: float = 0.0
    w_sensitivity: float = 0.0
    aoi_span: float = 2.0
    sens_span: float = 4.0
    edge_limits: bool = False
    clear_apertures: bool = False
    vignetting: float = 1.0
    w_transmit: float = 1.0
    vary_asphere: bool = False
    edge_own_rim: bool = False
    edge_min_glass: float = 0.0
    edge_min_air: float = 0.0
    center_min_air: float = 0.0

    @classmethod
    def smoke(cls) -> ScoreConfig:
        """The faster settings approved for smoke tests only."""
        return cls(vary_glass_thickness=False, opt_rings=4)


@dataclass
class Measurement:
    """What one optimized design measures.

    Attributes:
        design: The design after the short optimization.
        wfe_waves: RMS wavefront per (field, wavelength), in waves.
        wfe_total: Root-mean-square of ``wfe_waves``.
        efl: Paraxial EFL of the lens surfaces.
        achromat: |sum(phi/V)| / |sum(phi)| over the glass elements.
        petzval: |SIV| Seidel sum.
        seidel_peak: Largest |coefficient| on any surface, SI to SV.
        min_edge_glass: Thinnest glass at the clear rim (mm), nan if unknown.
        min_edge_air: Thinnest internal air gap at the clear rim (mm); nan
            when the lens has no internal air gap or the rim trace failed.
        min_center_glass: Thinnest glass on axis (mm).
        min_center_air: Thinnest internal air gap on axis (mm); nan when
            the lens has none.
        transmitted_frac: Share of the pupil samples (all fields and
            wavelengths) that carry a finite ray with intensity > 0; a
            diagnostic with ``clear_apertures`` off (rays that miss), and the
            basis of the transmit penalty with it on. nan if not measurable.
        ok: False when tracing failed.
        issue: Failure code when ``ok`` is False.
        error: Exception class name behind a failure, so a gym or install
            bug shows on the dashboard instead of passing as a bad design.
    """

    design: Design
    wfe_waves: list[float] = field(default_factory=list)
    wfe_total: float = math.inf
    efl: float = math.nan
    achromat: float = math.nan
    petzval: float = math.nan
    seidel_peak: float = math.nan
    ok: bool = True
    issue: str | None = None
    error: str | None = None
    min_edge_glass: float = math.nan
    min_edge_air: float = math.nan
    min_center_glass: float = math.nan
    min_center_air: float = math.nan
    transmitted_frac: float = math.nan


# The AOI and sensitivity terms are computed from a polished design inside
# ``score`` (memoized), so their weights and spans never change what
# ``measure`` returns and a polished lens survives changing them.
SCORE_ONLY_FIELDS = frozenset(
    {
        "efl_tol",
        "w_agreement",
        "w_principles",
        "w_performance",
        "w_aoi",
        "w_sensitivity",
        "aoi_span",
        "sens_span",
        "w_transmit",
    }
)


LEGACY_TIMEOUT_KEY = 120.0


def measure_key(cfg: ScoreConfig) -> str:
    """The part of a score config that changes what ``measure`` returns.

    Weights and the EFL tolerance only combine measurements into a score, so
    they are left out: a polished lens stays reusable when they change.
    ``opt_timeout_s`` is a hang guard: it never changes what a finished
    measurement returns. It is written into the key as the fixed value
    ``LEGACY_TIMEOUT_KEY`` (the old default) so every key built before the
    guard changed stays valid.

    Args:
        cfg: Scoring configuration.

    Returns:
        A stable text key.
    """
    from dataclasses import fields

    return repr(
        tuple(
            (
                f.name,
                LEGACY_TIMEOUT_KEY
                if f.name == "opt_timeout_s"
                else getattr(cfg, f.name),
            )
            for f in fields(cfg)
            if f.name not in SCORE_ONLY_FIELDS
            # Off is the old behaviour: leave it out so old keys stay valid.
            and not (f.name == "vary_asphere" and not cfg.vary_asphere)
            and not (f.name == "edge_own_rim" and not cfg.edge_own_rim)
            and not (f.name == "edge_min_glass" and cfg.edge_min_glass == 0.0)
            and not (f.name == "edge_min_air" and cfg.edge_min_air == 0.0)
            and not (f.name == "center_min_air" and cfg.center_min_air == 0.0)
            and not (f.name == "conic_surfaces" and cfg.conic_surfaces is None)
            and not (f.name == "held_gaps" and not cfg.held_gaps)
        )
    )


class MeasureHang(RuntimeError):
    """``measure`` ran past ``ScoreConfig.opt_timeout_s`` (the hang guard).

    A hang is a fact about the load or a stuck optimizer, never about the
    design, so it is raised and never becomes a score.
    """


class _Timeout(BaseException):
    """Raised by the alarm when an optimization runs too long.

    A ``BaseException`` so that a callee's ``except Exception`` (optiland's
    least-squares, the chief-ray trace) cannot swallow the one-shot alarm.
    """


@contextlib.contextmanager
def time_limit(seconds: float) -> Iterator[None]:
    """Raise ``_Timeout`` after ``seconds``.

    The alarm only works in a process's main thread. Elsewhere it is skipped
    and the iteration and evaluation caps are the only limits.

    Args:
        seconds: The limit; zero or less disables it.

    Yields:
        Nothing; the body runs under the alarm.
    """
    in_main = threading.current_thread() is threading.main_thread()
    if seconds <= 0 or not hasattr(signal, "setitimer") or not in_main:
        yield
        return

    def _raise(signum: int, frame: Any) -> None:
        raise _Timeout

    old = signal.signal(signal.SIGALRM, _raise)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


@dataclass(frozen=True)
class Limits:
    """Mechanical limits of one lens, held while the optimizer runs.

    They come from the reference (patent) lens of the task, so every lens gets
    its own: the same limits apply to the no-edit baseline and to every
    design the model proposes for that task.

    Attributes:
        bfd_min: Smallest back focal distance (image clearance); None when the
            lens has no image at a finite distance.
        track_max: Largest total track, first lens surface to image (to the
            last lens surface for afocal-output lenses).
        glass_t_min: Thinnest glass the optimizer may make.
    """

    bfd_min: float | None
    track_max: float | None
    glass_t_min: float


def _track(design: Design) -> float:
    """First lens surface to image; to the last surface for afocal output."""
    surfaces = (
        design.surfaces[:-1] if design.spec.image_at_infinity else design.surfaces
    )
    return sum(s.thickness for s in surfaces)


def limits_from(reference: Design, cfg: ScoreConfig) -> Limits:
    """The mechanical limits a task's reference lens sets.

    Args:
        reference: The task's reference lens.
        cfg: Scoring configuration (the fractions).

    Returns:
        The limits held while optimizing any design for this task.
    """
    glass = [s.thickness for s in reference.surfaces if s.glass is not None]
    t_min = min([cfg.glass_t_floor] + [0.5 * t for t in glass if t > 0])
    bfd = reference.surfaces[-1].thickness
    finite = not reference.spec.image_at_infinity and math.isfinite(bfd) and bfd > 0
    track = _track(reference)
    return Limits(
        bfd_min=cfg.bfd_frac * bfd if finite else None,
        track_max=(
            cfg.track_frac * track if cfg.track_frac is not None and track > 0 else None
        ),
        glass_t_min=t_min,
    )


def _range_track(optic: Any, start: int, end: int) -> float:
    """Sum of thicknesses from surface ``start`` through ``end``."""
    return sum(scalar(optic.surfaces.get_thickness(i)) for i in range(start, end + 1))


def _thickness(optic: Any, surface: int) -> float:
    """Thickness after one surface."""
    return scalar(optic.surfaces.get_thickness(surface))


def _edge_own_rim(optic: Any, surface_number: int) -> Any:
    """Rim thickness of the gap after a surface, each face at its own rim.

    ``t - sag_k(h_k) + sag_k+1(h_k+1)``, with ``h`` each face's own
    semi-aperture: the flat land outside a face's clear aperture carries the
    face outward. nan when a face has no sag at its own rim.
    """
    import optiland.backend as be

    s1 = optic.surfaces[surface_number]
    s2 = optic.surfaces[surface_number + 1]
    sag1 = s1.geometry.sag(y=be.array(s1.semi_aperture))
    sag2 = s2.geometry.sag(y=be.array(s2.semi_aperture))
    thickness = optic.surfaces.get_thickness(surface_number)
    return be.ravel(thickness - sag1 + sag2)[0]


def _register_operands() -> None:
    """Add the gym's limit operands to optiland's registry, once."""
    from optiland.optimization.operand.operand import operand_registry

    for name, func in (
        ("optivibe_track", _range_track),
        ("optivibe_thickness", _thickness),
        ("optivibe_edge_own_rim", _edge_own_rim),
    ):
        if name not in operand_registry:
            operand_registry.register(name, func)


def _lens_range(design: Design) -> tuple[int, int]:
    """Optiland indices of the first and last lens surfaces."""
    first = max(len(design.object_medium), 1)
    return first, first + len(design.surfaces) - 1


def _wfe(optic, rings: int) -> list[float]:
    """RMS wavefront (waves) at each field point and wavelength."""
    from optiland.optimization.operand.image_quality import ImageQualityOperand

    out = []
    for hy in FIELD_POINTS:
        for wl in optic.wavelengths.get_wavelengths():
            value = scalar(ImageQualityOperand.rms_wavefront(optic, 0.0, hy, rings, wl))
            out.append(value)
    return out


def _transmitted_fraction(optic, rings: int) -> float:
    """Share of pupil samples with a finite ray of intensity > 0.

    Sampled exactly as ``_wfe`` does (gaussian quadrature, ``rings``, every
    field point and wavelength), counting samples, not weights. Rays that miss
    a surface or are clipped by an aperture are lost; ``_wfe`` drops them and
    renormalises over the survivors.

    Args:
        optic: The optic (with its apertures, if any).
        rings: Pupil rings, as for ``_wfe``.

    Returns:
        The fraction in [0, 1].
    """
    import numpy as np

    from optiland.distribution import GaussianQuadrature
    from optiland.wavefront import Wavefront

    kept = total = 0
    for hy in FIELD_POINTS:
        for wl in optic.wavelengths.get_wavelengths():
            dist = GaussianQuadrature()
            dist.generate_points(rings)
            data = Wavefront(optic, [(0.0, hy)], [wl], rings, dist).get_data(
                (0.0, hy), wl
            )
            inten = np.asarray(data.intensity, dtype=float)
            kept += int((np.isfinite(inten) & (inten > 0)).sum())
            total += inten.size
    return kept / total if total else math.nan


def _edge_pairs(design: Design) -> list[tuple[str, int]]:
    """The gaps whose rim thickness is held and logged.

    Args:
        design: The design.

    Returns:
        ``("glass" | "air", optic surface index)`` for every glass element and
        every internal air gap: each lens surface but the last (the last one's
        thickness is the image distance, not a gap between two surfaces).
    """
    first, _ = _lens_range(design)
    return [
        ("glass" if s.glass is not None else "air", first + j)
        for j, s in enumerate(design.surfaces[:-1])
    ]


def _set_rim_apertures(
    optic: Any, design: Design, cfg: ScoreConfig | None = None
) -> bool:
    """Set each lens surface's semi-aperture from real rim rays.

    With ``cfg.clear_apertures`` the values are ``clear_apertures`` at
    ``cfg.vignetting``; otherwise the unvignetted ``rim_heights``. Only the
    recorded number is set here, never a clipping aperture.

    The values are what optiland's ``edge_thickness`` operand reads. They stay
    as set through a polish: optiland only re-derives them from paraxial rays
    for chebyshev, zernike and forbes surfaces, which the gym never builds.

    Args:
        optic: The optic built from ``design``.
        design: The design.
        cfg: Scoring configuration; None means the unvignetted rim.

    Returns:
        False (and nothing is set) when a rim ray fails to trace.
    """
    from optivibe_gym.raydata import clear_apertures, rim_heights

    first, last = _lens_range(design)
    try:
        if cfg is not None and cfg.clear_apertures:
            heights = [math.nan] * first + [
                math.nan if h is None else h
                for h in clear_apertures(design, cfg.vignetting, optic)
            ]
        else:
            heights = rim_heights(optic)
    except _Timeout:
        raise
    except Exception:  # noqa: BLE001 - no rim data means no edge operands
        log.debug("rim trace failed", exc_info=True)
        return False
    span = heights[first : last + 1]
    if len(span) != last - first + 1 or not all(
        math.isfinite(h) and h > 0 for h in span
    ):
        return False
    for k, h in zip(range(first, last + 1), span, strict=True):
        optic.surfaces[k].set_semi_aperture(r_max=h)
    return True


def _rim_apertures(optic: Any, design: Design, cfg: ScoreConfig | None) -> bool:
    """``_set_rim_apertures``, with the config only when clear apertures are on.

    With the flag off the call is exactly the old two-argument one.
    """
    if cfg is not None and cfg.clear_apertures:
        return _set_rim_apertures(optic, design, cfg)
    return _set_rim_apertures(optic, design)


def edge_thicknesses(
    design: Design, cfg: ScoreConfig | None = None
) -> dict[str, float]:
    """Rim and centre thickness of a design's glasses and internal air gaps.

    Rim thickness is optiland's ``edge_thickness`` operand at the clear
    semi-apertures of the real rim rays (``_set_rim_apertures``); with
    ``cfg.edge_own_rim``, each face is taken at its own rim instead.

    Args:
        design: The design to measure.
        cfg: Scoring configuration; with ``clear_apertures`` on, the rim is the
            clear aperture at ``cfg.vignetting``.

    Returns:
        ``min_edge_glass``, ``min_edge_air``, ``min_center_glass`` and
        ``min_center_air`` (lens units); nan where the lens has no such gap or
        the rim rays failed to trace.
    """
    from optiland.optimization.operand.lens import LensOperand

    pairs = _edge_pairs(design)
    first, _ = _lens_range(design)
    out = {
        "min_edge_glass": math.nan,
        "min_edge_air": math.nan,
        "min_center_glass": math.nan,
        "min_center_air": math.nan,
    }
    centres: dict[str, list[float]] = {"glass": [], "air": []}
    for kind, k in pairs:
        centres[kind].append(design.surfaces[k - first].thickness)
    for kind, values in centres.items():
        if values:
            out[f"min_center_{kind}"] = min(values)
    try:
        optic = to_optic(design)
        if not _rim_apertures(optic, design, cfg):
            return out
        edges: dict[str, list[float]] = {"glass": [], "air": []}
        for kind, k in pairs:
            if cfg is not None and cfg.edge_own_rim:
                edges[kind].append(scalar(_edge_own_rim(optic, k)))
            else:
                edges[kind].append(scalar(LensOperand.edge_thickness(optic, k)))
    except _Timeout:
        raise
    except Exception:  # noqa: BLE001 - a rim that cannot be measured is just unknown
        log.debug("edge thickness failed", exc_info=True)
        return out
    for kind, values in edges.items():
        # One unknown edge makes the minimum of its kind unknown.
        if values:
            out[f"min_edge_{kind}"] = (
                math.nan if any(math.isnan(v) for v in values) else min(values)
            )
    return out


def _edge_ops_installable(design: Design, cfg: ScoreConfig | None = None) -> bool:
    """Whether ``_build_problem`` would install edge operands for ``design``.

    Used to decide if a failed polish may be retried without them: only a
    polish that really carried edge operands can have been hurt by them.
    Never raises, except the alarm's ``_Timeout``.
    """
    try:
        return bool(_edge_pairs(design)) and _rim_apertures(
            to_optic(design), design, cfg
        )
    except _Timeout:
        raise
    except Exception:  # noqa: BLE001 - no usable rim means no operands
        return False


def _asph_index(asph: dict[int, float], power: int) -> int:
    """Index of the ``power`` term in optiland's coefficient list.

    Matches ``to_optiland``: odd-asphere lists start at r^1, even ones at r^2.
    """
    return power - 1 if any(p % 2 for p in asph) else power // 2 - 1


def _asph_heights(optic: Any, design: Design, cfg: ScoreConfig) -> list[float]:
    """Semi-aperture per lens surface, to scale the aspheric variables.

    The vignetted clear aperture when ``cfg.clear_apertures`` is on, else the
    unvignetted rim; a surface whose rim is unknown falls back to its printed
    semi-diameter, then to a fraction of its radius, then to 1.
    """
    from optivibe_gym.raydata import clear_apertures, rim_heights

    first, _ = _lens_range(design)
    try:
        if cfg.clear_apertures:
            heights = list(clear_apertures(design, cfg.vignetting, optic))
        else:
            heights = list(rim_heights(optic))[first:]
    except _Timeout:
        raise
    except Exception:  # noqa: BLE001 - fall back per surface below
        heights = []
    out = []
    for k, s in enumerate(design.surfaces):
        h = heights[k] if k < len(heights) else None
        if h is None or not math.isfinite(h) or h <= 0:
            h = s.semi_diameter or (
                0.3 * abs(s.radius) if math.isfinite(s.radius) else 1.0
            )
        out.append(float(h) if h and h > 0 else 1.0)
    return out


@dataclass
class PolishConfig(ScoreConfig):
    """A ``ScoreConfig`` that also fixes which surfaces vary their conic.

    A subclass, so the fields of ``ScoreConfig`` (and their pinned order) are
    untouched.

    Attributes:
        conic_surfaces: Indices (into ``design.surfaces``) of the surfaces that
            vary their conic, with every existing term below r^6 held. None
            (the default) takes them from the design passed in (printed
            conic != 0). Stabilise passes the printed lens's set for every
            round, so a conic that reached 0 is still varied. In the cache key
            only when set.
        held_gaps: Indices (into ``design.surfaces``) of the surfaces whose
            thickness is not varied (held at its start). In the cache key
            only when set.
    """

    conic_surfaces: tuple[int, ...] | None = None
    held_gaps: tuple[int, ...] = ()


def _conic_set(design: Design, cfg: ScoreConfig) -> frozenset[int]:
    """Indices of the surfaces whose conic is varied (see ``PolishConfig``)."""
    fixed = getattr(cfg, "conic_surfaces", None)
    if fixed is not None:
        return frozenset(fixed)
    return frozenset(
        k
        for k, s in enumerate(design.surfaces)
        if s.conic != 0 and math.isfinite(s.radius)
    )


def variable_kinds(
    design: Design, target_efl: float, cfg: ScoreConfig, limits: Limits
) -> list[str]:
    """The kinds of variable ``optimize`` installs for ``design``.

    Read from the optimization problem itself, in the order ``radius``,
    ``thickness``, ``asphere`` (aspheric coefficients), ``conic``.

    Args:
        design: The design to optimize.
        target_efl: EFL to hold.
        cfg: Scoring configuration.
        limits: Mechanical limits.

    Returns:
        The kinds present among the problem's variables.
    """
    problem, _ = _build_problem(design, target_efl, cfg, limits, cfg.edge_limits)
    present = {v.type for v in problem.variables}
    names = (
        ("radius", "radius"),
        ("thickness", "thickness"),
        ("asphere_coeff", "asphere"),
        ("conic", "conic"),
    )
    return [label for kind, label in names if kind in present]


def _build_problem(
    design: Design,
    target_efl: float,
    cfg: ScoreConfig,
    limits: Limits,
    edge_ops: bool = True,
) -> tuple[OptimizationProblem, Any]:
    """The optimization problem and its optic for one design.

    Variables: every radius, every air gap (>= 0) and, unless switched off,
    every glass thickness (>= the thinnest glass) and, with
    ``cfg.vary_asphere``, every aspheric order a surface already has and, on a
    surface with a printed conic k != 0, k itself with A4 held (never a k of
    0). Operands: EFL, image clearance, total track (when limited), rim
    thickness >= 0 of every glass and internal air gap, and the wavefront at
    every field and wavelength. ``cfg.edge_min_glass`` / ``cfg.edge_min_air``
    raise the rim floors, and ``cfg.center_min_air`` floors each internal air
    gap's thickness variable at ``min(center_min_air, its start)``.
    """
    _register_operands()
    optic = to_optic(design)
    first, last = _lens_range(design)
    problem = OptimizationProblem()
    air_gaps = {k for kind, k in _edge_pairs(design) if kind == "air"}
    for k, s in enumerate(design.surfaces):
        idx = first + k
        if math.isfinite(s.radius):
            problem.add_variable(optic, "radius", surface_number=idx)
        is_glass = s.glass is not None
        if k in getattr(cfg, "held_gaps", ()):
            continue
        if is_glass and not cfg.vary_glass_thickness:
            continue
        if is_glass:
            lo = min(limits.glass_t_min, s.thickness)
        elif idx in air_gaps and cfg.center_min_air > 0.0:
            lo = min(cfg.center_min_air, s.thickness)
        else:
            lo = 0.0
        problem.add_variable(
            optic,
            "thickness",
            surface_number=idx,
            min_val=lo,
            max_val=max(2.0 * s.thickness, s.thickness + 20.0),
        )
    if cfg.vary_asphere:
        from optiland.optimization.scaling.linear import LinearScaler

        heights = _asph_heights(optic, design, cfg)
        conics = _conic_set(design, cfg)
        for k, s in enumerate(design.surfaces):
            h = heights[k]
            if k in conics and math.isfinite(s.radius):
                # k and A4 are both r^4: with a printed k the conic is varied
                # and every term below r^6 (A3, A4, A5) is held. A printed k
                # of 0 is never varied.
                problem.add_variable(
                    optic,
                    "conic",
                    surface_number=first + k,
                    scaler=LinearScaler(factor=h**4 / (8.0 * abs(s.radius) ** 3)),
                )
            for power in s.asph:
                if k in conics and power < 6:
                    continue
                # Scaled so the variable is the term's sag at the rim (mm): the
                # default factor (10 ** (4 + 2 * index)) freezes the polish.
                problem.add_variable(
                    optic,
                    "asphere_coeff",
                    surface_number=first + k,
                    coeff_number=_asph_index(s.asph, power),
                    scaler=LinearScaler(factor=h**power),
                )
    # f2_range scales with the index of the medium after the last lens (an
    # objective traced from the infinity side ends in its immersion liquid):
    # the lens's focal length 1/phi is that range value divided by the index.
    n_after = scalar(optic.surfaces[last].material_post.n(optic.primary_wavelength))
    problem.add_operand(
        "f2_range",
        target=target_efl * n_after,
        weight=cfg.efl_weight * 1000.0 / abs(target_efl),
        input_data={"optic": optic, "start": first, "end": last},
    )
    if limits.bfd_min is not None:
        problem.add_operand(
            "optivibe_thickness",
            min_val=limits.bfd_min,
            weight=cfg.efl_weight * 1000.0 / limits.bfd_min,
            input_data={"optic": optic, "surface": last},
        )
    if limits.track_max is not None:
        end = last - 1 if design.spec.image_at_infinity else last
        problem.add_operand(
            "optivibe_track",
            max_val=limits.track_max,
            weight=cfg.efl_weight * 1000.0 / limits.track_max,
            input_data={"optic": optic, "start": first, "end": end},
        )
    if edge_ops and _rim_apertures(optic, design, cfg):
        edge_weight = cfg.efl_weight * 1000.0 / max(_track(design), 1e-9)
        for kind, k in _edge_pairs(design):
            problem.add_operand(
                "optivibe_edge_own_rim" if cfg.edge_own_rim else "edge_thickness",
                min_val=cfg.edge_min_glass if kind == "glass" else cfg.edge_min_air,
                weight=edge_weight,
                input_data={"optic": optic, "surface_number": k},
            )
    for hy in FIELD_POINTS:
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
                    "num_rays": cfg.opt_rings,
                },
            )
    return problem, optic


def optimize(
    design: Design,
    target_efl: float,
    cfg: ScoreConfig,
    limits: Limits | None = None,
    edge_ops: bool | None = None,
) -> Design:
    """Run the short, fixed-budget optimization.

    Args:
        design: The starting design; it is not modified.
        target_efl: EFL to hold during optimization.
        cfg: Scoring configuration.
        limits: Mechanical limits of the task's lens (image clearance, total
            track, thinnest glass); None takes them from ``design`` itself.
        edge_ops: Hold the rim thickness of every glass and air gap at >= 0;
            None takes ``cfg.edge_limits``.

    Returns:
        The optimized design (radii and thicknesses updated).
    """
    if limits is None:
        limits = limits_from(design, cfg)
    if edge_ops is None:
        edge_ops = cfg.edge_limits
    problem, optic = _build_problem(design, target_efl, cfg, limits, edge_ops)
    first, _ = _lens_range(design)
    iterations = 0

    def stop_after_budget(*_: Any, **__: Any) -> None:
        nonlocal iterations
        iterations += 1
        if iterations >= cfg.opt_iters:
            raise StopIteration

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        LeastSquares(problem).optimize(
            maxiter=cfg.opt_evals or 10 * cfg.opt_iters,
            method_choice="trf",
            tol=1e-12,
            callback=stop_after_budget,
        )
    surfaces = []
    conics = _conic_set(design, cfg)
    for k, s in enumerate(design.surfaces):
        idx = first + k
        geom = optic.surfaces[idx].geometry
        radius = scalar(geom.radius) if math.isfinite(s.radius) else s.radius
        thickness = scalar(optic.surfaces.get_thickness(idx))
        changes: dict[str, Any] = {"radius": radius, "thickness": thickness}
        if cfg.vary_asphere and k in conics and math.isfinite(s.radius):
            changes["conic"] = scalar(geom.k)
        if cfg.vary_asphere and s.asph:
            coeffs = geom.coefficients
            changes["asph"] = {
                p: scalar(coeffs[_asph_index(s.asph, p)]) for p in s.asph
            }
        surfaces.append(replace(s, **changes))
    return replace(design, surfaces=surfaces, flags=list(design.flags))


def element_powers(design: Design) -> list[tuple[float, float]]:
    """Thin-lens power and Abbe number of each glass layer.

    Args:
        design: The design.

    Returns:
        ``(phi, V)`` per glass, with phi = (n - 1)(1/R1 - 1/R2).
    """
    out = []
    for i, s in enumerate(design.surfaces[:-1]):
        if s.glass is None:
            continue
        r2 = design.surfaces[i + 1].radius
        phi = (s.glass.n - 1.0) * (1.0 / s.radius - 1.0 / r2)
        out.append((phi, s.glass.v))
    return out


def measure(
    design: Design,
    target_efl: float,
    cfg: ScoreConfig,
    limits: Limits | None = None,
) -> Measurement:
    """Optimize a design briefly, then measure it.

    Args:
        design: The design to measure.
        target_efl: EFL held during the optimization.
        cfg: Scoring configuration.
        limits: Mechanical limits of the task's lens; None takes them from
            ``design`` itself.

    Returns:
        The measurement; ``ok`` is False if tracing failed.

    Raises:
        MeasureHang: The measurement ran past ``cfg.opt_timeout_s``.
    """
    try:
        # One time budget for the whole measurement, retry included.
        with time_limit(cfg.opt_timeout_s):
            return _measure_body(design, target_efl, cfg, limits)
    except _Timeout:
        raise MeasureHang(
            f"measure ran past opt_timeout_s={cfg.opt_timeout_s:g} s"
        ) from None


def _measure_body(
    design: Design, target_efl: float, cfg: ScoreConfig, limits: Limits | None
) -> Measurement:
    """``measure`` without its time limit (the caller holds the alarm)."""
    # The rim-thickness operands can steer a polish to a state that does not
    # trace; a lens that traces without them is never failed because of them.
    # Only a polish that really carried edge operands is retried without them.
    from optivibe_gym.raydata import clear_apertures

    for edge_ops in (True, False) if cfg.edge_limits else (False,):
        try:
            opt = optimize(design, target_efl, cfg, limits, edge_ops)
            optic = to_optic(opt)
            bad_hy = unaimable_chief_field(optic)
            if bad_hy is not None:
                # No real beam at this field: the lens is not traceable.
                raise ValueError(f"chief ray cannot be aimed at field {bad_hy:g}")
            if cfg.clear_apertures:
                # Apertures of the polished lens itself: the polish changed it.
                set_clear_apertures(
                    optic, opt, clear_apertures(opt, cfg.vignetting, optic)
                )
            wfe = _wfe(optic, cfg.rings)
        except _Timeout:
            raise
        except Exception as exc:  # noqa: BLE001 - a failed trace is a failed design
            log.debug("measure failed", exc_info=True)
            if edge_ops and _edge_ops_installable(design, cfg):
                continue
            return Measurement(
                design=design, ok=False, issue="trace_failed", error=type(exc).__name__
            )
        if wfe and all(math.isfinite(w) for w in wfe):
            break
        if not (edge_ops and _edge_ops_installable(design, cfg)):
            return Measurement(design=opt, ok=False, issue="trace_failed")
    from optivibe_gym.to_optiland import objective_efl

    try:
        transmitted = _transmitted_fraction(optic, cfg.rings)
    except _Timeout:
        raise
    except Exception:  # noqa: BLE001 - a diagnostic never fails a measurement
        log.debug("transmitted fraction failed", exc_info=True)
        transmitted = math.nan
    powers = element_powers(opt)
    total = sum(p for p, _ in powers)
    achromat = abs(sum(p / v for p, v in powers)) / abs(total) if total else math.inf
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        seidel = optic.aberrations.seidels_per_surface()
    peak = scalar(abs(seidel).max())
    petzval = abs(scalar(seidel[3].sum()))
    return Measurement(
        design=opt,
        **edge_thicknesses(opt, cfg),
        wfe_waves=wfe,
        wfe_total=math.sqrt(sum(w * w for w in wfe) / len(wfe)),
        efl=objective_efl(opt),
        achromat=achromat,
        petzval=petzval,
        seidel_peak=peak,
        transmitted_frac=transmitted,
    )


def structure_signature(design: Design) -> dict[str, Any]:
    """The structural features compared against the reference lens.

    Args:
        design: The design.

    Returns:
        Power sign pattern, crown/flint pattern, element and cemented counts,
        stop position as a fraction of elements before it, asphere count.
    """
    signs, kinds = [], []
    for phi, v in element_powers(design):
        signs.append("+" if phi > 0 else "-")
        kinds.append("C" if v >= CROWN_ABBE else "F")
    cemented = sum(
        1
        for i, s in enumerate(design.surfaces[:-1])
        if s.glass is not None and design.surfaces[i + 1].glass is not None
    )
    n = len(signs)
    stop = design.stop_index or 0
    before = sum(1 for i, s in enumerate(design.surfaces[:stop]) if s.glass is not None)
    return {
        "signs": "".join(signs),
        "kinds": "".join(kinds),
        "elements": n,
        "cemented": cemented,
        "stop_fraction": before / n if n else 0.0,
        "aspheres": sum(1 for s in design.surfaces if s.asph or s.conic),
    }


def _count_sim(a: float, b: float) -> float:
    """1 when equal, falling with the relative difference."""
    return 1.0 - abs(a - b) / max(a, b, 1.0)


def structure_score(model: Design, ref: Design) -> float:
    """Partial-credit similarity of structure, in [0, 1].

    Args:
        model: The model's design.
        ref: The reference (patent) design.

    Returns:
        Mean of the per-feature similarities.
    """
    a, b = structure_signature(model), structure_signature(ref)
    parts = [
        difflib.SequenceMatcher(None, a["signs"], b["signs"]).ratio(),
        difflib.SequenceMatcher(None, a["kinds"], b["kinds"]).ratio(),
        _count_sim(a["elements"], b["elements"]),
        _count_sim(a["cemented"], b["cemented"]),
        1.0 - abs(a["stop_fraction"] - b["stop_fraction"]),
        _count_sim(a["aspheres"], b["aspheres"]),
    ]
    return sum(parts) / len(parts)


@dataclass(frozen=True)
class _Element:
    """One glass element, in scale-free terms (lengths over the patent's track)."""

    n: float
    v: float
    power: float
    bending: float
    thickness: float
    gap_after: float | None
    cemented_to_next: bool


def _elements(design: Design, scale: float) -> tuple[list[_Element], int]:
    """The glass elements of a design and the number of them before the stop.

    Args:
        design: The design.
        scale: Length unit, normally the patent lens's track length.

    Returns:
        The elements in order, and how many come before the stop surface.
    """
    surfaces = design.surfaces
    out: list[_Element] = []
    stop = design.stop_index
    before_stop = 0
    for i, s in enumerate(surfaces[:-1]):
        if s.glass is None:
            continue
        if stop is not None and i < stop:
            before_stop += 1
        nxt = surfaces[i + 1]
        c1 = 0.0 if math.isinf(s.radius) else 1.0 / s.radius
        c2 = 0.0 if math.isinf(nxt.radius) else 1.0 / nxt.radius
        bending = (c1 + c2) / (c1 - c2) if abs(c1 - c2) > 1e-12 else 0.0
        cemented = nxt.glass is not None
        out.append(
            _Element(
                n=s.glass.n,
                v=s.glass.v,
                power=(s.glass.n - 1.0) * (c1 - c2) * scale,
                bending=max(-10.0, min(10.0, bending)),
                thickness=s.thickness / scale,
                gap_after=None
                if cemented or i + 1 >= len(surfaces) - 1
                else nxt.thickness / scale,
                cemented_to_next=cemented,
            )
        )
    return out, before_stop


def _element_sim(a: _Element, b: _Element) -> float:
    """Similarity of two elements in [0, 1]: glass, power, bending, thickness."""
    glass = math.exp(-(abs(a.n - b.n) / 0.05 + abs(a.v - b.v) / 10.0))
    power = math.exp(-abs(a.power - b.power) / (0.25 * abs(b.power) + 0.2))
    bending = math.exp(-abs(a.bending - b.bending) / 1.0)
    thick = math.exp(-abs(a.thickness - b.thickness) / (0.5 * b.thickness + 0.005))
    return (glass + power + bending + thick) / 4.0


def _align(model: list[_Element], ref: list[_Element]) -> list[tuple[int, int, float]]:
    """Order-preserving element alignment maximising total similarity.

    An extra or missing element is skipped instead of shifting every later
    comparison (Needleman-Wunsch with no gap cost).

    Returns:
        ``(model index, ref index, similarity)`` per matched pair, in order.
    """
    m, r = len(model), len(ref)
    sim = [[_element_sim(model[i], ref[j]) for j in range(r)] for i in range(m)]
    best = [[0.0] * (r + 1) for _ in range(m + 1)]
    for i in range(m - 1, -1, -1):
        for j in range(r - 1, -1, -1):
            best[i][j] = max(
                sim[i][j] + best[i + 1][j + 1], best[i + 1][j], best[i][j + 1]
            )
    pairs, i, j = [], 0, 0
    while i < m and j < r:
        if math.isclose(best[i][j], sim[i][j] + best[i + 1][j + 1]):
            pairs.append((i, j, sim[i][j]))
            i, j = i + 1, j + 1
        elif best[i][j] == best[i + 1][j]:
            i += 1
        else:
            j += 1
    return pairs


AGREEMENT_PARTS = {"elements": 0.45, "cemented": 0.25, "gaps": 0.15, "stop": 0.15}


def agreement_detail(model: Design, ref: Design) -> dict[str, float]:
    """How much a lens agrees with the patent lens, part by part.

    Elements are aligned in order, so an inserted or removed element shifts
    the match rather than breaking every later comparison.

    - ``elements``: summed similarity of matched elements (glass, power,
      bending, thickness) over the larger element count, so unmatched
      elements count against it;
    - ``cemented``: which element pairs are cemented, by position (Jaccard
      over the patent's pairs and the model's pairs mapped through the
      alignment; a cement between unmatched elements counts as extra);
    - ``gaps``: air spaces between consecutive patent elements whose matches
      are also consecutive in the model;
    - ``stop``: whether the stop sits in the same gap.

    Args:
        model: The model's design (normally polished).
        ref: The patent design.

    Returns:
        Each part in [0, 1], plus ``agreement``, their weighted sum
        (``AGREEMENT_PARTS``).
    """
    scale = _track(ref) or 1.0
    a, a_stop = _elements(model, scale)
    b, b_stop = _elements(ref, scale)
    pairs = _align(a, b)
    to_ref = {i: j for i, j, _ in pairs}
    elements = sum(p for _, _, p in pairs) / max(len(a), len(b), 1)

    ref_cem = {(j, j + 1) for j, e in enumerate(b[:-1]) if e.cemented_to_next}
    mod_cem: set[tuple[Any, Any]] = set()
    for i, e in enumerate(a[:-1]):
        if e.cemented_to_next:
            j0, j1 = to_ref.get(i), to_ref.get(i + 1)
            mod_cem.add((j0, j1) if j0 is not None and j1 is not None else ("extra", i))
    union = ref_cem | mod_cem
    cemented = len(ref_cem & mod_cem) / len(union) if union else 1.0

    ref_gaps = [
        (j, e.gap_after) for j, e in enumerate(b[:-1]) if e.gap_after is not None
    ]
    from_ref = {j: i for i, j, _ in pairs}
    gap_sims = []
    for j, g in ref_gaps:
        i0, i1 = from_ref.get(j), from_ref.get(j + 1)
        if i0 is None or i1 is None or i1 != i0 + 1 or a[i0].gap_after is None:
            gap_sims.append(0.0)
            continue
        gap_sims.append(math.exp(-abs(a[i0].gap_after - g) / (0.25 * g + 0.01)))
    gaps = sum(gap_sims) / len(gap_sims) if gap_sims else 1.0

    # the stop's gap, counted in matched elements on each side
    before_model = sum(1 for i, _, _ in pairs if i < a_stop)
    before_ref = sum(1 for _, j, _ in pairs if j < b_stop)
    stop = 1.0 / (1.0 + abs(before_model - before_ref))

    out = {"elements": elements, "cemented": cemented, "gaps": gaps, "stop": stop}
    out["agreement"] = sum(AGREEMENT_PARTS[k] * out[k] for k in AGREEMENT_PARTS)
    return out


def agreement_score(model: Design, ref: Design) -> float:
    """Agreement of a lens with the patent lens, in [0, 1].

    Args:
        model: The model's design (normally polished).
        ref: The patent design.

    Returns:
        The weighted sum of ``agreement_detail``'s parts.
    """
    return agreement_detail(model, ref)["agreement"]


def cemented_layout_matches(model: Design, ref: Design) -> bool:
    """True when the same element pairs are cemented as in the patent lens.

    Args:
        model: The model's design.
        ref: The patent design.

    Returns:
        Whether the position-aware cemented check is perfect.
    """
    return agreement_detail(model, ref)["cemented"] >= 1.0 - 1e-9


def _ratio_score(value: float, ref: float) -> float:
    """1 at or below the reference, halving for each doubling above it."""
    if not math.isfinite(value):
        return 0.0
    if value <= ref:
        return 1.0
    return 1.0 / (1.0 + math.log2(value / ref))


def principles_score(model: Measurement, ref: Measurement) -> float:
    """Design-principle checks relative to the reference lens, in [0, 1].

    Args:
        model: The model's measurement.
        ref: The reference measurement.

    Returns:
        Mean of colour correction, Petzval and Seidel-spread scores.
    """
    parts = [
        _ratio_score(model.achromat, max(ref.achromat, 1e-3)),
        _ratio_score(model.petzval, max(ref.petzval, 1e-6)),
        _ratio_score(model.seidel_peak, max(ref.seidel_peak, 1e-6)),
    ]
    return sum(parts) / len(parts)


def performance_score(model: Measurement, ref: Measurement) -> float:
    """Wavefront performance relative to the reference, in [0, 1.2].

    1 when equal to the reference, 0 when 100 times worse.

    Args:
        model: The model's measurement.
        ref: The reference measurement.

    Returns:
        The score.
    """
    if not math.isfinite(model.wfe_total) or model.wfe_total <= 0:
        return 0.0
    rel = math.log10(model.wfe_total / max(ref.wfe_total, 1e-6))
    return min(max(1.0 - rel / 2.0, 0.0), 1.2)


# ----- buildability terms (AOI load, tolerance sensitivity) -----

RADIUS_SAG_UM = 1.0
THICKNESS_TOL_MM = 0.02
INDEX_TOL = 0.0005
_METRIC_MEMO: dict[tuple[str, str, Any], dict[str, float]] = {}
_METRIC_MEMO_MAX = 512


def _memo(kind: str, design: Design, scale: Any, compute: Any) -> dict[str, float]:
    """Compute a metric once per (kind, design, scale); small FIFO cache."""
    key = (kind, repr(design), scale)
    if key not in _METRIC_MEMO:
        if len(_METRIC_MEMO) >= _METRIC_MEMO_MAX:
            _METRIC_MEMO.pop(next(iter(_METRIC_MEMO)))
        _METRIC_MEMO[key] = compute()
    return _METRIC_MEMO[key]


def _log_span_score(value: float, ref: float, span: float) -> float:
    """1 when equal to the reference, 0 at ``span`` times it, linear in the
    log between, capped at 1.2; 0 for a value that is not a finite number."""
    if not math.isfinite(value) or not math.isfinite(ref) or value < 0:
        return 0.0
    ratio = max(value, 1e-12) / max(ref, 1e-12)
    return min(max(1.0 - math.log(ratio) / math.log(span), 0.0), 1.2)


def aoi_metrics(design: Design) -> dict[str, float]:
    """RMS and maximum rim angle of incidence of a design (memoized).

    Args:
        design: The design, normally polished.

    Returns:
        ``aoi_rms_deg`` and ``aoi_max_deg`` (nan when a ray fails).
    """
    from optivibe_gym.raydata import aoi_load

    return _memo("aoi", design, 0.0, lambda: aoi_load(design))


def aoi_score(model: Design, ref: Design, span: float = 2.0) -> float:
    """AOI-load term: 1 at the patent's RMS rim angle, 0 at ``span`` times it.

    Args:
        model: The model's design (normally polished).
        ref: The patent design (polished the same way).
        span: Multiple of the patent's RMS at which the term is 0.

    Returns:
        The term in [0, 1.2]; 0 when a ray fails.
    """
    return _log_span_score(
        aoi_metrics(model)["aoi_rms_deg"], aoi_metrics(ref)["aoi_rms_deg"], span
    )


def _refocused_wfe(design: Design, rings: int) -> float:
    """RMS wavefront (waves, over the field and wavelength set) at best focus.

    The last air space is the only compensator. A one-dimensional solve, much
    cheaper than ``stabilise.refocus``: start at the paraxial focus, fit a
    parabola to the mean squared wavefront at three image distances (defocus
    dominates its dependence on them) and measure at the vertex. Infinity-output
    designs have no compensator and are measured as they are.
    """
    optic = to_optic(design)
    wavefront = lambda: _rms(_wfe(optic, rings))  # noqa: E731
    if design.spec.image_at_infinity or design.image_medium:
        return wavefront()
    last = _lens_range(design)[1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        optic.updater.image_solve()
        t0 = scalar(optic.surfaces.get_thickness(last))
        h = max(0.005 * abs(t0), 1e-3)
        pts = []
        for t in (max(t0 - h, 0.0), t0, t0 + h):
            optic.updater.set_thickness(t, last)
            pts.append((t, wavefront() ** 2))
        (x0, y0), (x1, y1), (x2, y2) = pts
        d01, d12 = (y1 - y0) / (x1 - x0), (y2 - y1) / (x2 - x1)
        curv = (d12 - d01) / (x2 - x0)
        best = t0
        if curv > 0:
            best = 0.5 * (x0 + x1) - d01 / (2.0 * curv)
            best = min(max(best, max(t0 - 2 * h, 0.0)), t0 + 2 * h)
        optic.updater.set_thickness(best, last)
        return wavefront()


def _rms(values: list[float]) -> float:
    return math.sqrt(sum(v * v for v in values) / len(values))


def _curvature_step(c: float, y: float, sag_change: float) -> float:
    """Curvature change that moves the sag at height ``y`` by ``sag_change``."""
    u = 1.0 - (c * y) ** 2
    if u <= 0.05:
        return 2.0 * sag_change / (y * y)
    root = math.sqrt(u)
    return sag_change * root * (1.0 + root) / (y * y)


def _tolerance_set(
    design: Design, scale: float, heights: list[float]
) -> list[tuple[str, int, float]]:
    """The generic tolerance set: ``(kind, surface index, step)`` per parameter.

    Radius: the curvature step that moves the sag at the clear semi-diameter by
    1 um x scale. Thickness: 0.02 mm x scale on every surface but the last
    (the compensator). Index: 0.0005 per glass surface. ``scale`` is the
    patent's track over 100 mm, so the model and the patent are toleranced
    alike.
    """
    first, _ = _lens_range(design)
    items: list[tuple[str, int, float]] = []
    last = len(design.surfaces) - 1
    for j, s in enumerate(design.surfaces):
        y = s.semi_diameter or heights[first + j]
        if y > 0:
            c = 0.0 if math.isinf(s.radius) else 1.0 / s.radius
            items.append(
                ("curvature", j, _curvature_step(c, y, RADIUS_SAG_UM * 1e-3 * scale))
            )
        if j < last:
            items.append(("thickness", j, THICKNESS_TOL_MM * scale))
        if s.glass is not None:
            items.append(("index", j, INDEX_TOL))
    return items


def _nudged(design: Design, kind: str, j: int, step: float) -> Design:
    """The design with one parameter moved by ``step`` (signed)."""
    surfaces = list(design.surfaces)
    s = surfaces[j]
    if kind == "curvature":
        c = 0.0 if math.isinf(s.radius) else 1.0 / s.radius
        c += step
        s = replace(s, radius=math.inf if abs(c) < 1e-15 else 1.0 / c)
    elif kind == "thickness":
        s = replace(s, thickness=s.thickness + step)
    else:
        s = replace(s, glass=replace(s.glass, n=s.glass.n + step))
    surfaces[j] = s
    return replace(design, surfaces=surfaces, flags=list(design.flags))


def sensitivity_metrics(design: Design, scale: float, rings: int) -> dict[str, float]:
    """Tolerance sensitivity of a design (memoized).

    Each parameter of the generic tolerance set is nudged + and -, the last
    air space is refocused, and the size of the change of RMS wavefront from the
    refocused nominal is averaged over the two signs (magnitudes: a signed mean
    would cancel the linear effect); the sensitivity is the RSS over all
    parameters.

    Args:
        design: The design, normally polished.
        scale: Tolerance scale, the patent's track over 100 (lens units).
        rings: Pupil rings per wavefront evaluation.

    Returns:
        ``sens_rss_waves`` (nan when anything fails to trace).
    """

    def compute() -> dict[str, float]:
        from optivibe_gym.raydata import rim_heights

        try:
            heights = rim_heights(to_optic(design))
            nominal = _refocused_wfe(design, rings)
            total = 0.0
            for kind, j, step in _tolerance_set(design, scale, heights):
                moves = [
                    abs(
                        _refocused_wfe(_nudged(design, kind, j, sign * step), rings)
                        - nominal
                    )
                    for sign in (1.0, -1.0)
                ]
                total += (0.5 * (moves[0] + moves[1])) ** 2
            rss = math.sqrt(total)
        except Exception:  # noqa: BLE001 - no sensitivity means the term scores 0
            log.debug("sensitivity failed", exc_info=True)
            rss = math.nan
        return {"sens_rss_waves": rss if math.isfinite(rss) else math.nan}

    return _memo("sens", design, (round(scale, 9), rings), compute)


def sensitivity_score(
    model: Design, ref: Design, rings: int = 4, span: float = 4.0
) -> float:
    """Tolerance-sensitivity term: 1 at the patent's RSS, 0 at ``span`` times it.

    Both lenses get the identical tolerance set, scaled by the patent's track.

    Args:
        model: The model's design (normally polished).
        ref: The patent design (polished the same way).
        rings: Pupil rings per wavefront evaluation.
        span: Multiple of the patent's RSS at which the term is 0.

    Returns:
        The term in [0, 1.2]; 0 when a trace fails.
    """
    scale = _track(ref) / 100.0
    return _log_span_score(
        sensitivity_metrics(model, scale, rings)["sens_rss_waves"],
        sensitivity_metrics(ref, scale, rings)["sens_rss_waves"],
        span,
    )


def _defined(values: dict[str, float]) -> dict[str, float]:
    """The entries of ``values`` that are finite (absent means undefined)."""
    return {k: v for k, v in values.items() if math.isfinite(v)}


def score(
    model: Measurement,
    ref: Measurement,
    target_efl: float,
    cfg: ScoreConfig,
    ref_track: float | None = None,
) -> dict[str, float]:
    """Combine the terms into one score with a breakdown.

    Args:
        model: The model's measurement.
        ref: The reference measurement.
        target_efl: The spec EFL.
        cfg: Scoring configuration.
        ref_track: Track of the raw patent lens, the denominator of
            ``track_ratio`` (the same number the track cap is built from);
            None takes the reference measurement's own (polished) track.

    Returns:
        ``total`` plus every term, for the dashboard. A failed design scores
        -1, and so does anything scored against a failed reference (with
        ``ref_failed``). A diagnostic that is undefined is left out.
    """
    if not model.ok or not ref.ok:
        out = {"total": -1.0, "failed": 1.0}
        if not ref.ok:
            out["ref_failed"] = 1.0
        if model.error:
            out[f"error_{model.error}"] = 1.0
        return out
    efl_err = abs(abs(model.efl) - abs(target_efl)) / abs(target_efl)
    gate = -min(1.0, max(0.0, efl_err / cfg.efl_tol - 1.0))
    terms = {
        "agreement": agreement_score(model.design, ref.design),
        "principles": principles_score(model, ref),
        "performance": performance_score(model, ref),
        "gate_efl": gate,
    }
    terms["total"] = (
        cfg.w_agreement * terms["agreement"]
        + cfg.w_principles * terms["principles"]
        + cfg.w_performance * terms["performance"]
        + gate
    )
    if cfg.w_aoi:
        try:
            terms["aoi"] = aoi_score(model.design, ref.design, cfg.aoi_span)
            terms.update(_defined(aoi_metrics(model.design)))
        except Exception:  # noqa: BLE001 - a failed AOI trace scores 0, never crashes
            log.debug("aoi term failed", exc_info=True)
            terms["aoi"] = 0.0
        terms["total"] += cfg.w_aoi * terms["aoi"]
    if cfg.w_sensitivity:
        try:
            terms["sensitivity"] = sensitivity_score(
                model.design, ref.design, cfg.rings, cfg.sens_span
            )
            terms.update(
                _defined(
                    sensitivity_metrics(
                        model.design, _track(ref.design) / 100.0, cfg.rings
                    )
                )
            )
        except Exception:  # noqa: BLE001 - a failed trace scores 0, never crashes
            log.debug("sensitivity term failed", exc_info=True)
            terms["sensitivity"] = 0.0
        terms["total"] += cfg.w_sensitivity * terms["sensitivity"]
    if cfg.clear_apertures:
        # The wavefront is renormalised over surviving rays, so clipping the
        # worst outer rays would lower it for free: charge the lost pupil.
        ref_frac, frac = ref.transmitted_frac, model.transmitted_frac
        terms.update(
            _defined({"ref_transmitted_frac": ref_frac, "transmitted_frac": frac})
        )
        if math.isfinite(ref_frac) and ref_frac > 0:
            if math.isfinite(frac):
                penalty = cfg.w_transmit * max(0.0, ref_frac - frac) / ref_frac
            else:  # an unmeasurable pupil must not escape the penalty
                penalty = cfg.w_transmit
            terms["transmit_penalty"] = penalty
            terms["total"] -= penalty
    terms["wfe_waves"] = model.wfe_total
    terms["efl_err"] = efl_err
    if ref_track is None:
        ref_track = _track(ref.design)
    if ref_track > 0:
        terms["track_ratio"] = _track(model.design) / ref_track
    terms.update(
        _defined(
            {
                "min_edge_glass": model.min_edge_glass,
                "min_edge_air": model.min_edge_air,
                "min_center_glass": model.min_center_glass,
                "min_center_air": model.min_center_air,
            }
        )
    )
    return terms
