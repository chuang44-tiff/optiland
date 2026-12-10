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
from optivibe_gym.to_optiland import FIELD_POINTS, scalar, to_optic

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
        opt_timeout_s: Wall-clock limit for one optimization.
        rings: Pupil rings for wavefront sampling when measuring.
        opt_rings: Pupil rings while optimizing (fewer is faster).
        efl_weight: Weight of the EFL target during optimization, per
            0.1 percent of EFL error, so it holds whatever the lens scale and
            however large the wavefront residuals are.
        efl_tol: Relative EFL error allowed before the gate penalty starts.
        bfd_frac: Image clearance kept during optimization, as a fraction of
            the reference lens's own back focal distance.
        track_frac: Total track allowed during optimization, as a multiple of
            the reference lens's own track.
        glass_t_floor: Thinnest glass the optimizer may make, in lens units;
            lowered to half the reference's thinnest glass for lenses printed
            at a small scale, and never above a glass's starting value.
        vary_glass_thickness: Whether glass thicknesses are variables; False
            varies only radii and air gaps (the faster smoke-test setting).
        w_structure: Weight of the structure comparison.
        w_principles: Weight of the design-principle checks.
        w_performance: Weight of the wavefront performance term.
    """

    opt_iters: int = 20
    opt_evals: int | None = None
    opt_timeout_s: float = 120.0
    rings: int = 6
    opt_rings: int = 6
    efl_weight: float = 10.0
    efl_tol: float = 0.02
    bfd_frac: float = 0.95
    track_frac: float = 1.05
    glass_t_floor: float = 0.3
    vary_glass_thickness: bool = True
    w_structure: float = 0.25
    w_principles: float = 0.20
    w_performance: float = 0.45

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
        ok: False when tracing failed or timed out.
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


class _Timeout(Exception):
    """Raised by the alarm when an optimization runs too long."""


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
        track_max=cfg.track_frac * track if track > 0 else None,
        glass_t_min=t_min,
    )


def _range_track(optic: Any, start: int, end: int) -> float:
    """Sum of thicknesses from surface ``start`` through ``end``."""
    return sum(scalar(optic.surfaces.get_thickness(i)) for i in range(start, end + 1))


def _thickness(optic: Any, surface: int) -> float:
    """Thickness after one surface."""
    return scalar(optic.surfaces.get_thickness(surface))


def _register_operands() -> None:
    """Add the gym's limit operands to optiland's registry, once."""
    from optiland.optimization.operand.operand import operand_registry

    for name, func in (
        ("optivibe_track", _range_track),
        ("optivibe_thickness", _thickness),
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


def optimize(
    design: Design,
    target_efl: float,
    cfg: ScoreConfig,
    limits: Limits | None = None,
) -> Design:
    """Run the short, fixed-budget optimization.

    Args:
        design: The starting design; it is not modified.
        target_efl: EFL to hold during optimization.
        cfg: Scoring configuration.
        limits: Mechanical limits of the task's lens (image clearance, total
            track, thinnest glass); None takes them from ``design`` itself.

    Returns:
        The optimized design (radii and thicknesses updated).
    """
    if limits is None:
        limits = limits_from(design, cfg)
    _register_operands()
    optic = to_optic(design)
    first, last = _lens_range(design)
    problem = OptimizationProblem()
    for k, s in enumerate(design.surfaces):
        idx = first + k
        if math.isfinite(s.radius):
            problem.add_variable(optic, "radius", surface_number=idx)
        is_glass = s.glass is not None
        if is_glass and not cfg.vary_glass_thickness:
            continue
        lo = min(limits.glass_t_min, s.thickness) if is_glass else 0.0
        problem.add_variable(
            optic,
            "thickness",
            surface_number=idx,
            min_val=lo,
            max_val=max(2.0 * s.thickness, s.thickness + 20.0),
        )
    problem.add_operand(
        "f2_range",
        target=target_efl,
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
    for k, s in enumerate(design.surfaces):
        idx = first + k
        geom = optic.surfaces[idx].geometry
        radius = scalar(geom.radius) if math.isfinite(s.radius) else s.radius
        thickness = scalar(optic.surfaces.get_thickness(idx))
        surfaces.append(replace(s, radius=radius, thickness=thickness))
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
        The measurement; ``ok`` is False if tracing failed or timed out.
    """
    try:
        with time_limit(cfg.opt_timeout_s):
            opt = optimize(design, target_efl, cfg, limits)
            optic = to_optic(opt)
            wfe = _wfe(optic, cfg.rings)
    except _Timeout:
        return Measurement(design=design, ok=False, issue="timeout")
    except Exception as exc:  # noqa: BLE001 - a failed trace is a failed design
        log.debug("measure failed", exc_info=True)
        return Measurement(
            design=design, ok=False, issue="trace_failed", error=type(exc).__name__
        )
    if not wfe or not all(math.isfinite(w) for w in wfe):
        return Measurement(design=opt, ok=False, issue="trace_failed")
    from optivibe_gym.to_optiland import objective_efl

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
        wfe_waves=wfe,
        wfe_total=math.sqrt(sum(w * w for w in wfe) / len(wfe)),
        efl=objective_efl(opt),
        achromat=achromat,
        petzval=petzval,
        seidel_peak=peak,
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


def score(
    model: Measurement, ref: Measurement, target_efl: float, cfg: ScoreConfig
) -> dict[str, float]:
    """Combine the terms into one score with a breakdown.

    Args:
        model: The model's measurement.
        ref: The reference measurement.
        target_efl: The spec EFL.
        cfg: Scoring configuration.

    Returns:
        ``total`` plus every term, for the dashboard. A failed design scores
        -1.
    """
    if not model.ok:
        out = {"total": -1.0, "failed": 1.0}
        if model.error:
            out[f"error_{model.error}"] = 1.0
        return out
    efl_err = abs(abs(model.efl) - abs(target_efl)) / abs(target_efl)
    gate = -min(1.0, max(0.0, efl_err / cfg.efl_tol - 1.0))
    terms = {
        "structure": structure_score(model.design, ref.design),
        "principles": principles_score(model, ref),
        "performance": performance_score(model, ref),
        "gate_efl": gate,
    }
    terms["total"] = (
        cfg.w_structure * terms["structure"]
        + cfg.w_principles * terms["principles"]
        + cfg.w_performance * terms["performance"]
        + gate
    )
    terms["wfe_waves"] = model.wfe_total
    terms["efl_err"] = efl_err
    return terms
