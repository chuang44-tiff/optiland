"""Private term seam for the analytic tolerancing engine.

This module is the only home of the per-term dispatch for legacy
``Perturbation`` entries: the ``AnalysisTerm`` interface, its ``LegacyTerm``
implementation, the ``build_terms`` factory, and the
``AnalyticTolerancingError`` refusal type (re-exported by ``analytic.py``).
It never imports ``analytic.py`` -- the engine imports this module, so the
dependency runs one way.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, NoReturn

import numpy as np

import optiland.backend as be
from optiland.tolerancing.perturbation import (
    DistributionSampler,
    RangeSampler,
    SamplerMoments,
    ScalarSampler,
)

if TYPE_CHECKING:
    from optiland.tolerancing.base import BasePerturbation
    from optiland.tolerancing.perturbation import Perturbation
    from optiland.tolerancing.tolerance import Tolerance


class AnalyticTolerancingError(ValueError):
    """Refusal carrying the REQ-042 code and an optional offending term id."""

    def __init__(self, message: str, code: str, term_id: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.term_id = term_id


def _refuse(code: str, message: str, term_id: str | None = None) -> NoReturn:
    """Raise the refusal carrying ``code`` and ``message``.

    Args:
        code: The REQ-042 refusal code.
        message: The refusal message; the raised message is ``code: message``.
        term_id: The offending term id, when one is known.

    Raises:
        AnalyticTolerancingError: Always.
    """
    raise AnalyticTolerancingError(f"{code}: {message}", code, term_id)


class AnalysisTerm(ABC):
    """Uniform engine view of one registered panel entry.

    All members are declared here so the interface does not grow when
    tolerance terms join the panel. ``window`` and ``moments`` are
    properties; ``span()`` and ``surface_indices()`` are methods.
    """

    source: Perturbation | Tolerance
    """The registered object, stored as-is, never copied."""

    @property
    @abstractmethod
    def id(self) -> str:
        """Unique term identity (the results-table label).

        Legacy: ``str(source.variable)`` -- the byte-identical value the
        engine published before the seam.
        """

    @property
    @abstractmethod
    def target_key(self) -> tuple[str, tuple[tuple[str, Any], ...]]:
        """Physical-writer identity for cross-kind duplicate detection.

        The first element is the writer name with ``reciprocal_`` stripped;
        the second is the writer's bound arguments sorted by key.
        """

    @property
    @abstractmethod
    def x0(self) -> float:
        """Fit centre in absolute units.

        Legacy: the value captured from ``source.variable.variable`` on
        first access and cached thereafter -- never a live re-read.
        """

    @property
    @abstractmethod
    def window(self) -> tuple[float, float]:
        """Stencil bounds ``(low, high)`` in offset space, as computed.

        Bounds are returned as computed from the sampler; reversed
        bounds (``high < low``, e.g. a descending ``uniform`` or
        ``RangeSampler``) are possible and pass through unchanged.
        """

    @property
    @abstractmethod
    def moments(self) -> SamplerMoments:
        """First four moments of the offset-space draw about ``x0``."""

    @property
    @abstractmethod
    def driven_probe(self) -> tuple[str, int | None] | None:
        """``(normalized variable type, surface index)`` probe, or ``None``.

        Legacy: ``variable.type`` with ``reciprocal_`` stripped and
        ``variable.kwargs.get("surface_number")``. Never ``None`` for legacy
        terms; ``None`` tells the engine to skip the solve/pickup probe.
        """

    def span(self) -> float:
        """Return ``abs(window[1] - window[0])``, computed on each call."""
        low, high = self.window
        return abs(high - low)

    @abstractmethod
    def surface_indices(self) -> tuple[int, ...]:
        """Return the tuple of surfaces the term writes, in write order.

        ``()`` when no ``surface_number`` is bound in the term's kwargs.
        """

    @abstractmethod
    def write_offset(self, u: float) -> None:
        """Perturb by offset ``u`` from the cached ``x0`` snapshot.

        Offsets are from the cached ``x0`` snapshot (first-access capture,
        spec §5), not from any live "nominal" value; sync ``source.value``.
        """

    @abstractmethod
    def restore(self) -> None:
        """Write the cached ``x0`` snapshot back and re-sync ``source.value``.

        Calling ``restore()`` before any ``x0`` access captures the
        then-live value as the snapshot; unreachable via ``run()``, which
        snapshots first.
        """

    @abstractmethod
    def draw(self, n: int, seed: int | None) -> np.ndarray:
        """Return ``n`` closed-form draws in the term's column convention."""

    @abstractmethod
    def offsets(self, draws: np.ndarray) -> np.ndarray:
        """Convert column values to stencil offset space about ``x0``."""


class LegacyTerm(AnalysisTerm):
    """Adapter over the absolute-value ``Perturbation``."""

    def __init__(self, source: Perturbation, *, stencil_sigmas: float = 3.0) -> None:
        """Store the perturbation; capture nothing.

        Args:
            source: The registered ``Perturbation`` to adapt, stored as-is.
            stencil_sigmas: Half-width multiplier for normal-family windows.
        """
        self.source = source
        self.stencil_sigmas = stencil_sigmas
        self._x0: float | None = None
        self._window: tuple[float, float] | None = None
        self._moments: SamplerMoments | None = None

    @property
    def id(self) -> str:
        """Return ``str(source.variable)`` as the term identity."""
        return str(self.source.variable)

    @property
    def target_key(self) -> tuple[str, tuple[tuple[str, Any], ...]]:
        """Return the writer identity, ``reciprocal_`` stripped, kwargs sorted."""
        return (
            self.source.variable.type.replace("reciprocal_", ""),
            tuple(sorted(self.source.variable.kwargs.items())),
        )

    @property
    def x0(self) -> float:
        """Return the cached fit centre, captured on first access."""
        if self._x0 is None:
            self._x0 = float(self.source.variable.variable.get_value())
        return self._x0

    @property
    def window(self) -> tuple[float, float]:
        """Return the cached stencil bounds in offset space.

        Bounds gates fire first, in the pre-seam order; the unknown-family
        fallthrough still calls ``moments`` before refusing.
        """
        if self._window is None:
            self._window = self._compute_window()
        return self._window

    @property
    def moments(self) -> SamplerMoments:
        """Return the cached offset-space moments about ``x0``."""
        if self._moments is None:
            self._moments = self._compute_moments()
        return self._moments

    @property
    def driven_probe(self) -> tuple[str, int | None] | None:
        """Return ``(normalized type, surface_number)`` for the engine probe."""
        return (
            self.source.variable.type.replace("reciprocal_", ""),
            self.source.variable.kwargs.get("surface_number"),
        )

    def surface_indices(self) -> tuple[int, ...]:
        """Return ``(surface_number,)`` if bound, else ``()``."""
        if "surface_number" in self.source.variable.kwargs:
            return (int(self.source.variable.kwargs["surface_number"]),)
        return ()

    def write_offset(self, u: float) -> None:
        """Write ``x0 + u`` through the variable and sync ``source.value``."""
        value = self.x0 + u
        self.source.variable.update(value)
        self.source.value = value

    def restore(self) -> None:
        """Write the cached ``x0`` back and re-sync ``source.value``."""
        self.source.variable.update(self.x0)
        self.source.value = self.x0

    def draw(self, n: int, seed: int | None) -> np.ndarray:
        """Return ``n`` closed-form draws for the term's sampler.

        Args:
            n: Number of draws to produce.
            seed: Per-term clone seed, or ``None`` to advance the sampler's
                own generator.

        Returns:
            np.ndarray: The draws, landed on numpy as float64.
        """
        sampler = self.source.sampler
        if isinstance(sampler, RangeSampler):
            clone = RangeSampler(sampler.start, sampler.end, sampler.steps)
            grid = np.asarray(clone.values, dtype=float)
            return np.tile(grid, -(-n // len(grid)))[:n]
        if isinstance(sampler, DistributionSampler):
            gen = sampler.generator if seed is None else be.default_rng(seed)
            params = sampler.params
            # backend-faithful draws, landed on numpy so simulate() arithmetic
            # and the values-hash are backend-independent (identity on numpy)
            if sampler.distribution == "uniform":
                low, high = float(params["low"]), float(params["high"])
                return be.to_numpy(be.random_uniform(low, high, n, gen)).astype(float)
            if sampler.distribution == "normal":
                loc, scale = float(params["loc"]), float(params["scale"])
                return be.to_numpy(be.random_normal(loc, scale, n, gen)).astype(float)
        _refuse("distribution", f"{self.id}: cannot draw", self.id)

    def offsets(self, draws: np.ndarray) -> np.ndarray:
        """Return ``draws - x0``, centred on the cached run()-time snapshot."""
        return draws - self.x0

    def _compute_moments(self) -> SamplerMoments:
        try:
            return self.source.sampler.moments(center=self.x0)
        except Exception:
            _refuse("distribution", "moments() refused for this sampler", self.id)

    def _compute_window(self) -> tuple[float, float]:
        # ((lo, hi)) from the REQ-017 window table; every zero-width window
        # refuses BEFORE any moments() call (the uniform closed form divides
        # by the width). Bounds only -- moments come from self.moments.
        sampler = self.source.sampler
        if isinstance(sampler, ScalarSampler):
            _refuse("zero-window", "scalar sampler has no sweep width", self.id)
        if isinstance(sampler, RangeSampler):
            if int(sampler.steps) < 2:
                _refuse(
                    "zero-window", f"{sampler.steps}-point grid is zero-window", self.id
                )
            start, end = float(sampler.start), float(sampler.end)
            if not (math.isfinite(start) and math.isfinite(end)):
                _refuse("nonfinite", "non-finite grid endpoints", self.id)
            if start == end:
                _refuse("zero-window", "degenerate grid endpoints", self.id)
            return (start - self.x0, end - self.x0)
        if isinstance(sampler, DistributionSampler):
            kind = sampler.distribution
            params = sampler.params
            if kind == "uniform" and "low" in params and "high" in params:
                low, high = float(params["low"]), float(params["high"])
                if not (math.isfinite(low) and math.isfinite(high)):
                    _refuse("nonfinite", "non-finite window parameter", self.id)
                if high == low:
                    _refuse("zero-window", "uniform high == low", self.id)
                return (low - self.x0, high - self.x0)
            if kind == "normal" and "loc" in params and "scale" in params:
                loc, scale = float(params["loc"]), float(params["scale"])
                if not (math.isfinite(loc) and math.isfinite(scale)):
                    _refuse("nonfinite", "non-finite window parameter", self.id)
                half = self.stencil_sigmas * abs(scale)
                if half == 0.0:
                    _refuse("zero-window", "normal half-width is zero", self.id)
                mid = loc - self.x0
                return (mid - half, mid + half)
        # Unknown family: only moments() can classify it; one whose moments
        # succeed still has no window table entry here.
        _ = self.moments
        _refuse("distribution", f"unsupported family {type(sampler).__name__}", self.id)


def build_terms(
    perturbations: list[BasePerturbation], *, stencil_sigmas: float = 3.0
) -> list[AnalysisTerm]:
    """Wrap the whole panel in registration order, never reordering.

    Precondition: ``Perturbation`` entries only. A ``Tolerance`` entry is
    wrapped as a ``LegacyTerm`` like any other and crashes with a bare
    ``AttributeError`` at first ``id`` access — pinned behaviour, S1b
    territory.

    Args:
        perturbations: The registered panel entries, in registration order.
        stencil_sigmas: Half-width multiplier forwarded to each ``LegacyTerm``.

    Returns:
        list[AnalysisTerm]: One ``LegacyTerm`` per entry, in registration
            order. Construction touches no term property.
    """
    return [LegacyTerm(entry, stencil_sigmas=stencil_sigmas) for entry in perturbations]
