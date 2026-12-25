"""Private focus-only buildability screen surface (F4).

Portions derived from optivibe-mcp, Apache-2.0,
``packages/optivibe-harness/src/optivibe_harness/tools/_wfd_gauge.py``,
commit ``a59540b60a79a656f12c323f6389cfc7e4037a36``.

Modifications from the source:

- ``BuildabilityScreen`` is a private ``Tolerancing`` subclass. ``run()``
  acquires a focus-only pack with the F2 ``produce_pack`` from the ordered
  registered ``Tolerance`` objects in ``self.perturbations``; ``screen()``
  builds the F3 ``FocusModel`` from the acquired pack, draws offsets and
  evaluates the exact bounded focus model; ``summary()`` reports a diagnostic
  distribution summary of the last ``screen()`` result. All state lives on the
  instance: there is no module-level result store, no ``id(optic)`` cache, no
  global operand-registry mutation, no ``compare()``, no package export, and no
  ``ScreenCriterion`` export.
- ``summary()`` uses the Type-7 quantile convention on sorted backend values
  (``be.sort`` plus explicit indexing; there is no ``be.quantile`` dependency).
  The P90 standard error is the Type-7 density-spacing estimator
  ``sqrt(p*(1-p)/n) / f_hat`` with ``p=0.9``, ``h=1/sqrt(n)``,
  ``pa=max(p-h, 0.001)``, ``pb=min(p+h, 0.999)`` and
  ``f_hat=(pb-pa)/(x(pb)-x(pa))``. Unlike the spike's contradictory outer
  ``<1`` guard, this slice declares **no tail-count guard**: the estimator runs
  whenever ``n >= 2``, the probability window is valid and the density is
  finite and positive; otherwise ``p90_se`` is ``None`` and
  ``p90_se_reason`` names the refusal (``n-lt-2``, ``invalid-window``,
  ``zero-density``, ``nonfinite-density``). No absolute buildability or
  yield-oracle wording is used: the values are diagnostics only, and every
  summary carries the left-tail ``does_not_prove`` warning. The D-057
  spread-collapse rule has no pre-registered threshold, so
  ``distribution_mismatch`` is ``None`` and spread collapse is neither passed
  nor certified.
- Refusals raise ``AnalyticTolerancingError`` with the ``code: message``
  convention. The ordered panel is validated at the producer door before any
  acquisition or write: a legacy ``Perturbation`` or other unsupported entry
  refuses with code ``gauge-input``, and a non-default sampling law refuses with
  code ``sampling-mismatch``. Numeric paths use ``optiland.backend as be`` only.

Out of scope for F4: F5 benchmark drivers, Monte Carlo alignment,
``compare()``, exports, and package registration.
"""

from __future__ import annotations

import math
import numbers
from typing import TYPE_CHECKING, Any

import optiland.backend as be
from optiland.tolerancing._buildability_model import FocusModel, FocusResult
from optiland.tolerancing._buildability_pack_producer import (
    ProductionResult,
    produce_pack,
)
from optiland.tolerancing._term import AnalyticTolerancingError
from optiland.tolerancing.core import Tolerancing

if TYPE_CHECKING:
    from optiland.optic.optic import Optic
    from optiland.tolerancing._buildability_pack import BuildabilityPack
    from optiland.tolerancing.tolerance import Tolerance

_CODE_STALE = "stale-results"
"""Refusal code when ``screen()``/``summary()`` run before the required state."""

_CODE_THRESHOLD = "invalid-threshold"
"""Refusal code for a non-finite, non-numeric, or negative ``c_max``."""

_DEFAULT_SEED = 20261107
"""Default screen seed."""

_P90_PROBABILITY = 0.9
"""Probability ``p`` of the reported P90 quantile."""

_P90_WINDOW_CLAMP = (0.001, 0.999)
"""Clamp ``[lo, hi]`` of the P90-SE density probability window."""

_DOES_NOT_PROVE_LEFT_TAIL = (
    "The compensated focus-only model may not reproduce the engine left tail; "
    "the reported distribution statistics are diagnostics, not a yield oracle."
)
"""Left-tail warning carried by every summary."""


def _refuse(message: str, code: str) -> None:
    """Raise ``AnalyticTolerancingError`` with ``code: message``."""
    raise AnalyticTolerancingError(f"{code}: {message}", code)


def _is_finite_number(value: Any) -> bool:
    """Return True when ``value`` is a finite (non-bool) real number."""
    return (
        isinstance(value, numbers.Real)
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _scalar_float(array: Any, what: str) -> float:
    """Return the single finite Python float held by a scalar backend value."""
    try:
        value = float(be.to_numpy(array).item())
    except (TypeError, ValueError, IndexError):
        _refuse(f"{what} is not a scalar backend value", _CODE_STALE)
    if not math.isfinite(value):
        _refuse(f"{what} is not finite", _CODE_STALE)
    return value


def _type7_quantile(sorted_values: Any, probability: float) -> float:
    """Return the Type-7 quantile of ascending backend values.

    The zero-based position is ``q = (n-1)*p``; the result interpolates linearly
    between ``floor(q)`` and ``ceil(q)`` of the sorted values.

    Args:
        sorted_values: Ascending backend array ``[n]``.
        probability: Quantile probability in ``[0, 1]``.

    Returns:
        The Type-7 quantile as a Python float.
    """
    n = be.shape(sorted_values)[0]
    q = (n - 1) * probability
    lower = math.floor(q)
    upper = math.ceil(q)
    x_lo = _scalar_float(sorted_values[lower], "sorted value")
    if lower == upper:
        return x_lo
    x_hi = _scalar_float(sorted_values[upper], "sorted value")
    return x_lo + (x_hi - x_lo) * (q - lower)


def _p90_standard_error(sorted_values: Any) -> tuple[float | None, str | None]:
    """Return ``(p90_se, reason)`` for the Type-7 density-spacing estimator.

    The estimator is ``sqrt(p*(1-p)/n) / f_hat`` with ``p = 0.9``,
    ``h = 1/sqrt(n)``, ``pa = max(p-h, 0.001)``, ``pb = min(p+h, 0.999)`` and
    ``f_hat = (pb-pa)/(x(pb)-x(pa))``, where ``x`` is the Type-7 quantile of the
    sorted values. There is deliberately **no tail-count guard**: the spike's
    contradictory outer ``<1`` guard is not inherited. The estimator refuses
    only when ``n < 2`` (``n-lt-2``), the probability window is not a valid
    ordered pair inside ``[0, 1]`` (``invalid-window``), the spacing
    ``x(pb) - x(pa)`` is not strictly positive (``zero-density``), or the
    resulting density/SE is non-finite or non-positive (``nonfinite-density``).

    Args:
        sorted_values: Ascending backend array ``[n]`` of finite values.

    Returns:
        ``(se, None)`` when the estimator returns a finite positive SE, else
        ``(None, reason)`` with ``reason`` naming the refusal.
    """
    n = be.shape(sorted_values)[0]
    if n < 2:
        return None, "n-lt-2"
    h = 1.0 / math.sqrt(n)
    p = _P90_PROBABILITY
    pa = max(p - h, _P90_WINDOW_CLAMP[0])
    pb = min(p + h, _P90_WINDOW_CLAMP[1])
    if not (0.0 <= pa < pb <= 1.0):
        return None, "invalid-window"
    x_pa = _type7_quantile(sorted_values, pa)
    x_pb = _type7_quantile(sorted_values, pb)
    if not (math.isfinite(x_pa) and math.isfinite(x_pb)):
        return None, "nonfinite-density"
    if x_pb <= x_pa:
        return None, "zero-density"
    f_hat = (pb - pa) / (x_pb - x_pa)
    if not math.isfinite(f_hat) or f_hat <= 0.0:
        return None, "nonfinite-density"
    se = math.sqrt(p * (1.0 - p) / n) / f_hat
    if not math.isfinite(se) or se <= 0.0:
        return None, "nonfinite-density"
    return se, None


class BuildabilityScreen(Tolerancing):
    """Private focus-only buildability screen (F4).

    A ``Tolerancing`` subclass that acquires a focus-only wavefront/Zernike
    pack from an optic, draws manufacturing-tolerance offsets under the fixed
    F3 law, evaluates the exact bounded focus model, and summarizes the
    resulting diagnostic distribution. All results and metadata live on the
    instance; a second ``run()`` or ``screen()`` replaces the previous state.

    Args:
        optic: The optic to screen.
        terms: Number of Standard Zernike terms (default 37).
        rings: Number of Gauss-Legendre pupil rings (default 6).
        arms: Number of equispaced pupil arms per ring (default 24).

    Attributes:
        optic: The optic object to be screened.
        terms, rings, arms: The pupil/Zernike configuration.
    """

    def __init__(
        self,
        optic: Optic,
        *,
        terms: int = 37,
        rings: int = 6,
        arms: int = 24,
    ) -> None:
        """Initialize the screen; no pack is acquired until ``run()``."""
        super().__init__(optic)
        self.terms = terms
        self.rings = rings
        self.arms = arms
        self._production: ProductionResult | None = None
        self._pack: BuildabilityPack | None = None
        self._model: FocusModel | None = None
        self._result: FocusResult | None = None
        self._screen_meta: dict[str, Any] | None = None

    def run(self) -> dict[str, Any]:
        """Acquire and validate a focus-only pack from the ordered panel.

        Uses the ordered registered ``Tolerance`` objects in
        ``self.perturbations`` and the F2 ``produce_pack``. Every capture is
        restored in ``finally`` and fingerprint-verified by the producer.

        Returns:
            A dictionary with the validated ``pack``, the production
            ``checks``, the ``restoration`` record, the pack ``doc``, the
            ordered row ``keys``, and acquisition metadata (``terms``,
            ``rings``, ``arms``, ``pack_sha256``, ``backend``). This is a
            dictionary, not a bare ``ProductionResult``.

        Raises:
            AnalyticTolerancingError: On any producer refusal. The ordered
                panel is validated before any acquisition or write: a legacy
                ``Perturbation`` or other unsupported entry refuses with code
                ``gauge-input``, and a non-default sampling law refuses with
                code ``sampling-mismatch``.
        """
        tolerances: list[Tolerance] = list(self.perturbations)
        production = produce_pack(
            self.optic,
            tolerances,
            terms=self.terms,
            rings=self.rings,
            arms=self.arms,
        )
        self._production = production
        self._pack = production.pack
        self._model = FocusModel(production.pack)
        # A new acquisition invalidates any previous screen result.
        self._result = None
        self._screen_meta = None
        return {
            "pack": production.pack,
            "doc": production.doc,
            "checks": production.checks,
            "restoration": production.restoration,
            "keys": production.pack.keys,
            "terms": self.terms,
            "rings": self.rings,
            "arms": self.arms,
            "pack_sha256": production.pack.sha256,
            "backend": be.get_backend(),
        }

    def screen(
        self,
        c_max: float,
        *,
        n: int = 10000,
        seed: int = _DEFAULT_SEED,
    ) -> FocusResult:
        """Draw offsets and evaluate the exact bounded focus model.

        Requires a successful ``run()`` first. Builds no new pack: the model is
        the one acquired by ``run()``. A second call replaces the previous
        result and metadata on the instance.

        Args:
            c_max: Diagnostic threshold on the served worst-field RMS.
            n: Number of draws; an integer in ``[2, 200000]``.
            seed: Integer screen seed (default 20261107).

        Returns:
            The F3 ``FocusResult`` (served values, per-field RMS², clipped
            focus, at-bound flags, offsets).

        Raises:
            AnalyticTolerancingError: With code ``stale-results`` when ``run()``
                has not succeeded; with code ``invalid-threshold`` when
                ``c_max`` is not a finite non-negative number; with the F3
                refusal codes on invalid ``n``/``seed`` or model failures.
        """
        if self._pack is None or self._model is None:
            _refuse(
                "screen() requires a successful run() first; acquire the pack "
                "with run() before screening",
                _CODE_STALE,
            )
        if not _is_finite_number(c_max) or float(c_max) < 0.0:
            _refuse(
                f"c_max must be a finite non-negative number, got {c_max!r}",
                _CODE_THRESHOLD,
            )
        c_max = float(c_max)
        offsets = self._model.draw_offsets(n, seed)
        result = self._model.evaluate(offsets)
        if not bool(be.all(be.isfinite(result.values))):
            _refuse(
                "screen() produced non-finite values; refusing to summarize",
                "gauge-solve",
            )
        self._result = result
        self._screen_meta = {
            "n": int(n),
            "seed": int(seed),
            "threshold": c_max,
            "pack_sha256": self._pack.sha256,
            "row_keys": self._pack.keys,
            "backend": be.get_backend(),
        }
        return result

    def summary(self) -> dict[str, Any]:
        """Return the diagnostic distribution summary of the last ``screen()``.

        Requires a successful ``screen()`` first. The summary reports ``n``,
        ``seed``, ``threshold`` (``c_max``), ``yield`` with its binomial standard
        error, ``mean``, population ``std`` (``ddof=0``), ``min``, Type-7
        5th/50th/90th percentiles, ``p90`` and ``p90_se`` (or ``None`` with a
        ``p90_se_reason``), ``n_at_bound``, and ``pack_sha256``. Non-finite
        values are refused rather than silently dropped. Every summary carries
        the left-tail ``does_not_prove`` warning and
        ``distribution_mismatch: None`` (the D-057 spread-collapse rule has no
        pre-registered threshold).

        Returns:
            A dictionary of diagnostic distribution statistics.

        Raises:
            AnalyticTolerancingError: With code ``stale-results`` when no
                successful ``screen()`` has run; with code ``gauge-solve`` when
                the stored result holds non-finite values.
        """
        if self._result is None or self._screen_meta is None or self._pack is None:
            _refuse(
                "summary() requires a successful screen() first; run screen() "
                "before summarizing",
                _CODE_STALE,
            )
        meta = self._screen_meta
        values = self._result.values
        if not bool(be.all(be.isfinite(values))):
            _refuse(
                "summary() refuses non-finite result values; nothing is dropped "
                "silently",
                "gauge-solve",
            )
        n = meta["n"]
        threshold = meta["threshold"]
        sorted_values = be.sort(values)
        np_values = be.to_numpy(values)
        passes = np_values <= threshold
        n_pass = int(passes.sum())
        yield_value = n_pass / n
        yield_se = math.sqrt(yield_value * (1.0 - yield_value) / n)
        mean = _scalar_float(be.mean(values), "mean")
        # Population standard deviation (ddof=0), computed from backend values.
        centered = values - mean
        std = _scalar_float(be.sqrt(be.sum(centered * centered) / n), "std")
        minimum = _scalar_float(sorted_values[0], "min")
        q05 = _type7_quantile(sorted_values, 0.05)
        q50 = _type7_quantile(sorted_values, 0.50)
        p90 = _type7_quantile(sorted_values, _P90_PROBABILITY)
        p90_se, p90_se_reason = _p90_standard_error(sorted_values)
        at_bound = self._result.at_bound
        n_at_bound = int(be.to_numpy(at_bound).sum())
        return {
            "n": n,
            "seed": meta["seed"],
            "threshold": threshold,
            "yield": yield_value,
            "yield_se": yield_se,
            "mean": mean,
            "std": std,
            "min": minimum,
            "q05": q05,
            "q50": q50,
            "p90": p90,
            "p90_se": p90_se,
            "p90_se_reason": p90_se_reason,
            "n_at_bound": n_at_bound,
            "pack_sha256": meta["pack_sha256"],
            "row_keys": meta["row_keys"],
            "backend": meta["backend"],
            "does_not_prove": _DOES_NOT_PROVE_LEFT_TAIL,
            "distribution_mismatch": None,
        }
