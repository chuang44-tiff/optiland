"""Private focus model and exact bounded focus solve for the buildability screen (F3).

Portions derived from optivibe-mcp, Apache-2.0,
``packages/optivibe-harness/src/optivibe_harness/tools/_wfd_gauge.py``,
commit ``a59540b60a79a656f12c323f6389cfc7e4037a36``.

Modifications from the source:

- Draw law: per-row independent standard normal draws conditioned to ``[-2, 2]``,
  mapped to ``midpoint + z * half_width / 2``. The source's per-row list-seed
  ``numpy.random.SeedSequence`` is replaced by an integer derivation
  (``zlib.crc32`` over the screen seed and ordered row keys) because the
  backend RNG API is not uniform across the NumPy and torch backends. Draws are
  reproducible per backend for the complete ``(seed, ordered keys, n)`` tuple;
  different ``n`` values are not prefixes (``n`` is part of the per-row seed
  derivation), and cross-backend identical draws are not claimed. Rejection
  sampling resamples only out-of-band entries.
- Weighted quadratic form without a dense ``G`` matrix: the source builds a
  dense ``G = diag(w) - w w^T`` tilt block plus higher-order diagonal terms.
  This module implements the self and cross bilinear forms directly from
  ``sum_w w_j c_j^2 - (sum_w w_j c_j)^2`` for Z2/Z3 and ``sum_w w_j c_j^2`` for
  higher orders, which is mathematically equivalent and never materializes a
  dense ``(W*T, W*T)`` matrix.
- Exact one-DOF bounded solve: the unconstrained minimizer ``d = -B/A`` is
  clipped to ``pack.focus_limits`` and evaluated at the clipped value. At-bound
  detection uses exact equality to the validated limits after clipping; the
  source's ``SAT_REL`` tolerance and its positive-lower-bound ``at_min`` formula
  are not inherited.
- Refusals raise ``AnalyticTolerancingError`` with codes ``draw-count``,
  ``gauge-input``, ``gauge-solve``, and ``gauge-model-invalid`` instead of
  returning refusal dicts. No new public error class is created.
- Numeric paths use ``optiland.backend as be`` only; no numpy or torch import.

Out of scope for F3: the ``worst_field`` minimax dual, fold rows, order 2,
threshold/yield logic, ``undetermined`` handling, summaries, and Monte Carlo
alignment.
"""

from __future__ import annotations

import math
import numbers
import zlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import optiland.backend as be
from optiland.tolerancing._term import AnalyticTolerancingError

if TYPE_CHECKING:
    from optiland.tolerancing._buildability_pack import BuildabilityPack

_CODE_DRAW = "draw-count"
"""Refusal code for an invalid draw count ``n``."""

_CODE_INPUT = "gauge-input"
"""Refusal code for malformed offsets or model input."""

_CODE_SOLVE = "gauge-solve"
"""Refusal code for a non-finite solve result."""

_CODE_MODEL = "gauge-model-invalid"
"""Refusal code for an invalid quadratic or focus model."""

_MIN_DRAWS = 2
"""Smallest accepted draw count."""

_MAX_DRAWS = 200000
"""Largest accepted draw count."""

_SIGMA_BAND = 2.0
"""Half-width of the standard-normal conditioning band ``[-2, 2]``."""

_ROUNDOFF_TOL = -1e-12
"""Per-field RMS² values below this are refused; only small negative roundoff
is clamped to zero."""


def _refuse(message: str, code: str) -> None:
    """Raise ``AnalyticTolerancingError`` with ``code: message``."""
    raise AnalyticTolerancingError(f"{code}: {message}", code)


def _is_finite(value: Any) -> bool:
    """Return True when a scalar backend/Python value is finite."""
    try:
        return bool(be.all(be.isfinite(be.asarray(value))))
    except (TypeError, ValueError, RuntimeError):
        return False


def _scalar_float(array: Any, what: str) -> float:
    """Return the single finite Python float held by a scalar backend array."""
    try:
        value = float(be.to_numpy(array).item())
    except (TypeError, ValueError, IndexError):
        _refuse(f"{what} is not a scalar backend value", _CODE_INPUT)
    if not math.isfinite(value):
        _refuse(f"{what} is not finite", _CODE_SOLVE)
    return value


def _as_offsets(offsets: Any, K: int) -> Any:
    """Validate and convert an ``[n, K]`` offsets array to a backend array.

    Raises:
        AnalyticTolerancingError: With code ``gauge-input`` on a non-array,
            wrong shape, ragged, or non-finite input.
    """
    if not be.is_array_like(offsets):
        try:
            offsets = be.asarray(offsets)
        except (TypeError, ValueError, RuntimeError):
            _refuse("offsets is not a numeric array", _CODE_INPUT)
    shape = be.shape(offsets)
    if len(shape) != 2 or shape[1] != K:
        _refuse(f"offsets has shape {shape}, expected [n, {K}]", _CODE_INPUT)
    if shape[0] < 1:
        _refuse("offsets must hold at least one row", _CODE_INPUT)
    if not _is_finite(offsets):
        _refuse("offsets holds a non-finite value", _CODE_INPUT)
    return offsets


@dataclass(frozen=True)
class FocusResult:
    """The result of evaluating one batch of offsets under the focus model.

    Attributes:
        values: Served worst-field RMS, backend array ``[n]``.
        field_rms2: Unweighted per-field RMS² after compensation,
            backend array ``[n, F]``.
        focus: Clipped focus displacement, backend array ``[n]``.
        at_bound: Whether the clipped focus equals a declared limit exactly,
            backend bool array ``[n]``.
        offsets: The offsets that produced this result, backend array ``[n, K]``.
    """

    values: Any
    field_rms2: Any
    focus: Any
    at_bound: Any
    offsets: Any


class FocusModel:
    """Private order-1 focus model built from a validated F1 ``BuildabilityPack``.

    The model forms per-row linear Zernike response Jacobians without touching
    unused NaN-filled capture sides, evaluates the weighted quadratic form
    per field, and solves the single focus degree of freedom exactly with a
    clipped scalar quadratic minimizer.

    Args:
        pack: A validated focus-only pack from ``load_pack``.
    """

    def __init__(self, pack: BuildabilityPack) -> None:
        self.pack = pack
        self._build_linear_model()

    def _build_linear_model(self) -> None:
        """Build per-row Jacobians, fixed contributions, and focus response.

        Unused NaN-filled capture sides are never used in any arithmetic.
        """
        pack = self.pack
        K = pack.K
        z0 = pack.z0  # [F, W, T]
        row_lo = pack.row_lo  # [K]
        row_hi = pack.row_hi  # [K]
        widths = pack.row_widths

        # Per-row midpoint and half width of the offset range.
        midpoint = (row_lo + row_hi) / 2.0
        half_width = (row_hi - row_lo) / 2.0

        # Jacobians [K, F, W, T], zero for fixed/zero rows; built row by row so
        # unused NaN capture sides never enter arithmetic.
        jacobians: list[Any] = []
        fixed_dz: list[Any] = []
        for k in range(K):
            width = widths[k]
            lo = float(be.to_numpy(row_lo[k]).item())
            hi = float(be.to_numpy(row_hi[k]).item())
            if width == "two_sided":
                # (z_hi - z_lo) / (hi - lo); both captures are used.
                jac = (pack.row_z_hi[k] - pack.row_z_lo[k]) / (hi - lo)
                fixed = be.zeros_like(z0)
            elif width == "one_sided" and lo == 0.0:
                # [0, hi]: (z_hi - z0) / hi
                jac = (pack.row_z_hi[k] - z0) / hi
                fixed = be.zeros_like(z0)
            elif width == "one_sided" and hi == 0.0:
                # [lo, 0]: (z_lo - z0) / lo
                jac = (pack.row_z_lo[k] - z0) / lo
                fixed = be.zeros_like(z0)
            elif width == "fixed":
                # Constant offset lo: zero Jacobian plus fixed_dz = z_lo - z0.
                jac = be.zeros_like(z0)
                fixed = pack.row_z_lo[k] - z0
            else:  # "zero"
                jac = be.zeros_like(z0)
                fixed = be.zeros_like(z0)
            jacobians.append(jac)
            fixed_dz.append(fixed)
        self._J = be.stack(jacobians, axis=0)  # [K, F, W, T]
        self._fixed_dz = be.stack(fixed_dz, axis=0)  # [K, F, W, T]
        self._midpoint = midpoint  # [K]
        self._half_width = half_width  # [K]
        self._row_lo = row_lo
        self._row_hi = row_hi
        self._widths = widths

        # Focus response coefficient C = (z_hi - z_lo) / (2*h) per [F, W, T].
        self._C = (pack.focus_z_hi - pack.focus_z_lo) / (2.0 * pack.focus_h)

        # Normalized wavelength weights [W] and field weights [F].
        self._w = pack.wave_weights
        self._field_weights = pack.field_weights
        self._z0 = z0

    def _row_seed(self, seed: int, keys: tuple[str, ...], row: int, n: int) -> int:
        """Derive an integer per-row seed from the screen seed, keys, and n.

        Includes ``n`` so that different draw counts produce different streams
        (different ``n`` values are not prefixes). Uses stdlib ``zlib.crc32``
        so the derivation is identical on every platform; the result is masked
        to a non-negative 32-bit integer.
        """
        blob = "|".join([str(seed), *keys, str(row), str(n)]).encode("utf-8")
        return zlib.crc32(blob) & 0xFFFFFFFF

    def _truncated_normal(self, rng: Any, size: tuple[int, ...]) -> Any:
        """Draw standard normals conditioned to ``[-2, 2]`` by rejection.

        Only out-of-band entries are resampled; in-band entries are kept.
        """
        z = be.random_normal(size=size, generator=rng)
        band = _SIGMA_BAND
        bad = be.logical_not(
            be.logical_and(be.asarray(z) >= -band, be.asarray(z) <= band)
        )
        # Resample only the out-of-band entries until the band holds.
        while bool(be.any(bad)):
            replacement = be.random_normal(size=size, generator=rng)
            z = be.where(bad, replacement, z)
            bad = be.logical_not(
                be.logical_and(be.asarray(z) >= -band, be.asarray(z) <= band)
            )
        return z

    def draw_offsets(self, n: int, seed: int) -> Any:
        """Draw ``n`` offset rows under the fixed truncated-normal law.

        Each tolerance row has a fixed stream: an independent per-row generator
        derived from the screen seed, the ordered row keys, and ``n`` draws
        ``n`` conditioned standard normals. Because ``n`` is part of the seed
        derivation, different draw counts are not prefixes of each other.
        Two-sided rows map a conditioned standard normal ``z`` to
        ``midpoint + z * half_width / 2``; one-sided rows use the same formula
        (naturally covering ``[0, hi]`` or ``[lo, 0]``); fixed and zero rows
        use the constant ``lo``.

        Args:
            n: Number of draws; an integer in ``[2, 200000]`` (not bool).
            seed: The declared integer screen seed.

        Returns:
            A backend array ``[n, K]`` of offsets.

        Raises:
            AnalyticTolerancingError: With code ``draw-count`` on an invalid
                ``n``, or ``gauge-input`` on an invalid ``seed``.
        """
        if (
            not isinstance(n, numbers.Integral)
            or isinstance(n, bool)
            or not (_MIN_DRAWS <= int(n) <= _MAX_DRAWS)
        ):
            _refuse(
                f"n must be an integer in [{_MIN_DRAWS}, {_MAX_DRAWS}], got {n!r}",
                _CODE_DRAW,
            )
        n = int(n)
        if isinstance(seed, bool) or not isinstance(seed, numbers.Integral):
            _refuse(f"seed must be an integer, got {seed!r}", _CODE_INPUT)
        seed = int(seed)
        pack = self.pack
        K = pack.K
        keys = pack.keys

        columns: list[Any] = []
        for k in range(K):
            width = self._widths[k]
            lo = float(be.to_numpy(self._row_lo[k]).item())
            if width in ("fixed", "zero"):
                columns.append(be.full((n,), lo))
                continue
            row_seed = self._row_seed(seed, keys, k, n)
            rng = be.default_rng(row_seed)
            z = self._truncated_normal(rng, size=(n,))
            midpoint = float(be.to_numpy(self._midpoint[k]).item())
            half_width = float(be.to_numpy(self._half_width[k]).item())
            columns.append(midpoint + z * half_width / 2.0)
        return be.stack(columns, axis=1)  # [n, K]

    def _quadratic_forms(self, Z: Any, C: Any) -> tuple[Any, Any, Any]:
        """Compute per-field ``a = Q(Z)``, ``b = B(Z, C)``, ``A = Q(C)``.

        The weighted quadratic form per field and wavelength set uses:
        higher orders (indices ``3..T-1``) weighted by ``w``; Z2/Z3 (indices
        1 and 2) use the coupled tilt variance
        ``sum_w w_j c_j^2 - (sum_w w_j c_j)^2``; piston (index 0) is omitted.

        Args:
            Z: Total Zernike vector before focus compensation,
                backend array ``[n, F, W, T]``.
            C: Focus response coefficient, backend array ``[F, W, T]``.

        Returns:
            A tuple of backend arrays ``(a, b, A)``, each ``[n, F]`` (``A``
            broadcast to ``[n, F]``).
        """
        w = self._w  # [W]

        def self_form(X: Any) -> Any:
            # X: [..., F, W, T] -> [...] , F]
            hi = X[..., 3:]  # higher orders
            q_hi = be.einsum("w,...wt->...", w, hi * hi)  # [..., F]
            tilt = X[..., 1:3]  # [..., F, W, 2]
            mean_tilt = be.einsum("w,...wt->...t", w, tilt)  # [..., F, 2]
            sq_tilt = be.einsum("w,...wt->...t", w, tilt * tilt)  # [..., F, 2]
            q_tilt = be.sum(sq_tilt - mean_tilt * mean_tilt, axis=-1)  # [..., F]
            return q_hi + q_tilt

        def cross_form(X: Any, Y: Any) -> Any:
            # Bilinear form B(X, Y) with the same weighting as self_form.
            hi_x, hi_y = X[..., 3:], Y[..., 3:]
            b_hi = be.einsum("w,...wt,...wt->...", w, hi_x, hi_y)  # [..., F]
            tilt_x, tilt_y = X[..., 1:3], Y[..., 1:3]  # [..., F, W, 2]
            mean_x = be.einsum("w,...wt->...t", w, tilt_x)  # [..., F, 2]
            mean_y = be.einsum("w,...wt->...t", w, tilt_y)  # [..., F, 2]
            cross_tilt = be.einsum("w,...wt,...wt->...t", w, tilt_x, tilt_y)
            b_tilt = be.sum(cross_tilt - mean_x * mean_y, axis=-1)  # [..., F]
            return b_hi + b_tilt

        a = self_form(Z)  # [n, F]
        b = cross_form(Z, C)  # [n, F]
        A = self_form(C)  # [F]
        A = be.broadcast_to(A, be.shape(a))  # [n, F]
        return a, b, A

    def evaluate(self, offsets: Any) -> FocusResult:
        """Evaluate a batch of offsets and solve the bounded focus displacement.

        For each draw, forms the total Zernike vector
        ``Z = z0 + sum_k offsets_k * J_k + fixed_dz``, the focus response
        coefficient ``C``, and per-field ``a = Q(Z)``, ``b = B(Z, C)``,
        ``A = Q(C)``. The solve objective is the field-weighted sum
        ``sum_f field_weight_f * (a_f + 2*b_f*d + A_f*d^2)``; its
        unconstrained minimizer ``d = -B_obj/A_obj`` is clipped to
        ``pack.focus_limits`` and evaluated at the clipped value. Served values
        are the unweighted worst-field RMS ``max_f sqrt(max(q_f, 0))``.

        Args:
            offsets: Backend array (or array-like) ``[n, K]`` of row offsets.

        Returns:
            FocusResult with served values, per-field RMS², clipped focus,
            at-bound flags, and the offsets.

        Raises:
            AnalyticTolerancingError: With code ``gauge-input`` on malformed
                offsets, ``gauge-model-invalid`` on a non-positive focus
                curvature or negative per-field RMS² beyond roundoff, or
                ``gauge-solve`` on a non-finite solve result.
        """
        pack = self.pack
        offsets = _as_offsets(offsets, pack.K)
        n = be.shape(offsets)[0]

        with be.errstate(over="ignore", invalid="ignore"):
            # Z = z0 + sum_k offsets_k * J_k + fixed_dz  ->  [n, F, W, T]
            # This is the total wavefront before focus compensation.
            Z = (
                be.einsum("nk,kfwt->nfwt", offsets, self._J)
                + be.sum(self._fixed_dz, axis=0)
                + self._z0
            )
            Z = be.broadcast_to(Z, (n, pack.F, pack.W, pack.T))

            C = self._C  # [F, W, T]
            a, b, A = self._quadratic_forms(Z, C)  # each [n, F]

            # Focus curvature of the field-weighted solve objective.
            fw = self._field_weights  # [F]
            A_obj = be.sum(A * fw, axis=-1)  # [n]
            B_obj = be.sum(b * fw, axis=-1)  # [n]

            if not _is_finite(A_obj) or not _is_finite(B_obj):
                _refuse("non-finite solve coefficients", _CODE_SOLVE)
            if bool(be.any(A_obj <= 0.0)):
                _refuse(
                    "focus curvature A_obj must be finite and positive",
                    _CODE_MODEL,
                )

            # Exact unconstrained minimizer, clipped to the validated limits.
            lo, hi = pack.focus_limits
            d_raw = -B_obj / A_obj  # [n]
            d = be.clip(d_raw, lo, hi)  # [n]

            # Per-field unweighted RMS² after compensation at the clipped d.
            q = a + 2.0 * b * be.unsqueeze_last(d) + A * be.unsqueeze_last(d) ** 2
            if not _is_finite(q):
                _refuse("non-finite per-field RMS²", _CODE_SOLVE)
            if bool(be.any(q < _ROUNDOFF_TOL)):
                _refuse(
                    "per-field RMS² below -1e-12 indicates an invalid model",
                    _CODE_MODEL,
                )
            q = be.maximum(q, 0.0)  # clamp only small negative roundoff

            # served value = max_f sqrt(max(q_f, 0)) = sqrt(max_f q_f)
            values = be.sqrt(be.nanmax(q, axis=-1))
            at_bound = be.logical_or(d == lo, d == hi)

        return FocusResult(
            values=values,
            field_rms2=q,
            focus=d,
            at_bound=at_bound,
            offsets=offsets,
        )
