"""Private focus-only pack producer for the buildability screen (F2).

Derived from optivibe-mcp, Apache-2.0,
``packages/optivibe-harness/src/optivibe_harness/tools/_wfd_acquire.py`` and
``packages/optivibe-harness/src/optivibe_harness/tools/_wfd_gauge.py``,
commit ``a59540b60a79a656f12c323f6389cfc7e4037a36``.
Modifications from the source:

- Re-targeted to optiland: rows use ``Tolerance.apply_value``/``reset``
  and focus uses ``OpticUpdater.set_thickness(-2)``; no engine.
- Chief-ray OPD from ``optiland.wavefront.Wavefront`` on ported weighted
  Gauss-Legendre pupil nodes (6 rings x 24 arms), projected with the ported
  Standard/Noll basis. No surface sag, ``ZernikeFit``, or zero-default basis.
- Nominal criterion is the raw-sample worst-field polychromatic RMS (no
  Zernike). The pack is validated with the F1 ``load_pack``.
- Refusals raise ``AnalyticTolerancingError``. Focus steps use
  ``h = 0.02 * abs(bfl0)`` with the ``-y/u`` convention; non-global-z systems
  refuse, never falling back to a direct image-z write. Panel validation
  (legacy entries, non-default laws) is in ``_buildability_panel``.
- Numeric paths use ``optiland.backend as be``. No module-level state, no
  result stores, no ``id(optic)`` cache, no global registry mutation.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import optiland.backend as be
from optiland.distribution import GaussianQuadrature
from optiland.paraxial_path import (
    UnsupportedParaxialGeometryError,
    require_global_z_geometry,
)
from optiland.tolerancing._buildability_pack import (
    SCHEMA,
    BuildabilityPack,
    _required_captures,
    _row_width_class,
    load_pack,
)
from optiland.tolerancing._buildability_panel import validate_panel
from optiland.tolerancing._term import AnalyticTolerancingError
from optiland.utils import resolve_fields, resolve_wavelengths
from optiland.wavefront import Wavefront

if TYPE_CHECKING:
    from collections.abc import Sequence

    from optiland.optic.optic import Optic
    from optiland.tolerancing.tolerance import Tolerance

_CODE_INPUT = "gauge-input"  # refusal code for all producer refusals
_DEFAULT_TERMS = 37  # Standard Zernike terms (upstream T = 37)
_DEFAULT_RINGS = 6  # Gauss-Legendre rings in rho^2 (upstream RINGS)
_DEFAULT_ARMS = 24  # equispaced arms per ring (upstream ARMS)
_GRAM_TOL = 1e-8  # max allowed ||B^T W B - I||_inf for the weighted Gram
_SLOPE_TOL = 0.05  # max relative deviation of a half-bound slope ratio from 1
_RESPONSE_TOL = 1e-12  # minimum response norm; below it a row is inert
_NONVACUITY_TOL = 1e-9  # minimum norm of a positive-control response
# Write failures are translated to producer-local refusals (no blanket except).
_WRITE_ERRORS = (ValueError, RuntimeError, AttributeError, TypeError, IndexError)


def _refuse(message: str) -> None:
    """Raise ``AnalyticTolerancingError`` with ``gauge-input: message``."""
    raise AnalyticTolerancingError(f"{_CODE_INPUT}: {message}", _CODE_INPUT)


def _scalar(array: Any) -> float:
    """Return the single finite Python float held by a scalar backend array."""
    try:
        value = float(be.to_numpy(array).item())
    except (TypeError, ValueError, IndexError):
        _refuse(f"expected a scalar backend value, got {array!r}")
    if not math.isfinite(value):
        _refuse(f"expected a finite scalar backend value, got {array!r}")
    return value


def _row_key(index: int, tolerance: Tolerance) -> str:
    """Return the provisional unique key for a registered tolerance."""
    return f"{index}:{type(tolerance.type).__name__}:{tolerance.label}"


def _noll_nm(j: int) -> tuple[int, int]:
    """Return ``(n, |m|)`` of Standard term ``j`` (1-based, Noll ordered)."""
    if j < 1:
        _refuse("Noll index starts at 1")
    n = 0
    while j > (n + 1) * (n + 2) // 2:
        n += 1
    k, ms = j - n * (n + 1) // 2 - 1, []
    for m in range(n % 2, n + 1, 2):
        ms += [m] if m == 0 else [m, m]
    return n, ms[k]


def _radial(n: int, m: int, rho: Any) -> Any:
    """Evaluate the radial polynomial ``R_n^m(rho)`` at the given radii."""
    out = be.zeros_like(rho)
    for s in range((n - m) // 2 + 1):
        ks = (s, (n + m) // 2 - s, (n - m) // 2 - s)
        denom = math.prod(math.factorial(k) for k in ks)
        coef = ((-1) ** s) * math.factorial(n - s) / denom
        out = out + coef * rho ** (n - 2 * s)
    return out


def _zernike_standard(j: int, rho: Any, phi: Any) -> Any:
    """Evaluate the orthonormal Standard Zernike term ``j`` on the nodes."""
    n, m = _noll_nm(j)
    if m == 0:
        return math.sqrt(n + 1) * _radial(n, m, rho)
    trig = be.cos(m * phi) if j % 2 == 0 else be.sin(m * phi)
    return math.sqrt(2 * (n + 1)) * _radial(n, m, rho) * trig


def _pupil_basis(
    rings: int, arms: int, terms: int
) -> tuple[GaussianQuadrature, Any, Any]:
    """Build the weighted Gauss-Legendre pupil nodes and Zernike matrix.

    The design matrix is evaluated at the distribution's own ``(x, y)``
    nodes so the projection matches the traced samples exactly.
    """
    if rings < 1 or arms < 1 or terms < 4:
        _refuse("pupil basis needs at least one ring, one arm, and four terms")
    distribution = GaussianQuadrature()
    distribution.generate_points(num_rings=rings, num_spokes=arms)
    x, y = be.asarray(distribution.x), be.asarray(distribution.y)
    rho, phi = be.sqrt(x * x + y * y), be.arctan2(y, x)
    terms_list = [_zernike_standard(j, rho, phi) for j in range(1, terms + 1)]
    matrix = be.stack(terms_list, axis=1)
    return distribution, be.asarray(distribution.weights), matrix


def _gram_residual(matrix: Any, weights: Any) -> float:
    """Return ``||B^T W B - I||_inf`` for the weighted basis."""
    gram = be.matmul(matrix.T, matrix * weights[:, None])
    residual = _scalar(be.max(be.abs(gram - be.eye(matrix.shape[1]))))
    if residual > _GRAM_TOL:
        _refuse(
            f"weighted Gram residual {residual:.3e} exceeds tolerance "
            f"{_GRAM_TOL:.1e}; the pupil basis is not orthonormal"
        )
    return residual


def _project(opd: Any, matrix: Any, weights: Any, keep: Any) -> Any:
    """Project one OPD sample set onto the Zernike basis over kept nodes."""
    sqrt_w = be.sqrt(weights[keep])
    b_w = matrix[keep] * sqrt_w[:, None]
    gram = be.matmul(b_w.T, b_w)
    rhs = be.matmul(b_w.T, opd[keep] * sqrt_w)
    return be.linalg.solve(gram, rhs)


def _weighted_rms(opd: Any, weights: Any) -> float:
    """Return the quadrature-weighted RMS of ``opd`` about its weighted mean."""
    total = _scalar(be.sum(weights))
    if total <= 0.0:
        _refuse("pupil weights must have a positive sum")
    mean = _scalar(be.sum(weights * opd) / total)
    return _scalar(be.sqrt(be.sum(weights * (opd - mean) ** 2) / total))


def _surviving(opd: Any, intensity: Any) -> Any:
    """Return the keep mask for finite OPD with positive intensity."""
    return be.isfinite(opd) & be.isfinite(intensity) & (intensity > 0)


def _count_keep(keep: Any) -> int:
    """Return the number of surviving nodes as a Python int."""
    ones = be.ones_like(keep)
    return int(_scalar(be.sum(be.where(keep, ones, be.zeros_like(keep)))))


def _paraxial_bfl(optic: Optic) -> float:
    """Return the paraxial back focal length with the ``-y/u`` convention."""
    path = optic.surfaces.build_paraxial_path()
    z_start = path.axial_positions.reshape(-1, 1)[1] - 1
    y, u = optic.paraxial.trace_generic(
        1.0, 0.0, z_start, optic.primary_wavelength, path=path
    )
    y_last, u_last = _scalar(y[-1]), _scalar(u[-1])
    if u_last == 0.0:
        _refuse("paraxial back focal length is not finite")
    return -y_last / u_last


def _check_global_z(optic: Optic) -> None:
    """Refuse non-global-z systems with a clear ``gauge-input`` refusal."""
    try:
        require_global_z_geometry(optic.surfaces, "focus capture")
    except UnsupportedParaxialGeometryError as exc:
        _refuse(f"focus capture refuses non-global-z geometry: {exc}")


def _fingerprint(optic: Optic) -> str:
    """Return a canonical fingerprint of the optic from ``to_dict()``.

    Numeric leaves are compared as Python floats (the serializer's
    int-to-float widening does not move the fingerprint); signed zero is
    normalized and infinite object thicknesses are tokenized.
    """

    def _normalize(value: Any) -> Any:
        if isinstance(value, dict):
            return {k: _normalize(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [_normalize(v) for v in value]
        if be.is_array_like(value):
            return _normalize(be.to_numpy(value).tolist())
        if isinstance(value, bool) or value is None or isinstance(value, str):
            return value
        try:
            number = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return None
        if not math.isfinite(number):
            return f"nonfinite:{number}"
        return 0.0 if number == 0.0 else number

    blob = json.dumps(_normalize(optic.to_dict()), sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


@dataclass
class ProductionResult:
    """The result of a focus-only pack production: pack, doc, checks, restoration."""

    pack: BuildabilityPack
    doc: dict[str, Any]
    checks: dict[str, Any]
    restoration: dict[str, Any] = field(default_factory=dict)


@dataclass
class _Acquisition:
    """Shared acquisition state; every write is restored in ``finally``."""

    optic: Optic
    fields: list
    waves: list
    distribution: GaussianQuadrature
    matrix: Any
    weights: Any
    terms: int
    initial: str
    geometries: list
    restoration: list = field(default_factory=list)

    def _wavefront(self) -> Wavefront:
        """Trace the chief-ray OPD for every field/wavelength."""
        fields = [fp.coord for fp in self.fields]
        waves = [wp.value for wp in self.waves]
        dist, strat = self.distribution, "chief_ray"
        return Wavefront(
            self.optic,
            fields=fields,
            wavelengths=waves,
            distribution=dist,
            strategy=strat,
        )

    def verify_restored(self, context: str) -> None:
        """Refuse unless the optic is bit-identical to its initial state."""
        current = _fingerprint(self.optic)
        pairs = zip(self.optic.surfaces, self.geometries, strict=True)
        identity_ok = all(s.geometry is g for s, g in pairs)
        if current != self.initial or not identity_ok:
            _refuse(
                f"{context}: restoration drift after capture "
                f"(fingerprint {current[:16]} != {self.initial[:16]}, "
                f"geometry identity preserved: {identity_ok})"
            )

    def capture(self, context: str) -> tuple[Any, int]:
        """Capture Standard Zernike coefficients ``[F][W][T]``; return dropped count."""
        wf, rows, dropped_total = self._wavefront(), [], 0
        for fp in self.fields:
            row: list[Any] = []
            for wp in self.waves:
                data = wf.get_data(fp.coord, wp.value)
                opd = be.asarray(data.opd)
                keep = _surviving(opd, be.asarray(data.intensity))
                n_keep = _count_keep(keep)
                dropped_total += len(opd) - n_keep
                if n_keep < 2 * self.terms:
                    _refuse(
                        f"{context}: starved cell field={fp.coord} "
                        f"wave={wp.value}: {n_keep} of {len(opd)} nodes "
                        f"survive, fewer than 2T={2 * self.terms}"
                    )
                row.append(_project(opd, self.matrix, self.weights, keep))
            rows.append(be.stack(row, axis=0))
        coeffs = be.stack(rows, axis=0)
        if not bool(be.all(be.isfinite(coeffs))):
            _refuse(f"{context}: captured coefficients are not finite")
        return coeffs, dropped_total

    def nominal_criterion(self) -> tuple[float, list[float], list[float]]:
        """Return ``(worst-field polychromatic RMS, field weights, wave weights)``."""
        field_raw = [float(fp.weight) for fp in self.fields]
        wave_raw = [float(wp.weight) for wp in self.waves]
        if any(not math.isfinite(w) or w < 0 for w in field_raw + wave_raw):
            _refuse("field and wave weights must be finite and non-negative")
        if not (sum(field_raw) > 0 and sum(wave_raw) > 0):
            _refuse("field and wave weights must have a positive sum")
        field_weights = [w / sum(field_raw) for w in field_raw]
        wave_weights = [w / sum(wave_raw) for w in wave_raw]
        wf, worst = self._wavefront(), 0.0
        for fp in self.fields:
            rms2 = 0.0
            for wp, wave_weight in zip(self.waves, wave_weights, strict=True):
                data = wf.get_data(fp.coord, wp.value)
                opd = be.asarray(data.opd)
                keep = _surviving(opd, be.asarray(data.intensity))
                if _count_keep(keep) < 2 * self.terms:
                    _refuse(
                        f"nominal criterion: starved cell field={fp.coord} "
                        f"wave={wp.value}"
                    )
                cell_weights = self.weights[keep]
                cell_weights = cell_weights / be.sum(cell_weights)
                rms2 += wave_weight * _weighted_rms(opd[keep], cell_weights) ** 2
            worst = max(worst, math.sqrt(rms2))
        if not math.isfinite(worst):
            _refuse("nominal criterion is not finite")
        return worst, field_weights, wave_weights

    def _capture_bound(
        self, tolerance: Tolerance, key: str, side: str, value: float
    ) -> Any:
        """Write one bound, capture, and restore; return the coefficients."""
        if not math.isfinite(value):
            _refuse(f"row {key}: bound value {value!r} is not finite")
        try:
            try:
                tolerance.apply_value(value)
            except _WRITE_ERRORS as exc:
                _refuse(f"row {key}: apply_value({value!r}) failed: {exc}")
            if not math.isfinite(float(tolerance.value)):
                _refuse(f"row {key}: applied value {tolerance.value!r} is not finite")
            coeffs, dropped = self.capture(f"row {key} {side}")
        finally:
            tolerance.reset()
        self.verify_restored(f"row {key} {side}")
        self.restoration.append(
            {"context": f"row {key} {side}", "restored": True, "dropped": dropped}
        )
        return coeffs

    def capture_row(
        self, tolerance: Tolerance, index: int, z0: Any
    ) -> tuple[dict[str, Any], list[float], list[float]]:
        """Capture one tolerance row at each required bound from nominal.

        ``apply_value`` does not enforce bounds, so bound values are
        validated finite and within ``[minus, plus]`` before writing;
        write failures become producer-local refusals, never fold rows.
        Returns ``(row_doc, response_norms, slope_ratios)``.
        """
        lo, hi = float(tolerance.minus), float(tolerance.plus)
        width = _row_width_class(lo, hi)
        if width == "malformed":
            _refuse(
                f"row bounds (lo={lo!r}, hi={hi!r}) are malformed; the bounds "
                "must be finite, ordered and bracket 0"
            )
        key = _row_key(index, tolerance)
        sides = _required_captures(width, lo)
        captured = {
            side: self._capture_bound(tolerance, key, side, value)
            for side, value in (("z_lo", lo), ("z_hi", hi))
            if side in sides
        }
        norms = [_scalar(be.linalg.norm(captured[side])) for side in sides]
        for side, norm in zip(sides, norms, strict=True):
            if norm <= _RESPONSE_TOL:
                _refuse(
                    f"row {key}: response at {side} has norm {norm:.3e}; "
                    "the row is inert and cannot be published"
                )
        ratios = self._slope_ratios(key, (lo, hi, width), captured, z0)
        row_doc: dict[str, Any] = {
            "key": key,
            "lo": lo,
            "hi": hi,
            "mode": "edit",
            "width": width,
        }
        for side in ("z_lo", "z_hi"):
            if side in captured:
                row_doc[side] = be.to_numpy(captured[side]).tolist()
        return row_doc, norms, ratios

    def _slope_ratios(
        self, key: str, bounds: tuple[float, float, str], captured: dict, z0: Any
    ) -> list[float]:
        """Return half-bound/published slope ratios for a two_sided row."""
        lo, hi, width = bounds
        if width != "two_sided":
            return []
        span_norm = be.linalg.norm(captured["z_hi"] - captured["z_lo"])
        published = _scalar(span_norm / (hi - lo))
        if published <= _RESPONSE_TOL:
            _refuse(f"row {key}: two_sided response has zero span slope")
        ratios = []
        for side, bound in (("z_lo", lo), ("z_hi", hi)):
            half = _scalar(be.linalg.norm(captured[side] - z0) / abs(bound))
            ratio = half / published
            if not math.isfinite(ratio) or abs(ratio - 1.0) > _SLOPE_TOL:
                _refuse(
                    f"row {key}: half-bound slope ratio {ratio:.4f} for {side} "
                    f"deviates from 1 by more than {_SLOPE_TOL:.1e}"
                )
            ratios.append(ratio)
        return ratios

    def capture_focus(self, bfl0: float) -> tuple[float, float, Any, Any, float]:
        """Capture the focus column at ``±h`` via ``set_thickness(-2)``.

        Returns ``(h, t_nominal, z_lo, z_hi, span)``; every write is restored in
        ``finally`` and fingerprint-verified; non-global-z systems refuse before
        any write, with no image-z fallback.
        """
        h = 0.02 * abs(bfl0)
        if not math.isfinite(h) or h <= 0.0:
            _refuse("focus step h is not positive")
        t_nominal = _scalar(self.optic.surfaces[-2].thickness)
        _check_global_z(self.optic)
        pair: list[Any] = []
        for delta in (-h, h):
            try:
                try:
                    self.optic.updater.set_thickness(t_nominal + delta, -2)
                except _WRITE_ERRORS as exc:
                    _refuse(f"focus {delta:+.6g}: set_thickness failed: {exc}")
                coeffs, dropped = self.capture(f"focus {delta:+.6g}")
            finally:
                self.optic.updater.set_thickness(t_nominal, -2)
            self.verify_restored(f"focus {delta:+.6g}")
            self.restoration.append(
                {"context": f"focus {delta:+.6g}", "restored": True, "dropped": dropped}
            )
            pair.append(coeffs)
        span = _scalar(be.linalg.norm(pair[1] - pair[0]))
        if span <= _NONVACUITY_TOL:
            _refuse(
                "focus column response is identically zero; "
                "the real defocus control failed"
            )
        return h, t_nominal, pair[0], pair[1], span


def _build_acquisition(optic: Optic, terms: int, rings: int, arms: int) -> _Acquisition:
    """Validate the optic and build the shared acquisition state."""
    fields, waves = resolve_fields(optic, "all"), resolve_wavelengths(optic, "all")
    if not fields or not waves:
        _refuse("optic has no fields or wavelengths")
    if terms < 4:
        _refuse("terms must be at least 4")
    _check_global_z(optic)  # gate before any write; non-global-z refuses untouched
    distribution, weights, matrix = _pupil_basis(rings, arms, terms)
    geometries = [s.geometry for s in optic.surfaces]
    return _Acquisition(
        optic,
        fields,
        waves,
        distribution,
        matrix,
        weights,
        terms,
        _fingerprint(optic),
        geometries,
    )


def _synthetic_defocus_control(matrix: Any, weights: Any) -> float:
    """Project a pure defocus OPD; the defocus coefficient must be 1.0."""
    keep_all = be.ones_like(matrix[:, 0]) > 0
    value = _scalar(_project(matrix[:, 3], matrix, weights, keep_all)[3])
    if abs(value - 1.0) > 1e-6:
        _refuse("synthetic pure-defocus control failed to project to unit defocus")
    return value


def _assemble_doc(acq: _Acquisition, captured: dict[str, Any]) -> dict[str, Any]:
    """Assemble the ``wfd_pack v1`` document from the captured states."""
    h, focus_z_lo, focus_z_hi = captured["focus"]
    return {
        "schema": SCHEMA,
        "zernike": {"type": "standard", "terms": acq.terms},
        "fields": [
            {
                "hx": float(fp.coord[0]),
                "hy": float(fp.coord[1]),
                "weight": float(fp.weight),
            }
            for fp in acq.fields
        ],
        "waves": [
            {"um": float(wp.value), "weight": float(wp.weight)} for wp in acq.waves
        ],
        "z0": be.to_numpy(captured["z0"]).tolist(),
        "native": {"nominal_criterion": captured["nominal"]},
        "lens": {"sha256": acq.initial, "topology_digest": None},
        "bfl0": captured["bfl0"],
        "rows": captured["rows"],
        "columns": {
            "focus": {
                "h": h,
                "z_lo": be.to_numpy(focus_z_lo).tolist(),
                "z_hi": be.to_numpy(focus_z_hi).tolist(),
            },
        },
        "limits": {"focus": [-4.0 * h, 4.0 * h]},
    }


def produce_pack(
    optic: Optic,
    tolerances: Sequence[Tolerance],
    *,
    terms: int = _DEFAULT_TERMS,
    rings: int = _DEFAULT_RINGS,
    arms: int = _DEFAULT_ARMS,
) -> ProductionResult:
    """Produce a validated focus-only ``BuildabilityPack`` from an optic.

    Captures nominal coefficients, each row at its required bounds, and the
    focus column at ``±h`` with ``h = 0.02 * abs(bfl0)``. Every write is
    restored in ``finally`` and fingerprint-verified; the final optic state
    must be bit-identical to the initial state. The document is validated with
    the F1 ``load_pack``. Never calls ``AnalyticTolerancing.run()``.

    The panel is validated first (see ``_buildability_panel``): legacy entries
    refuse ``gauge-input``; non-default laws refuse ``sampling-mismatch``,
    before any acquisition or write.
    """
    tolerances = list(tolerances)
    if not tolerances:
        _refuse("produce_pack needs at least one tolerance row")
    validate_panel(tolerances)
    keys = [_row_key(i, tol) for i, tol in enumerate(tolerances)]
    if len(set(keys)) != len(keys):
        _refuse("two tolerance rows share one identity key")
    acq = _build_acquisition(optic, terms, rings, arms)
    gram = _gram_residual(acq.matrix, acq.weights)
    bfl0 = _paraxial_bfl(optic)
    nominal, field_weights, wave_weights = acq.nominal_criterion()
    z0, nominal_dropped = acq.capture("nominal")
    if _scalar(be.linalg.norm(z0)) <= _NONVACUITY_TOL:
        _refuse("nominal capture is identically zero; the non-vacuity control failed")
    synthetic = _synthetic_defocus_control(acq.matrix, acq.weights)
    rows, response_norms, slope_ratios = [], [], []
    for index, tolerance in enumerate(tolerances):
        row_doc, norms, ratios = acq.capture_row(tolerance, index, z0)
        rows.append(row_doc)
        response_norms.append(norms)
        slope_ratios.append(ratios)
    h, t_nominal, focus_z_lo, focus_z_hi, focus_span = acq.capture_focus(bfl0)
    captured = {
        "z0": z0,
        "nominal": nominal,
        "bfl0": bfl0,
        "rows": rows,
        "focus": (h, focus_z_lo, focus_z_hi),
    }
    doc = _assemble_doc(acq, captured)
    pack = load_pack(doc)
    acq.verify_restored("final state")
    checks: dict[str, Any] = {
        "gram_residual": gram,
        "nonvacuity": {
            "synthetic_defocus": synthetic,
            "nominal_norm": _scalar(be.linalg.norm(z0)),
            "focus_span": focus_span,
        },
        "response_norms": response_norms,
        "slope_ratios": slope_ratios,
        "field_weights": field_weights,
        "wave_weights": wave_weights,
        "dropped_nodes_nominal": nominal_dropped,
    }
    restoration: dict[str, Any] = {
        "initial_fingerprint": acq.initial,
        "final_fingerprint": _fingerprint(optic),
        "bit_identical": True,
        "geometry_identity_preserved": True,
        "per_capture": acq.restoration,
        "t_nominal": t_nominal,
        "h": h,
    }
    return ProductionResult(pack=pack, doc=doc, checks=checks, restoration=restoration)
