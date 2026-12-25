"""Private focus-only pack reader for the buildability screen (F1).

Portions derived from optivibe-mcp, Apache-2.0,
``packages/optivibe-harness/src/optivibe_harness/tools/_wfd_gauge.py``,
commit ``a59540b60a79a656f12c323f6389cfc7e4037a36``.

Modifications from the source:

- Focus-only restriction: only the ``focus`` compensator column is admitted;
  push/tilt columns and fold rows are refused at the door.
- Refusal protocol translated: the source returns refusal dicts; this module
  raises ``AnalyticTolerancingError`` with ``gauge-input: <message>`` and code
  ``gauge-input`` (``compensation-unvalidated`` for push/tilt columns).
- Backend conversion: numeric paths use ``optiland.backend as be``; arrays are
  converted explicitly to NumPy when hashing or validating.
- Pack digest: SHA-256 covers canonical validated content only: schema, terms,
  validated field/wave geometry and normalized weights, validated captures,
  ordered semantic rows, nominal criterion, lens digest values, bfl0, and focus
  step/limits. Raw metadata, key order, list-versus-array representation, and
  unused capture sides do not affect it. Captures are normalized through the
  backend before hashing, and every numeric leaf uses the same Python-float
  conversion; unused row sides are JSON null rather than NaN placeholders.
- No engine coupling, no result store, no prior-vendor identifiers.

The validated result holds backend arrays and scalar metadata needed by the
later F2/F3 slices; it implements no drawing, solving, or scoring behavior.
"""

from __future__ import annotations

import hashlib
import json
import math
import numbers
from dataclasses import dataclass
from typing import Any

import optiland.backend as be
from optiland.tolerancing._term import AnalyticTolerancingError

SCHEMA = "wfd_pack v1"
"""The pack schema string this reader accepts."""

_COMPENSATOR_COLUMNS = ("focus",)
"""The only compensator column the focus-only reader admits."""

_UNSUPPORTED_COLUMNS = ("push_x", "push_y", "tilt_x", "tilt_y")
"""Compensator columns the source knows but this reader refuses."""

_CODE_INPUT = "gauge-input"
"""Refusal code for malformed or unsupported pack input."""

_CODE_COMPENSATION = "compensation-unvalidated"
"""Refusal code for push/tilt compensator columns."""


def _refuse(message: str, code: str = _CODE_INPUT) -> None:
    """Raise ``AnalyticTolerancingError`` with ``code: message``."""
    raise AnalyticTolerancingError(f"{code}: {message}", code)


def _is_finite_number(value: Any) -> bool:
    """Return True when ``value`` is a finite (non-bool) number."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _row_width_class(lo: Any, hi: Any) -> str:
    """Classify ``(lo, hi)`` as two_sided/one_sided/fixed/zero/malformed."""
    if not (_is_finite_number(lo) and _is_finite_number(hi)) or lo > hi:
        return "malformed"
    if lo == hi:
        return "zero" if lo == 0 else "fixed"
    if not (lo <= 0 <= hi):
        return "malformed"
    if lo == 0 or hi == 0:
        return "one_sided"
    return "two_sided"


def _to_nested_list(value: Any) -> Any:
    """Convert a JSON-like nested value to plain Python lists of floats."""
    if isinstance(value, (list, tuple)):
        return [_to_nested_list(item) for item in value]
    if be.is_array_like(value):
        return be.to_numpy(value).tolist()
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    _refuse("value is not a numeric array")


def _nested_shape(value: Any) -> tuple[int, ...] | None:
    """Return a rectangular nested-list shape, or ``None`` when ragged."""
    if not isinstance(value, list):
        return ()
    if not value:
        return (0,)
    child_shapes = [_nested_shape(item) for item in value]
    first = child_shapes[0]
    if first is None or any(shape != first for shape in child_shapes[1:]):
        return None
    return (len(value),) + first


def _check_finite_nested(value: Any, what: str) -> None:
    """Check that every leaf of a nested list is finite; refuse otherwise."""
    if isinstance(value, list):
        for item in value:
            _check_finite_nested(item, what)
    elif not math.isfinite(value):
        _refuse(f"{what} holds a non-finite value")


def _read_capture(value: Any, shape: tuple[int, ...], what: str) -> list:
    """Validate a capture value and return it as plain nested lists.

    Raises:
        AnalyticTolerancingError: If not numeric, wrong shape, or non-finite.
    """
    try:
        nested = _to_nested_list(value)
    except AnalyticTolerancingError:
        _refuse(f"{what} is not a numeric array")
    actual = _nested_shape(nested)
    if actual is None:
        _refuse(f"{what} has ragged shape, expected {shape}")
    if actual != shape:
        _refuse(f"{what} has shape {actual}, expected {shape}")
    _check_finite_nested(nested, what)
    # Normalize after rectangularity and finiteness checks so ragged input is
    # refused above rather than leaking a backend conversion error.
    return be.to_numpy(be.asarray(nested)).tolist()


def _as_finite_float_pair(value: Any, what: str) -> tuple[float, float]:
    """Validate a finite ordered [lo, hi] pair such as ``limits.focus``."""
    if not (
        isinstance(value, (list, tuple))
        and len(value) == 2
        and all(_is_finite_number(x) for x in value)
        and value[0] < value[1]
    ):
        _refuse(f"{what} must be a finite ordered [lo, hi] pair")
    return float(value[0]), float(value[1])


def _canonical_scalar(value: Any) -> float:
    """Return one finite Python float for every supported numeric scalar."""
    if isinstance(value, bool) or type(value).__name__ == "bool":
        number = float(value)
    elif isinstance(value, numbers.Real):
        # Convert by numeric value, never by backend-dependent str formatting.
        number = float(value)
    else:
        _refuse("value is not a numeric array")
    if not math.isfinite(number):
        _refuse("value is not a numeric array")
    return 0.0 if number == 0.0 else number


def _canonical_nested(value: Any) -> Any:
    """Convert validated numeric content to canonical plain Python lists."""
    if isinstance(value, (list, tuple)):
        return [_canonical_nested(item) for item in value]
    if be.is_array_like(value):
        array = be.to_numpy(value)
        if array.ndim == 0:
            return _canonical_scalar(array[()])
        return [_canonical_nested(array[index]) for index in range(array.shape[0])]
    return _canonical_scalar(value)


def _canonical_metadata(value: Any) -> Any:
    """Return a JSON-safe digest value without stringifying raw objects."""
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, numbers.Real):
        try:
            if math.isfinite(float(value)):
                return _canonical_scalar(value)
        except (TypeError, ValueError, OverflowError):
            pass
    return None


def _pack_sha256(content: dict[str, Any]) -> str:
    """Hash canonical validated content, excluding raw metadata and arrays.

    Unused row sides are JSON ``null`` rather than NaN placeholders. Numeric
    leaves are finite plain Python floats; signed zero is normalized.
    """
    blob = json.dumps(content, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(blob.encode()).hexdigest()


@dataclass(frozen=True)
class BuildabilityPack:
    """A validated focus-only pack: backend arrays plus scalar metadata.

    Built only by :func:`load_pack`. Immutable-ish: array attributes are
    backend arrays held by reference; scalar metadata is fixed at construction.
    Carries the data later F2/F3 slices need; implements no drawing, solving,
    or scoring behavior.

    Attributes:
        doc: The original pack document.
        keys: The ordered unique row keys.
        rows: The ordered row definitions, as given.
        F, W, T, K: Number of fields, wavelengths, Zernike terms, and rows.
        fields, waves: The field and wavelength definitions.
        field_weights, wave_weights: Normalized weights as backend arrays.
        z0: Nominal Zernike coefficients, backend array ``[F][W][T]``.
        row_z_lo, row_z_hi: Per-row captures, backend array ``[K][F][W][T]``.
        row_lo, row_hi: Per-row bounds as backend arrays ``[K]``.
        row_widths, row_modes: Per-row width class and mode, in order.
        nominal_criterion: The native nominal criterion (finite, non-negative).
        bfl0: The nominal back focal length (0.0 when absent).
        focus_h: The focus column step ``h`` (positive).
        focus_z_lo, focus_z_hi: Focus column captures, backend array ``[F][W][T]``.
        focus_limits: The declared focus displacement bounds ``(lo, hi)``.
        lens_sha256, topology_digest: Lens digests recorded in the pack.
        sha256: The deterministic pack SHA-256.
    """

    doc: dict[str, Any]
    keys: tuple[str, ...]
    rows: tuple[dict[str, Any], ...]
    F: int
    W: int
    T: int
    K: int
    fields: tuple[dict[str, Any], ...]
    waves: tuple[dict[str, Any], ...]
    field_weights: Any
    wave_weights: Any
    z0: Any
    row_z_lo: Any
    row_z_hi: Any
    row_lo: Any
    row_hi: Any
    row_widths: tuple[str, ...]
    row_modes: tuple[str, ...]
    nominal_criterion: float
    bfl0: float
    focus_h: float
    focus_z_lo: Any
    focus_z_hi: Any
    focus_limits: tuple[float, float]
    lens_sha256: str | None
    topology_digest: str | None
    sha256: str


def _validate_fields_waves(
    fields: Any, waves: Any
) -> tuple[tuple[dict[str, Any], ...], tuple[dict[str, Any], ...], Any, Any]:
    """Validate field/wavelength lists and return them with normalized weights.

    Raises:
        AnalyticTolerancingError: On malformed entries or bad weights.
    """
    if not (isinstance(fields, list) and fields and isinstance(waves, list) and waves):
        _refuse("fields and waves must be non-empty lists")
    for what, items, keys in (
        ("fields", fields, ("hx", "hy", "weight")),
        ("waves", waves, ("um", "weight")),
    ):
        for i, item in enumerate(items):
            if not (
                isinstance(item, dict)
                and all(_is_finite_number(item.get(k)) for k in keys)
            ):
                _refuse(f"{what}[{i}] lacks finite {'/'.join(keys)}")
    fw = [float(f["weight"]) for f in fields]
    ww = [float(w["weight"]) for w in waves]
    if any(w < 0 for w in fw) or not sum(fw) > 0:
        _refuse("field weights must be non-negative with a positive sum")
    if any(w < 0 for w in ww) or not sum(ww) > 0:
        _refuse("wave weights must be non-negative with a positive sum")
    fw_sum, ww_sum = sum(fw), sum(ww)
    return (
        tuple(fields),
        tuple(waves),
        be.asarray([w / fw_sum for w in fw]),
        be.asarray([w / ww_sum for w in ww]),
    )


def _required_captures(width: str, lo: float) -> tuple[str, ...]:
    """Return the capture sides required for a row of the given width."""
    return {
        "two_sided": ("z_lo", "z_hi"),
        "one_sided": ("z_hi",) if lo == 0 else ("z_lo",),
        "fixed": ("z_lo",),
        "zero": (),
    }[width]


def _validate_row(
    row: Any,
    i: int,
    shape: tuple[int, ...],
    seen: set[str],
) -> tuple[str, str, str, list | None, list | None]:
    """Validate one row; return ``(key, width, mode, z_lo, z_hi)`` nested lists.

    Capture sides that are not required are ``None``. Updates ``seen`` in place.

    Raises:
        AnalyticTolerancingError: On duplicate keys, malformed widths, fold
            rows, or missing/malformed captures.
    """
    if not isinstance(row, dict) or not isinstance(row.get("key"), str):
        _refuse(f"rows[{i}] has no string key")
    key = row["key"]
    lo, hi = row.get("lo"), row.get("hi")
    if key in seen:
        _refuse(f"row {key} appears twice")
    seen.add(key)
    width = _row_width_class(lo, hi)
    if width == "malformed":
        _refuse(
            f"row {key}: malformed width (lo={lo!r}, hi={hi!r}; the bounds "
            "must be finite, ordered and bracket 0)"
        )
    if row.get("width") != width or row.get("mode") not in ("edit", "fold"):
        _refuse(
            f"row {key}: width {row.get('width')!r} / mode {row.get('mode')!r} "
            f"disagree with (lo, hi) = ({lo!r}, {hi!r})"
        )
    if row["mode"] == "fold":
        _refuse(f"row {key}: fold rows are not supported by the focus-only reader")
    need = _required_captures(width, lo)
    captures: dict[str, list | None] = {"z_lo": None, "z_hi": None}
    for side in ("z_lo", "z_hi"):
        if side in need:
            captures[side] = _read_capture(row.get(side), shape, f"row {key} {side}")
    if width == "fixed":
        captures["z_hi"] = captures["z_lo"]
    return key, width, row["mode"], captures["z_lo"], captures["z_hi"]


def _validate_rows(
    rows: Any, shape: tuple[int, ...]
) -> tuple[
    tuple[str, ...],
    tuple[dict[str, Any], ...],
    Any,
    Any,
    Any,
    Any,
    tuple[str, ...],
    tuple[str, ...],
    list[dict[str, Any]],
]:
    """Validate the ordered row list and build per-row capture arrays.

    Captures are accumulated as plain Python nested lists first (NaN for absent
    sides) and converted to backend arrays once, avoiding in-place backend
    operations that torch grad mode forbids.

    Raises:
        AnalyticTolerancingError: On any row validation failure.
    """
    if not isinstance(rows, list):
        _refuse("rows is not a list")
    nan_cube = [
        [[float("nan")] * shape[2] for _ in range(shape[1])] for _ in range(shape[0])
    ]
    z_lo_list: list[list] = []
    z_hi_list: list[list] = []
    canonical: list[dict[str, Any]] = []
    keys: list[str] = []
    seen: set[str] = set()
    widths: list[str] = []
    modes: list[str] = []
    for i, row in enumerate(rows):
        key, width, mode, z_lo, z_hi = _validate_row(row, i, shape, seen)
        keys.append(key)
        widths.append(width)
        modes.append(mode)
        z_lo_list.append(nan_cube if z_lo is None else z_lo)
        z_hi_list.append(nan_cube if z_hi is None else z_hi)
        need = _required_captures(width, row["lo"])
        canonical.append(
            {
                "key": key,
                "lo": _canonical_scalar(row["lo"]),
                "hi": _canonical_scalar(row["hi"]),
                "width": width,
                "mode": mode,
                "z_lo": _canonical_nested(z_lo) if "z_lo" in need else None,
                "z_hi": _canonical_nested(z_hi) if "z_hi" in need else None,
            }
        )
        if width == "fixed":
            canonical[-1]["z_hi"] = canonical[-1]["z_lo"]
    return (
        tuple(keys),
        tuple(rows),
        be.asarray(z_lo_list),
        be.asarray(z_hi_list),
        be.asarray([float(r["lo"]) for r in rows]),
        be.asarray([float(r["hi"]) for r in rows]),
        tuple(widths),
        tuple(modes),
        canonical,
    )


def _validate_focus_column(
    columns: Any, shape: tuple[int, ...]
) -> tuple[float, Any, Any, Any, Any]:
    """Validate the single ``focus`` compensator column.

    Returns:
        A tuple of the step ``h``, the lower capture array, and the upper
        capture array.

    Raises:
        AnalyticTolerancingError: On missing, unknown, unsupported, or
            malformed columns.
    """
    if not isinstance(columns, dict):
        _refuse("columns is not an object")
    for name in sorted(k for k in columns if k not in _COMPENSATOR_COLUMNS):
        if name in _UNSUPPORTED_COLUMNS:
            _refuse(
                f"the pack carries unsupported compensator column {name!r}; "
                "only focus is validated here",
                _CODE_COMPENSATION,
            )
        _refuse(
            f"the pack carries unknown compensator column {name!r}; "
            f"this reader solves {list(_COMPENSATOR_COLUMNS)} only"
        )
    if "focus" not in columns:
        _refuse("the pack has no compensator column (columns.focus is required)")
    doc_col = columns["focus"]
    if not isinstance(doc_col, dict):
        _refuse("columns.focus is not an object")
    step = doc_col.get("h")
    if not _is_finite_number(step) or step <= 0:
        _refuse("columns.focus step is missing or not positive")
    z_lo_nested = _read_capture(doc_col.get("z_lo"), shape, "focus.z_lo")
    z_hi_nested = _read_capture(doc_col.get("z_hi"), shape, "focus.z_hi")
    return (
        float(step),
        be.asarray(z_lo_nested),
        be.asarray(z_hi_nested),
        _canonical_nested(z_lo_nested),
        _canonical_nested(z_hi_nested),
    )


def load_pack(
    doc: dict[str, Any], expect_lens_sha: str | None = None
) -> BuildabilityPack:
    """Validate a JSON-like ``wfd_pack v1`` document and return a pack.

    Only the focus-only subset is admitted: fold rows, push/tilt columns, and
    unknown compensator columns are refused. Field and wavelength weights are
    normalized to sum to 1. The returned object holds backend arrays.

    Args:
        doc: The pack document (JSON-like nested dicts/lists).
        expect_lens_sha: When given, the pack's ``lens.sha256`` must match.

    Returns:
        BuildabilityPack: The validated pack.

    Raises:
        AnalyticTolerancingError: With code ``gauge-input`` on any schema,
            shape, width, finiteness, or dimension problem; with code
            ``compensation-unvalidated`` on push/tilt columns.
    """
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        _refuse(f"the pack schema is not {SCHEMA!r}")
    terms = (doc.get("zernike") or {}).get("terms")
    if not (isinstance(terms, int) and not isinstance(terms, bool) and terms >= 4):
        _refuse("zernike.terms is missing or below 4")
    fields, waves = doc.get("fields"), doc.get("waves")
    fields_t, waves_t, field_weights, wave_weights = _validate_fields_waves(
        fields, waves
    )
    F, W = len(fields), len(waves)
    shape = (F, W, terms)
    z0_nested = _read_capture(doc.get("z0"), shape, "z0")
    z0 = be.asarray(z0_nested)
    lens = doc.get("lens") or {}
    if expect_lens_sha is not None and lens.get("sha256") != expect_lens_sha:
        _refuse("the pack lens digest does not match the loaded lens")
    nominal = (doc.get("native") or {}).get("nominal_criterion")
    if not (_is_finite_number(nominal) and nominal >= 0):
        _refuse(
            "native.nominal_criterion is missing or not a finite non-negative number"
        )
    (
        keys,
        rows_t,
        row_z_lo,
        row_z_hi,
        row_lo,
        row_hi,
        row_widths,
        row_modes,
        canonical_rows,
    ) = _validate_rows(doc.get("rows"), shape)
    (
        focus_h,
        focus_z_lo,
        focus_z_hi,
        canonical_focus_z_lo,
        canonical_focus_z_hi,
    ) = _validate_focus_column(doc.get("columns"), shape)
    limits = doc.get("limits") or {}
    focus_limits = _as_finite_float_pair(limits.get("focus"), "limits.focus")
    bfl0 = float(doc["bfl0"]) if _is_finite_number(doc.get("bfl0")) else 0.0
    field_weight_sum = sum(float(field["weight"]) for field in fields_t)
    wave_weight_sum = sum(float(wave["weight"]) for wave in waves_t)
    canonical_content = {
        "schema": SCHEMA,
        "terms": terms,
        "fields": [
            {
                "hx": _canonical_scalar(field["hx"]),
                "hy": _canonical_scalar(field["hy"]),
                "weight": _canonical_scalar(float(field["weight"]) / field_weight_sum),
            }
            for field in fields_t
        ],
        "waves": [
            {
                "um": _canonical_scalar(wave["um"]),
                "weight": _canonical_scalar(float(wave["weight"]) / wave_weight_sum),
            }
            for wave in waves_t
        ],
        "z0": _canonical_nested(z0_nested),
        "rows": canonical_rows,
        "native": {"nominal_criterion": _canonical_scalar(nominal)},
        "lens": {
            "sha256": _canonical_metadata(lens.get("sha256")),
            "topology_digest": _canonical_metadata(lens.get("topology_digest")),
        },
        "bfl0": _canonical_scalar(bfl0),
        "columns": {
            "focus": {
                "h": _canonical_scalar(focus_h),
                "z_lo": canonical_focus_z_lo,
                "z_hi": canonical_focus_z_hi,
            }
        },
        "limits": {"focus": [_canonical_scalar(value) for value in focus_limits]},
    }
    return BuildabilityPack(
        doc=doc,
        keys=keys,
        rows=rows_t,
        F=F,
        W=W,
        T=terms,
        K=len(keys),
        fields=fields_t,
        waves=waves_t,
        field_weights=field_weights,
        wave_weights=wave_weights,
        z0=z0,
        row_z_lo=row_z_lo,
        row_z_hi=row_z_hi,
        row_lo=row_lo,
        row_hi=row_hi,
        row_widths=row_widths,
        row_modes=row_modes,
        nominal_criterion=float(nominal),
        bfl0=bfl0,
        focus_h=focus_h,
        focus_z_lo=focus_z_lo,
        focus_z_hi=focus_z_hi,
        focus_limits=focus_limits,
        lens_sha256=lens.get("sha256"),
        topology_digest=lens.get("topology_digest"),
        sha256=_pack_sha256(canonical_content),
    )
