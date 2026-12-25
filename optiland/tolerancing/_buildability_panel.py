"""Private ordered-panel validation for the focus-only buildability screen.

Validates every entry of the ordered panel passed to the F2 ``produce_pack``
producer before any acquisition, trace, or optic write. Only actual ``Tolerance``
rows are supported; a legacy ``Perturbation`` (or any other unsupported entry)
refuses with ``AnalyticTolerancingError`` code ``gauge-input``. Each supported
``Tolerance`` must use only the built-in ``TruncatedNormal(num_sigma=2.0)``
sampling law; any other law (``uniform``, ``parabolic``, ``end_point``, a custom
``Distribution`` instance, or ``TruncatedNormal`` with any other ``num_sigma``)
refuses with code ``sampling-mismatch``.

The validation is pure: it reads the panel, the tolerances, and their
distributions without mutating the panel, the optic, any registry, or any
global state. It uses ordinary Python scalar/type checks only (no backend
numerics).

Refusals raise ``AnalyticTolerancingError`` with the ``code: message``
convention, matching the producer and screen refusal style.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from optiland.tolerancing._term import AnalyticTolerancingError
from optiland.tolerancing.distributions import TruncatedNormal
from optiland.tolerancing.tolerance import Tolerance

if TYPE_CHECKING:
    from collections.abc import Sequence

_CODE_GAUGE = "gauge-input"
"""Refusal code for unsupported panel entries (legacy Perturbation etc.)."""

_CODE_SAMPLING = "sampling-mismatch"
"""Refusal code for a non-default sampling law on a supported Tolerance row."""

_DEFAULT_NUM_SIGMA = 2.0
"""The only accepted ``TruncatedNormal.num_sigma`` (the fixed F3 draw law)."""


def _refuse(message: str, code: str) -> None:
    """Raise ``AnalyticTolerancingError`` with ``code: message``."""
    raise AnalyticTolerancingError(f"{code}: {message}", code)


def _is_default_law(distribution: object) -> bool:
    """Return True only for the built-in default ``TruncatedNormal(2.0)`` law."""
    return (
        isinstance(distribution, TruncatedNormal)
        and float(distribution.num_sigma) == _DEFAULT_NUM_SIGMA
    )


def validate_panel(tolerances: Sequence[Tolerance]) -> None:
    """Validate every entry of the ordered panel before any acquisition or write.

    Only actual ``Tolerance`` rows are supported. A legacy ``Perturbation`` or
    any other unsupported entry refuses with code ``gauge-input``. Each
    ``Tolerance`` must use only the built-in ``TruncatedNormal(num_sigma=2.0)``
    sampling law; any other law refuses with code ``sampling-mismatch``.

    Args:
        tolerances: The ordered panel entries to validate.

    Raises:
        AnalyticTolerancingError: With code ``gauge-input`` on an unsupported
            panel entry, or ``sampling-mismatch`` on a non-default sampling law.
    """
    for index, entry in enumerate(tolerances):
        if not isinstance(entry, Tolerance):
            name = type(entry).__name__
            _refuse(
                f"panel row {index} is a {name}, not a Tolerance; legacy "
                "Perturbation and other unsupported panel entries are not "
                "supported by the focus-only producer",
                _CODE_GAUGE,
            )
        if not _is_default_law(entry.distribution):
            law = type(entry.distribution).__name__
            num_sigma = getattr(entry.distribution, "num_sigma", None)
            detail = (
                f" (num_sigma={num_sigma!r})"
                if isinstance(entry.distribution, TruncatedNormal)
                else ""
            )
            _refuse(
                f"panel row {index} ({entry.label}) uses sampling law {law}{detail}; "
                "only the built-in TruncatedNormal(num_sigma=2.0) default is "
                "supported",
                _CODE_SAMPLING,
            )
