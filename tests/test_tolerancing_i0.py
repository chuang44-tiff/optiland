"""I0 drive-by pins for the tolerancing package.

Tests for increment I0 (drive-by fixes) of the tolerancing roadmap. They pin
two contract facts: ``MonteCarlo`` is importable from ``optiland.tolerancing``,
and the ``Tolerancing`` docstring makes no claim of a ``_optic_nominal``
deep-copy attribute (none exists; reset scope is registered variables only).
"""

from __future__ import annotations


def test_tolerancing_exports_monte_carlo(set_test_backend):
    """``MonteCarlo`` must be importable from ``optiland.tolerancing`` itself."""
    from optiland.tolerancing import MonteCarlo
    from optiland.tolerancing.monte_carlo import MonteCarlo as MonteCarloSource

    assert MonteCarlo is MonteCarloSource


def test_tolerancing_docstring_no_phantom_attr(set_test_backend):
    """The docstring must not claim an ``_optic_nominal`` deep copy exists."""
    from optiland.tolerancing import Tolerancing

    doc = Tolerancing.__doc__ or ""
    assert "_optic_nominal" not in doc

    normalized = " ".join(doc.split()).lower()
    assert "deep copy of the optic object" not in normalized
