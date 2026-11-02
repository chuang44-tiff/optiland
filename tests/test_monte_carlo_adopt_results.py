"""PR-U1 pins for ``MonteCarlo.adopt_results`` (I1 Part B, REQ-016a/REQ-061).

Tests for increment I1 Part B (upstream PR-U1) of the tolerancing roadmap. They
pin the not-yet-existing public method ``MonteCarlo.adopt_results(results)``: a
non-empty ``pandas.DataFrame`` becomes the stored results source (renderable by
the MC views), while an empty frame or a non-DataFrame input is refused with
``ValueError``. The file is expected RED until PR-U1 lands: every
``adopt_results()`` call fails with an ``AttributeError`` because the method
does not exist yet. Checks use the public API only (``get_results()``).
"""

from __future__ import annotations

import matplotlib
import pandas as pd
import pytest

from optiland.samples.objectives import ReverseTelephoto
from optiland.tolerancing.core import Tolerancing
from optiland.tolerancing.monte_carlo import MonteCarlo
from optiland.tolerancing.perturbation import DistributionSampler

matplotlib.use("Agg")  # use non-interactive backend for testing


@pytest.fixture
def monte_carlo(set_test_backend):
    """MonteCarlo over a minimal sample optic (existing MC-suite pattern)."""
    optic = ReverseTelephoto()
    tolerancing = Tolerancing(optic)
    tolerancing.add_operand(operand_type="f1", input_data={"optic": optic})
    sampler = DistributionSampler("normal", loc=100, scale=2)
    tolerancing.add_perturbation("radius", sampler, surface_number=1)
    return MonteCarlo(tolerancing)


def test_adopt_validates_and_stores(set_test_backend, monte_carlo):
    """REQ-016a/REQ-061: a non-empty frame becomes the stored results source."""
    frame = pd.DataFrame(
        {"Radius of Curvature, Surface 1": [99.0, 101.5], "0: f1": [5.01, 4.98]}
    )
    monte_carlo.adopt_results(frame)
    results = monte_carlo.get_results()
    assert isinstance(results, pd.DataFrame)
    assert not results.empty
    assert results is frame or results.equals(frame)


@pytest.mark.parametrize(
    ("bad_results", "match"),
    [
        (pd.DataFrame(), None),
        ({"0: f1": [5.0, 5.1]}, "DataFrame"),
        ([5.0, 5.1], "DataFrame"),
    ],
    ids=["empty-frame", "dict", "list"],
)
def test_adopt_results_semantics(set_test_backend, monte_carlo, bad_results, match):
    """REQ-061: empty frames and non-DataFrame input raise ValueError.

    The non-DataFrame refusals must mention the DataFrame requirement.
    """
    with pytest.raises(ValueError, match=match):
        monte_carlo.adopt_results(bad_results)
