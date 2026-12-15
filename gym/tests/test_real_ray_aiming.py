"""Real (robust) ray aiming on every lens; unaimable rays vignetted; chief check.

Owner, 2026-12-14: "no use ray aiming for all this is the only proper way".
The lenses are the Cooke triplet (``test_stabilise.TRIPLET``) at larger half
fields, with the stop on its third surface: at 25 deg every ray aims; at 30 deg
the lower rim ray at full field does not exist in the lens (the chief ray
still aims); at 40 deg the chief ray itself cannot be aimed.
"""

from __future__ import annotations

import copy
import math
import warnings

import numpy as np
import pytest
from optivibe_gym import raydata
from optivibe_gym.patent_loader import row_to_design
from optivibe_gym.scoring import ScoreConfig, measure
from optivibe_gym.stabilise import stabilise_row, with_stop
from optivibe_gym.to_optiland import chief_rays_aim, to_optic, unaimable_chief_field
from test_stabilise import TRIPLET

STOP_SURFACE = 3  # index into design.surfaces


def _row(half_field: float) -> dict:
    row = copy.deepcopy(TRIPLET)
    row["spec"]["field"]["max"] = half_field
    return row


def _design(half_field: float):
    return with_stop(row_to_design(_row(half_field)).design, STOP_SURFACE)


def _stop_heights(optic, design) -> tuple[float, float, float, float]:
    """Heights at the stop of: full-field chief, +rim, -rim; axial marginal."""
    k = max(len(design.object_medium), 1) + STOP_SURFACE
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for hy, py in ((1.0, 0.0), (1.0, 1.0), (1.0, -1.0), (0.0, 1.0)):
            optic.trace_generic(0.0, hy, 0.0, py, 0.5876)
            out.append(float(np.ravel(optic.surfaces.y)[k]))
    return tuple(out)


def test_robust_aiming_is_always_on():
    """Every lens is built with robust aiming, wide field or not."""
    for fm in (14.0, 25.0):
        optic = to_optic(_design(fm))
        assert optic.ray_tracer.ray_aiming_config["mode"] == "robust"


def test_wide_field_beam_crosses_the_real_stop():
    """Full-field chief ray at the stop centre, rim rays at the axial stop height."""
    d = _design(25.0)
    chief, upper, lower, axial = _stop_heights(to_optic(d), d)
    assert abs(chief) < 1e-6
    assert upper == pytest.approx(axial, abs=1e-4)
    assert lower == pytest.approx(-axial, abs=1e-4)


def _unaimable_lower_rim(optic) -> bool:
    y, _, _ = raydata._ray(optic, 1.0, -1.0)
    return all(math.isnan(v) for v in y)


def test_unaimable_lower_rim_ray_is_vignetted_not_fatal():
    """30 deg: the full-field lower rim ray does not exist; heights stay finite."""
    d = _design(30.0)
    optic = to_optic(d)
    assert _unaimable_lower_rim(optic)  # the fixture really has that ray missing
    assert chief_rays_aim(optic)
    heights = raydata.rim_heights(optic)
    assert len(heights) == len(optic.surfaces.surfaces)
    assert all(math.isfinite(h) and h > 0 for h in heights[1:])
    clear = raydata.clear_apertures(d, 0.7, optic)
    assert len(clear) == len(d.surfaces)
    assert all(c is not None and math.isfinite(c) and c > 0 for c in clear)
    # The surviving rays set the heights: the axial marginal ray at the stop.
    axial = raydata._ray(optic, 0.0, 1.0)[0][1 + STOP_SURFACE]
    assert heights[1 + STOP_SURFACE] >= abs(axial) - 1e-9


def test_unaimable_chief_ray_is_reported_at_its_field():
    """40 deg: no chief ray can be aimed; 25 deg: all can."""
    assert chief_rays_aim(to_optic(_design(25.0)))
    assert unaimable_chief_field(to_optic(_design(25.0))) is None
    optic = to_optic(_design(40.0))
    assert not chief_rays_aim(optic)
    assert unaimable_chief_field(optic) == 1.0


def test_stabilise_drops_a_lens_whose_chief_ray_cannot_be_aimed():
    """The row is dropped with the field named, not scored on the rays left."""
    report = stabilise_row(_row(40.0))
    assert report["kept"] is False
    assert report["reason"] == "chief ray cannot be aimed at field 1"


def test_stabilise_drops_a_patent_stated_stop_whose_chief_ray_fails():
    """At 32 deg a plane in the gap after surface 2 aims, one in the gap after
    surface 4 does not. A stated stop is not moved by a scan: the stop stated in
    the gap after 4 (text) drops the row, the one after 2 does not drop it."""
    from optivibe_gym.stabilise import air_gaps, insert_stop_plane

    base = row_to_design(_row(32.0)).design
    aimed = {
        g: unaimable_chief_field(
            to_optic(insert_stop_plane(base, g, base.surfaces[g].thickness / 2))
        )
        is None
        for g in air_gaps(base)
    }
    assert aimed == {1: True, 3: False}  # the fixture is mixed
    row = _row(32.0)
    row["stop_as_printed"] = "between 4 and 5"
    report = stabilise_row(row)
    assert report["kept"] is False
    assert report["reason"] == "chief ray cannot be aimed at field 1"
    assert report["stop_source"] == "patent text"


def test_measure_fails_a_lens_whose_chief_ray_cannot_be_aimed(monkeypatch):
    """Scoring treats it as untraceable: ok False, trace_failed. The polish is
    stubbed out (it raises on this lens by itself). The explicit chief check in
    ``measure`` is not what fails it here: ``_wfe`` raises for this lens too, so the
    check is defence in depth and this test does not prove it (see the report)."""
    from optivibe_gym import scoring

    monkeypatch.setattr(scoring, "optimize", lambda design, *a, **k: design)
    cfg = ScoreConfig(opt_iters=2, rings=3, opt_rings=3)
    got = measure(_design(40.0), 50.0, cfg)
    assert got.ok is False
    assert got.issue == "trace_failed"
    assert got.error == "ValueError"
