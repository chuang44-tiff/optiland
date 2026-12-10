"""Tests for the per-surface ray block."""

from __future__ import annotations

import copy
import math

from test_loader import DOUBLET

from optivibe_gym.patent_loader import row_to_design
from optivibe_gym.raydata import COLUMNS, surface_rows, surface_table


def test_marginal_angle_on_the_first_surface_matches_snell_geometry():
    """An axial ray parallel to the axis meets a sphere at asin(y / R)."""
    design = row_to_design(copy.deepcopy(DOUBLET)).design
    rows = surface_rows(design)
    r = design.surfaces[0].radius
    y = rows[0]["y_mar"]
    assert math.isclose(abs(rows[0]["aoi_mar"]), math.degrees(math.asin(y / r)), rel_tol=1e-3)


def test_chief_ray_crosses_the_axis_at_the_stop():
    """The chief ray height is zero at the stop surface."""
    design = row_to_design(copy.deepcopy(DOUBLET)).design
    rows = surface_rows(design)
    stop = design.stop_index
    assert abs(rows[stop]["y_chf"]) < 1e-6 * max(1.0, abs(rows[0]["y_mar"]))


def test_table_has_one_row_per_surface():
    design = row_to_design(copy.deepcopy(DOUBLET)).design
    lines = surface_table(design).splitlines()
    assert lines[0].split() == list(COLUMNS)
    assert len(lines) == 1 + len(design.surfaces)
