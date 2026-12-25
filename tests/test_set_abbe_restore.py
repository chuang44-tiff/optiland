"""Tests for ``OpticUpdater.set_abbe`` restore and ``set_conic`` stray-``k``.

Acceptance contract: ``set_abbe(v)`` then ``set_abbe(v0)`` (the original
value, measured before any write) returns the surface to the original
material object with its original dispersion, and ``set_conic`` never
creates an inert ``k`` attribute on a geometry that has none.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import optiland.backend as be
from optiland import materials
from optiland.coordinate_system import CoordinateSystem
from optiland.geometries import (
    GridSagGeometry,
    Plane,
    PlaneGrating,
    SagErrorGeometry,
    StandardGeometry,
)
from optiland.optic import Optic
from optiland.samples import CookeTriplet

from .utils import assert_allclose

# Fraunhofer F, d, C lines plus the model wavelength grid: all inside every
# material class's valid range.
WAVELENGTHS = (0.45, 0.4861327, 0.55, 0.5875618, 0.6562725, 0.65)


def build_model(material, primary=0.55):
    """One-lens optic (mirrors tests/test_materials.py ``build_model``)."""
    lens = Optic()
    lens.fields.set_type("angle")
    lens.fields.add(0, 0)
    lens.wavelengths.add(primary)
    lens.set_aperture("EPD", 2)
    lens.surfaces.add(index=0)
    lens.surfaces.add(index=1, material=material, radius=10, thickness=10, is_stop=True)
    lens.surfaces.add(index=2, radius=-10, thickness=10)
    lens.surfaces.add(index=3, radius=np.inf)
    return lens


def _scalar(value):
    """First element of a backend array or tensor as a Python float."""
    return float(np.ravel(be.to_numpy(value))[0])


def measured_vd(lens, surface_number):
    """The vd ``set_abbe`` would read for this surface, before any write."""
    return float(be.to_numpy(lens.surfaces.abbe()[surface_number]))


def dispersion_snapshot(lens, surface_number):
    """Indices at the snapshot wavelengths, from the live material object."""
    material = lens.surfaces[surface_number].material_post
    return tuple(material.n(wavelength) for wavelength in WAVELENGTHS)


def criterion_tolerances():
    """f2() comparison tolerances: exact on NumPy, 1e-12 on torch."""
    if be.get_backend() == "torch":
        return {"rtol": 1e-12, "atol": 1e-12}
    return {"rtol": 0, "atol": 0}


def assert_snapshot_and_criterion(lens, surface_number, snapshot, f2_before):
    """Bit-exact dispersion restore plus criterion equality after restore."""
    for wavelength, before in zip(WAVELENGTHS, snapshot, strict=False):
        assert_allclose(
            lens.surfaces[surface_number].material_post.n(wavelength),
            before,
            rtol=0,
            atol=0,
        )
    assert_allclose(lens.paraxial.f2(), f2_before, **criterion_tolerances())


def assert_intermediate_state(lens, surface_number, original, value):
    """First changed write converts to a fresh ModelMaterial with ``value``."""
    current = lens.surfaces[surface_number].material_post
    assert current is not original
    assert isinstance(current, materials.ModelMaterial)
    assert_allclose(current.vd, value, rtol=0, atol=1e-12)
    return current


def test_catalog_round_trip_restores_identity(set_test_backend):
    lens = CookeTriplet()
    original = lens.surfaces[1].material_post
    v0 = measured_vd(lens, 1)
    snapshot = dispersion_snapshot(lens, 1)
    f2_before = lens.paraxial.f2()

    lens.updater.set_abbe(v0 + 2.0, 1)
    assert_intermediate_state(lens, 1, original, v0 + 2.0)

    lens.updater.set_abbe(v0, 1)
    assert lens.surfaces[1].material_post is original
    # The catalog file model is back, not a fitted replacement.
    assert getattr(lens.surfaces[1].material_post, "filename", None) is not None
    assert getattr(lens.surfaces[1].material_post, "coefficients", None) is not None
    assert_snapshot_and_criterion(lens, 1, snapshot, f2_before)


def test_catalog_round_trip_other_glass(set_test_backend):
    lens = build_model(materials.Material("N-BK7"))
    original = lens.surfaces[1].material_post
    v0 = measured_vd(lens, 1)
    snapshot = dispersion_snapshot(lens, 1)
    f2_before = lens.paraxial.f2()

    lens.updater.set_abbe(v0 + 2.0, 1)
    assert_intermediate_state(lens, 1, original, v0 + 2.0)

    lens.updater.set_abbe(v0, 1)
    assert lens.surfaces[1].material_post is original
    assert_snapshot_and_criterion(lens, 1, snapshot, f2_before)


def test_model_material_round_trip_in_place(set_test_backend):
    material = materials.ModelMaterial(1.5168, 64.17, 0.0)
    lens = build_model(material)
    # Restore with the stored vd, not the computed one: surfaces.abbe() lands
    # 1 ULP off on torch float64, and the in-place path has no stash, so only
    # the stored vd restores bit-exactly.
    stored_vd = material.vd
    snapshot = dispersion_snapshot(lens, 1)
    f2_before = lens.paraxial.f2()

    lens.updater.set_abbe(66.0, 1)
    # In place: same object, and every other parameter untouched.
    assert lens.surfaces[1].material_post is material
    assert_allclose(material.vd, 66.0, rtol=0, atol=1e-12)
    assert_allclose(material.nd, 1.5168, rtol=0, atol=1e-12)
    assert_allclose(material.dPgf, 0.0, rtol=0, atol=1e-12)
    assert material.p_ref is None
    assert material.lambda_ref is None

    lens.updater.set_abbe(stored_vd, 1)
    assert lens.surfaces[1].material_post is material
    assert_snapshot_and_criterion(lens, 1, snapshot, f2_before)


def test_model_material_ir_anchor_preserved(set_test_backend):
    material = materials.ModelMaterial(1.5168, 64.17, 0.0, P_ref=0.60, lambda_ref=1.0)
    lens = build_model(material)
    snapshot = dispersion_snapshot(lens, 1)
    f2_before = lens.paraxial.f2()
    n_ref_before = material.n(1.0)

    lens.updater.set_abbe(66.0, 1)
    assert lens.surfaces[1].material_post is material
    assert_allclose(material.p_ref, 0.60, rtol=0, atol=1e-12)
    assert_allclose(material.lambda_ref, 1.0, rtol=0, atol=1e-12)
    # n(lambda_ref) follows the anchor equation at the new vd; the anchor
    # values themselves are what must not move (as pinned in
    # test_existing_anchor_keeps_its_reference_wavelength).
    assert_allclose(
        material.n(1.0),
        material.nd + 0.60 * (material.nd - 1.0) / 66.0,
        rtol=0,
        atol=1e-12,
    )
    assert_allclose(material.n(1.0), n_ref_before, rtol=0, atol=2e-4)

    lens.updater.set_abbe(64.17, 1)
    assert lens.surfaces[1].material_post is material
    assert_allclose(material.p_ref, 0.60, rtol=0, atol=1e-12)
    assert_allclose(material.lambda_ref, 1.0, rtol=0, atol=1e-12)
    assert_snapshot_and_criterion(lens, 1, snapshot, f2_before)


def test_model_material_rejects_out_of_range_vd_in_place(set_test_backend):
    material = materials.ModelMaterial(1.5168, 64.17, 0.0)
    lens = build_model(material)
    snapshot = dispersion_snapshot(lens, 1)

    with pytest.raises(ValueError, match="out of typical range"):
        lens.updater.set_abbe(200.0, 1)
    assert lens.surfaces[1].material_post is material
    assert_allclose(material.vd, 64.17, rtol=0, atol=1e-12)
    for wavelength, before in zip(WAVELENGTHS, snapshot, strict=False):
        assert_allclose(material.n(wavelength), before, rtol=0, atol=0)


@pytest.mark.parametrize("model", ["buchdahl", "polynomial"])
def test_abbe_material_round_trip(set_test_backend, model):
    material = materials.AbbeMaterial(1.52, 58.0, model=model)
    lens = build_model(material)
    v0 = measured_vd(lens, 1)
    snapshot = dispersion_snapshot(lens, 1)
    f2_before = lens.paraxial.f2()

    lens.updater.set_abbe(57.0, 1)
    assert_intermediate_state(lens, 1, material, 57.0)

    lens.updater.set_abbe(v0, 1)
    assert lens.surfaces[1].material_post is material
    assert_snapshot_and_criterion(lens, 1, snapshot, f2_before)


def test_abbe_material_e_round_trip_uses_computed_vd(set_test_backend):
    material = materials.AbbeMaterialE(1.52, 58.0)
    lens = build_model(material)
    # Stored abbe is V_e; the restore value must be the computed V_d.
    v0 = measured_vd(lens, 1)
    assert abs(v0 - 58.0) > 1e-3
    snapshot = dispersion_snapshot(lens, 1)
    f2_before = lens.paraxial.f2()

    lens.updater.set_abbe(57.0, 1)
    assert_intermediate_state(lens, 1, material, 57.0)

    lens.updater.set_abbe(v0, 1)
    assert lens.surfaces[1].material_post is material
    assert_snapshot_and_criterion(lens, 1, snapshot, f2_before)


def test_offset_material_round_trip(set_test_backend):
    original = materials.OffsetMaterial(
        materials.Material("N-BK7"), delta_nd=0.001, delta_vd=1.0
    )
    lens = build_model(original)
    v0 = measured_vd(lens, 1)
    snapshot = dispersion_snapshot(lens, 1)
    f2_before = lens.paraxial.f2()

    lens.updater.set_abbe(v0 + 2.0, 1)
    converted = assert_intermediate_state(lens, 1, original, v0 + 2.0)
    # The conversion preserves the d-line index (nd), including the offset.
    assert_allclose(converted.n(0.5875618), original.n(0.5875618), rtol=0, atol=1e-12)

    lens.updater.set_abbe(v0, 1)
    assert lens.surfaces[1].material_post is original
    assert_allclose(original.delta_nd, 0.001, rtol=0, atol=0)
    assert_allclose(original.delta_vd, 1.0, rtol=0, atol=0)
    assert_snapshot_and_criterion(lens, 1, snapshot, f2_before)


def test_ideal_material_set_abbe_still_raises_and_keeps_object(set_test_backend):
    material = materials.IdealMaterial(n=1.5)
    lens = build_model(material)

    with pytest.raises(ValueError, match="does not have a defined vd"):
        lens.updater.set_abbe(45.0, 1)
    assert lens.surfaces[1].material_post is material


def test_noop_write_keeps_catalog_object(set_test_backend):
    lens = build_model(materials.Material("N-BK7"))
    original = lens.surfaces[1].material_post
    v0 = measured_vd(lens, 1)
    snapshot = dispersion_snapshot(lens, 1)
    f2_before = lens.paraxial.f2()

    lens.updater.set_abbe(v0, 1)
    assert lens.surfaces[1].material_post is original
    assert_snapshot_and_criterion(lens, 1, snapshot, f2_before)


def test_write_twice_then_restore(set_test_backend):
    lens = build_model(materials.Material("N-BK7"))
    original = lens.surfaces[1].material_post
    v0 = measured_vd(lens, 1)
    snapshot = dispersion_snapshot(lens, 1)
    f2_before = lens.paraxial.f2()

    lens.updater.set_abbe(66.0, 1)
    converted = lens.surfaces[1].material_post
    assert isinstance(converted, materials.ModelMaterial)
    lens.updater.set_abbe(68.0, 1)
    # Second write mutates the converted object in place; the stash still
    # holds the first pre-conversion object.
    assert lens.surfaces[1].material_post is converted
    assert_allclose(converted.vd, 68.0, rtol=0, atol=1e-12)

    lens.updater.set_abbe(v0, 1)
    assert lens.surfaces[1].material_post is original
    assert_snapshot_and_criterion(lens, 1, snapshot, f2_before)


def test_two_surfaces_restore_independently(set_test_backend):
    lens = CookeTriplet()
    original_1 = lens.surfaces[1].material_post
    original_5 = lens.surfaces[5].material_post
    v0_1 = measured_vd(lens, 1)
    v0_5 = measured_vd(lens, 5)
    f2_before = lens.paraxial.f2()

    lens.updater.set_abbe(v0_1 + 2.0, 1)
    lens.updater.set_abbe(v0_5 + 2.0, 5)
    assert isinstance(lens.surfaces[1].material_post, materials.ModelMaterial)
    assert isinstance(lens.surfaces[5].material_post, materials.ModelMaterial)

    lens.updater.set_abbe(v0_1, 1)
    assert lens.surfaces[1].material_post is original_1
    # Surface 5 is untouched by surface 1's restore.
    assert isinstance(lens.surfaces[5].material_post, materials.ModelMaterial)

    lens.updater.set_abbe(v0_5, 5)
    assert lens.surfaces[5].material_post is original_5
    assert_allclose(lens.paraxial.f2(), f2_before, **criterion_tolerances())


def test_shared_converted_material_restores_on_both_surfaces(set_test_backend):
    lens = CookeTriplet()
    original = lens.surfaces[1].material_post
    v0 = measured_vd(lens, 1)
    snapshot = dispersion_snapshot(lens, 1)

    lens.updater.set_abbe(v0 + 2.0, 1)
    converted = lens.surfaces[1].material_post
    assert isinstance(converted, materials.ModelMaterial)
    # Install the same converted object on a second surface.
    lens.updater.set_material(converted, 3)
    assert lens.surfaces[3].material_post is converted

    lens.updater.set_abbe(v0, 1)
    assert lens.surfaces[1].material_post is original
    # The second surface still holds the converted object.
    assert lens.surfaces[3].material_post is converted

    lens.updater.set_abbe(v0, 3)
    assert lens.surfaces[3].material_post is original
    # Dispersion bit-exact against the pre-write snapshot. f2() is not
    # compared: surface 3 intentionally ends up with surface 1's glass.
    for wavelength, before in zip(WAVELENGTHS, snapshot, strict=False):
        assert_allclose(
            lens.surfaces[3].material_post.n(wavelength),
            before,
            rtol=0,
            atol=0,
        )


def test_set_index_after_set_abbe_invalidates_stash(set_test_backend):
    lens = build_model(materials.Material("N-BK7"))
    original = lens.surfaces[1].material_post
    v0 = measured_vd(lens, 1)

    lens.updater.set_abbe(v0 + 2.0, 1)
    lens.updater.set_index(1.52, 1)
    assert isinstance(lens.surfaces[1].material_post, materials.ModelMaterial)

    # The stash was dropped by set_index: writing back v0 writes into the new
    # ModelMaterial in place and does not resurrect the catalog object.
    lens.updater.set_abbe(v0, 1)
    current = lens.surfaces[1].material_post
    assert current is not original
    assert isinstance(current, materials.ModelMaterial)
    assert_allclose(current.nd, 1.52, rtol=0, atol=1e-12)
    assert_allclose(current.vd, v0, rtol=0, atol=1e-12)


def test_set_material_after_set_abbe_invalidates_stash(set_test_backend):
    lens = build_model(materials.Material("N-BK7"))
    original = lens.surfaces[1].material_post
    v0 = measured_vd(lens, 1)

    lens.updater.set_abbe(v0 + 2.0, 1)
    replacement = materials.ModelMaterial(1.52, 60.0, 0.0)
    lens.updater.set_material(replacement, 1)
    lens.updater.set_abbe(v0, 1)
    # The user-installed material takes the write in place; the stashed
    # catalog object is not resurrected.
    assert lens.surfaces[1].material_post is replacement
    assert_allclose(replacement.vd, v0, rtol=0, atol=1e-12)
    assert lens.surfaces[1].material_post is not original


def test_set_conic_on_plane_promotes_and_reads_back(set_test_backend):
    lens = build_model(materials.IdealMaterial(n=1.5))
    lens.surfaces[3].geometry = Plane(CoordinateSystem(z=0.0))
    original_cs = lens.surfaces[3].geometry.cs

    lens.updater.set_conic(0.5, 3)
    geometry = lens.surfaces[3].geometry
    assert isinstance(geometry, StandardGeometry)
    assert geometry.cs is original_cs
    assert_allclose(geometry.k, 0.5, rtol=0, atol=0)
    assert be.isinf(geometry.radius)
    assert_allclose(lens.surfaces.conic[3], 0.5, rtol=0, atol=0)
    # Still optically flat at sample points.
    for x, y in ((0.0, 0.0), (1.0, 2.0), (-3.0, 4.0)):
        assert_allclose(geometry.sag(x, y), 0.0, rtol=0, atol=0)


def test_set_conic_on_plane_grating_raises_without_stray_k(set_test_backend):
    lens = build_model(materials.IdealMaterial(n=1.5))
    lens.surfaces[3].geometry = PlaneGrating(
        CoordinateSystem(z=0.0),
        grating_order=1,
        grating_period=2.0,
        groove_orientation_angle=0.5,
    )
    geometry = lens.surfaces[3].geometry

    with pytest.raises(AttributeError, match="has no 'k' attribute"):
        lens.updater.set_conic(0.5, 3)
    assert lens.surfaces[3].geometry is geometry
    assert "k" not in vars(geometry)
    assert_allclose(geometry.grating_order, 1, rtol=0, atol=0)
    assert_allclose(geometry.grating_period, 2.0, rtol=0, atol=0)
    assert_allclose(geometry.groove_orientation_angle, 0.5, rtol=0, atol=0)
    assert_allclose(geometry.sag(1.0, 1.0), 0.0, rtol=0, atol=0)


def test_set_conic_on_grid_sag_raises_without_stray_k(set_test_backend):
    lens = build_model(materials.IdealMaterial(n=1.5))
    lens.surfaces[3].geometry = GridSagGeometry(
        CoordinateSystem(z=0.0),
        [-1.0, 0.0, 1.0],
        [-1.0, 0.0, 1.0],
        [[0.1, 0.2, 0.1], [0.2, 0.4, 0.2], [0.1, 0.2, 0.1]],
    )
    geometry = lens.surfaces[3].geometry

    with pytest.raises(AttributeError, match="GridSagGeometry"):
        lens.updater.set_conic(0.5, 3)
    assert lens.surfaces[3].geometry is geometry
    assert "k" not in vars(geometry)
    assert_allclose(geometry.sag(0.0, 0.0), 0.4, rtol=0, atol=0)


def test_flip_after_conversion_restores_at_moved_surface(set_test_backend):
    lens = CookeTriplet()
    original = lens.surfaces[1].material_post
    v0 = measured_vd(lens, 1)
    snapshot = dispersion_snapshot(lens, 1)

    lens.updater.set_abbe(v0 + 2.0, 1)
    converted = lens.surfaces[1].material_post
    assert isinstance(converted, materials.ModelMaterial)

    # Flip moves surface 1's material to surface 5; the identity-keyed
    # stash must still restore it there.
    lens.updater.flip()
    assert lens.surfaces[5].material_post is converted

    lens.updater.set_abbe(v0, 5)
    assert lens.surfaces[5].material_post is original
    # Dispersion restored bit-exactly at the moved surface. (f2() is not
    # flip-invariant, so it is not compared across the flip.)
    for wavelength, before in zip(WAVELENGTHS, snapshot, strict=False):
        assert_allclose(
            lens.surfaces[5].material_post.n(wavelength),
            before,
            rtol=0,
            atol=0,
        )


def test_restore_after_serialization_round_trip(set_test_backend):
    lens = build_model(materials.Material("N-BK7"))
    v0 = measured_vd(lens, 1)

    lens.updater.set_abbe(v0 + 2.0, 1)
    loaded = Optic.from_dict(lens.to_dict())
    saved = loaded.surfaces[1].material_post
    # The file holds the converted ModelMaterial; the stash does not survive.
    assert isinstance(saved, materials.ModelMaterial)
    assert_allclose(saved.vd, v0 + 2.0, rtol=0, atol=1e-12)
    snapshot = dispersion_snapshot(loaded, 1)
    f2_before = loaded.paraxial.f2()

    loaded.updater.set_abbe(67.0, 1)
    assert loaded.surfaces[1].material_post is saved
    loaded.updater.set_abbe(v0 + 2.0, 1)
    assert loaded.surfaces[1].material_post is saved
    assert_snapshot_and_criterion(loaded, 1, snapshot, f2_before)


def test_optic_reset_drops_stash(set_test_backend):
    lens = build_model(materials.Material("N-BK7"))
    v0 = measured_vd(lens, 1)
    lens.updater.set_abbe(v0 + 2.0, 1)

    lens.reset()
    # Rebuild with a fresh catalog object; the pre-reset stash must not
    # resurrect the old material.
    fresh = materials.Material("N-BK7")
    lens.fields.set_type("angle")
    lens.fields.add(0, 0)
    lens.wavelengths.add(0.55)
    lens.set_aperture("EPD", 2)
    lens.surfaces.add(index=0)
    lens.surfaces.add(index=1, material=fresh, radius=10, thickness=10, is_stop=True)
    lens.surfaces.add(index=2, radius=-10, thickness=10)
    lens.surfaces.add(index=3, radius=np.inf)
    snapshot = dispersion_snapshot(lens, 1)
    f2_before = lens.paraxial.f2()

    lens.updater.set_abbe(v0 + 2.0, 1)
    assert lens.surfaces[1].material_post is not fresh
    lens.updater.set_abbe(v0, 1)
    assert lens.surfaces[1].material_post is fresh
    assert_snapshot_and_criterion(lens, 1, snapshot, f2_before)


def test_model_material_tensor_write_keeps_gradient(set_test_backend):
    if be.get_backend() != "torch":
        pytest.skip("gradients need the torch backend")
    import torch

    vd0, h = 64.17, 1e-3
    lens = build_model(materials.ModelMaterial(1.5168, 64.17, 0.0))
    vd = torch.tensor(vd0, dtype=torch.float64, requires_grad=True)
    lens.updater.set_abbe(vd, 1)
    lens.paraxial.f2().backward()

    assert vd.grad is not None
    assert torch.isfinite(vd.grad)
    fd = (float(_f2_after(vd0 + h)) - float(_f2_after(vd0 - h))) / (2 * h)
    assert_allclose(vd.grad, fd, rtol=1e-7, atol=0)


def _f2_after(vd):
    """f2() of the one-lens ModelMaterial model after a plain set_abbe(vd)."""
    lens = build_model(materials.ModelMaterial(1.5168, 64.17, 0.0))
    lens.updater.set_abbe(vd, 1)
    return lens.paraxial.f2()


def test_model_material_out_of_range_and_nan_raise_unchanged(set_test_backend):
    material = materials.ModelMaterial(1.5168, 64.17, 0.0)
    lens = build_model(material)
    snapshot = dispersion_snapshot(lens, 1)

    with pytest.raises(ValueError, match="out of typical range"):
        lens.updater.set_abbe(200.0, 1)
    with pytest.raises(ValueError, match="finite"):
        lens.updater.set_abbe(float("nan"), 1)
    assert lens.surfaces[1].material_post is material
    assert_allclose(material.vd, 64.17, rtol=0, atol=1e-12)
    for wavelength, before in zip(WAVELENGTHS, snapshot, strict=False):
        assert_allclose(material.n(wavelength), before, rtol=0, atol=0)


def test_out_of_range_original_round_trip_restores(set_test_backend):
    material = materials.AbbeMaterial(1.5, 5.0, model="buchdahl")
    lens = build_model(material)
    # Measured vd is the out-of-range 5.0; restore must not hit the range
    # check before the stash match.
    v0 = measured_vd(lens, 1)
    assert v0 < 10.0
    snapshot = dispersion_snapshot(lens, 1)
    f2_before = lens.paraxial.f2()

    lens.updater.set_abbe(57.0, 1)
    assert_intermediate_state(lens, 1, material, 57.0)

    lens.updater.set_abbe(v0, 1)
    assert lens.surfaces[1].material_post is material
    assert_snapshot_and_criterion(lens, 1, snapshot, f2_before)


def test_set_conic_on_sag_error_over_plane_raises(set_test_backend):
    lens = build_model(materials.IdealMaterial(n=1.5))
    plane = Plane(CoordinateSystem(z=0.0))
    lens.surfaces[3].geometry = SagErrorGeometry(plane, be.zeros(9), 5.0)
    geometry = lens.surfaces[3].geometry
    # The wrapper's k getter masks the k-less leaf; probe must walk to it.
    assert hasattr(geometry, "k")
    assert not hasattr(plane, "k")

    with pytest.raises(AttributeError, match="SagErrorGeometry"):
        lens.updater.set_conic(0.5, 3)
    assert lens.surfaces[3].geometry is geometry
    assert "k" not in vars(plane)


def test_set_conic_on_nested_sag_error_over_plane_raises(set_test_backend):
    lens = build_model(materials.IdealMaterial(n=1.5))
    plane = Plane(CoordinateSystem(z=0.0))
    inner = SagErrorGeometry(plane, be.zeros(9), 5.0)
    lens.surfaces[3].geometry = SagErrorGeometry(inner, be.zeros(9), 5.0)
    geometry = lens.surfaces[3].geometry

    with pytest.raises(AttributeError, match="SagErrorGeometry"):
        lens.updater.set_conic(0.5, 3)
    assert lens.surfaces[3].geometry is geometry
    # The assignment must not have walked the chain to create a stray k.
    assert "k" not in vars(plane)
    assert "k" not in vars(inner)


def test_grad_tensor_at_original_vd_falls_through(set_test_backend):
    """A grad-requiring tensor at the stashed original vd is never a restore.

    HIGH-1 ruling: fall-through wins. The write must stay on the
    graph-preserving in-place path on the converted ModelMaterial, so the
    tensor keeps a gradient instead of the catalog object being reinstalled.
    """
    if be.get_backend() != "torch":
        pytest.skip("gradients need the torch backend")
    import torch

    lens = build_model(materials.Material("N-BK7"))
    original = lens.surfaces[1].material_post
    v0 = measured_vd(lens, 1)
    lens.updater.set_abbe(v0 + 2.0, 1)
    converted = lens.surfaces[1].material_post
    assert isinstance(converted, materials.ModelMaterial)

    vd = torch.tensor(v0, dtype=torch.float64, requires_grad=True)
    lens.updater.set_abbe(vd, 1)
    # Still the converted ModelMaterial, not a restore of the catalog object.
    assert lens.surfaces[1].material_post is converted
    assert_allclose(converted.vd, v0, rtol=0, atol=1e-12)
    lens.paraxial.f2().backward()
    assert vd.grad is not None
    assert math.isfinite(float(vd.grad))
    # The stash still points at the original for a later non-trainable write.
    lens.updater.set_abbe(v0, 1)
    assert lens.surfaces[1].material_post is original


def test_non_dispersive_material_set_abbe_raises(set_test_backend):
    material = materials.GradientMaterial(n0=1.5, nr2=0.001)
    lens = build_model(material)

    with pytest.raises(ValueError, match="non-dispersive"):
        lens.updater.set_abbe(57.0, 1)
    assert lens.surfaces[1].material_post is material


def test_failed_set_index_preserves_abbe_stash(set_test_backend):
    lens = build_model(materials.Material("N-BK7"))
    original = lens.surfaces[1].material_post
    v0 = measured_vd(lens, 1)
    snapshot = dispersion_snapshot(lens, 1)
    f2_before = lens.paraxial.f2()

    lens.updater.set_abbe(v0 + 2.0, 1)
    converted = lens.surfaces[1].material_post
    assert isinstance(converted, materials.ModelMaterial)

    # nd=5.0 is out of range, so the ModelMaterial is never installed and
    # set_index must leave the material, vd, and stash untouched.
    with pytest.raises(ValueError, match="Refractive index is out of typical range"):
        lens.updater.set_index(5.0, 1)
    assert lens.surfaces[1].material_post is converted
    assert_allclose(converted.vd, v0 + 2.0, rtol=0, atol=1e-12)

    lens.updater.set_abbe(v0, 1)
    assert lens.surfaces[1].material_post is original
    assert_snapshot_and_criterion(lens, 1, snapshot, f2_before)


def test_deepcopy_restore_round_trip(set_test_backend):
    import copy

    lens = build_model(materials.Material("N-BK7"))
    original = lens.surfaces[1].material_post
    v0 = measured_vd(lens, 1)
    snapshot = dispersion_snapshot(lens, 1)

    lens.updater.set_abbe(v0 + 2.0, 1)
    converted = lens.surfaces[1].material_post
    assert isinstance(converted, materials.ModelMaterial)

    clone = copy.deepcopy(lens)
    assert clone.surfaces[1].material_post is not converted
    assert isinstance(clone.surfaces[1].material_post, materials.ModelMaterial)
    # The copy's own stashed original: distinct from the source's original,
    # and the object set_abbe(v0) must reinstall.
    clone_original = clone.updater._abbe_stashes[0][1]
    assert clone_original is not original

    clone.updater.set_abbe(v0, 1)
    assert clone.surfaces[1].material_post is clone_original
    for wavelength, before in zip(WAVELENGTHS, snapshot, strict=False):
        assert_allclose(
            clone.surfaces[1].material_post.n(wavelength), before, rtol=0, atol=0
        )
    # The source lens stays converted.
    assert lens.surfaces[1].material_post is converted
    assert_allclose(converted.vd, v0 + 2.0, rtol=0, atol=1e-12)
