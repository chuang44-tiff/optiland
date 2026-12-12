"""FFT MTF frequency axis and working F/# with clipped or non-finite edge rays."""

from __future__ import annotations

import numpy as np
import pytest

import optiland.backend as be
from optiland.mtf import FFTMTF
from optiland.optic import Optic
from optiland.physical_apertures import RadialAperture
from optiland.samples.objectives import CookeTriplet
from optiland.utils import get_working_FNO
from tests.utils import assert_allclose

WAVELENGTH = 0.6328
# Edge-ray order used by get_working_FNO and the MTF: chief, +Y, -Y, +X, -X.
PX = [0.0, 0.0, 0.0, 1.0, -1.0]
PY = [0.0, 1.0, -1.0, 0.0, 0.0]

pytestmark = pytest.mark.parametrize(
    "set_test_backend",
    be.list_available_backends(),
    indirect=True,
    ids=[f"backend={b}" for b in be.list_available_backends()],
)


def _singlet(r_max=None, image_radius=np.inf):
    """Singlet with a 10 degree field; r_max clips surface 2 (None: no aperture).

    r_max=5.0 clips only the +Y edge ray of the 10 degree field; r_max=4.5
    clips all four edge rays but leaves the chief ray.
    """
    aperture = None if r_max is None else RadialAperture(r_max=r_max, r_min=0.0)
    optic = Optic()
    optic.surfaces.add(index=0, radius=np.inf, thickness=np.inf)
    optic.surfaces.add(
        index=1, radius=102.4, thickness=3.58, material="N-BK7", is_stop=True
    )
    optic.surfaces.add(index=2, radius=-102.4, thickness=98.806, aperture=aperture)
    optic.surfaces.add(index=3, radius=image_radius)
    optic.set_aperture("EPD", 10.0)
    optic.fields.set_type("angle")
    optic.fields.add(y=0.0)
    optic.fields.add(y=10.0)
    optic.wavelengths.add(WAVELENGTH, is_primary=True)
    return optic


def _poison(
    optic, indices, fields=("x", "y", "z", "L", "M", "N", "i"), pair_limit=None
):
    """Make the 5-ray edge traces return NaN for the given ray indices.

    The pupil grid trace is never touched. The 2-ray symmetric retraces the FFT
    calibration makes at a reduced pupil fraction are left alone unless
    ``pair_limit`` is given: then every such ray beyond that fraction is NaN
    (``pair_limit=0.0`` poisons them all). ``fields`` names the ray attributes
    that are set to NaN.
    """
    original = optic.trace_generic

    def trace_generic(*args, **kwargs):
        rays = original(*args, **kwargs)
        px = be.to_numpy(kwargs.get("Px", []))
        py = be.to_numpy(kwargs.get("Py", []))
        bad = None
        if px.size == 5:
            bad = indices
        elif px.size == 2 and pair_limit is not None:
            bad = [k for k in range(2) if max(abs(px[k]), abs(py[k])) > pair_limit]
        if bad:
            for name in fields:
                data = be.to_numpy(getattr(rays, name)).copy()
                data[bad] = np.nan
                setattr(rays, name, be.array(data))
        return rays

    optic.trace_generic = trace_generic
    return optic


def _intensity(optic, field=(0.0, 1.0)):
    rays = optic.trace_generic(
        *field, Px=be.array(PX), Py=be.array(PY), wavelength=WAVELENGTH
    )
    return be.to_numpy(rays.i)


def _directions(optic, field=(0.0, 1.0)):
    rays = optic.trace_generic(
        *field, Px=be.array(PX), Py=be.array(PY), wavelength=WAVELENGTH
    )
    return np.stack([be.to_numpy(a) for a in (rays.L, rays.M, rays.N)], axis=-1)


def _step(diff, n_rays):
    """Image-space frequency step for a direction difference on a flat image."""
    bandwidth = np.hypot(diff[0], diff[1])  # drop the image-normal (Z) component
    return bandwidth / ((n_rays - 1) * WAVELENGTH * 1e-3)


def test_clean_lens_is_unchanged(set_test_backend):
    """Reference values were taken from the code before the edge-ray masks."""
    optic = CookeTriplet()
    mtf = FFTMTF(optic)
    steps = [
        (5.797285689389743, 5.797285689389743),
        (5.258226945851494, 5.644128495203525),
        (4.7857063493957765, 5.4614046155862415),
    ]
    fnos = [4.97819676419323, 5.2202352406686465, 5.480462110584711]
    for k, field in enumerate(mtf.resolved_fields):
        assert_allclose(mtf._frequency_steps[k][0], steps[k][0], rtol=1e-9, atol=0)
        assert_allclose(mtf._frequency_steps[k][1], steps[k][1], rtol=1e-9, atol=0)
        fno = get_working_FNO(optic, field, mtf.resolved_wavelength)
        assert_allclose(fno, fnos[k], rtol=1e-9, atol=0)
    assert_allclose(
        mtf.mtf[1][0][[1, 5, 20]],
        [0.914633421771287, 0.2774208707755274, 0.008832745653056568],
        rtol=1e-6,
        atol=1e-9,
    )
    assert_allclose(
        mtf.mtf[2][1][[1, 5, 20]],
        [0.9402329099863617, 0.3349603227795208, 0.07432294583596011],
        rtol=1e-6,
        atol=1e-9,
    )


def _symmetric_diff(optic, axis, frac, field=(0.0, 1.0)):
    """Independent (d(+p) - d(-p)) / p from a direct trace, and both intensities."""
    px, py = (0.0, frac) if axis == "y" else (frac, 0.0)
    rays = optic.trace_generic(
        *field,
        Px=be.array([px, -px]),
        Py=be.array([py, -py]),
        wavelength=WAVELENGTH,
    )
    d = np.stack([be.to_numpy(a) for a in (rays.L, rays.M, rays.N)], axis=-1)
    return (d[0] - d[1]) / frac, be.to_numpy(rays.i)


def test_one_clipped_edge_ray_is_retraced_symmetrically(set_test_backend):
    """A pair with one clipped ray is retraced at a reduced pupil fraction."""
    optic = _singlet(5.0)
    assert _intensity(optic).tolist()[1] == 0.0  # +Y edge ray is clipped
    assert (_intensity(optic)[[0, 2, 3, 4]] > 0).all()
    mtf = FFTMTF(optic, fields=[(0.0, 1.0)])
    n = mtf.num_rays
    for frac in (0.95, 0.9, 0.8, 0.7, 0.5):
        diff, inten = _symmetric_diff(optic, "y", frac)
        if (inten > 0).all():
            break
    assert_allclose(mtf.freq_tang[0][1], _step(diff, n), rtol=1e-9, atol=0)
    d = _directions(optic)
    doubled = _step(2 * (d[2] - d[0]), n)  # the retired one-ray-against-chief rule
    assert abs(float(be.to_numpy(mtf.freq_tang[0][1])) - doubled) > 1e-5 * doubled
    # The sagittal pair is complete and keeps the plain two-ray difference.
    assert_allclose(mtf.freq_sag[0][1], _step(d[3] - d[4], n), rtol=1e-9, atol=0)
    assert np.isfinite(be.to_numpy(mtf.mtf[0][0])).all()


def test_one_nan_edge_ray_gives_finite_axis_and_mtf(set_test_backend):
    optic = _poison(_singlet(), [1])
    mtf = FFTMTF(optic, fields=[(0.0, 1.0)])
    assert np.isfinite(be.to_numpy(mtf.freq_tang[0])).all()
    assert np.isfinite(be.to_numpy(mtf.freq_sag[0])).all()
    assert np.isfinite(be.to_numpy(mtf.mtf[0][0])).all()
    assert np.isfinite(be.to_numpy(mtf.mtf[0][1])).all()


def test_pair_with_no_usable_rays_raises_instead_of_borrowing_an_axis(
    set_test_backend,
):
    optic = _poison(_singlet(), [1, 2], pair_limit=0.0)
    with pytest.raises(ValueError, match="raytrace errors"):
        FFTMTF(optic, fields=[(0.0, 1.0)])


def test_all_edge_rays_clipped_gives_finite_fno_from_those_rays(set_test_backend):
    clipped = _singlet(4.5)
    assert (_intensity(clipped)[1:] == 0).all()
    reference = _singlet()  # clipping leaves directions untouched
    fno = get_working_FNO(clipped, (0.0, 1.0), WAVELENGTH)
    assert np.isfinite(float(be.to_numpy(fno)))
    assert_allclose(
        fno, get_working_FNO(reference, (0.0, 1.0), WAVELENGTH), rtol=1e-12, atol=0
    )
    mtf = FFTMTF(clipped, fields=[(0.0, 1.0)])
    assert np.isfinite(be.to_numpy(mtf.freq_tang[0])).all()


def test_nan_edge_rays_are_left_out_of_the_fno(set_test_backend):
    reference = get_working_FNO(_singlet(), (0.0, 1.0), WAVELENGTH)
    # three NaN edge rays: the fourth alone sets the F/#; no NaN reaches the mean
    fno = get_working_FNO(_poison(_singlet(), [1, 2, 3]), (0.0, 1.0), WAVELENGTH)
    assert np.isfinite(float(be.to_numpy(fno)))
    assert float(be.to_numpy(fno)) == pytest.approx(
        float(be.to_numpy(reference)), rel=0.05
    )


def test_no_valid_ray_raises(set_test_backend):
    optic = _poison(_singlet(), [1, 2, 3, 4])
    with pytest.raises(ValueError, match="raytrace errors"):
        get_working_FNO(optic, (0.0, 1.0), WAVELENGTH)
    with pytest.raises(ValueError, match="raytrace errors"):
        FFTMTF(optic, fields=[(0.0, 1.0)])


@pytest.mark.parametrize(
    "pair_limit,frac", [(None, 0.95), (0.93, 0.9), (0.85, 0.8), (0.6, 0.5)]
)
def test_largest_usable_pupil_fraction_is_used(set_test_backend, pair_limit, frac):
    optic = _poison(_singlet(), [2], pair_limit=pair_limit)
    mtf = FFTMTF(optic, fields=[(0.0, 1.0)])
    diff, _ = _symmetric_diff(_singlet(), "y", frac)
    assert_allclose(mtf.freq_tang[0][1], _step(diff, mtf.num_rays), rtol=1e-9, atol=0)


def test_direction_only_nan_edge_ray_is_left_out_of_the_fno(set_test_backend):
    # intensity stays positive, so only the finite check can exclude this ray
    nan_dir = _poison(_singlet(), [1], fields=("L", "M", "N"))
    nan_all = _poison(_singlet(), [1])
    fno = get_working_FNO(nan_dir, (0.0, 1.0), WAVELENGTH)
    assert np.isfinite(float(be.to_numpy(fno)))
    assert_allclose(
        fno, get_working_FNO(nan_all, (0.0, 1.0), WAVELENGTH), rtol=1e-12, atol=0
    )


def test_clipped_edge_ray_is_left_out_of_the_fno(set_test_backend):
    """A clipped ray (intensity 0) with a finite direction must not count."""
    original = _singlet()
    optic = _singlet()
    inner = optic.trace_generic

    def trace_generic(*args, **kwargs):
        rays = inner(*args, **kwargs)
        # ray 1: clipped and with a wildly different direction
        for name, value in (("L", 0.3), ("M", 0.3), ("N", 0.9), ("i", 0.0)):
            data = be.to_numpy(getattr(rays, name)).copy()
            data[1] = value
            setattr(rays, name, be.array(data))
        return rays

    optic.trace_generic = trace_generic
    assert_allclose(
        get_working_FNO(optic, (0.0, 1.0), WAVELENGTH),
        get_working_FNO(_poison(original, [1]), (0.0, 1.0), WAVELENGTH),
        rtol=1e-12,
        atol=0,
    )


def test_fully_clipped_pair_uses_its_finite_rays_not_the_other_axis(
    set_test_backend,
):
    """No reduced pair is usable: the finite clipped full-pupil pair is used."""
    reference = _singlet()
    d = _directions(reference)
    optic = _singlet()
    inner = optic.trace_generic

    def trace_generic(*args, **kwargs):
        rays = inner(*args, **kwargs)
        px = be.to_numpy(kwargs.get("Px", []))
        data = be.to_numpy(rays.i).copy()
        if px.size == 5:
            data[[1, 2]] = 0.0  # both tangential edge rays clipped
        elif px.size == 2 and px[0] == 0.0:
            data[:] = 0.0  # and every tangential reduced pair too
        rays.i = be.array(data)
        return rays

    optic.trace_generic = trace_generic
    mtf = FFTMTF(optic, fields=[(0.0, 1.0)])
    n = mtf.num_rays
    assert_allclose(mtf.freq_tang[0][1], _step(d[1] - d[2], n), rtol=1e-9, atol=0)
    assert_allclose(mtf.freq_sag[0][1], _step(d[3] - d[4], n), rtol=1e-9, atol=0)
    tang = float(be.to_numpy(mtf.freq_tang[0][1]))
    sag = float(be.to_numpy(mtf.freq_sag[0][1]))
    assert abs(tang - sag) > 1e-4 * sag  # the two bandwidths really differ


def test_missing_chief_ray_raises(set_test_backend):
    optic = _singlet(image_radius=-60.0)
    mtf = FFTMTF(optic, fields=[(0.0, 1.0)])
    _poison(optic, [0])
    with pytest.raises(ValueError, match="raytrace errors"):
        mtf._get_mtf_frequency_steps((0.0, 1.0))
    with pytest.raises(ValueError, match="raytrace errors"):
        FFTMTF(optic, fields=[(0.0, 1.0)])


def test_steps_raise_when_no_edge_ray_is_finite(set_test_backend):
    optic = _singlet()
    mtf = FFTMTF(optic, fields=[(0.0, 1.0)])
    _poison(optic, [1, 2, 3, 4], pair_limit=0.0)
    with pytest.raises(ValueError, match="raytrace errors"):
        mtf._get_mtf_frequency_steps((0.0, 1.0))


def test_position_only_nan_edge_ray_is_left_out(set_test_backend):
    """A ray that missed a surface may keep finite-looking direction data."""
    nan_pos = _poison(_singlet(), [1], fields=("x", "y", "z"))
    nan_all = _poison(_singlet(), [1])
    assert_allclose(
        get_working_FNO(nan_pos, (0.0, 1.0), WAVELENGTH),
        get_working_FNO(nan_all, (0.0, 1.0), WAVELENGTH),
        rtol=1e-12,
        atol=0,
    )
    steps_pos = FFTMTF(nan_pos, fields=[(0.0, 1.0)])._frequency_steps[0]
    steps_all = FFTMTF(nan_all, fields=[(0.0, 1.0)])._frequency_steps[0]
    assert_allclose(steps_pos[0], steps_all[0], rtol=1e-12, atol=0)


def test_clipped_fallback_ignores_nan_edge_rays(set_test_backend):
    """No usable edge ray: the finite clipped ones set the F/#, NaN ones do not."""
    expected = get_working_FNO(_poison(_singlet(), [1, 2]), (0.0, 1.0), WAVELENGTH)
    optic = _poison(_singlet(), [1, 2])
    inner = optic.trace_generic

    def trace_generic(*args, **kwargs):
        rays = inner(*args, **kwargs)
        data = be.to_numpy(rays.i).copy()
        data[[3, 4]] = 0.0  # clipped, directions kept
        rays.i = be.array(data)
        return rays

    optic.trace_generic = trace_generic
    fno = get_working_FNO(optic, (0.0, 1.0), WAVELENGTH)
    assert np.isfinite(float(be.to_numpy(fno)))
    assert_allclose(fno, expected, rtol=1e-12, atol=0)


def test_chief_with_nan_position_and_finite_direction_raises(set_test_backend):
    optic = _poison(_singlet(), [0], fields=("x", "y", "z"))
    with pytest.raises(ValueError, match="raytrace errors"):
        get_working_FNO(optic, (0.0, 1.0), WAVELENGTH)


def test_fno_gradient_is_finite_with_a_nan_edge_ray(set_test_backend):
    """A NaN marginal ray must not put NaN into a PyTorch gradient."""
    torch = pytest.importorskip("torch")
    if be.get_backend() != "torch":
        pytest.skip("torch backend not active")
    optic = _singlet()
    surface = optic.surfaces[1]
    radius = surface.geometry.radius
    radius.requires_grad_(True)
    _poison(optic, [1])
    fno = get_working_FNO(optic, (0.0, 1.0), WAVELENGTH)
    fno.backward()
    assert torch.isfinite(radius.grad).all()
