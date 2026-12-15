"""Clear apertures and vignetting: rule, clipped trace, scoring, stabilise."""

from __future__ import annotations

import copy
import dataclasses as dc
import json
import math
from pathlib import Path

import pytest
from optivibe_gym import raydata
from optivibe_gym import scoring as sc
from optivibe_gym.patent_loader import row_to_design
from optivibe_gym.raydata import clear_apertures, rim_heights
from optivibe_gym.scoring import ScoreConfig, limits_from, measure, measure_key, score
from optivibe_gym.stabilise import _mtf, stabilise_row
from optivibe_gym.to_optiland import objective_efl, to_optic
from test_loader import DOUBLET
from test_stabilise import TRIPLET

NIKON_ROWS = Path(
    "~/optivibe-pipeline/gym-pipeline/agy-tx/nikon-w1/pass2/double-gauss/double-gauss.jsonl"
).expanduser()


@pytest.fixture(scope="module")
def triplet():
    """The Cooke triplet (14 degree half field) as a design."""
    return row_to_design(copy.deepcopy(TRIPLET)).design


@pytest.fixture(scope="module")
def doublet():
    """The test doublet as a design."""
    return row_to_design(copy.deepcopy(DOUBLET)).design


def _first(design):
    return max(len(design.object_medium), 1)


# ----- the rule -----


def test_vignetting_one_is_todays_unvignetted_rim(triplet):
    """vignetting = 1.0 reproduces ``rim_heights`` on every lens surface."""
    first = _first(triplet)
    rim = rim_heights(to_optic(triplet))[first : first + len(triplet.surfaces)]
    assert clear_apertures(triplet, 1.0) == pytest.approx(rim, rel=1e-9)


def test_smaller_vignetting_shrinks_the_full_field_beam(triplet):
    """A smaller pupil fraction never enlarges, and here shrinks, the apertures."""
    full = clear_apertures(triplet, 1.0)
    half = clear_apertures(triplet, 0.5)
    assert all(h <= f * (1 + 1e-12) for h, f in zip(half, full, strict=True))
    assert any(h < 0.9 * f for h, f in zip(half, full, strict=True))


def test_printed_semi_diameter_overrides_the_derived_value(triplet):
    """A printed semi-diameter replaces the derived one on its own surface only."""
    derived = clear_apertures(triplet, 0.5)
    printed = copy.deepcopy(triplet)
    printed.surfaces[2].semi_diameter = 3.21
    out = clear_apertures(printed, 0.5)
    assert out[2] == 3.21
    assert [o for k, o in enumerate(out) if k != 2] == [
        d for k, d in enumerate(derived) if k != 2
    ]


@pytest.mark.parametrize("bad", [0.0, -0.5, 1.5, math.nan])
def test_vignetting_outside_zero_one_is_refused(triplet, bad):
    """vignetting outside (0, 1] is refused."""
    with pytest.raises(ValueError):
        clear_apertures(triplet, bad)


def test_untraceable_surface_gets_no_aperture():
    """A rule ray that cannot be aimed is vignetted: at 30 deg the full-field lower
    rim ray does not exist, and the last two surfaces take their aperture from the
    rays that trace (before real aiming they got None). None remains only for a
    surface no rule ray reaches."""
    row = copy.deepcopy(TRIPLET)
    row["spec"]["field"]["max"] = 30.0
    design = row_to_design(row).design
    out = clear_apertures(design, 0.5)
    assert len(out) == 6
    assert all(a is not None and math.isfinite(a) and a > 0 for a in out)
    assert out[4] == 17.375152581247548
    assert out[5] == 14.595474047116312


# ----- the clipped trace -----


def test_ray_beyond_an_aperture_is_clipped_and_excluded(triplet):
    """Rays past the clear aperture carry zero intensity; the wavefront and the
    MTF ignore them and neither raises."""
    import optiland.backend as be

    apertures = clear_apertures(triplet, 0.5)
    open_optic = to_optic(triplet)
    clipped = to_optic(triplet, apertures=apertures)
    px, py = be.array([0.0, 0.0]), be.array([1.0, 0.5])
    wl = triplet.spec.primary_um
    # full-field upper rim: beyond the 0.5 apertures; the 0.5 ray: inside them
    out = be.to_numpy(clipped.trace_generic(0.0, 1.0, px, py, wl).i)
    assert out[0] == 0.0
    assert out[1] > 0.0
    assert be.to_numpy(open_optic.trace_generic(0.0, 1.0, px, py, wl).i)[0] > 0.0
    # the on-axis marginal ray sits on the stop edge and must survive
    axis = be.to_numpy(clipped.trace_generic(0.0, 0.0, px, be.array([1.0, 1.0]), wl).i)
    assert (axis > 0.0).all()

    wfe_open = sc._wfe(open_optic, 4)
    wfe_clipped = sc._wfe(clipped, 4)
    assert all(math.isfinite(w) for w in wfe_clipped)
    assert wfe_clipped != wfe_open
    mtf = _mtf(clipped, wl, [(0.0, 0.0), (0.0, 0.7)], [10.0])
    assert all(math.isfinite(v) for field in mtf for pair in field for v in pair)

    # The FFT pupil carries no amplitude where the ray was clipped.
    import numpy as np

    from optiland.psf import FFTPSF

    def zeros_in_disk(optic):
        pupil = be.to_numpy(FFTPSF(optic, (0.0, 1.0), wl, num_rays=32).pupils[0])
        axis = np.linspace(-1, 1, pupil.shape[0])
        disk = (axis[None, :] ** 2 + axis[:, None] ** 2) <= 1
        return int(((np.abs(pupil) == 0) & disk).sum()), int(disk.sum())

    open_zeros, disk = zeros_in_disk(open_optic)
    clipped_zeros, _ = zeros_in_disk(clipped)
    assert open_zeros == 0
    assert 0 < clipped_zeros < disk


def test_full_field_trace_that_fails_today_passes_with_and_without_apertures():
    """A 25 degree triplet loses an edge ray to a ray miss: the FFT MTF used to
    raise ValueError there. It now traces, open and with apertures at 0.5."""
    row = copy.deepcopy(TRIPLET)
    row["spec"]["field"]["max"] = 25.0
    design = row_to_design(row).design
    wl = design.spec.primary_um
    for vignetting in (None, 0.5):
        apertures = None if vignetting is None else clear_apertures(design, vignetting)
        optic = to_optic(design, apertures=apertures)
        mtf = _mtf(optic, wl, [(0.0, 0.0), (0.0, 1.0)], [10.0])
        assert all(math.isfinite(v) for field in mtf for pair in field for v in pair)


# ----- scoring -----


def test_new_score_fields_default_off_and_come_last():
    """The new fields default off and sit after every old one."""
    names = [f.name for f in dc.fields(ScoreConfig)]
    assert names[-8:] == [
        "clear_apertures",
        "vignetting",
        "w_transmit",
        "vary_asphere",
        "edge_own_rim",
        "edge_min_glass",
        "edge_min_air",
        "center_min_air",
    ]
    cfg = ScoreConfig()
    assert cfg.clear_apertures is False
    assert cfg.vignetting == 1.0
    assert cfg.w_transmit == 1.0


def test_new_fields_are_part_of_the_measurement_key():
    """Both fields change what ``measure`` returns, so they key the cache."""
    base = ScoreConfig()
    assert measure_key(base) != measure_key(dc.replace(base, clear_apertures=True))
    assert measure_key(base) != measure_key(dc.replace(base, vignetting=0.5))
    # the transmit weight only combines measurements into a score
    assert measure_key(base) == measure_key(dc.replace(base, w_transmit=3.0))


# Pinned values with real (robust) ray aiming (owner, 2026-12-14); the values
# before it were wfe_total 241.78518165763538, min_edge_glass
# 0.7497931861546396, min_edge_air 3.52388430768693, doublet total
# 0.9940283070696181 (paraxial aiming missed the real stop).
HEAD_TRIPLET = {
    "wfe_total": 227.080228551661,
    "min_edge_glass": 1.0009018447358926,
    "min_edge_air": 3.5964282722062575,
}
HEAD_DOUBLET_TOTAL = 0.9926910786476418


def test_flag_off_reproduces_the_old_numbers_exactly(doublet, triplet):
    """With clear_apertures False the measurement and the score are byte-identical
    to the old code, whatever ``vignetting`` says."""
    cfg = ScoreConfig(
        opt_iters=2,
        rings=4,
        opt_rings=4,
        edge_limits=True,
        clear_apertures=False,
        vignetting=0.5,
    )
    m = measure(triplet, objective_efl(triplet), cfg)
    assert m.ok
    assert m.wfe_total == HEAD_TRIPLET["wfe_total"]
    assert m.min_edge_glass == HEAD_TRIPLET["min_edge_glass"]
    assert m.min_edge_air == HEAD_TRIPLET["min_edge_air"]

    cfg = ScoreConfig(
        opt_iters=4, rings=4, opt_rings=4, clear_apertures=False, vignetting=0.5
    )
    efl = objective_efl(doublet)
    ref = measure(doublet, efl, cfg)
    model = copy.deepcopy(doublet)
    model.surfaces[0].radius *= 1.05
    assert score(measure(model, efl, cfg), ref, efl, cfg)["total"] == HEAD_DOUBLET_TOTAL


def test_edge_operands_read_the_clear_apertures(triplet):
    """With the flag on the edge operands' semi-apertures are the rule's values;
    with it off they are the unvignetted rim."""
    cfg_on = ScoreConfig(
        opt_iters=2,
        rings=4,
        opt_rings=4,
        edge_limits=True,
        clear_apertures=True,
        vignetting=0.5,
    )
    cfg_off = dc.replace(cfg_on, clear_apertures=False)
    first = _first(triplet)
    n = len(triplet.surfaces)
    limits = limits_from(triplet, cfg_on)
    for cfg, expected in (
        (cfg_on, clear_apertures(triplet, 0.5)),
        (cfg_off, rim_heights(to_optic(triplet))[first : first + n]),
    ):
        problem, _ = sc._build_problem(triplet, objective_efl(triplet), cfg, limits)
        ops = [
            o for o in problem.operands.operands if o.operand_type == "edge_thickness"
        ]
        assert ops
        optic = ops[0].input_data["optic"]
        for j in range(n - 1):  # the last surface carries no edge operand
            assert optic.surfaces[first + j].semi_aperture == pytest.approx(expected[j])


def test_logged_edge_minima_follow_the_flag(triplet):
    """The logged edge minima follow the flag; flag off is unchanged."""
    off = sc.edge_thicknesses(triplet)
    on = sc.edge_thicknesses(triplet, ScoreConfig(clear_apertures=True, vignetting=0.5))
    assert sc.edge_thicknesses(triplet, ScoreConfig()) == off  # flag off: unchanged
    assert on["min_edge_glass"] > off["min_edge_glass"]  # smaller rim, thicker edge
    assert on["min_center_glass"] == off["min_center_glass"]


def test_measure_clips_to_the_apertures_of_the_polished_design(doublet, monkeypatch):
    """The polish edits the lens, so the apertures are derived from the polished
    design and not from the one that went in."""
    seen = []
    real = raydata.clear_apertures

    def spy(design, vignetting=1.0, optic=None):
        seen.append(design)
        return real(design, vignetting, optic)

    monkeypatch.setattr(raydata, "clear_apertures", spy)
    cfg = ScoreConfig(
        opt_iters=4, rings=4, opt_rings=4, clear_apertures=True, vignetting=0.5
    )
    m = measure(doublet, objective_efl(doublet), cfg)
    assert m.ok
    assert seen
    assert seen[0] is m.design
    assert [s.radius for s in m.design.surfaces] != [s.radius for s in doublet.surfaces]


def test_measured_wavefront_is_the_clipped_one(triplet):
    """With the flag on the reported WFE is the polished design's wavefront
    traced through its own clear apertures, not the open lens's."""
    cfg = ScoreConfig(
        opt_iters=2, rings=4, opt_rings=4, clear_apertures=True, vignetting=0.5
    )
    m = measure(triplet, objective_efl(triplet), cfg)
    assert m.ok
    clipped = to_optic(m.design, apertures=clear_apertures(m.design, 0.5))
    expect = sc._rms(sc._wfe(clipped, cfg.rings))
    open_ = sc._rms(sc._wfe(to_optic(m.design), cfg.rings))
    assert m.wfe_total == pytest.approx(expect, rel=1e-9)
    assert abs(m.wfe_total - open_) > 1e-3 * open_
    assert m.transmitted_frac == pytest.approx(
        sc._transmitted_fraction(clipped, cfg.rings), rel=1e-12
    )
    assert m.transmitted_frac < 1.0


def test_measure_logs_edge_minima_at_the_clear_apertures(triplet):
    """The edge minima in a measurement follow the flag, like the polish does."""
    cfg = ScoreConfig(
        opt_iters=2, rings=4, opt_rings=4, clear_apertures=True, vignetting=0.5
    )
    m = measure(triplet, objective_efl(triplet), cfg)
    assert m.ok
    assert m.min_edge_glass == sc.edge_thicknesses(m.design, cfg)["min_edge_glass"]
    assert m.min_edge_glass != sc.edge_thicknesses(m.design)["min_edge_glass"]


def test_unvignetted_apertures_do_not_change_the_wavefront(doublet):
    """vignetting = 1.0 is today's rim: nothing is clipped, the measurement is the
    same (the margin keeps rim rays from being clipped by rounding)."""
    cfg = ScoreConfig(opt_iters=4, rings=4, opt_rings=4)
    off = measure(doublet, objective_efl(doublet), cfg)
    on = measure(
        doublet,
        objective_efl(doublet),
        dc.replace(cfg, clear_apertures=True, vignetting=1.0),
    )
    assert on.wfe_total == pytest.approx(off.wfe_total, rel=1e-9)


# ----- stabilise -----


def test_stabilise_records_the_apertures_it_used():
    """The stabilise report and the written row record the apertures."""
    rep = stabilise_row(copy.deepcopy(TRIPLET), rings=4, vignetting=0.5)
    assert rep["kept"], rep["reason"]
    assert rep["vignetting"] == 0.5
    assert len(rep["clear_apertures"]) == 7  # six lens surfaces + the stop plane
    assert rep["row"]["stabilised"]["vignetting"] == 0.5
    assert rep["row"]["stabilised"]["clear_apertures"] == rep["clear_apertures"]
    plain = stabilise_row(copy.deepcopy(TRIPLET), rings=4)
    assert rep["wfe_waves"] != plain["wfe_waves"]  # the trace really was clipped
    assert "clear_apertures" not in plain
    assert "vignetting" not in plain["row"]["stabilised"]


def test_stabilise_wavefront_and_refocus_honour_the_apertures(triplet):
    """The wavefront scan and the refocus each trace the clipped lens."""
    from optivibe_gym.stabilise import _wfe_total, refocus, with_stop

    design = with_stop(triplet, 3)
    assert _wfe_total(design, 4, 0.5) != _wfe_total(design, 4, None)
    clipped = refocus(design, 4, iters=6, vignetting=0.5)
    open_ = refocus(design, 4, iters=6)
    assert clipped.surfaces[-1].thickness != open_.surfaces[-1].thickness


def test_stabilise_cli_takes_vignetting(tmp_path, monkeypatch):
    """``--vignetting`` reaches ``stabilise_dir``; the default is None."""
    from optivibe_gym import stabilise

    seen = {}

    def fake(data, out, jobs, gate, rings, vignetting):
        seen["vignetting"] = vignetting
        return []

    monkeypatch.setattr(stabilise, "stabilise_dir", fake)
    stabilise.main([str(tmp_path), str(tmp_path / "o"), "--vignetting", "0.7"])
    assert seen["vignetting"] == 0.7
    stabilise.main([str(tmp_path), str(tmp_path / "o")])
    assert seen["vignetting"] is None


@pytest.mark.skipif(not NIKON_ROWS.exists(), reason="pipeline rows not on this machine")
@pytest.mark.parametrize("vignetting", [None, 0.7, 0.5])
def test_real_nikon_gauss_row_passes_the_camera_mtf_gate(vignetting):
    """A real Nikon double-Gauss row (read as JSON, never copied into the repo)
    failed the camera MTF gate with ``MTF trace failed: ValueError`` on the old
    optiland; it passes now, open and clipped."""
    row = None
    for line in NIKON_ROWS.read_text(encoding="utf-8").splitlines():
        if line.strip() and json.loads(line).get("id") == "US4234242-ex1":
            row = json.loads(line)
    if row is None:
        pytest.skip("row not in this pipeline copy")
    rep = stabilise_row(row, vignetting=vignetting)
    assert rep["kept"], rep["reason"]
    assert rep["mtf"]["ok"]
    assert rep["mtf"]["axis_mtf10"] >= 0.5
    if vignetting is not None:
        assert rep["mtf"]["vignetting"] == vignetting
        assert len(rep["mtf"]["clear_apertures"]) == len(rep["clear_apertures"])


# ----- transmitted fraction -----


def test_transmitted_fraction_counts_clipped_and_missing_rays(triplet):
    """Clipped and missing rays both reduce the transmitted share."""
    open_optic = to_optic(triplet)
    clipped = to_optic(triplet, apertures=clear_apertures(triplet, 0.5))
    assert sc._transmitted_fraction(open_optic, 4) == 1.0
    assert 0.0 < sc._transmitted_fraction(clipped, 4) < 1.0
    wide = copy.deepcopy(TRIPLET)
    wide["spec"]["field"]["max"] = 30.0  # rays miss: nan, not clipped
    lost = sc._transmitted_fraction(to_optic(row_to_design(wide).design), 4)
    assert 0.0 < lost < 1.0


def test_flag_off_still_logs_the_diagnostic_but_not_in_the_breakdown(doublet):
    """Flag off: the measurement logs the share, the score breakdown is unchanged."""
    cfg = ScoreConfig(opt_iters=2, rings=4, opt_rings=4)
    m = measure(doublet, objective_efl(doublet), cfg)
    assert m.transmitted_frac == 1.0
    terms = score(m, m, objective_efl(doublet), cfg)
    assert not any("transmit" in k for k in terms)


def _frac(m, value):
    return dc.replace(m, transmitted_frac=value)


def test_transmit_penalty_charges_the_lost_pupil_only_with_the_flag_on(doublet):
    """The penalty is the relative shortfall against the reference, flag on only."""
    efl = objective_efl(doublet)
    off = ScoreConfig(opt_iters=2, rings=4, opt_rings=4)
    on = dc.replace(off, clear_apertures=True, w_transmit=2.0)
    base = measure(doublet, efl, off)
    ref, model = _frac(base, 0.9), _frac(base, 0.6)
    flat = score(model, ref, efl, on)["total"]
    same = score(_frac(base, 0.9), ref, efl, on)
    assert same["transmit_penalty"] == 0.0
    terms = score(model, ref, efl, on)
    assert terms["transmit_penalty"] == pytest.approx(2.0 * 0.3 / 0.9)
    assert terms["transmitted_frac"] == 0.6
    assert terms["ref_transmitted_frac"] == 0.9
    assert terms["total"] == pytest.approx(same["total"] - 2.0 * 0.3 / 0.9)
    # transmitting more than the reference is not rewarded
    assert score(_frac(base, 1.0), ref, efl, on)["transmit_penalty"] == 0.0
    # flag off: no penalty, no keys, same total
    assert "transmit_penalty" not in score(model, ref, efl, off)
    assert score(model, ref, efl, off)["total"] == score(ref, ref, efl, off)["total"]
    assert flat < score(ref, ref, efl, on)["total"]
    # an unmeasurable pupil is charged in full
    nan = _frac(base, math.nan)
    assert score(nan, ref, efl, on)["transmit_penalty"] == 2.0
