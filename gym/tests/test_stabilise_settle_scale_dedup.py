"""Brief 2026-12-16: stabilise settle rule and hang guard, camera-scale edge
limits, in-gap stop scan, redraw de-dup, insert_element out of STRUCTURAL.

Most tests run on fakes (scripted optimizer, wavefront and polish): no real
optics are needed for the rules themselves.
"""

from __future__ import annotations

import contextlib
import json
import copy
import hashlib
import math
from dataclasses import replace

import pytest
from optivibe_gym import env as env_mod
from optivibe_gym import scoring, stabilise
from optivibe_gym import task_start as ts_mod
from optivibe_gym.env import Env, EnvConfig, row_limit_scale
from optivibe_gym.patent_loader import row_to_design
from optivibe_gym.perturb import STRUCTURAL, perturb, rng_for
from optivibe_gym.table_parser import design_to_table
from optivibe_gym.scoring import MeasureHang, ScoreConfig, measure_key
from optivibe_gym.stabilise import (
    CENTER_MIN_AIR_MM,
    EDGE_MIN_AIR_MM,
    EDGE_MIN_GLASS_MM,
    STAB_HANG_S,
    STOP_SCAN_FRACTIONS,
    STAB_MAX_CYCLES,
    _optimize_to_buildable,
    insert_stop_plane,
    limit_scale_of,
    scale_row,
    scan_stop_fraction,
    stabilise_row,
    table_limits,
)
from optivibe_gym.task_start import (
    TaskStartFailed,
    _polish_cfg,
    build_task_start,
    polish_held_stop,
)
from test_env import make_env
from test_floating_stop import GAP_A, T_A, fast, reread, tri_row, triplet_design  # noqa: F401
from test_loader import DOUBLET
from test_stabilise_audit_fixes import microscope_singlet
from test_stabilise_optimize import run, singlet
from test_task_start_polish_fixes import OK_REF, TASK, World, good_polish, reasons  # noqa: F401

# ----- helpers -------------------------------------------------------------


class Script:
    """A scripted polish: ``wfes[i]`` / ``buildable[i]`` for candidate ``i``.

    Replaces ``scoring.optimize`` (identity, counting calls and the cycles each
    asked for; ``raise_at`` makes the n-th call raise) and
    ``stabilise._candidate`` (the scripted wavefront error and buildable flag).
    """

    def __init__(self, monkeypatch, wfes, buildable=None, raise_at=None, exc=None):
        """Install the scripted fakes.."""
        self.wfes = list(wfes)
        self.buildable = buildable
        self.calls = 0
        self.iters: list[int] = []
        self.cands = 0
        self.tols: list[float | None] = []
        self.raise_at, self.exc = raise_at, exc
        self.seconds: list[float] = []
        mp = monkeypatch

        def fake_optimize(design, target, cfg, limits=None, edge_ops=None):
            self.calls += 1
            self.iters.append(cfg.opt_iters)
            if self.raise_at == self.calls:
                raise self.exc
            return replace(
                design,
                surfaces=[
                    replace(s, thickness=s.thickness + 0.001 * self.calls)
                    if k == 0
                    else s
                    for k, s in enumerate(design.surfaces)
                ],
                flags=list(design.flags),
            )

        def fake_candidate(design, target, cfg, t_min, rings, v, tol=None):
            i = self.cands
            self.cands += 1
            self.tols.append(tol)
            ok = (
                True
                if self.buildable is None
                else self.buildable[min(i, len(self.buildable) - 1)]
            )
            cand = {
                "design": design,
                "wfe": self.wfes[min(i, len(self.wfes) - 1)],
                "efl": target,
                "efl_rel": 0.0,
                "edges": {
                    "min_edge_glass": 1.0 if ok else -1.0,
                    "min_edge_air": math.nan,
                    "min_center_glass": 3.0,
                    "min_center_air": math.nan,
                },
            }
            cand["violation"] = stabilise._violation(cand, t_min, 0.5)
            cand["failed"] = []
            cand["buildable"] = cand["violation"] == 0.0
            return cand

        @contextlib.contextmanager
        def fake_limit(seconds):
            self.seconds.append(seconds)
            yield

        mp.setattr(scoring, "optimize", fake_optimize)
        mp.setattr(scoring, "time_limit", fake_limit)
        mp.setattr(scoring, "variable_kinds", lambda *a, **k: [])
        mp.setattr(stabilise, "_candidate", fake_candidate)


def loop(monkeypatch, wfes, buildable=None, max_cycles=STAB_MAX_CYCLES, **kw):
    """Run ``_optimize_to_buildable`` on the singlet with a scripted polish."""
    script = Script(monkeypatch, wfes, buildable, **kw)
    start = row_to_design(singlet()).design
    cands, _, _, info = _optimize_to_buildable(start, 40.0, 4, 0.7, max_cycles, False)
    return script, cands, info


# ===== 1. settle rule ======================================================


def test_a_worse_round_does_not_end_the_loop(monkeypatch):
    """0.060 -> 0.074 (worse, JP7690997) used to stop the loop at round 1."""
    s, cands, info = loop(monkeypatch, [0.060, 0.074, 0.050, 0.0500001, 0.04])
    assert s.calls == 3 and len(cands) == 4
    assert info["settled"] is True and info["cycles"] == 30


def test_loop_stops_at_the_first_consecutive_pair_under_1e3(monkeypatch):
    """0.4000 -> 0.3999 (2.5e-4 relative) settles; later rounds never run."""
    s, cands, info = loop(monkeypatch, [1.0, 0.5, 0.4, 0.3999, 0.2, 0.1])
    assert s.calls == 3 and len(cands) == 4 and info["settled"]
    # 0.5 -> 0.4 (20 percent) is not settled; the pair is judged on relative size
    s, cands, info = loop(monkeypatch, [1.0, 0.5, 0.4, 0.39, 0.38, 0.3799, 0.1])
    assert s.calls == 5 and info["settled"]  # 0.38 -> 0.3799 is 2.6e-4


def test_the_relative_floor_of_005_is_applied(monkeypatch):
    """0.01 -> 0.01004: 4e-3 relative, 8e-4 over the 0.05 floor: settled."""
    s, cands, info = loop(monkeypatch, [0.01, 0.01004, 0.001, 0.0001])
    assert s.calls == 1 and info["settled"] and len(cands) == 2


def test_it_never_settles_while_nothing_is_buildable(monkeypatch):
    """Equal WFE pairs while unbuildable keep going; it settles once one exists."""
    # Brief 2026-12-17: 5 unbuildable rounds in a row without progress stop the
    # loop, so the first buildable round comes at round 4 here (was 6).
    s, cands, info = loop(monkeypatch, [1.0], buildable=[False] * 4 + [True])
    assert s.calls == 4 and info["settled"]  # round 4 is the first buildable
    assert [c["buildable"] for c in cands] == [False] * 4 + [True]


def test_the_cap_is_160_cycles_of_10_and_a_short_last_round(monkeypatch):
    """Never buildable: 16 rounds of 10 cycles; a cap of 25 is 10, 10, 5."""
    assert STAB_MAX_CYCLES == 160
    s, cands, info = loop(
        monkeypatch, [1.0 / (k + 1) for k in range(40)], buildable=[False]
    )
    assert s.calls == 16 and info == {
        "settled": False,
        "cycles": 160,
        "hang": None,
        "stop": "cap",
        "stall_rounds": 5,
    }
    assert s.iters == [10] * 16
    s, cands, info = loop(monkeypatch, [1.0, 0.5, 0.2, 0.1], [False], max_cycles=25)
    assert s.iters == [10, 10, 5] and info["cycles"] == 25


def test_every_round_runs_under_the_hang_guard(monkeypatch):
    """Each optimize call is wrapped in ``time_limit(STAB_HANG_S)``, 900 s."""
    assert STAB_HANG_S == 900
    s, _, _ = loop(monkeypatch, [1.0, 0.5, 0.25, 0.1], [True], max_cycles=30)
    assert s.seconds == [900.0, 900.0, 900.0]


def test_max_rounds_maps_to_20_cycles_each(monkeypatch):
    """The deprecated ``max_rounds=2`` is a cap of 40 cycles; default is 160."""
    wfes = [1.0 / (k + 1) for k in range(60)]
    for kw, rounds in (({"max_rounds": 2}, 4), ({"max_cycles": 30}, 3), ({}, 16)):
        s = Script(monkeypatch, wfes, buildable=[False])
        rep = run(singlet(), **{"max_rounds": None, **kw})
        assert rep["reason"] == "not buildable after stabilise"
        assert s.calls == rounds and rep["rounds"] == rounds
        assert rep["cycles"] == 10 * rounds and rep["settled"] is False


def test_cli_max_rounds_and_max_cycles(monkeypatch, tmp_path):
    """``--max-rounds`` stays, ``--max-cycles`` is new (default 160)."""
    seen = {}
    monkeypatch.setattr(
        stabilise,
        "stabilise_dir",
        lambda *a, **k: seen.update(k) or [],
    )
    stabilise.main([str(tmp_path), str(tmp_path / "o"), "--optimize"])
    assert seen["max_cycles"] == 160 and "max_rounds" not in seen
    stabilise.main(
        [
            str(tmp_path),
            str(tmp_path / "o"),
            "--optimize",
            "--max-rounds",
            "3",
            "--max-cycles",
            "70",
        ]
    )
    assert seen["max_rounds"] == 3 and seen["max_cycles"] == 70


def test_unsettled_row_is_kept_and_flagged(monkeypatch):
    """No settling in 160 cycles: kept (not dropped), flagged, settled False."""
    Script(monkeypatch, [1.0 * 0.9**k for k in range(40)], buildable=[True])
    rep = run(singlet(), max_rounds=None)
    assert rep["kept"], rep
    opt = rep["optimize"]
    assert opt["settled"] is False and opt["cycles"] == 160 and opt["hang"] is False
    assert "polish: not settled within 160 cycles" in rep["flags"]
    assert opt["rounds"] == 16


def test_a_settled_row_has_no_unsettled_flag(monkeypatch):
    """A settled row has no unsettled flag."""
    Script(monkeypatch, [1.0, 0.5, 0.5], buildable=[True])
    rep = run(singlet(), max_rounds=None)
    opt = rep["optimize"]
    assert opt["settled"] is True and opt["cycles"] == 20
    assert not any("polish:" in f for f in rep["flags"])


# ===== 2. hang guard ========================================================


@pytest.mark.parametrize("hang", ["measure", "timeout"])
def test_a_hang_in_round_3_keeps_rounds_0_to_2(monkeypatch, hang):
    """MeasureHang or the time limit's own timeout ends the loop; the picked
    round is among 0-2 and the row is flagged; the hang is never scored."""
    exc = MeasureHang("slow") if hang == "measure" else scoring._Timeout()
    s = Script(
        monkeypatch, [1.0, 0.9, 0.5, 0.01], buildable=[True], raise_at=3, exc=exc
    )
    rep = run(singlet(), max_rounds=None)
    assert rep["kept"], rep
    opt = rep["optimize"]
    assert s.calls == 3 and s.cands == 3  # the hung round made no candidate
    assert opt["hang"] is True and opt["rounds"] == 2
    assert opt["chosen_round"] == 2 and len(opt["by_round"]) == 3
    assert "polish: hang in round 3" in rep["flags"]
    assert not any("not settled" in f for f in rep["flags"])


# ===== 3. limit scale, stabilise ============================================

CAMERA_SCALE = 0.02  # a triplet printed at about focal length 1


def small_triplet(lens_class="camera-prime", factor=CAMERA_SCALE):
    """Small triplet."""
    return scale_row(tri_row(lens_class), factor, "test")


def test_table_limits_divide_and_refuse_below_one():
    """Table limits divide and refuse below one."""
    base = table_limits()
    assert base == {
        "edge_min_glass": EDGE_MIN_GLASS_MM,
        "edge_min_air": EDGE_MIN_AIR_MM,
        "center_min_air": CENTER_MIN_AIR_MM,
        "edge_tol": stabilise.EDGE_TOLERANCE_MM,
    }
    got = table_limits(4.0)
    assert got["edge_min_glass"] == pytest.approx(0.125)
    assert got["edge_min_air"] == pytest.approx(0.025)
    assert got["center_min_air"] == pytest.approx(0.025)
    assert got["edge_tol"] == pytest.approx(0.00025)
    with pytest.raises(ValueError):
        table_limits(0.5)


def test_a_table_at_focal_length_one_gets_limits_divided_by_s():
    """Camera class, EFL about 1: ``limit_scale = sensor half-diagonal / own``."""
    d = row_to_design(small_triplet()).design
    own = stabilise.image_height(d)
    s = limit_scale_of(d, "camera-prime")
    assert s > 1.0
    assert s == pytest.approx(stabilise.FULL_FRAME_HALF_DIAGONAL_MM / own)
    # the MTF gate's own scale is the same number (one code path)
    assert stabilise.camera_scale(d, "camera-prime")[2] == pytest.approx(s)


def test_a_table_larger_than_real_size_keeps_todays_limits():
    """s < 1 (an image taller than the sensor): limit_scale 1, never stricter."""
    d = row_to_design(small_triplet(factor=10.0)).design
    assert stabilise.camera_scale(d, "camera-prime")[2] < 1.0
    assert limit_scale_of(d, "camera-prime") == 1.0


def test_an_objective_and_an_eyepiece_keep_limit_scale_1():
    """The class decides: the same small camera table gets s > 1 as a camera
    lens and 1 as an objective or an eyepiece."""
    d = row_to_design(small_triplet()).design
    assert stabilise.is_camera(d) and limit_scale_of(d, "camera-prime") > 1.0
    for cls in ("microscope-dry", "microscope-immersion", "eyepiece"):
        assert limit_scale_of(d, cls) == 1.0
    assert limit_scale_of(row_to_design(microscope_singlet()).design, None) == 1.0


def test_an_unmeasurable_lens_keeps_1_and_says_so(monkeypatch):
    """An unmeasurable lens keeps 1 and says so."""
    d = row_to_design(small_triplet()).design

    def boom(*a, **k):
        raise RuntimeError("no height")

    monkeypatch.setattr(stabilise, "image_height", boom)
    flags: list[str] = []
    assert limit_scale_of(d, "camera-prime", flags) == 1.0
    assert flags and "limit_scale" in flags[0]


def test_stabilise_polishes_with_the_scaled_limits_and_writes_the_scale(monkeypatch):
    """The polish config, the candidate slack and the stabilised block carry s."""
    cfgs = []
    s = Script(monkeypatch, [1.0, 0.5, 0.5], buildable=[True])
    orig = scoring.optimize

    def spy(design, target, cfg, limits=None, edge_ops=None):
        cfgs.append(cfg)
        return orig(design, target, cfg, limits, edge_ops)

    monkeypatch.setattr(scoring, "optimize", spy)
    monkeypatch.setattr(
        stabilise, "camera_mtf", lambda *a, **k: {"ok": True, "focus_shift": 0.0}
    )
    row = small_triplet()
    rep = stabilise_row(
        row,
        optimize=True,
        rings=4,
        gate=1e9,
        max_rounds=None,
        stop_reread=reread("between", between=["2", "3"]),
    )
    assert rep["kept"], rep
    scale = rep["limit_scale"]
    assert scale > 1.0
    assert rep["row"]["stabilised"]["limit_scale"] == scale
    assert rep["row"]["stabilised"]["optimize"]["limit_scale"] == scale
    cfg = cfgs[0]
    assert cfg.edge_min_glass == pytest.approx(EDGE_MIN_GLASS_MM / scale)
    assert cfg.edge_min_air == pytest.approx(EDGE_MIN_AIR_MM / scale)
    assert cfg.center_min_air == pytest.approx(CENTER_MIN_AIR_MM / scale)
    assert s.tols and all(t == pytest.approx(0.001 / scale) for t in s.tols)


def test_an_objective_row_is_written_with_limit_scale_1(monkeypatch):
    """An objective row is written with limit scale 1."""
    Script(monkeypatch, [1.0, 0.5, 0.5], buildable=[True])
    rep = run(microscope_singlet(), max_rounds=None)
    assert rep["kept"], rep
    assert rep["row"]["stabilised"]["limit_scale"] == 1.0
    cfgs = []
    monkeypatch.setattr(
        scoring, "optimize", lambda d, t, cfg, *a, **k: cfgs.append(cfg) or d
    )
    run(microscope_singlet(), max_rounds=None)
    assert cfgs[0].edge_min_glass == EDGE_MIN_GLASS_MM


def test_the_stop_plane_clearance_uses_the_scaled_minimum():
    """The stop plane clearance uses the scaled minimum."""
    d = triplet_design()
    tiny = 0.025
    assert insert_stop_plane(d, GAP_A, 0.0, tiny).surfaces[GAP_A].thickness == tiny
    assert (
        insert_stop_plane(d, GAP_A, 0.0).surfaces[GAP_A].thickness == CENTER_MIN_AIR_MM
    )
    thin = replace(
        d,
        surfaces=[
            replace(s, thickness=0.12) if k == GAP_A else s
            for k, s in enumerate(d.surfaces)
        ],
    )
    with pytest.raises(ValueError):  # 0.12 < 2 * 0.1
        insert_stop_plane(thin, GAP_A, 0.06)
    assert insert_stop_plane(thin, GAP_A, 0.06, tiny).surfaces[GAP_A].thickness == 0.06


def test_a_small_table_can_hold_a_stop_where_the_unscaled_gap_cannot(fast):  # noqa: F811
    """The class rule needs a gap of 2 * min air: the 0.12 mm gap of the
    focal-length-1 triplet holds the plane only with the scaled minimum."""
    row = small_triplet("double-gauss")
    rep = stabilise_row(row, optimize=True, rings=4, gate=1e9, max_rounds=1)
    # kept or dropped as unbuildable, the stop came from the class rule
    assert rep["stop_source"] == "class rule", rep
    assert rep["limit_scale"] > 5.0  # 0.1 / s is under half the 0.12 mm gap


# ===== 4. limit scale, gym ================================================


@pytest.fixture(scope="module")
def ref():
    """Ref."""
    return row_to_design(copy.deepcopy(DOUBLET)).design


def test_polish_cfg_divides_the_three_limits(ref):
    """Polish cfg divides the three limits."""
    cfg = _polish_cfg(ref, 0.7, 6, 10, limit_scale=4)
    assert cfg.edge_min_glass == pytest.approx(EDGE_MIN_GLASS_MM / 4)
    assert cfg.edge_min_air == pytest.approx(EDGE_MIN_AIR_MM / 4)
    assert cfg.center_min_air == pytest.approx(CENTER_MIN_AIR_MM / 4)
    d = _polish_cfg(ref, 0.7, 6, 10)
    assert (d.edge_min_glass, d.edge_min_air, d.center_min_air) == (0.5, 0.1, 0.1)


def test_limit_scale_below_one_raises(ref):
    """Limit scale below one raises."""
    with pytest.raises(ValueError):
        _polish_cfg(ref, 0.7, 6, 10, limit_scale=0.5)
    with pytest.raises(ValueError):
        polish_held_stop(ref, ref, score_total=lambda d: 1.0, limit_scale=0.9)
    with pytest.raises(ValueError):
        build_task_start(
            ref, TASK, 1, "move_stop", reference_measurement=OK_REF, limit_scale=0.1
        )


def test_polish_held_stop_applies_the_scaled_limits_and_slack(monkeypatch, ref):
    """Polish held stop applies the scaled limits and slack."""
    seen = {"cfg": [], "tol": []}

    def fake_optimize(design, target, cfg, limits=None, edge_ops=None):
        seen["cfg"].append(cfg)
        return design

    def fake_candidate(design, target, cfg, t_min, rings, v, tol=None):
        seen["tol"].append(tol)
        return {"design": design, "buildable": True, "wfe": 1.0}

    monkeypatch.setattr(ts_mod.scoring, "optimize", fake_optimize)
    monkeypatch.setattr(ts_mod, "_candidate", fake_candidate)
    polish_held_stop(ref, ref, score_total=lambda d: 1.0, max_cycles=10, limit_scale=4)
    assert seen["cfg"][0].edge_min_glass == pytest.approx(0.125)
    assert seen["tol"] == [pytest.approx(0.00025)] * 2
    seen["tol"].clear()
    polish_held_stop(ref, ref, score_total=lambda d: 1.0, max_cycles=10)
    assert seen["cfg"][1].edge_min_glass == 0.5 and seen["tol"] == [None, None]


def test_build_task_start_passes_and_records_the_scale(monkeypatch, ref):
    """Build task start passes and records the scale."""
    w = World(monkeypatch, ref, [good_polish(ref)], [0.6])
    seen = []
    inner = ts_mod.polish_held_stop

    def spy(broken, reference, **kw):
        seen.append(kw.get("limit_scale"))
        return inner(broken, reference, **kw)

    monkeypatch.setattr(ts_mod, "polish_held_stop", spy)
    start = w.build(limit_scale=4.0)
    assert seen == [4.0] and start.limit_scale == 4.0
    assert start.to_entry(gym_git_sha="x")["limit_scale"] == 4.0
    w = World(monkeypatch, ref, [good_polish(ref)], [0.6])
    assert w.build().to_entry(gym_git_sha="x")["limit_scale"] == 1.0


def _env_with_scale(tmp_path, monkeypatch, scale):
    cfg = ScoreConfig(
        opt_iters=3,
        rings=4,
        opt_rings=3,
        edge_limits=True,
        edge_min_glass=0.5,
        edge_min_air=0.1,
        center_min_air=0.1,
    )
    row = row_to_design(copy.deepcopy(DOUBLET))
    if scale is not None:
        row.raw["stabilised"] = {"limit_scale": scale}
    env = Env(
        tasks=[row], score_config=cfg, config=EnvConfig(), cache_dir=tmp_path / "c"
    )
    seen = []

    def fake_measure(design, efl, cfg, limits=None):
        seen.append(cfg)
        return scoring.Measurement(design=design, ok=True)

    monkeypatch.setattr(env_mod, "measure", fake_measure)
    return env, cfg, row, seen


def test_env_passes_the_references_limit_scale(tmp_path, monkeypatch):
    """Env passes the references limit scale."""
    env, cfg, row, seen = _env_with_scale(tmp_path, monkeypatch, 4.0)
    assert row_limit_scale(row) == 4.0
    env.warm_reference(row.id)
    assert seen[0].edge_min_glass == pytest.approx(0.125)
    assert seen[0].edge_min_air == pytest.approx(0.025)
    assert seen[0].center_min_air == pytest.approx(0.025)
    env, cfg, row, seen = _env_with_scale(tmp_path / "b", monkeypatch, None)
    assert row_limit_scale(row) == 1.0
    env.warm_reference(row.id)
    assert seen[0].edge_min_glass == 0.5


def test_env_cache_key_is_unchanged_at_1_and_changes_at_4(tmp_path, monkeypatch):
    """Env cache key is unchanged at 1 and changes at 4."""
    env, cfg, row, _ = _env_with_scale(tmp_path, monkeypatch, None)
    env.warm_reference(row.id)
    efl = env_mod.objective_efl(row.design)
    limits = env_mod.limits_from(row.design, cfg)
    old = hashlib.sha256(
        f"{row.design!r}|{efl!r}|{measure_key(cfg)}|{limits!r}".encode()
    ).hexdigest()[:24]
    assert (env.cache_dir / f"m-{old}.pkl").exists()  # today's key, byte for byte
    env4, _, row4, _ = _env_with_scale(tmp_path, monkeypatch, 4.0)
    env4.warm_reference(row4.id)
    files = sorted(p.name for p in env4.cache_dir.glob("m-*.pkl"))
    assert len(files) == 2 and f"m-{old}.pkl" in files


def test_env_refuses_a_recorded_scale_below_one(tmp_path, monkeypatch):
    """Env refuses a recorded scale below one."""
    env, _, row, _ = _env_with_scale(tmp_path, monkeypatch, 0.5)
    with pytest.raises(ValueError):
        env.warm_reference(row.id)


def test_start_total_and_env_measure_use_the_same_scaled_config(
    tmp_path, monkeypatch, ref
):
    """build_task_start measures with the config Env._measure uses at that scale,
    so a start's total is the number reset() computes."""
    cfg = ScoreConfig(
        opt_iters=3,
        rings=4,
        opt_rings=3,
        edge_limits=True,
        edge_min_glass=0.5,
        edge_min_air=0.1,
        center_min_air=0.1,
    )
    seen_build = []

    def fake_measure(design, efl, c, limits=None):
        seen_build.append(c)
        return scoring.Measurement(design=design, ok=True)

    monkeypatch.setattr(ts_mod.scoring, "measure", fake_measure)
    with pytest.raises(TaskStartFailed):
        build_task_start(
            ref,
            TASK,
            1,
            "move_stop",
            score_config=cfg,
            max_redraws=0,
            limit_scale=4.0,
        )
    assert seen_build[0].edge_min_glass == pytest.approx(0.125)
    env, _, row, seen_env = _env_with_scale(tmp_path, monkeypatch, 4.0)
    env.warm_reference(row.id)
    assert seen_env[0] == seen_build[0]
    assert ts_mod.scaled_score_config(cfg, 1.0) is cfg


# ===== 5. in-gap stop scan ==================================================


def stop_design():
    """The triplet with a stop plane in its 6.0 mm gap (plane = surface 2)."""
    return insert_stop_plane(triplet_design(), GAP_A, T_A / 2)


def frac(design, stop=2):
    """Frac."""
    a = design.surfaces[stop - 1].thickness
    return a / (a + design.surfaces[stop].thickness)


def clamp_only(bare, gap, distance, vignetting, behind=False, min_air=0.1):
    """A rim-free stand-in for ``clear_of_rims``: only the min-air clamp acts."""
    total = bare.surfaces[gap].thickness
    return min(max(distance, min_air), total - min_air), True


@pytest.fixture
def waves(monkeypatch):
    """Scan fakes: no refocus, no rims (``box["clear"]``), every plane aims
    (``box["aims"]``), wfe read from a function of the REQUESTED fraction (the
    nearest of the five to the plane's measured place)."""
    box = {"fn": lambda f: 1.0, "fronts": [], "clear": clamp_only}
    box["aims"] = lambda d: None
    monkeypatch.setattr(stabilise, "refocus", lambda d, *a, **k: d)
    monkeypatch.setattr(stabilise, "clear_of_rims", lambda *a: box["clear"](*a))
    monkeypatch.setattr(stabilise, "_aims", lambda d: box["aims"](d))

    def fake_wfe(design, rings, v=None):
        f = frac(design)
        box["fronts"].append(design.surfaces[1].thickness)
        w = box["fn"](min(STOP_SCAN_FRACTIONS, key=lambda r: abs(r - f)))
        if isinstance(w, BaseException):
            raise w
        return w

    monkeypatch.setattr(stabilise, "_wfe_total", fake_wfe)
    return box


def test_the_scan_reports_its_five_fractions(waves):
    """The scan reports its five fractions."""
    d = stop_design()
    _, scan = scan_stop_fraction(d, 2, 4, 0.7)
    assert [e["requested"] for e in scan] == [0.1, 0.3, 0.5, 0.7, 0.9]
    assert [e["fraction"] for e in scan] == pytest.approx([0.1, 0.3, 0.5, 0.7, 0.9])
    assert all(e["wfe"] == 1.0 for e in scan)


def test_the_midpoint_is_kept_within_one_percent(waves):
    """The midpoint is kept within one percent."""
    waves["fn"] = lambda f: {0.5: 1.0, 0.9: 0.991}.get(f, 1.2)
    d = stop_design()
    out, scan = scan_stop_fraction(d, 2, 4, 0.7)
    assert frac(out) == pytest.approx(0.5)  # 0.9 percent better: the midpoint wins
    waves["fn"] = lambda f: {0.5: 1.0, 0.9: 0.98}.get(f, 1.2)
    out, _ = scan_stop_fraction(d, 2, 4, 0.7)
    assert frac(out) == pytest.approx(0.9)  # 2 percent better: moves


def test_a_clearly_better_fraction_is_chosen_and_track_is_kept(waves):
    """A clearly better fraction is chosen and track is kept."""
    waves["fn"] = lambda f: {0.1: 0.4, 0.3: 0.6}.get(f, 1.0)
    d = stop_design()
    out, scan = scan_stop_fraction(d, 2, 4, 0.7)
    assert frac(out) == pytest.approx(0.1)
    assert sum(s.thickness for s in out.surfaces) == pytest.approx(
        sum(s.thickness for s in d.surfaces)
    )
    assert out.surfaces[2].is_stop and out.surfaces[2].glass is None


def test_ties_go_to_the_fraction_nearer_the_midpoint(waves):
    """Ties go to the fraction nearer the midpoint."""
    waves["fn"] = lambda f: {0.1: 0.5, 0.3: 0.5}.get(f, 1.0)
    out, _ = scan_stop_fraction(stop_design(), 2, 4, 0.7)
    assert frac(out) == pytest.approx(0.3)


def test_a_fraction_that_fails_to_trace_is_skipped_and_recorded(waves):
    """A fraction that fails to trace is skipped and recorded."""
    waves["fn"] = lambda f: (
        RuntimeError("no trace")
        if f == 0.1
        else math.inf
        if f == 0.3
        else {0.7: 0.5}.get(f, 1.0)
    )
    out, scan = scan_stop_fraction(stop_design(), 2, 4, 0.7)
    assert [e["wfe"] for e in scan][:2] == [None, None]
    assert frac(out) == pytest.approx(0.7)


def test_with_no_traced_midpoint_the_best_traced_fraction_wins(waves):
    """With no traced midpoint the best traced fraction wins."""
    waves["fn"] = lambda f: RuntimeError("x") if f == 0.5 else {0.9: 0.4}.get(f, 1.0)
    out, _ = scan_stop_fraction(stop_design(), 2, 4, 0.7)
    assert frac(out) == pytest.approx(0.9)


def test_the_clamp_respects_the_scaled_center_min_air(waves):
    """A 0.5 mm gap: the 0.1 fraction asks 0.05 mm, clamped up to the minimum."""
    d = stop_design()
    surfaces = list(d.surfaces)
    surfaces[1] = replace(surfaces[1], thickness=0.25)
    surfaces[2] = replace(surfaces[2], thickness=0.25)
    d = replace(d, surfaces=surfaces)
    _, scan = scan_stop_fraction(d, 2, 4, 0.7)
    # amendment 1, fix 7a: the record is the measured place, not the request
    assert (scan[0]["requested"], scan[0]["fraction"]) == (0.1, pytest.approx(0.2))
    assert min(waves["fronts"]) == pytest.approx(CENTER_MIN_AIR_MM)
    assert max(waves["fronts"]) == pytest.approx(0.5 - CENTER_MIN_AIR_MM)
    waves["fronts"].clear()
    scan_stop_fraction(d, 2, 4, 0.7, CENTER_MIN_AIR_MM / 4)
    assert min(waves["fronts"]) == pytest.approx(0.05)  # 0.1 * 0.5: not clamped
    # a gap under twice the minimum cannot hold the scan at all
    waves["fronts"].clear()
    assert scan_stop_fraction(d, 2, 4, 0.7, 0.3)[1] == [] and not waves["fronts"]


def test_every_trial_goes_through_the_rim_clearance(waves):
    """Fix 2: a rim pushes the 0.1 trial from 0.6 mm to 1.0 mm; the scan scores
    and returns that cleared design, and records its measured place."""
    waves["clear"] = lambda b, g, dist, v, behind, m: (max(dist, 1.0), True)
    waves["fn"] = lambda f: 0.4 if f == 0.1 else 1.0
    d = stop_design()
    out, scan = scan_stop_fraction(d, 2, 4, 0.7)
    assert out.surfaces[1].thickness == pytest.approx(1.0)  # not the raw 0.6
    assert scan[0]["requested"] == 0.1
    assert scan[0]["fraction"] == pytest.approx(frac(out))
    assert min(waves["fronts"]) == pytest.approx(1.0)  # no trial scored raw


def test_a_midpoint_win_returns_the_cleared_midpoint(waves):
    """Fix 2: the returned design is the one evaluated, not the input."""
    waves["clear"] = lambda b, g, dist, v, behind, m: (
        (3.5, True) if abs(dist - 3.0) < 0.1 else (dist, True)
    )
    d = stop_design()
    out, _ = scan_stop_fraction(d, 2, 4, 0.7)
    assert out is not d and out.surfaces[1].thickness == pytest.approx(3.5)


def test_when_every_trial_fails_clearance_the_original_start_is_kept(waves):
    """Fix 2: no trial clears the rims: the input design comes back."""
    waves["clear"] = lambda b, g, dist, v, behind, m: (dist, False)
    d = stop_design()
    out, scan = scan_stop_fraction(d, 2, 4, 0.7)
    assert out is d and all(e["wfe"] is None for e in scan)
    assert not waves["fronts"]


def test_an_unaimable_fraction_is_a_failed_fraction(waves):
    """Fix 3: 0.5 does not aim and 0.7 does: the scan picks 0.7."""
    waves["aims"] = lambda d: 0.7 if frac(d) < 0.55 else None
    waves["fn"] = lambda f: 0.4 if f == 0.7 else 1.0
    out, scan = scan_stop_fraction(stop_design(), 2, 4, 0.7)
    assert [e["wfe"] is None for e in scan] == [True, True, True, False, False]
    assert frac(out) == pytest.approx(0.7)
    waves["aims"] = lambda d: 0.7  # nothing aims: the input comes back
    d = stop_design()
    out, scan = scan_stop_fraction(d, 2, 4, 0.7)
    assert out is d and all(e["wfe"] is None for e in scan)


def test_a_stop_that_is_not_a_floating_plane_is_not_scanned(waves):
    """A stop that is not a floating plane is not scanned."""
    d = triplet_design()
    for k in (0, 1, len(d.surfaces) - 1):
        assert scan_stop_fraction(d, k, 4, 0.7) == (d, [])


@pytest.fixture
def scans(monkeypatch):
    """Count ``scan_stop_fraction`` calls inside ``stabilise_row``."""
    calls = []
    orig = stabilise.scan_stop_fraction

    def spy(*a, **k):
        calls.append(a[1])
        return orig(*a, **k)

    monkeypatch.setattr(stabilise, "scan_stop_fraction", spy)
    return calls


def test_scan_runs_for_a_plane_scan_start_and_reports(fast, scans):  # noqa: F811
    """A plane-scan start is scanned and the scan is reported."""
    rep = stabilise_row(tri_row(), optimize=True, rings=4, gate=1e9, max_rounds=1)
    assert rep["stop_source"] == "plane scan" and len(scans) == 1
    assert [e["fraction"] for e in rep["stop_scan"]] == [0.1, 0.3, 0.5, 0.7, 0.9]
    st = rep["row"]["stabilised"]
    assert st["stop_scan"] == rep["stop_scan"]
    assert 0 < st["stop_fraction_start"] < 1 and 0 < st["stop_fraction_final"] < 1
    assert all(0 < r["stop_fraction_final"] < 1 for r in st["optimize"]["by_round"])


def test_scan_runs_for_a_class_rule_start(fast, scans):  # noqa: F811
    """A class-rule midpoint start is scanned."""
    rep = stabilise_row(
        tri_row("double-gauss"), optimize=True, rings=4, gate=1e9, max_rounds=1
    )
    assert rep["stop_source"] == "class rule" and len(scans) == 1
    assert len(rep["stop_scan"]) == 5


def test_scan_runs_for_a_drawn_stop_between_two_surfaces(fast, scans):  # noqa: F811
    """A drawn stop between two surfaces (no distance) is scanned."""
    seen = {
        "TEST-triplet": {
            "A": {"stop_kind": "between", "between": ["2", "3"]},
            "agreed": True,
            "source": "drawn stop",
        }
    }
    rep = stabilise_row(
        tri_row(), optimize=True, rings=4, gate=1e9, max_rounds=1, stop_vision=seen
    )
    assert rep["stop_source"] == "patent drawing (stop)" and len(scans) == 1


def test_scan_does_not_run_for_a_stated_distance(fast, scans):  # noqa: F811
    """A stop with a stated distance is not scanned."""
    rr = reread(
        "between", between=["2", "3"], distance_mm="1.5", distance_from_surface="2"
    )
    rep = stabilise_row(
        tri_row(), optimize=True, rings=4, gate=1e9, max_rounds=1, stop_reread=rr
    )
    assert rep["stop_source"] == "stop reread" and scans == []
    assert "stop_scan" not in rep


def test_scan_does_not_run_for_a_reread_gap_without_a_distance(fast, scans):  # noqa: F811
    """Only the four listed sources (drawing, chief ray, class rule, plane scan)
    are scanned: a re-read gap with no distance starts at the midpoint but is
    the patent's own reading, so it keeps it."""
    rr = reread("between", between=["2", "3"])
    rep = stabilise_row(
        tri_row(), optimize=True, rings=4, gate=1e9, max_rounds=1, stop_reread=rr
    )
    assert rep["stop_source"] == "stop reread" and scans == []
    assert rep["stop_distance_mm"] == pytest.approx(T_A / 2)
    assert "stop_scan" not in rep


def test_scan_does_not_run_for_a_table_plane_stop(fast, scans):  # noqa: F811
    """A table-plane stop is not scanned."""
    from lens_fixtures import GAUSS

    rep = stabilise_row(
        copy.deepcopy(GAUSS), optimize=True, rings=4, gate=1e9, max_rounds=1
    )
    assert rep["stop_source"] == "table plane" and scans == []
    assert "stop_scan" not in rep


def test_scan_does_not_run_for_an_external_stop(fast, scans):  # noqa: F811
    """An external stop is not scanned."""
    rep = stabilise_row(
        microscope_singlet(), optimize=True, rings=4, gate=1e9, max_rounds=1
    )
    assert "external" in rep["stop_source"] and scans == []
    assert "stop_scan" not in rep


# ===== 6. redraw de-dup =====================================================


def nudged(design, v):
    """The design with its first thickness nudged by ``v * 1e-12`` (a new lens)."""
    first = design.surfaces[0]
    nudge = replace(first, thickness=first.thickness + v * 1e-12)
    return replace(design, surfaces=[nudge, *design.surfaces[1:]])


def varying_perturb(monkeypatch, variants, log=None):
    """Perturb returns the lens ``variants[attempt]`` (the last repeats) with a
    constant log: the de-dup keys on the lens, never on the log."""
    n = {"i": 0}
    log = log or [{"kind": "merge_doublet"}]

    def fake(design, rng, n_changes=2, first_kind=None):
        v = variants[min(n["i"], len(variants) - 1)]
        n["i"] += 1
        return nudged(design, v), copy.deepcopy(log)

    monkeypatch.setattr(ts_mod, "perturb", fake)


def bad_polish(ref):
    """A polish that did not converge (every attempt is rejected)."""
    p = good_polish(ref)
    p["converged"] = False
    return p


def test_an_identical_breakage_after_a_rejection_is_not_polished(monkeypatch, ref):
    """The same broken lens after a rejection is rejected without a polish."""
    w = World(monkeypatch, ref, [bad_polish(ref)], [])
    varying_perturb(monkeypatch, [0])
    with pytest.raises(TaskStartFailed) as err:
        w.build(max_redraws=3)
    assert reasons(err)[0].startswith("not converged")
    assert reasons(err)[1:] == ["same breakage as attempt 0"] * 3
    assert w.polish_calls == 1  # attempts 1-3 were never polished


def test_the_same_log_on_a_different_lens_is_polished(monkeypatch, ref):
    """Real split_cemented draws: two seeds log the same ``{kind, surface}`` but
    draw different gaps. Keyed on the lens, both are polished."""
    d = row_to_design(copy.deepcopy(DOUBLET)).design
    seen: dict[str, list] = {}
    for seed in range(40):
        broken, log = perturb(d, rng_for(TASK, seed), 1, first_kind="split_cemented")
        seen.setdefault(repr(log), []).append((repr(broken), broken, log))
    pair = next((v[0], w) for v in seen.values() for w in v[1:] if w[0] != v[0][0])
    assert pair[0][2] == pair[1][2] and pair[0][0] != pair[1][0]  # the collision
    designs = iter([pair[0][1], pair[1][1]])
    logs = pair[0][2]
    w = World(monkeypatch, ref, [bad_polish(ref)], [])
    monkeypatch.setattr(
        ts_mod, "perturb", lambda *a, **k: (next(designs), copy.deepcopy(logs))
    )
    with pytest.raises(TaskStartFailed) as err:
        w.build(max_redraws=1)
    assert w.polish_calls == 2
    assert all(r.startswith("not converged") for r in reasons(err))


def test_an_identical_breakage_after_a_hang_is_polished(monkeypatch, ref):
    """A hang is exempt: the same lens is polished again."""
    w = World(monkeypatch, ref, [MeasureHang("slow"), good_polish(ref)], [0.6])
    varying_perturb(monkeypatch, [0])
    s = w.build(max_redraws=3)
    assert s.redraws == 1 and w.polish_calls == 2


def test_a_different_lens_is_polished(monkeypatch, ref):
    """A different broken lens is polished, even when the log is identical and
    the lenses differ in the last float digits (the key is exact)."""
    w = World(monkeypatch, ref, [bad_polish(ref)], [])
    varying_perturb(monkeypatch, [0, 1, 2, 3])
    with pytest.raises(TaskStartFailed) as err:
        w.build(max_redraws=3)
    assert w.polish_calls == 4
    assert all(r.startswith("not converged") for r in reasons(err))


def test_a_repeat_of_a_hang_after_a_real_rejection_is_still_deduped(monkeypatch, ref):
    """Attempt 0 hangs (exempt), 1 is rejected for real, 2 repeats it: deduped."""
    w = World(monkeypatch, ref, [MeasureHang("x"), bad_polish(ref)], [])
    varying_perturb(monkeypatch, [0])
    with pytest.raises(TaskStartFailed) as err:
        w.build(max_redraws=2)
    assert reasons(err)[0] == "hang"
    assert reasons(err)[2] == "same breakage as attempt 1"
    assert w.polish_calls == 2


# ===== amendment 1 ==========================================================


def unaimable_below_55(design):
    """An ``_aims`` stand-in: a plane in the front half of its gap does not aim."""
    f = stabilise.stop_fraction(design, design.stop_index or 0)
    return 0.7 if f is not None and f < 0.55 else None


def test_a_row_whose_midpoint_does_not_aim_is_kept_at_a_fraction_that_does(
    fast,
    monkeypatch,  # noqa: F811
):
    """Fix 3: the midpoint is a failed fraction, not a drop."""
    monkeypatch.setattr(stabilise, "_aims", unaimable_below_55)
    rep = stabilise_row(
        tri_row("double-gauss"), optimize=True, rings=4, gate=1e9, max_rounds=1
    )
    assert "cannot be aimed" not in str(rep.get("reason")), rep
    assert rep["stop_fraction_start"] > 0.55
    assert [e["wfe"] is None for e in rep["stop_scan"]][:3] == [True, True, True]


def test_a_row_is_dropped_only_when_no_fraction_aims(fast, monkeypatch):  # noqa: F811
    """Fix 3: every fraction unaimable: dropped, naming the chief ray."""
    monkeypatch.setattr(stabilise, "_aims", lambda d: 0.7)
    rep = stabilise_row(
        tri_row("double-gauss"), optimize=True, rings=4, gate=1e9, max_rounds=1
    )
    assert rep["kept"] is False
    assert rep["reason"] == "chief ray cannot be aimed at field 0.7"
    assert all(e["wfe"] is None for e in rep["stop_scan"])


def test_the_stop_plane_of_a_reversed_objective_is_checked_in_patent_order(
    fast,
    monkeypatch,  # noqa: F811
):
    """Fix 3: the row with the plane inserted loads with ``reverse=False``: the
    patent-order stop index points at the flat plane. Auto-reversal would leave
    that index on another surface."""
    from optivibe_gym.stabilise import is_plane_stop_row
    from test_objective_reverse import objective

    seen = []
    real = stabilise._aims
    monkeypatch.setattr(stabilise, "_aims", lambda d: seen.append(d) or real(d))
    row = objective(stated="between 3 and 4")  # the air gap after surface 3
    stabilise_row(row, optimize=True, rings=4, gate=1e9, max_rounds=1)
    first = seen[0]  # the placement check, before the flip
    assert first.stop_index == 2  # patent index 2, inserted in the 0.5 mm gap
    assert first.object_medium  # patent order: the specimen side first
    assert is_plane_stop_row(first, first.stop_index)


def test_setup_only_stabilise_uses_the_scaled_stop_minimum(fast, monkeypatch):  # noqa: F811
    """Fix 4: without ``optimize`` a scale-4 camera row gets the scaled stop
    minimum and records ``limit_scale``."""
    rr = reread("at_surface", surface="2")
    out = {}
    for scale in (1.0, 4.0):
        monkeypatch.setattr(stabilise, "limit_scale_of", lambda *a, s=scale, **k: s)
        rep = stabilise_row(tri_row(), rings=4, gate=1e9, stop_reread=rr)
        out[scale] = rep
    assert out[1.0]["limit_scale"] == 1.0 and out[4.0]["limit_scale"] == 4.0
    assert out[4.0]["row"]["stabilised"]["limit_scale"] == 4.0
    assert out[4.0]["stop_distance_mm"] < out[1.0]["stop_distance_mm"]
    assert out[4.0]["stop_distance_mm"] >= CENTER_MIN_AIR_MM / 4 - 1e-9


def _start_entry(env, row, scale):
    """A valid saved start for ``row`` (its own reference design, as the start)."""
    table = design_to_table(ts_mod.as_d_line(row.design))
    design = ts_mod.design_from_table(table, row.design)
    entry = {
        "schema_version": ts_mod.SCHEMA_VERSION,
        "reference_sha256": ts_mod.reference_sha256(row.design),
        "design": table,
        "design_sha256": ts_mod.design_sha256(design),
        "perturbation": [],
        "start_total": 0.5,
    }
    if scale is not None:
        entry["limit_scale"] = scale
    return entry


def test_a_start_built_at_another_scale_is_stale(tmp_path, monkeypatch):
    """Fix 5: an entry made at scale 1 (or with no scale) is refused when the
    row says 4; one made at 4 is accepted."""
    env, cfg, row, _ = _env_with_scale(tmp_path, monkeypatch, 4.0)
    efl = env_mod.objective_efl(row.design)
    limits = env_mod.limits_from(row.design, cfg)
    for scale in (1.0, None):
        with pytest.raises(ValueError, match="limit_scale"):
            env._precomputed_start(row, _start_entry(env, row, scale), efl, limits)
    got = env._precomputed_start(row, _start_entry(env, row, 4.0), efl, limits)
    assert got[3] == 0.5
    env1, cfg1, row1, _ = _env_with_scale(tmp_path / "b", monkeypatch, None)
    env1._precomputed_start(row1, _start_entry(env1, row1, None), efl, limits)


def test_a_scanned_row_with_no_buildable_candidate_keeps_its_scan(monkeypatch):
    """Fix 7b: the drop report carries the scan, ``stop_fraction_final`` null."""
    Script(monkeypatch, [1.0, 0.5, 0.25], buildable=[False])
    rep = stabilise_row(tri_row(), optimize=True, rings=4, gate=1e9, max_rounds=1)
    assert rep["reason"] == "not buildable after stabilise"
    assert [e["requested"] for e in rep["stop_scan"]] == [0.1, 0.3, 0.5, 0.7, 0.9]
    assert rep["stop_fraction_start"] is not None
    assert rep["stop_fraction_final"] is None


@pytest.mark.parametrize("with_entry", [True, False])
def test_offline_converged_score_uses_the_saved_start(
    tmp_path, monkeypatch, with_entry
):
    """Fix 8: with a ``task_starts`` entry loaded, ``converged_score_for`` starts
    from it like ``reset`` does; the live and offline baselines agree. Without
    an entry both draw the start (the old path)."""
    env = make_env(tmp_path, max_edit_rounds=3, converged_runs=3)
    seed = 5
    if with_entry:
        d = row_to_design(copy.deepcopy(DOUBLET)).design
        broken, log = perturb(d, rng_for(TASK, 99), 1, first_kind="move_stop")
        table = design_to_table(ts_mod.as_d_line(broken))
        built = ts_mod.design_from_table(table, d)
        env.task_starts = {
            f"{TASK}:{seed}": {
                "schema_version": ts_mod.SCHEMA_VERSION,
                "reference_sha256": ts_mod.reference_sha256(d),
                "design": table,
                "design_sha256": ts_mod.design_sha256(built),
                "perturbation": log,
                "start_total": 0.3,
            }
        }
    env.reset(TASK, mode="fix", seed=seed)
    env.step("SET R2 -60")
    live = env.converged_score()
    offline = env.converged_score_for(TASK, seed, json.dumps(env.final_table()))
    assert offline["baseline_total"] == pytest.approx(live["baseline_total"], abs=1e-3)
    assert offline["closed"] == pytest.approx(live["closed"], abs=1e-3)
    if with_entry:  # precondition: the drawn start would have been another lens
        plain = make_env(tmp_path / "plain", max_edit_rounds=3, converged_runs=3)
        drawn = plain.converged_score_for(TASK, seed, json.dumps(env.final_table()))
        assert abs(drawn["baseline_total"] - live["baseline_total"]) > 1e-3


# ===== 7. STRUCTURAL =======================================================


def test_insert_element_is_no_longer_structural():
    """Insert element is no longer structural."""
    assert "insert_element" not in STRUCTURAL
    assert STRUCTURAL == (
        "remove_element",
        "move_stop",
        "split_cemented",
        "merge_doublet",
    )
    d = row_to_design(copy.deepcopy(DOUBLET)).design
    with pytest.raises(ValueError, match="is not one of"):
        perturb(d, rng_for("t", 1), 1, first_kind="insert_element")
    from optivibe_gym.perturb import _FUNCS  # the function and its entry stay

    assert "insert_element" in _FUNCS


# ===== amendment 2: the live converged round trip =========================


def _eline_env(tmp_path):
    """An env over an e-line doublet with a dispersive first glass."""
    row = copy.deepcopy(DOUBLET)
    row["id"] = "TASK-E2"
    row["index_line"] = "e"
    row["surfaces"][1]["material"].update(nd="1.7200", vd="29.0")
    task = row_to_design(row)
    env = make_env(tmp_path, max_edit_rounds=3, converged_runs=3)
    env.tasks = {"TASK-E2": task}
    return env


def test_live_converged_score_exports_at_the_d_line(tmp_path):
    """Amendment 2 fix 1: on an e-line patent the live converged score parses
    the same d-line table the offline path gets, so both agree."""
    env = _eline_env(tmp_path)
    env.reset("TASK-E2", mode="fix", seed=3)
    env.step("SET R2 -60")
    raw = design_to_table(env._ep.base)
    assert raw != env.final_table()  # precondition: the e-line restatement moves n/v
    live = env.converged_score()
    fresh = _eline_env(tmp_path)
    offline = fresh.converged_score_for("TASK-E2", 3, json.dumps(env.final_table()))
    assert offline["ok"] and live["ok"]
    assert offline["model_total"] == pytest.approx(live["model_total"], abs=1e-3)


def test_unparseable_final_table_scores_as_a_failed_model(tmp_path):
    """Amendment 2 fix 2: a glass thickness that rounds to 0 at 6 decimals is
    accepted by the edit but cannot be parsed back; live and offline both
    return a failed model result instead of raising."""
    from optivibe_gym.table_parser import TableError, parse_table

    env = make_env(tmp_path, max_edit_rounds=3, converged_runs=3)
    env.reset("TEST-doublet", mode="fix", seed=2)
    k = next(i for i, sf in enumerate(env._ep.base.surfaces, 1) if sf.glass)
    r = env.step(f"SET T{k} 4e-7")  # the edit itself is accepted (edits.py)
    assert env._ep.n_opt > 0 and not r["done"]
    # The polish after the edit moves the thickness; pin the state under test.
    env._ep.base.surfaces[k - 1].thickness = 4e-7
    row = env._ep.row
    with pytest.raises(TableError):  # precondition: the table cannot be re-read
        parse_table(
            json.dumps(env.final_table()),
            row.design.spec,
            row.design.object_medium,
            check_glass_map=False,
            allowed_glasses=env_mod._task_glasses(row),
            image_medium=row.design.image_medium,
        )
    live = env.converged_score()
    fresh = make_env(tmp_path, max_edit_rounds=3, converged_runs=3)
    offline = fresh.converged_score_for(
        "TEST-doublet", 2, json.dumps(env.final_table())
    )
    for out in (live, offline):
        assert out["ok"] is False
        assert out["model_total"] == -1.0
        assert math.isfinite(out["ref_total"])
        assert math.isfinite(out["baseline_total"])
    for key in ("ref_total", "baseline_total"):
        assert offline[key] == pytest.approx(live[key])
