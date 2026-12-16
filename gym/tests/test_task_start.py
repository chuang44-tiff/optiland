"""Run-6 build_task_start: forced breakage, polish with the stop held, redraws."""

from __future__ import annotations

import copy
import json
import math

import pytest
from test_stabilise import TRIPLET

from optivibe_gym import task_start as ts_mod
from optivibe_gym.patent_loader import row_to_design
from optivibe_gym.perturb import NotApplicable, perturb
from optivibe_gym.scoring import ScoreConfig
from optivibe_gym.stabilise import stabilise_row
from optivibe_gym.table_parser import design_to_table
from optivibe_gym.task_start import (
    TaskStartFailed,
    build_task_start,
    design_from_table,
    design_sha256,
    reference_sha256,
)

SC = ScoreConfig(opt_iters=3, rings=4, opt_rings=3)
# Fixture budget (brief 2026-12-15 C): 2 rounds of 3 cycles, and converge_tol
# 0.05 instead of the default 1e-3. Real triplet probe: the totals go
# 0.618, 0.653, 0.666 (changes 5.6 percent, 1.9 percent); 1e-3 needs ~12 cycles
# and two attempts (132 s). The guard tests for the 1e-3 rule are in
# test_task_start_polish_fixes.py (fakes).
FAST = {
    "score_config": SC,
    "rings": 4,
    "max_cycles": 6,
    "round_cycles": 3,
    "converge_tol": 0.05,
}


@pytest.fixture(scope="module")
def triplet_ref():
    """The test triplet with its stabilised stop plane."""
    rep = stabilise_row(copy.deepcopy(TRIPLET), rings=4)
    assert rep["kept"], rep
    return row_to_design(rep["row"]).design


@pytest.fixture(scope="module")
def move_start(triplet_ref):
    """One built start, forced to move the stop."""
    return build_task_start(triplet_ref, "TEST-triplet", 1, "move_stop", **FAST)


def untraceable(ref):
    """A breakage no polish can start from: a surface with a nan radius."""
    bad = copy.deepcopy(ref)
    bad.surfaces[0].radius = float("nan")
    return bad


# Measured 153s setup (+call) in the second full run, 6 workers; limit about 3x. Method: see conftest.py.
@pytest.mark.timeout(600, method="thread")
def test_the_stop_survives_the_polish(triplet_ref, move_start):
    """A move_stop breakage keeps its stop on the surface the breakage chose:
    the perturbation log says where (1-based), and the stop is not the
    reference's."""
    rec = move_start.perturbation[0]
    assert rec["kind"] == "move_stop"
    assert move_start.design.stop_index == rec["to"] - 1
    assert move_start.design.stop_index != triplet_ref.stop_index
    assert move_start.broken_unpolished.stop_index == rec["to"] - 1
    assert sum(s.is_stop for s in move_start.design.surfaces) == 1


def test_the_polish_really_changed_the_lens(move_start):
    """The start is a polished lens, not the breakage: the radii moved."""
    before = [s.radius for s in move_start.broken_unpolished.surfaces]
    after = [s.radius for s in move_start.design.surfaces]
    assert before != after
    assert len(move_start.by_round) >= 2
    assert move_start.by_round[0]["total"] == move_start.broken_unpolished_total


def test_build_is_deterministic(triplet_ref, move_start):
    """The same input gives the same entry twice."""
    again = build_task_start(triplet_ref, "TEST-triplet", 1, "move_stop", **FAST)
    assert again.to_entry("x") == move_start.to_entry("x")


def test_entry_has_every_field_and_round_trips(triplet_ref, move_start):
    """The entry is strict JSON with the amendment-1 fields; its design
    rebuilds byte-exactly (stop and glass line included) and its shas match."""
    entry = move_start.to_entry("abc123")
    assert set(entry) >= {
        "schema_version", "task_id", "seed", "first_kind", "redraws",
        "perturbation", "reference_id", "reference_sha256", "gym_git_sha",
        "broken_unpolished", "broken_unpolished_total", "design",
        "design_sha256", "start_total", "measurement", "buildable", "by_round",
        "converged", "last_rel_change",
    }  # fmt: skip
    json.dumps(entry, allow_nan=False)
    assert entry["first_kind"] == "move_stop"
    assert entry["gym_git_sha"] == "abc123"
    assert entry["reference_sha256"] == reference_sha256(triplet_ref)
    rebuilt = design_from_table(entry["design"], triplet_ref)
    assert repr(rebuilt) == repr(move_start.design)
    assert design_sha256(rebuilt) == entry["design_sha256"]
    assert design_to_table(rebuilt) == entry["design"]
    assert isinstance(entry["converged"], bool)
    assert isinstance(entry["buildable"], bool)


def test_sha_changes_with_the_design(triplet_ref, move_start):
    """Both shas react to a change (a radius; a stop)."""
    d = copy.deepcopy(move_start.design)
    d.surfaces[1].radius *= 1.001
    assert design_sha256(d) != design_sha256(move_start.design)
    r = copy.deepcopy(triplet_ref)
    r.spec.field_max += 0.5  # not in the table, so only the full hash sees it
    assert reference_sha256(r) != reference_sha256(triplet_ref)


def test_a_loose_tolerance_stops_at_the_first_buildable_round(triplet_ref):
    """With a huge converge_tol the polish stops as soon as a round is
    buildable, and says it converged."""
    s = build_task_start(
        triplet_ref, "TEST-triplet", 1, "move_stop",
        **{**FAST, "converge_tol": 1e9, "max_cycles": 12},
    )  # fmt: skip
    assert s.buildable
    assert s.converged
    assert s.last_rel_change is not None
    assert len(s.by_round) < 5  # stopped before the round cap (4 rounds + input)


def test_not_applicable_propagates_without_redraws(monkeypatch, triplet_ref):
    """A kind that cannot apply raises at once: one perturb call, no polish."""
    calls = []

    def spy(*a, **k):
        calls.append(1)
        return perturb(*a, **k)

    monkeypatch.setattr(ts_mod, "perturb", spy)
    with pytest.raises(NotApplicable):
        build_task_start(triplet_ref, "TEST-triplet", 1, "split_cemented", **FAST)
    assert calls == [1]


def test_an_untraceable_first_draw_is_redrawn(monkeypatch, triplet_ref):
    """The first draw cannot trace: the start comes from attempt 1."""
    calls = []

    def first_bad(design, rng, n_changes=2, first_kind=None):
        calls.append(1)
        if len(calls) == 1:
            return untraceable(design), [{"kind": "fake"}]
        return perturb(design, rng, n_changes, first_kind=first_kind)

    monkeypatch.setattr(ts_mod, "perturb", first_bad)
    s = build_task_start(triplet_ref, "TEST-triplet", 1, "move_stop", **FAST)
    assert s.redraws == 1
    assert len(calls) == 2
    assert s.perturbation[0]["kind"] == "move_stop"
    assert math.isfinite(s.start_total)


def test_nothing_traces_raises_with_every_attempts_reason(monkeypatch, triplet_ref):
    """Every attempt fails: TaskStartFailed, one reason and log per attempt."""
    monkeypatch.setattr(
        ts_mod,
        "perturb",
        lambda d, r, n=2, first_kind=None: (untraceable(d), [{"kind": "fake"}]),
    )
    with pytest.raises(TaskStartFailed) as err:
        build_task_start(
            triplet_ref, "TEST-triplet", 1, "move_stop", max_redraws=2, **FAST
        )
    assert [a["attempt"] for a in err.value.attempts] == [0, 1, 2]
    assert all(
        a["reason"] and a["perturbation"] == [{"kind": "fake"}]
        for a in err.value.attempts
    )
# Measured 167s and 248s (two full runs, 6 workers); limit about 3x. See conftest.py.

# Measured 167s and 248s (two full runs, 6 workers); limit about 3x of the larger. Method: see conftest.py.
@pytest.mark.timeout(750, method="thread")
def test_a_lens_whose_chief_ray_cannot_be_aimed_is_redrawn(monkeypatch, triplet_ref):
    """The acceptance gate: a polished lens with an unaimable chief ray is never
    returned; attempt 0 fails naming the chief ray and attempt 1 is kept."""
    seen = []

    def first_unaimable(optic, *a, **k):
        seen.append(1)
        return 1.0 if len(seen) == 1 else None

    monkeypatch.setattr(ts_mod, "unaimable_chief_field", first_unaimable)
    s = build_task_start(triplet_ref, "TEST-triplet", 1, "move_stop", **FAST)
    assert s.redraws == 1
    assert len(seen) == 2

    monkeypatch.setattr(ts_mod, "unaimable_chief_field", lambda *a, **k: 1.0)
    with pytest.raises(TaskStartFailed) as err:
        build_task_start(
            triplet_ref,
            "TEST-triplet",
            1,
            "move_stop",
            max_redraws=0,
            **FAST,
        )
    assert "chief ray" in err.value.attempts[0]["reason"]
