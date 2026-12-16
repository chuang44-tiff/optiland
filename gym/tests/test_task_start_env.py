"""Run-6 env: precomputed starts, rule-B baseline floor, gain threshold.

``data/env_pin.json`` was captured from env.py at HEAD d6037c80 (sha256
438bdfd2f2ba3ff722345f4651e7c22c0548ae4dde9654986ebebb39975853ce) BEFORE this
change: the reset text, info, every step's report and breakdown, the final
reward and the episode lenses of a fix episode, a fix episode whose one step
closes 0 < closed <= 0.01 of the gap, and a design episode.

The two fix episodes were regenerated 2026-12-16 (brief
2026-12-16-stabilise-settle-scale-dedup, change 5): ``insert_element`` left
``STRUCTURAL``, so the unforced draw for the same seed is another breakage. The
design episode (no breakage) is unchanged from HEAD. The small-gain episode
moved from seed 7 to seed 16 (same step, "SET R2 -44.7"): under the new draw
seed 7 closes 0.10 of the gap, seed 16 closes 0.0003 (0 < closed <= 0.01).
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
from test_env import SCFG, make_env
from test_loader import DOUBLET

from optivibe_gym import env as env_mod
from optivibe_gym.env import Env, EnvConfig
from optivibe_gym.patent_loader import row_to_design
from optivibe_gym.table_parser import design_to_table
from optivibe_gym.task_start import build_task_start

PIN = json.loads((Path(__file__).parent / "data" / "env_pin.json").read_text())
TASK = "TEST-doublet"
SEED = 3
KEY = f"{TASK}:{SEED}"


@pytest.fixture(scope="module")
def entry():
    """A built start entry for the test doublet."""
    ref = row_to_design(copy.deepcopy(DOUBLET)).design
    start = build_task_start(
        ref, TASK, SEED, "split_cemented",
        score_config=SCFG, rings=4, max_cycles=6, round_cycles=3, converge_tol=0.05,
    )  # fmt: skip
    return start.to_entry("deadbeef")


def starts_env(tmp_path, entry, **cfg) -> Env:
    """An env over the doublet with the entry mapped in."""
    env = make_env(tmp_path, **cfg)
    env.task_starts = {KEY: copy.deepcopy(entry)}
    return env


def run_pin(tmp_path, key, mode, seed, steps, **env_kw):
    """Replay a pinned episode; returns what the pin recorded."""
    env = make_env(tmp_path)
    for k, v in env_kw.items():
        setattr(env, k, v)
    out = {"reset": env.reset(TASK, mode=mode, seed=seed), "info": env.info}
    if steps is None:
        steps = [
            json.dumps(design_to_table(env.tasks[TASK].design)),
            "SET R3 -120",
            "DONE",
        ]
    out["steps"] = []
    for s in steps:
        r = env.step(s)
        out["steps"].append(
            {"report": r["report_text"], "done": r["done"], "bd": r["score_breakdown"]}
        )
    out["final"] = env.final_reward()
    out["lenses"] = env.episode_lenses()
    return json.loads(json.dumps(out, default=repr))


PINNED = (
    ("fix:7", "fix", 7, ["SET R3 -120", "SET R2 -50", "DONE"]),
    ("fix:16:small", "fix", 16, ["SET R2 -44.7", "DONE"]),
    ("design:0", "design", 0, None),
)


@pytest.mark.parametrize(("key", "mode", "seed", "steps"), PINNED)
@pytest.mark.parametrize("mapping", [None, {}, "other"])
def test_without_the_mapping_the_env_is_unchanged(
    tmp_path, key, mode, seed, steps, mapping, entry
):
    """No mapping, an empty one, or one without this key: byte-identical to
    HEAD, including a gain of 0 < closed <= 0.01 that is still paid."""
    if mapping == "other":
        mapping = {"TEST-doublet:99": entry}
    got = run_pin(tmp_path, key, mode, seed, steps, task_starts=mapping)
    want = PIN[key]
    for k in ("reset", "info", "final", "lenses"):
        assert got[k] == want[k]
    assert got["steps"] == want["steps"]
    if key == "fix:16:small":
        bd = want["steps"][0]["bd"]
        assert 0 < bd["engineering"] <= 0.01
        assert "closed_raw" not in bd
        assert got["final"] == pytest.approx(bd["engineering"] - 0.02)


def test_a_precomputed_start_is_used_and_nothing_is_perturbed(
    tmp_path, entry, monkeypatch
):
    """reset takes the entry's design, log and start_total; perturb is never called."""

    def boom(*a, **k):
        raise AssertionError("perturb must not run")

    monkeypatch.setattr(env_mod, "perturb", boom)
    env = starts_env(tmp_path, entry)
    text = env.reset(TASK, mode="fix", seed=SEED)
    assert env.info["perturbation"] == entry["perturbation"]
    assert env.info["start_total"] == entry["start_total"]
    assert json.dumps(entry["design"]) in text
    assert env.info["task_start"]["first_kind"] == "split_cemented"
    # the baseline chain starts at that start, so k=1 is the start itself
    assert env._fix_baseline(env._ep) == pytest.approx(entry["start_total"], abs=1e-12)


def test_the_precomputed_start_is_not_the_seeds_own_breakage(tmp_path, entry):
    """The mapped start differs from the unmapped one for the same key."""
    a = make_env(tmp_path / "a").reset(TASK, mode="fix", seed=SEED)
    b = starts_env(tmp_path / "b", entry).reset(TASK, mode="fix", seed=SEED)
    assert a != b


def test_design_mode_ignores_the_mapping(tmp_path, entry):
    """Only fix mode reads the mapping."""
    env = starts_env(tmp_path, entry)
    env.reset(TASK, mode="design", seed=SEED)
    assert env.info["perturbation"] == []


def tampered(entry, **changes):
    """A copy of the entry with fields replaced."""
    out = copy.deepcopy(entry)
    out.update(changes)
    return out


def test_a_design_that_does_not_match_its_sha_raises(tmp_path, entry):
    """Edit the design table, keep the sha: reset refuses."""
    design = copy.deepcopy(entry["design"])
    design["surfaces"][0]["radius"] = round(design["surfaces"][0]["radius"] * 1.01, 6)
    env = make_env(tmp_path)
    env.task_starts = {KEY: tampered(entry, design=design)}
    with pytest.raises(ValueError, match="design_sha256"):
        env.reset(TASK, mode="fix", seed=SEED)


def test_an_entry_from_another_reference_raises(tmp_path, entry):
    """A re-stabilised reference changes reference_sha256: old entries die."""
    env = make_env(tmp_path)
    env.task_starts = {KEY: tampered(entry, reference_sha256="0" * 64)}
    with pytest.raises(ValueError, match="reference_sha256"):
        env.reset(TASK, mode="fix", seed=SEED)


def test_an_unknown_schema_version_raises(tmp_path, entry):
    """A schema the env does not know is refused."""
    env = make_env(tmp_path)
    env.task_starts = {KEY: tampered(entry, schema_version=999)}
    with pytest.raises(ValueError, match="schema_version"):
        env.reset(TASK, mode="fix", seed=SEED)


def test_a_restabilised_reference_is_caught(tmp_path, entry):
    """The env's own reference changes (a thickness): the entry is refused."""
    env = starts_env(tmp_path, entry)
    env.tasks[TASK].design.surfaces[-1].thickness += 1.0
    with pytest.raises(ValueError, match="reference_sha256"):
        env.reset(TASK, mode="fix", seed=SEED)


# ----- baseline floor (rule B) and gain threshold -----


def first_edit(tmp_path, entry, edit="SET R3 -120", **cfg):
    """Reset the entry's fix episode, play one edit, return env and breakdown."""
    env = starts_env(tmp_path, entry, **cfg)
    env.reset(TASK, mode="fix", seed=SEED)
    return env, env.step(edit)["score_breakdown"]


@pytest.mark.parametrize("delta", [-0.2, 0.2])
def test_the_baseline_is_the_larger_of_start_and_no_edit(
    tmp_path, entry, monkeypatch, delta
):
    """Rule B: max(start_total, _fix_baseline), both logged; the step breakdown
    and the final reward both use it."""
    start = entry["start_total"]
    monkeypatch.setattr(Env, "_fix_baseline", lambda self, ep: start + delta)
    env, bd = first_edit(tmp_path, entry)
    want = max(start, start + delta)
    assert bd["baseline_total"] == want
    assert bd["start_total"] == start
    assert bd["fix_baseline_total"] == start + delta
    gap = max(env._ep.ref_total - want, 1e-6)
    closed = (env._ep.current_total - want) / gap
    assert bd["closed_raw"] == pytest.approx(closed)
    # The reward is measured from the same floored baseline, with the rule applied
    # by hand. No cement bonus: the start is split_cemented and SET R3 does not
    # CEMENT it, so the cemented layout stays different from the patent's.
    paid = closed if closed > 0.01 or closed <= 0 else 0.0
    assert env.final_reward() == pytest.approx(paid)


@pytest.mark.parametrize(
    ("closed", "paid", "counted"),
    [
        (0.005, 0.0, 0.0),  # a gain under the threshold pays nothing
        (0.01, 0.0, 0.0),  # exactly the threshold: the rule is closed > 0.01
        (0.0101, 0.0101, 1.0),
        (0.3, 0.3, 1.0),
        (0.0, 0.0, 0.0),
        (-0.0003, -0.0003, 0.0),  # a small loss is not forgiven
        (-0.3, -0.3, 0.0),
    ],
)
def test_the_gain_threshold_on_the_gap_closed(
    tmp_path, entry, monkeypatch, closed, paid, counted
):
    """Only a gain above reward_min_gain (0.01 of the gap) counts; losses are
    paid as they are. Per try: the raw closed, the threshold, whether it counted."""
    monkeypatch.setattr(Env, "_closed", lambda self, ep, base: closed)
    env, bd = first_edit(tmp_path, entry)
    assert bd["closed_raw"] == closed
    assert bd["reward_min_gain"] == 0.01
    assert bd["gain_counted"] == counted
    assert bd["engineering"] == pytest.approx(paid)
    # no cement bonus: the layout was not re-cemented (see the floor test)
    assert env.final_reward() == pytest.approx(paid)


def test_the_threshold_is_a_config_field(tmp_path, entry, monkeypatch):
    """reward_min_gain is read from EnvConfig, default 0.01."""
    assert EnvConfig().reward_min_gain == 0.01
    monkeypatch.setattr(Env, "_closed", lambda self, ep, base: 0.5)
    _, bd = first_edit(tmp_path, entry, reward_min_gain=0.6)
    assert bd["gain_counted"] == 0.0
    assert bd["engineering"] == 0.0
    assert bd["reward_min_gain"] == 0.6


def test_a_no_edit_try_closes_nothing(tmp_path, entry):
    """No round played: closed is 0 and nothing counts."""
    env = starts_env(tmp_path, entry)
    env.reset(TASK, mode="fix", seed=SEED)
    assert env.final_reward() == 0.0


def test_the_constructor_takes_the_mapping(tmp_path, entry):
    """Env(task_starts=...) is the public route: the entry is read at reset."""
    row = row_to_design(copy.deepcopy(DOUBLET))
    env = Env(
        tasks=[row],
        score_config=SCFG,
        config=EnvConfig(),
        cache_dir=tmp_path / "cache",
        task_starts={KEY: copy.deepcopy(entry)},
    )
    env.reset(TASK, mode="fix", seed=SEED)
    assert env.info["perturbation"] == entry["perturbation"]
    assert env.info["start_total"] == entry["start_total"]
