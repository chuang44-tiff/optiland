"""End-to-end tests of the environment contract on the test doublet."""

from __future__ import annotations

import copy
import json

import pytest
from test_loader import DOUBLET

from optivibe_gym.env import Env, EnvConfig, load_phrases, split_tasks
from optivibe_gym.patent_loader import row_to_design
from optivibe_gym.scoring import ScoreConfig
from optivibe_gym.table_parser import design_to_table

SCFG = ScoreConfig(opt_iters=3, rings=4, opt_rings=3)


def make_env(tmp_path, **cfg) -> Env:
    """An env over the doublet task with a fast scorer and a disk cache."""
    row = row_to_design(copy.deepcopy(DOUBLET))
    return Env(
        tasks=[row],
        score_config=SCFG,
        config=EnvConfig(**cfg),
        cache_dir=tmp_path / "cache",
    )


def test_phrase_file_has_a_brief_for_every_key():
    """Every phrase key is described for agy, and no prose ships in code."""
    data = json.loads(
        __import__("importlib.resources", fromlist=["files"])
        .files("optivibe_gym")
        .joinpath("text/phrases.json")
        .read_text()
    )
    assert set(data["_brief"]["keys"]) == set(load_phrases())


def test_design_episode(tmp_path):
    """Round 1 takes a table, round 2 an edit list, DONE ends the episode."""
    env = make_env(tmp_path, max_edit_rounds=5)
    first = env.reset("TEST-doublet", mode="design")
    assert "0.5876" in first  # the spec (its wavelengths) is in the first message
    assert env.info["element_count"] == 2
    table = json.dumps(design_to_table(env.tasks["TEST-doublet"].design))
    r1 = env.step(table)
    assert not r1["done"]
    assert r1["score_breakdown"]["total"] > 0.5
    assert '"surfaces"' in r1["report_text"]
    r2 = env.step("SET R3 -120")
    assert "total" in r2["score_breakdown"]
    r3 = env.step("DONE")
    assert r3["done"]
    assert env.final_reward() == pytest.approx(
        r2["score_breakdown"]["total"]
        + 0.1
        * max(0.0, r2["score_breakdown"]["total"] - r1["score_breakdown"]["total"])
        - 0.02 * 2
    )
    env.render(tmp_path / "final.png")
    assert (tmp_path / "final.png").stat().st_size > 0


def test_malformed_rounds_count(tmp_path):
    """An empty turn uses a round, reports why, and ends at max_rounds."""
    env = make_env(tmp_path, max_edit_rounds=1)
    env.reset("TEST-doublet")
    r1 = env.step("")
    assert env._say("issue_empty_output") in r1["report_text"]
    assert r1["score_breakdown"]["malformed"] == 1.0
    assert env.step("")["done"]
    assert env.final_reward() == pytest.approx(-1.0 - 0.02)


def test_fix_mode_is_deterministic_per_seed(tmp_path):
    """Same (task, seed) gives the same breakage; it is logged in info."""
    a = make_env(tmp_path).reset("TEST-doublet", mode="fix", seed=7)
    env = make_env(tmp_path)
    b = env.reset("TEST-doublet", mode="fix", seed=7)
    assert a == b
    assert env.info["perturbation"]
    assert env.info["start_total"] is not None


def test_split_keeps_families_together():
    """Rows of one family land in the same half."""
    rows = [row_to_design(copy.deepcopy(DOUBLET)) for _ in range(3)]
    for i, r in enumerate(rows):
        r.id = f"x-{i}"
    split = split_tasks(rows)
    assert sorted(split["train"] + split["test"]) == ["x-0", "x-1", "x-2"]
    assert len(split["train"]) in (0, 3)


def test_no_op_edits_earn_nothing_in_fix_mode(tmp_path):
    """Re-optimizing without real edits scores about 0, not the optimizer's gain."""
    env = make_env(tmp_path, max_edit_rounds=3)
    env.reset("TEST-doublet", mode="fix", seed=3)
    r = env.step("SET T3 " + str(env._ep.base.surfaces[2].thickness))
    assert env._say("issue_no_change") in r["report_text"]
    env.step("DONE")
    assert env.final_reward() == pytest.approx(0.0 - 0.02)


def test_fix_reward_measures_against_the_no_edit_chain(tmp_path):
    """After a real edit, the breakdown carries the no-edit baseline."""
    env = make_env(tmp_path, max_edit_rounds=2)
    env.reset("TEST-doublet", mode="fix", seed=3)
    r = env.step("SET T3 " + str(env._ep.base.surfaces[2].thickness + 1.0))
    if "total" in r["score_breakdown"] and "malformed" not in r["score_breakdown"]:
        assert "baseline_total" in r["score_breakdown"]
        assert "engineering" in r["score_breakdown"]


def test_step_works_off_the_main_thread(tmp_path):
    """The timeout is skipped outside the main thread instead of failing."""
    import threading

    env = make_env(tmp_path)
    env.reset("TEST-doublet")
    table = json.dumps(design_to_table(env.tasks["TEST-doublet"].design))
    out = {}
    t = threading.Thread(target=lambda: out.update(env.step(table)))
    t.start()
    t.join()
    assert out["score_breakdown"]["total"] > 0.5


def test_phrase_with_unknown_slot_is_refused(tmp_path):
    """A template using a slot its key does not provide stops the env early."""
    from importlib import resources

    data = json.loads(
        resources.files("optivibe_gym").joinpath("text/phrases.json").read_text()
    )
    data["report_header"] = "Round {round} of {max_rounds}, {oops}"
    path = tmp_path / "phrases.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="oops"):
        load_phrases(path)
    data["report_header"] = "Round {round} of {max_rounds}"
    path.write_text(json.dumps(data))
    assert load_phrases(path)["report_header"].startswith("Round")


def test_converged_score_is_evaluation_only(tmp_path):
    """The converged check chains short polishes on the reference, the
    unedited start and the model's design, and leaves the training reward
    unchanged."""
    env = make_env(tmp_path, max_edit_rounds=3, converged_runs=3)
    env.reset("TEST-doublet", mode="fix", seed=0)
    env.step("SET R2 -60")
    reward = env.final_reward()
    out = env.converged_score()
    assert out["ok"]
    assert set(out) == {"closed", "ref_total", "baseline_total", "model_total", "ok"}
    assert out["ref_total"] >= out["baseline_total"]
    assert env.final_reward() == reward


def test_converged_score_needs_a_fix_round(tmp_path):
    """No round yet: nothing to compare."""
    env = make_env(tmp_path)
    env.reset("TEST-doublet", mode="fix", seed=0)
    with pytest.raises(RuntimeError):
        env.converged_score()


@pytest.mark.parametrize("seed", [1, 2])
def test_offline_converged_score_matches_the_live_one(tmp_path, seed):
    """Scoring a logged episode (task, seed, final table) offline gives the
    same numbers as scoring it live."""
    env = make_env(tmp_path, max_edit_rounds=3, converged_runs=3)
    env.reset("TEST-doublet", mode="fix", seed=seed)
    env.step("SET R2 -60")
    live = env.converged_score()
    table = env.final_table()
    fresh = make_env(tmp_path, max_edit_rounds=3, converged_runs=3)
    offline = fresh.converged_score_for("TEST-doublet", seed, json.dumps(table))
    assert offline["ok"]
    for key in ("ref_total", "baseline_total"):
        assert offline[key] == pytest.approx(live[key])
    assert offline["model_total"] == pytest.approx(live["model_total"], abs=1e-3)


def test_ray_block_is_off_by_default_and_on_when_asked(tmp_path):
    """The per-surface ray table follows the start table only when switched
    on, with one row per lens surface."""
    off = make_env(tmp_path).reset("TEST-doublet", mode="fix", seed=0)
    assert "aoi_mar" not in off
    on = make_env(tmp_path, ray_report=True).reset("TEST-doublet", mode="fix", seed=0)
    assert "surf y_mar aoi_mar y_chf aoi_chf" in on
    header = on.index("surf y_mar aoi_mar")
    rows = [ln for ln in on[header:].splitlines()[1:] if ln and ln[0].isdigit()]
    assert len(rows) >= 2


def test_optimizer_settings_are_stated_only_when_asked(tmp_path):
    """With optimizer_report on, the first message carries the task's own
    optimizer settings (its iterations and limits)."""
    off = make_env(tmp_path).reset("TEST-doublet", mode="fix", seed=0)
    env = make_env(tmp_path, optimizer_report=True)
    on = env.reset("TEST-doublet", mode="fix", seed=0)
    block = env._optimizer_block(env._ep.target_efl, env._ep.limits)
    assert len(block) == 1
    assert block[0] in on
    assert block[0] not in off
    assert f"{env._ep.limits.track_max:.4g}" in block[0]


def test_cement_bonus_pays_only_for_restoring_the_patent_cemented_layout(tmp_path):
    """Start split, end cemented as in the patent, not below the baseline:
    bonus. Already cemented at the start, or ending below the baseline: none."""
    import copy as _copy

    from optivibe_gym.edits import apply_edits

    env = make_env(tmp_path)
    env.reset("TEST-doublet", mode="fix", seed=0)
    ep = env._ep
    patent = ep.row.design
    split = _copy.deepcopy(patent)
    split.surfaces.insert(1, _copy.deepcopy(split.surfaces[1]))
    split.surfaces[1].glass = None
    split.surfaces[1].thickness = 0.5
    rejoined, _ = apply_edits(split, "CEMENT 2", 3)

    ep.start, ep.base, ep.n_opt, ep.current_total = split, rejoined, 1, 0.5
    assert env._cement_bonus(ep, 0.4) == pytest.approx(env.cfg.cement_bonus)
    assert env._cement_bonus(ep, 0.6) == 0.0  # below the no-edit baseline
    ep.base = split
    assert env._cement_bonus(ep, 0.4) == 0.0  # still split
    ep.start, ep.base = patent, rejoined
    assert env._cement_bonus(ep, 0.4) == 0.0  # nothing was broken


def test_new_score_weights_reuse_every_polished_lens(tmp_path, monkeypatch):
    """Re-scoring under other weights reads the cache instead of polishing."""
    import dataclasses

    import optivibe_gym.env as env_module

    first = make_env(tmp_path)
    first.reset("TEST-doublet", mode="fix", seed=0)
    first.step("DONE")

    def no_polish(*args, **kwargs):
        raise AssertionError("polished again")

    monkeypatch.setattr(env_module, "measure", no_polish)
    reweighted = Env(
        tasks=[row_to_design(copy.deepcopy(DOUBLET))],
        score_config=dataclasses.replace(
            SCFG, w_agreement=0.6, w_principles=0.1, w_performance=0.3, efl_tol=0.05
        ),
        cache_dir=tmp_path / "cache",
    )
    reweighted.reset("TEST-doublet", mode="fix", seed=0)


def test_episode_lenses_returns_the_tables_behind_the_reward(tmp_path):
    env = make_env(tmp_path)
    env.reset("TEST-doublet", mode="fix", seed=0)
    before = env.episode_lenses()
    assert before["reference"]["surfaces"] and before["start"]["surfaces"]
    assert before["baseline"] is None and before["n_opt"] == 0
    env.step("SET T2 2.0")
    after = env.episode_lenses()
    assert after["n_opt"] == 1
    assert after["baseline"]["surfaces"] and after["final"]["surfaces"]
