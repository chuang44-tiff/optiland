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

SCFG = ScoreConfig(opt_evals=6, rings=4, opt_rings=3)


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
    assert "spec:" in first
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
        + 0.1 * max(0.0, r2["score_breakdown"]["total"] - r1["score_breakdown"]["total"])
        - 0.02 * 2
    )
    env.render(tmp_path / "final.png")
    assert (tmp_path / "final.png").stat().st_size > 0


def test_malformed_rounds_count(tmp_path):
    """An empty turn uses a round, reports why, and ends at max_rounds."""
    env = make_env(tmp_path, max_edit_rounds=1)
    env.reset("TEST-doublet")
    r1 = env.step("")
    assert "issue_empty_output" in r1["report_text"]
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
