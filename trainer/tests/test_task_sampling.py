"""Task sampling by patent, not by row (smoke_grpo.task_keys), plus a gym dry run on the agy MTF pool.

Share test: pool = one patent with 10 rows + four patents with 1 row. Patent-uniform share of the big patent is
1/5 = 0.20 (row-uniform would be 10/14 = 0.714). 4000 draws: sd = sqrt(.2*.8/4000) = 0.0063, so the bound
0.17..0.23 is about +-4.7 sd; the mutant sits 0.5 away.

Dry run: needs the dev image with /data mounted (patent_gym_agy_mtf) and the models mounted.
"""
import importlib.util
import os
import subprocess
import sys
import types

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "..", "scripts", "smoke_grpo.py")
MODEL = os.environ.get("QWEN_TOKENIZER_DIR", "/models/Qwen3.5-9B")
DATA = os.environ.get("AGY_MTF_DATA", "/data")


@pytest.fixture(scope="module")
def sg():
    spec = importlib.util.spec_from_file_location("smoke_grpo_under_test", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture
def pool(monkeypatch):
    ids = [f"US1-ex{i}" for i in range(1, 11)] + [f"US{n}-ex1" for n in (2, 3, 4)] + ["WO5"]
    rows = [types.SimpleNamespace(id=i, lens_class="triplet") for i in ids]
    mod = types.ModuleType("optivibe_gym.patent_loader")
    mod.load_dataset = lambda d: rows
    monkeypatch.setitem(sys.modules, "optivibe_gym", types.ModuleType("optivibe_gym"))
    monkeypatch.setitem(sys.modules, "optivibe_gym.patent_loader", mod)
    return rows


def test_patent_id(sg):
    assert sg.patent_id("US8422143-ex1") == "US8422143"
    assert sg.patent_id("US8422143-ex12") == "US8422143"
    assert sg.patent_id("WO5") == "WO5"


def test_big_patent_share_is_one_fifth(sg, pool):
    keys = sg.task_keys("x", 4000, 1, 1, seed=3)
    share = sum(k.startswith("US1-ex") for k in keys) / len(keys)
    assert 0.17 <= share <= 0.23, share
    assert {k.split("|")[0] for k in keys if k.startswith("US1-ex")} == {f"US1-ex{i}" for i in range(1, 11)}


def test_alias_file_merges_patents(sg, pool, tmp_path, capsys):
    """US1 (10 rows) and US2 (1 row) are the same lens: 4 patents, not 5; the merged one gets share 1/4."""
    (tmp_path / "patent_aliases.json").write_text('{"US2": "US1"}')
    keys = sg.task_keys(str(tmp_path), 4000, 1, 1, seed=3)
    assert "tasks: 14 rows, 4 patents" in capsys.readouterr().out
    share = sum(k.startswith(("US1-ex", "US2-ex")) for k in keys) / len(keys)
    assert 0.22 <= share <= 0.28, share  # merged patent = 1 of 4: 0.25, sd 0.007 (without the alias: 2/5 = 0.40)
    assert sg.patent_id("US2-ex1", {"US2": "US1"}) == "US1"


def test_deterministic(sg, pool):
    a = sg.task_keys("x", 5, 3, 2, seed=7, modes=("fix", "design"))
    assert a == sg.task_keys("x", 5, 3, 2, seed=7, modes=("fix", "design"))
    assert a != sg.task_keys("x", 5, 3, 2, seed=8, modes=("fix", "design"))
    assert all(k.count("|") == 2 for k in a)


@pytest.mark.skipif(not os.path.isdir(MODEL), reason="needs dev image with /models and /data")
@pytest.mark.parametrize("data", [DATA, os.environ.get("CAMERA_MTF_DATA", "/data2")])
def test_gym_dry_run_one_step(tmp_path, data):
    if not os.path.isdir(data):
        pytest.skip(f"{data} not mounted")
    cmd = [sys.executable, SCRIPT, "--dry", "--model", MODEL, "--env", "gym", "--data", data, "--out", str(tmp_path),
           "--job-file", str(tmp_path / "job.json"), "--steps", "1", "--tasks", "1", "--group", "2",
           "--check-n", "0", "--workers", "1", "--max-new", "8"]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=1500)
    log = r.stdout + r.stderr
    assert r.returncode == 0, log[-3000:]
    line = [x for x in log.splitlines() if x.startswith("tasks: ")]
    assert line and "families" in line[0] and "singlet-doublet" in line[0], log[-2000:]
    print(line[0])
