"""--edge-limits: make_gym_env / score_config switch ScoreConfig.edge_limits on; smoke_grpo.py parses and forwards it.

CPU, no data: Env and load_dataset are monkeypatched to capture the score config. The smoke_grpo run path is too heavy
(torch, vLLM, model load), so main() is driven with run() stubbed (parser check) and the factory partial inside run()
is checked on the source AST (keyword edge_limits=args.edge_limits).
"""
import ast
import dataclasses
import importlib.util
import os
import sys

import pytest

from optivibe_trainer import gym_factory

SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts", "smoke_grpo.py")


class CapEnv:
    def __init__(self, **kw):
        self.kw = kw


@pytest.fixture
def captured(monkeypatch):
    import optivibe_gym.env as genv
    import optivibe_gym.patent_loader as pl
    monkeypatch.setattr(genv, "Env", CapEnv)
    monkeypatch.setattr(pl, "load_dataset", lambda d: [])
    monkeypatch.setattr(gym_factory, "_TASKS", {})
    return lambda **kw: gym_factory.make_gym_env("nodata", **kw).kw["score_config"]


def test_edge_limits_true_only_flips_that_field(captured):
    from optivibe_gym.scoring import ScoreConfig
    cfg = captured(edge_limits=True)
    assert cfg.edge_limits is True
    assert cfg == dataclasses.replace(ScoreConfig.smoke(), edge_limits=True)


def test_edge_limits_false_and_omitted_are_todays_smoke_config(captured):
    from optivibe_gym.scoring import ScoreConfig
    assert captured(edge_limits=False) == ScoreConfig.smoke()
    assert captured() == ScoreConfig.smoke()
    assert captured().edge_limits is False


def test_full_config_also_gets_the_flag(captured):
    from optivibe_gym.scoring import ScoreConfig
    assert captured(smoke=False, edge_limits=True) == dataclasses.replace(ScoreConfig(), edge_limits=True)


def test_scoreconfig_without_the_field_raises_typeerror(monkeypatch):
    import optivibe_gym.scoring as sc

    @dataclasses.dataclass(frozen=True)
    class OldConfig:
        track_frac: float = 1.1

        @classmethod
        def smoke(cls):
            return cls()
    monkeypatch.setattr(sc, "ScoreConfig", OldConfig)
    with pytest.raises(TypeError, match="has no edge_limits field"):
        gym_factory.score_config(True, True)
    assert gym_factory.score_config(True, False) == OldConfig()  # off still works on an old gym


@pytest.fixture(scope="module")
def sg():
    spec = importlib.util.spec_from_file_location("smoke_grpo_edge_test", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class Stop(Exception):
    pass


def parse(sg, monkeypatch, tmp_path, extra):
    seen = {}

    def fake_run(args, job):
        seen["args"] = args
    monkeypatch.setattr(sg, "run", fake_run)
    monkeypatch.setattr(sg.os, "_exit", lambda code: (_ for _ in ()).throw(Stop()))
    monkeypatch.setattr(sys, "argv", ["smoke_grpo.py", "--dry", "--out", str(tmp_path)] + extra)
    with pytest.raises(Stop):
        sg.main()
    return seen["args"]


def test_smoke_grpo_flag_defaults_off_and_parses_on(sg, monkeypatch, tmp_path):
    assert parse(sg, monkeypatch, tmp_path, []).edge_limits is False
    assert parse(sg, monkeypatch, tmp_path, ["--edge-limits"]).edge_limits is True


def test_smoke_grpo_forwards_flag_to_factory_partial():
    tree = ast.parse(open(SCRIPT).read())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and ast.unparse(n.func) == "functools.partial"
             and n.args and ast.unparse(n.args[0]) == "make_gym_env"]
    assert len(calls) == 1
    kw = {k.arg: ast.unparse(k.value) for k in calls[0].keywords}
    assert kw.get("edge_limits") == "args.edge_limits"
