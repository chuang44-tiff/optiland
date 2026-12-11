"""MTP speculative decoding flag on VLLMSwapGenerator: CPU-only, fake vLLM, tiny safetensors model dir."""
import os
import subprocess
import sys
import types

import pytest
import torch
from safetensors.torch import save_file

from optivibe_trainer import vllm_gen

TRAINER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVENTS = []


class Rec:
    def __init__(self, tag, ret):
        self.tag, self.ret = tag, ret

    def load_weights(self, weights):
        list(weights)
        EVENTS.append(self.tag)
        return self.ret


class FakeRunner:
    def __init__(self, drafter_ret):
        self.model = Rec("target", {"w"})
        self.drafter = types.SimpleNamespace(model=Rec("drafter", drafter_ret))
        self.drafter.model.seen = []

        def lw(weights, _orig=self.drafter.model.load_weights):
            return _orig(weights)
        self.drafter.model.load_weights = lw


class FakeLLM:
    kwargs = None
    runner = None

    def __init__(self, **kw):
        FakeLLM.kwargs = kw
        r = FakeLLM.runner
        self.llm_engine = types.SimpleNamespace(model_executor=types.SimpleNamespace(
            driver_worker=types.SimpleNamespace(model_runner=r)))

    def sleep(self, level=1):
        pass

    def wake_up(self, tags=None):
        pass

    def reset_prefix_cache(self):
        pass


class FakeTrain:
    def parameters(self):
        return iter([torch.zeros(1)])

    def to(self, d):
        return self


@pytest.fixture
def env(monkeypatch, tmp_path):
    EVENTS.clear()
    fake = types.ModuleType("vllm")
    fake.LLM = FakeLLM
    fake.SamplingParams = lambda **kw: kw
    monkeypatch.setitem(sys.modules, "vllm", fake)
    monkeypatch.setattr(vllm_gen, "lora_merged_weights", lambda *a, **k: iter([("x", torch.zeros(1))]))
    d = tmp_path / "model"
    d.mkdir()
    t = {"mtp.fc.weight": torch.ones(2), "mtp.layers.0.w": torch.ones(2),
         "model.language_model.embed_tokens.weight": torch.ones(3), "model.layers.0.w": torch.ones(2)}
    save_file(t, str(d / "model-00001.safetensors"))
    FakeLLM.runner = FakeRunner({"p"})
    return str(d)


def make(path, train, **kw):
    return vllm_gen.VLLMSwapGenerator(path, FakeTrain() if train else None, device="cpu", **kw)


def test_off_by_default(env):
    g = make(env, True)
    assert "speculative_config" not in FakeLLM.kwargs
    assert g._drafter_host == []
    g.begin()
    g.end()
    g.begin()
    assert EVENTS == ["target", "target"]


def test_k3_config_host_and_order(env):
    g = make(env, True, mtp_k=3)
    assert FakeLLM.kwargs["speculative_config"] == {"method": "mtp", "num_speculative_tokens": 3}
    assert sorted(n for n, _ in g._drafter_host) == [
        "model.language_model.embed_tokens.weight", "mtp.fc.weight", "mtp.layers.0.w"]
    g.begin()
    g.end()
    g.begin()
    assert EVENTS == ["target", "drafter", "target", "drafter"]


@pytest.mark.parametrize("ret", [set(), None])
def test_empty_drafter_load_raises(env, ret):
    FakeLLM.runner = FakeRunner(ret)
    g = make(env, True, mtp_k=3)
    with pytest.raises(RuntimeError):
        g.begin()


def test_missing_drafter_path_raises(env):
    FakeLLM.runner = types.SimpleNamespace(model=Rec("target", {"w"}))
    g = make(env, True, mtp_k=3)
    with pytest.raises(RuntimeError):
        g.begin()


def test_no_train_model_sets_config_only(env):
    g = make(env, False, mtp_k=3)
    assert FakeLLM.kwargs["speculative_config"] == {"method": "mtp", "num_speculative_tokens": 3}
    assert g._drafter_host == []
    g.begin()
    g.end()
    assert EVENTS == []


def test_smoke_grpo_flag():
    out = subprocess.run([sys.executable, os.path.join(TRAINER, "scripts", "smoke_grpo.py"), "--help"],
                         capture_output=True, text=True, env={**os.environ, "PYTHONPATH": os.path.join(TRAINER, "src")})
    assert "--mtp" in out.stdout
    src = open(os.path.join(TRAINER, "scripts", "smoke_grpo.py")).read()
    assert src.count("VLLMSwapGenerator(") == src.count("mtp_k=args.mtp") == 1
    assert 'ap.add_argument("--mtp", type=int, default=0' in src
