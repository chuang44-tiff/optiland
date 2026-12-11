"""swap="lora" on VLLMSwapGenerator: CPU only, fake vLLM, tiny real PEFT model (save_pretrained writes files)."""
import ast
import os
import sys
import types

import pytest
import torch
from peft import LoraConfig, get_peft_model

from optivibe_trainer import vllm_gen

TRAINER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SMOKE = os.path.join(TRAINER, "scripts", "smoke_grpo.py")


class FakeLLM:
    last = None

    def __init__(self, **kw):
        self.kwargs = kw
        self.sleeps, self.wakes, self.gens, self.removed, self.resets = [], [], [], [], 0
        self.loaded = 0
        self.llm_engine = types.SimpleNamespace(remove_lora=lambda i: self.removed.append(i))
        FakeLLM.last = self

    def sleep(self, level=1):
        self.sleeps.append(level)

    def wake_up(self, tags=None):
        self.wakes.append(tags)

    def reset_prefix_cache(self):
        self.resets += 1

    def generate(self, prompts, sampling, use_tqdm=False, **kw):
        self.gens.append(kw)
        out = types.SimpleNamespace(token_ids=[5, 6], logprobs=[{5: types.SimpleNamespace(logprob=-1.0)},
                                                                {6: types.SimpleNamespace(logprob=-2.0)}])
        return [types.SimpleNamespace(outputs=[out]) for _ in prompts]


class FakeRequest:
    def __init__(self, lora_name, lora_int_id, lora_path):
        self.lora_name, self.lora_int_id, self.lora_path = lora_name, lora_int_id, lora_path


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = torch.nn.Linear(4, 4)

    def forward(self, x):
        return self.q_proj(x)


@pytest.fixture
def env(monkeypatch):
    calls = []
    fake = types.ModuleType("vllm")
    fake.LLM = FakeLLM
    fake.SamplingParams = lambda **kw: kw
    inputs = types.ModuleType("vllm.inputs")
    inputs.TokensPrompt = lambda prompt_token_ids: prompt_token_ids
    lora = types.ModuleType("vllm.lora")
    req = types.ModuleType("vllm.lora.request")
    req.LoRARequest = FakeRequest
    for n, m in (("vllm", fake), ("vllm.inputs", inputs), ("vllm.lora", lora), ("vllm.lora.request", req)):
        monkeypatch.setitem(sys.modules, n, m)
    monkeypatch.setattr(vllm_gen, "lora_merged_weights", lambda *a, **k: iter([("x", torch.zeros(1))]))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    return calls


def peft_model():
    return get_peft_model(Tiny(), LoraConfig(r=2, target_modules=["q_proj"]))


def make(swap=None, **kw):
    if swap is not None:
        kw["swap"] = swap
    g = vllm_gen.VLLMSwapGenerator("m", peft_model(), device="cpu", **kw)
    g.llm.load_weights_calls = 0
    runner = types.SimpleNamespace(load_weights=lambda w: (list(w), setattr(g.llm, "loaded", g.llm.loaded + 1)))
    g._runner_model = lambda: runner
    return g


def test_merged_mode_unchanged(env):
    g = make()
    llm = FakeLLM.last
    for k in ("enable_lora", "max_loras", "max_lora_rank", "max_cpu_loras"):
        assert k not in llm.kwargs
    assert llm.sleeps == [2]
    g.begin()
    assert llm.loaded == 1 and llm.wakes == [["weights"], ["kv_cache"]]
    g([[1, 2]])
    assert llm.gens == [{}]          # no lora_request keyword at all
    g.end()
    assert llm.sleeps == [2, 2] and g._lora is None


def test_lora_mode_kwargs_and_sleep_level(env):
    g = make("lora", lora_rank=8)
    llm = FakeLLM.last
    kw = llm.kwargs
    assert kw["enable_lora"] is True and kw["max_loras"] == 1 and kw["max_lora_rank"] == 8
    assert kw["max_cpu_loras"] == 2
    assert llm.sleeps == [1]
    g.begin()
    g.end()
    assert llm.sleeps == [1, 1]


def test_lora_begin_never_loads_weights_and_wakes_all(env):
    g = make("lora")
    llm = FakeLLM.last
    g.begin()
    assert llm.loaded == 0
    assert llm.wakes == [None] and llm.resets == 1


def test_lora_request_passed_and_version_increments(env):
    g = make("lora")
    llm = FakeLLM.last
    for n in (1, 2, 3):
        g.begin()
        g([[1, 2]])
        req = llm.gens[-1]["lora_request"]
        assert (req.lora_name, req.lora_int_id) == (f"policy-v{n}", n)
        assert os.path.basename(req.lora_path) == f"v{n}"
        assert os.path.isfile(os.path.join(req.lora_path, "adapter_config.json"))
        g.end()
    assert llm.removed == [1, 2]
    assert llm.loaded == 0


def test_lora_old_versions_deleted_beyond_two(env):
    g = make("lora")
    for _ in range(4):
        g.begin()
        g.end()
    d = g._lora_dir
    assert sorted(os.listdir(d)) == ["v3", "v4"]


def test_lora_adapter_holds_current_weights(env):
    from safetensors.torch import load_file
    g = make("lora")
    g.begin()
    with torch.no_grad():
        g.train_model.base_model.model.q_proj.lora_B["default"].weight.fill_(3.0)
    g.end()
    g.begin()
    f = load_file(os.path.join(g._lora.lora_path, "adapter_model.safetensors"))
    assert any(torch.all(v == 3.0) for k, v in f.items() if "lora_B" in k)


def test_lora_generate_without_request_raises(env):
    g = make("lora")
    g.awake = True   # skip the auto-begin in __call__
    with pytest.raises(RuntimeError):
        g([[1, 2]])


def test_lora_auto_begins_when_asleep(env):
    g = make("lora")
    g([[1]])
    assert FakeLLM.last.gens[-1]["lora_request"].lora_int_id == 1


def test_bad_swap_and_lora_needs_train_model(env):
    with pytest.raises(ValueError):
        vllm_gen.VLLMSwapGenerator("m", peft_model(), swap="x")
    with pytest.raises(ValueError):
        vllm_gen.VLLMSwapGenerator("m", None, swap="lora")


def test_smoke_grpo_swap_flag():
    src = open(SMOKE).read()
    tree = ast.parse(src)
    adds = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "add_argument"
            and n.args and getattr(n.args[0], "value", None) == "--swap"]
    assert len(adds) == 1
    kw = {k.arg: ast.literal_eval(k.value) for k in adds[0].keywords if k.arg in ("choices", "default")}
    assert kw == {"choices": ["merged", "lora"], "default": "merged"}
    gens = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "VLLMSwapGenerator"]
    assert len(gens) == 1
    passed = {k.arg: ast.unparse(k.value) for k in gens[0].keywords}
    assert passed["swap"] == "args.swap" and passed["lora_rank"] == "args.rank"
    assert 'print(f"swap: {args.swap}"' in src
