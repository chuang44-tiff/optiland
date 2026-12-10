"""vLLM rollout generator that takes turns with the training model on ONE GPU.

Measured on the RTX Pro 6000 96 GB with Qwen3.8-27B bf16 (trainer/scripts/gpu_memory_spike.py, 2026-12-10):
vLLM awake at 0.80 utilisation leaves 17.5 GB, asleep (level 2) frees the whole card; the HF copy takes ~51 GB;
moving it to CPU takes 24 s and pushing its weights into a woken vLLM 3.7 s, after which greedy output is
token-identical. So per training step:

    begin():  HF model -> CPU, vLLM wake(weights), push base + LoRA delta, wake(kv_cache)
    __call__: generate (any number of times: one call per episode round)
    end():    vLLM sleep(level 2), HF model -> GPU

The LoRA is pushed as W + scale * B @ A computed per module, so the training copy's base weights are never
merged/unmerged in place (that round-trip drifts bf16 weights a little every step).
vLLM runs in-process (VLLM_ENABLE_V1_MULTIPROCESSING=0) so its model is reachable for load_weights.
"""
import os
import time

import torch


def lora_merged_weights(model, compute_device=None):
    """Yield (checkpoint_name, tensor) for every non-LoRA parameter, with each LoRA delta added to its base weight.

    model: a peft PeftModel (or a plain model, whose parameters are yielded unchanged). Names are those of the
    underlying transformers model, i.e. what vLLM's load_weights expects.
    compute_device: where to form W + delta (e.g. "cuda:0" while the model sits on CPU). bf16 matmuls on CPU made
    the first GPU check's push take minutes; on the GPU it is one small matmul per module.
    """
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    lora_mods = {}
    for name, mod in base.named_modules():
        if hasattr(mod, "lora_A") and hasattr(mod, "get_delta_weight") and len(getattr(mod, "lora_A", {})):
            lora_mods[name] = mod
    for name, p in base.named_parameters():
        if "lora_" in name:
            continue
        clean = name.replace(".base_layer.", ".")
        mod_name, leaf = clean.rsplit(".", 1)
        t = p.detach()
        mod = lora_mods.get(mod_name)
        if mod is not None and leaf == "weight" and not getattr(mod, "merged", False):
            dev = compute_device or t.device
            delta = None
            for a in mod.active_adapters:
                if a in mod.lora_A:
                    A = mod.lora_A[a].weight.detach().to(dev, torch.float32)
                    B = mod.lora_B[a].weight.detach().to(dev, torch.float32)
                    d = (B @ A) * mod.scaling[a]
                    if getattr(mod, "fan_in_fan_out", False):
                        d = d.T
                    delta = d if delta is None else delta + d
            if delta is not None:
                t = (t.to(dev, torch.float32) + delta).to(t.dtype)
        yield clean, t


class VLLMSwapGenerator:
    def __init__(self, model_path, train_model, max_new_tokens=2048, temperature=1.0, gpu_util=0.80,
                 max_model_len=16384, max_num_seqs=32, enforce_eager=False, seed=0, device=None, log=print,
                 **llm_kwargs):
        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
        from vllm import LLM, SamplingParams
        self.train_model, self.log = train_model, log
        # train_model=None: plain generator for evaluation (no swapping, vLLM keeps the card)
        self.device = device or (next(train_model.parameters()).device if train_model is not None else None)
        self.llm = LLM(model=model_path, dtype="bfloat16", enable_sleep_mode=True, gpu_memory_utilization=gpu_util,
                       max_model_len=max_model_len, max_num_seqs=max_num_seqs, enforce_eager=enforce_eager,
                       enable_prefix_caching=True, seed=seed, **llm_kwargs)
        self.sampling = SamplingParams(temperature=temperature, top_p=1.0, top_k=-1, max_tokens=max_new_tokens,
                                       logprobs=0, skip_special_tokens=False)
        self.awake = True
        self.stats = {"gen_tokens": 0, "gen_s": 0.0, "swap_s": 0.0}
        if train_model is not None:
            self.sleep()   # the trainer is about to place / use its model on the GPU

    def _runner_model(self):
        return self.llm.llm_engine.model_executor.driver_worker.model_runner.model

    def sleep(self):
        if self.awake:
            self.llm.sleep(level=2)
            torch.cuda.empty_cache()
            self.awake = False

    def begin(self):
        if self.train_model is None:
            return
        t = time.time()
        self.train_model.to("cpu")
        torch.cuda.empty_cache()
        self.llm.wake_up(tags=["weights"])
        with torch.no_grad():
            self._runner_model().load_weights(lora_merged_weights(self.train_model, compute_device="cuda:0"))
        self.llm.wake_up(tags=["kv_cache"])
        self.llm.reset_prefix_cache()
        self.awake = True
        self.stats["swap_s"] += time.time() - t

    def end(self):
        if self.train_model is None:
            return
        t = time.time()
        self.sleep()
        self.train_model.to(self.device)
        self.stats["swap_s"] += time.time() - t

    def __call__(self, prompts):
        from vllm.inputs import TokensPrompt
        if not self.awake:
            self.begin()
        t = time.time()
        outs = self.llm.generate([TokensPrompt(prompt_token_ids=p) for p in prompts], self.sampling, use_tqdm=False)
        res = []
        for o in outs:
            c = o.outputs[0]
            ids = list(c.token_ids)
            lps = [float(d[t].logprob) if d and t in d else float("nan") for t, d in zip(ids, c.logprobs or [])]
            if len(lps) != len(ids):
                lps = (lps + [float("nan")] * len(ids))[:len(ids)]
            res.append((ids, lps))
            self.stats["gen_tokens"] += len(ids)
        self.stats["gen_s"] += time.time() - t
        return res
