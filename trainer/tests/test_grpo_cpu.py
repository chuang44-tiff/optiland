"""End-to-end CPU smoke test: TRL GRPOTrainer + our rollout_func + FakeEnv on a tiny random Qwen2 model.

It checks the plumbing (shapes, env_mask, env reward, a real optimizer step), not learning.
Run in the optivibe-rl env with PYTHONNOUSERSITE=1.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
TOK_PATH = os.environ.get("QWEN_TOKENIZER", "/media/linuxmachine/SSDVolume1/models/Qwen3.8-27B")


@pytest.mark.slow
def test_grpo_two_steps_cpu(tmp_path):
    import torch
    from datasets import Dataset
    from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM
    from trl import GRPOConfig, GRPOTrainer

    from optivibe_trainer.fake_env import FakeEnv
    from optivibe_trainer.rollout import HFGenerator, env_reward_func, make_rollout_func

    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(TOK_PATH)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64,
                                         num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                                         eos_token_id=tok.convert_tokens_to_ids("<|im_end|>")))
    class LenEnv(FakeEnv):
        """Reward with spread even for a random model: shorter answers score higher."""
        def step(self, model_text):
            res = super().step(model_text)
            self.last_score = 1.0 - min(len(model_text), 200) / 100.0
            return res

    class RandomStopGen(HFGenerator):
        """Ends each turn at a random length with <|im_end|>, so answers (and rewards) differ within a group."""
        def __call__(self, prompts):
            import random
            out, end = super().__call__(prompts), tok.convert_tokens_to_ids("<|im_end|>")
            res = []
            for ids, lps in out:
                k = random.randint(1, max(1, len(ids) - 1))
                res.append((ids[:k] + [end], lps[:k] + [-1.0]))
            return res

    G = 4
    log = tmp_path / "episodes.jsonl"
    rollout = make_rollout_func(LenEnv, RandomStopGen(model, tok, max_new_tokens=12), tok, num_generations=G,
                                max_rounds=3, log_path=str(log))
    ds = Dataset.from_list([{"prompt": f"toy{i}|{'design' if i % 2 else 'fix'}|{i}"} for i in range(4)])
    args = GRPOConfig(output_dir=str(tmp_path / "out"), per_device_train_batch_size=G * 2, num_generations=G,
                      max_steps=2, learning_rate=1e-3, beta=0.0, use_cpu=True, report_to=[], logging_steps=1,
                      save_strategy="no", max_completion_length=256)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    trainer = GRPOTrainer(model=model, reward_funcs=env_reward_func, args=args, train_dataset=ds,
                          processing_class=tok, rollout_func=rollout)
    trainer.train()
    changed = sum(not torch.equal(before[n], p) for n, p in model.named_parameters())
    assert changed > 0, "no parameter moved"
    rows = log.read_text().strip().splitlines()
    assert len(rows) == 2 * 2 * G  # 2 steps x (batch 2G = 2 task keys x G repeats)
    import json
    first = [json.loads(r) for r in rows[:G]]
    assert len({(r["task"], r["mode"], r["seed"]) for r in first}) == 1  # a GRPO group shares its task
    hist = [h for h in trainer.state.log_history if "loss" in h]
    assert hist and all(h["loss"] == h["loss"] for h in hist)  # not NaN
