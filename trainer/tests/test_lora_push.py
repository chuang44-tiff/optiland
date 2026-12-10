"""The weights pushed into vLLM each step = base + LoRA delta, under the base model's own parameter names."""
import copy

import torch


def test_merged_weights_match_peft_merge():
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen2Config, Qwen2ForCausalLM

    from optivibe_trainer.vllm_gen import lora_merged_weights

    torch.manual_seed(0)
    base = Qwen2ForCausalLM(Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                        num_attention_heads=2, num_key_value_heads=1))
    names = {n for n, _ in base.named_parameters()}
    model = get_peft_model(copy.deepcopy(base), LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "down_proj"]))
    for n, p in model.named_parameters():
        if "lora_B" in n:
            torch.nn.init.normal_(p)          # LoRA B starts at zero; make the delta real
    pushed = dict(lora_merged_weights(model))
    want = copy.deepcopy(model).merge_and_unload().state_dict()
    assert set(pushed) == names
    for n, t in pushed.items():
        torch.testing.assert_close(t, want[n])
    assert not torch.equal(pushed["model.layers.0.self_attn.q_proj.weight"], base.state_dict()["model.layers.0.self_attn.q_proj.weight"])
    # the training copy itself is untouched (no in-place merge)
    assert not any(getattr(m, "merged", False) for m in model.modules())
