Read-only audit; no GPU used or files changed. **Image-specific verification is incomplete:** the requested Docker command failed with permission denied on `/var/run/docker.sock`. No memory savings or gradient correctness were measured.

1. **OK mechanism; RISK pending exact torch 2.14 verification.** Checkpoint’s inner hooks do **not** imply that boundary-input offloading saves nothing.

   In locally available **torch 2.10**, `torch/utils/checkpoint.py:1600` saves inputs with:
   > `new_frame.input_saver = _NoopSaveInputs.apply(dummy, kwargs, *args)`

   This precedes line 1607:
   > `with _checkpoint_hook(new_frame), forward_context:`

   `_NoopSaveInputs` calls `ctx.save_for_backward(*tensors)` at line 825, so these inputs encounter the outer pack hook. Current upstream likewise calls `new_frame.save_inputs(*args)` **before** entering `_checkpoint_hook` (lines 1915–1917). [Upstream checkpoint.py](https://github.com/pytorch/pytorch/blob/main/torch/utils/checkpoint.py#L1915)

   **Inference:** layer-boundary tensor inputs can be offloaded; internal checkpoint intermediates use checkpoint’s own hooks. Recompute still needs GPU inputs and temporaries, so this does not establish that the 121k-token LoRA backward will fit.

2. **OK for model residency; RISK as a full training-memory proxy.** [smoke_grpo.py:174–182](/media/linuxmachine/SSDVolume1/optivibe-gym/trainer/scripts/smoke_grpo.py:174) now constructs `VLLMSwapGenerator` for non-dry memtests, then executes:
   > `model.to("cuda:0")`

   The generator constructor calls `self.sleep()`; its sleep method executes `self.llm.sleep(level=2)`. Training’s `end()` uses the same sleep-then-HF-to-GPU sequence. [vllm_gen.py:74–105](/media/linuxmachine/SSDVolume1/optivibe-gym/trainer/src/optivibe_trainer/vllm_gen.py:74)

   **Source-confirmed:** vLLM asleep, HF on GPU. **Not equivalent to full training:** memtest performs one synthetic-row backward, without optimizer state, accumulated gradients from preceding rows, the complete GRPO loss, or a preceding rollout’s allocation history. Passing it is useful evidence, not proof that training fits.

3. **OK — no definite correctness bug found in this diff.** [smoke_grpo.py:286–290](/media/linuxmachine/SSDVolume1/optivibe-gym/trainer/scripts/smoke_grpo.py:286) correctly scopes `save_on_cpu(pin_memory=True)` around the grad-enabled forward. Exiting that context before backward is valid: saved tensors retain their unpack hooks. The changed memtest initialization follows the existing training initialization.

   This is a source-review verdict; exact-image behavior, numerical equivalence, and actual peak-memory reduction remain unmeasured.
tree-unchanged
