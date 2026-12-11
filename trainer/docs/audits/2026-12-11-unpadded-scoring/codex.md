Read-only audit completed; no files changed, training run, or GPU work. Docker access was denied. I inspected a local TRL **1.19.0** installation and upstream transformers **5.20.2** sources; container-specific modifications remain unverified. Your CPU/GPU measurements were supplied evidence, not reproduced.

1. **OK for this rollout; BUG outside its input contract — low severity.**

   At [lines 273–280](/media/linuxmachine/SSDVolume1/optivibe-gym/trainer/scripts/smoke_grpo.py:273):
   > `labels[:, :L - logits_to_keep - a] = -100`  
   > `lp[:, a:b - 1] = out.log_probs`

   Let `P = L - logits_to_keep`. Cropped output entry `j` scores original token `a+j+1`; scattering it at `a+j` and taking the final completion-width slice correctly starts with token `P`. Masking the first `P-a` labels is correct, including the first completion token’s prediction from the last prompt token.

   **Measured:** a pure-Python indexing check passed **58,904** configurations with nonempty prompts and varying padding/completion lengths. This verifies indexing, not model numerics.

   If `a >= P`, the first real token is a completion token and its score is incorrectly left zero: its predecessor was sliced away. The contiguity assertion does not catch this. **Inferred unreachable here:** the episode builder supplies a nonempty chat-templated prompt, implying `a < P`. Numerical equivalence also has the qualification in item 3.

2. **OK — no identified severity.**

   At [line 267](/media/linuxmachine/SSDVolume1/optivibe-gym/trainer/scripts/smoke_grpo.py:267):
   > `idx = attention_mask[i].nonzero().flatten()`

   This is the correct mask. [The rollout return](/media/linuxmachine/SSDVolume1/optivibe-gym/trainer/src/optivibe_trainer/rollout.py:69) supplies `completion_ids` and `env_mask` separately. Environment reports and inserted delimiters remain real context tokens.

   **Source-verified:** TRL constructs completion attention masks from sequence lengths, concatenates them with left-padded prompt masks, and applies `env_mask` separately as `tool_mask` for loss masking. Consequently, environment/tool tokens introduce holes in the **loss mask**, not this attention mask. Keep the contiguity assertion.

3. **RISK — medium severity for claiming numerical exactness; no demonstrated semantic bug.**

   At [line 275](/media/linuxmachine/SSDVolume1/optivibe-gym/trainer/scripts/smoke_grpo.py:275):
   > `out = model(input_ids=ids, labels=labels, fused_lm_head=True)`

   **Positions are not identical.** In this text-only, uncached forward, Qwen’s multimodal position helper returns `None`; the text backbone uses sequence-index positions. Original real-token positions are `a…b-1`; cropped positions are `0…b-a-1`. The local 9B configuration uses default, fixed-frequency RoPE. A common position offset preserves relative rotations mathematically, but BF16 rounding and changed attention kernels need not preserve numerical outputs exactly. [Qwen 5.20.2 source](https://raw.githubusercontent.com/huggingface/transformers/v5.20.2/src/transformers/models/qwen3_5/modeling_qwen3_5.py).

   **Linear attention is mathematically compatible:** padding states are zeroed before bias-free projections and convolution. Leading zeros leave the initially zero recurrent state unchanged; removing trailing padding cannot affect earlier causal outputs. Kernel/chunk alignment can still change rounding. [Same source](https://raw.githubusercontent.com/huggingface/transformers/v5.20.2/src/transformers/models/qwen3_5/modeling_qwen3_5.py).

   These are source-based conclusions. The supplied tiny-model CPU agreement supports them; the 82k finite-output result does **not** establish long-context BF16 score or gradient agreement. Loosen the docstring’s unconditional “exact” claim.

4. **RISK — medium severity if the fallback becomes reachable; currently inferred inactive.**

   At [line 259](/media/linuxmachine/SSDVolume1/optivibe-gym/trainer/scripts/smoke_grpo.py:259):
   > `if sampling_mask is not None or compute_aux_loss or any(v is not None for v in kw.values()):`

   **Source-verified:** TRL’s custom rollout branch sets `sampling_mask=None` and `images=None`; this rollout supplies no multimodal inputs. The dense 9B configuration lacks the router-output setting enabling auxiliary loss. Passing image keyword arguments whose values are `None` does not trigger this condition.

   Thus the configured run should stay on the override. This is inference from configuration, not live-call instrumentation. **Yes: replace the silent fallback with a clear exception** for this narrowly scoped trainer. Re-entering the known OOM path defeats its purpose.

5. **RISK — medium severity when interpreting memtest as full training capacity.**

   At [lines 293–295](/media/linuxmachine/SSDVolume1/optivibe-gym/trainer/scripts/smoke_grpo.py:293):
   > `model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})`

   And [line 316](/media/linuxmachine/SSDVolume1/optivibe-gym/trainer/scripts/smoke_grpo.py:316):
   > `model.train()`

   **Source inspection:** checkpointing is explicitly enabled if absent, and training mode is explicitly selected. Those are appropriate; I did not instrument checkpoint recomputation.

   However, `torch.cuda.max_memory_allocated()` measures this process’s PyTorch allocations. The test omits vLLM entirely, optimizer states/steps, accumulated gradients already present on later microbatches, and the real allocator history. It includes resident model allocations despite resetting the peak counter. Sleeping vLLM uses level 2 in production, but any residual/non-PyTorch allocation is not established by this test.

   Also, elapsed time is evaluated before the later tensor-to-Python synchronization, without explicit CUDA synchronization. Treat **68.2 GiB as standalone forward/backward allocation evidence**, and **125 s as approximate timing**, not full-run capacity.

6. **BUG — low severity, memtest input bounds. No additional production-path bug identified.**

   At [lines 292 and 312](/media/linuxmachine/SSDVolume1/optivibe-gym/trainer/scripts/smoke_grpo.py:292):
   > `prompt = n // 4 if args.dry else 4000`  
   > `keep = n - prompt + pad_r`

   Positive GPU `--memtest N` values at or below 4000 do not represent a row with scored completion tokens. Below 3700, `keep` becomes negative and the slicing/multiplication can fail; other small values produce an empty entropy selection and misleading results. Tiny CPU values can also leave the second synthetic row empty.

   **Inferred directly from the bounds**, not executed. Require a sufficiently large `N` or cap the synthetic prompt length. This does not affect the reported 82k test.
codex rc=0
