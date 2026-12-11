# Audit: unpadded log-prob scoring (trainer/scripts/smoke_grpo.py)

Verdict overall: APPROVE with one loosen-the-code change (Q4: raise instead of fall back). No blocking bug.
Read-only; nothing run on the GPU. "Read" = verified in source; "inferred" = reasoning/not executed.

1. Exactness vs TRL path: OK (none). Read.
   - Shift: TRL fused forward (trl/trainer/utils.py `_fused_forward`) does hidden[:, :-1], labels[:, 1:], so log_probs has
     (row_len - 1) entries, entry j scores token j+1. On the cut row (b-a tokens) that gives b-a-1 entries at full-row index a..b-2,
     so `lp[:, a:b - 1] = out.log_probs` is right; `[:, -logits_to_keep:]` of L-1 entries is what TRL returns.
   - Label offset: TRL masks full-row positions < L-keep. In the cut row that is positions < L-keep-a, so
     `labels[:, :L - logits_to_keep - a] = -100` is right. The `if L - logits_to_keep > a` guard only covers a > L-keep,
     which cannot happen (prompt always has >=1 real token left of the completion block).
   - Masked/pad positions: TRL returns 0 there (masked_scatter into zeros); the override's new_zeros gives 0. Same.
   - Rows with nothing in the completion block (all-masked): labels all -100, fused head returns zeros (the "differentiable zero"
     path is in TRL). Fine.
   - Numerics note: in the padded path position_ids are NOT mask-aware for text (see Q3), so it already runs real tokens at
     offsets a..b; the override runs them at 0..b-a. RoPE is relative so equal; your 1.9e-6 CPU test confirms it.

2. Contiguity / mask choice: OK (none). Read.
   - TRL builds attention_mask = cat(prompt_mask left-padded, completion_mask right-padded) (_compute_loss, and the
     scoring in _generate_and_score_completions). Real tokens are therefore one block: [prompt][completion] with no gap.
   - env_mask arrives as `tool_mask` (grpo_trainer.py ~2417, padded with 1). It only enters `loss_mask = completion_mask * tool_mask`
     and never touches attention_mask, so env/tool tokens are attended exactly as before and stay inside the block. The rollout_func
     path returns plain completion_ids per row; no holes are possible.
   - attention_mask is the right mask: it is what TRL itself feeds the model and what masks labels.
   - Only way to a hole: `mask_truncated_completions=True` zeros the whole completion_mask for a truncated row; the block is then
     prompt-only, still contiguous, and all labels are masked (label cut = L-keep-a = prompt length). Default is False and the
     smoke config does not set it. Handled correctly anyway.
   - The assert is fine. An all-zero row would IndexError on idx[0]; cannot occur (prompt non-empty).

3. Positions and linear attention without a mask: OK (none). Read.
   - Qwen3.5 `compute_3d_position_ids`: for text-only input (no image_grid_thw) `can_compute_mrope` is False and the
     rope_deltas branch needs past_key_values_length > 0 or input_ids None, so position_ids = None. Then
     Qwen3_5TextModel does `torch.arange(seq_len)` ignoring attention_mask. So the padded path never "restarted" positions at the
     first real token (get_rope_index's mask-aware cumsum only runs for multimodal). Unpadded start at 0 differs from padded start at a
     by a constant shift; rotary attention depends on differences only. No mrope text/height/width disparity (all 3 rows equal).
   - Linear-attention layers: padded path multiplies hidden states by the mask (apply_mask_to_padding_states) so left-pad inputs to the
     causal conv and gated delta rule are zero (zero k,v: no state written, state was zero; conv zero-initial = zero left pad).
     Unpadded path has no such tokens. Same result by construction; right pad is causally after the real tokens so cannot influence them.
     create_recurrent_attention_mask returns None for an all-ones/None mask, so no masking multiply: correct for an unpadded row.
   - The dry test uses tiny_model with the real hybrid layer_types[:4] (3 linear + 1 full if the pattern holds), and CPU torch
     fallbacks for the delta rule, so the exactness number covers both layer kinds. It does not cover the GPU fla/flash-linear-attention
     kernels, which have different numerics. Residual RISK-low: bf16 differences between kernels. Not a correctness issue.

4. Fallback to super(): RISK, medium (silent OOM return). Inferred from reading the call sites.
   - Call sites pass: sampling_mask (None: use_vllm is False here; rollout_func returns no sampling mask), compute_aux_loss
     = self.aux_loss_enabled (needs output_router_logits on the config and a coef != 0; Qwen3.5-9B dense: False),
     pixel_values / image_grid_thw / token_type_ids etc. (all `inputs.get(...)` of keys that only exist when `images` is not None),
     and in the no_grad old-logps call `num_images`, `num_tiles` passed straight through.
   - `num_images = [...] if images is not None else None` (grpo_trainer.py ~2673). With the rollout_func path and string prompts,
     `images = dataset_images = None`, so num_images is None. Hence no fallback in our runs, but this rests on the dataset never
     gaining an image column (nothing in the code enforces it).
   - Also note: `any(v is not None for v in kw.values())` includes `num_images`; if it were ever `[0, 0, ...]` (images column present but
     empty) you would fall back silently and the OOM would return. Recommend: replace the whole fallback branch by
     `raise NotImplementedError("unpadded scoring is text-only, no sampling/aux")` (delete ~5 lines, no new rule). Failing at step 1 is
     better than OOM at step N.

5. --memtest: RISK, low. Read.
   - Gradient checkpointing: memtest enables it itself when `is_gradient_checkpointing` is False, which is right because Trainer only
     turns it on inside train(); and `model.train()` is called before the forward, so HF checkpoints (it only does so when training).
   - Real run differs by: (a) vLLM sleeping memory/CUDA graph/context stay on the card; max_memory_allocated counts only this
     process's torch allocator, and in the real run vLLM is in-process. Report `max_memory_reserved` too, and leave headroom for vLLM's
     residual (sleep level dependent). (b) allocator fragmentation across steps and AdamW LoRA state (small) are absent. (c) the 125 s
     includes first-call kernel build/autotune, so it is not a throughput figure.
   - 82k tokens vs real cap max_total 14000 (+max_new): memtest is a large upper bound for activation memory, so the OOM fix is
     adequately demonstrated. Backward uses `(lp*mask).sum()`, not TRL's loss, but the graph is the same size.
   - Gradient correctness is not tested (finite logps only); the in-place `lp[:, a:b-1] = out.log_probs` is autograd-safe (copy into
     a non-grad zeros tensor), so this is a low worry. Dry mode prints peak 0.0, harmless.
   - Note per_device_train_batch_size=1: padding comes from the generation batch (tasks x G rows padded to the longest), then rows are
     split to micro-batches of 1. That is exactly why per-row slicing removes the padding cost.

6. Other issues: none blocking.
   - `batch_size` is accepted and ignored (always 1 row at a time). Correct for batch=1 and for the old-logps call; do not "fix".
   - Each row does a `.nonzero()` plus `.sum()` host sync; negligible against a multi-second forward.
   - Simplification if you want fewer lines: no need for the `if L - logits_to_keep > a` guard (slicing with a negative count is the
     only thing it prevents, and it cannot occur); delete it. The assert can stay.
   - Nothing else found; no new rules suggested.
