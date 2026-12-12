# Audit: `optivibe-rl:rl45-3b006729` (Host RAM & Episode Length)

Every claim is labeled **read in source** (with `file:line`; `lib/` = `/tmp/claude-1000/s/477206765196/scratchpad/agy-image-audit/lib/`) or **inference**.

---

## 1. Where Does the Host RAM Go?

### Forward/backward saved tensors per token

`UnpaddedGRPOTrainer` slices each episode to length $S=b-a$ (`per_device_train_batch_size=1`, `gradient_accumulation_steps=48`, `bf16=True`, `gradient_checkpointing=True`, `use_reentrant=False`) and wraps only grad-enabled `model(input_ids=ids, labels=labels, fused_lm_head=True)` in `save_on_cpu(pin_memory=True)` (**read in source**: `trainer/scripts/smoke_grpo.py:279,337-342,377-391`). LoRA targets only text linear `TARGET_LEAVES`; embeddings, norms, `lm_head`, and DeltaNet `conv1d`/`in_proj_a`/`in_proj_b`/`A_log`/`dt_bias` stay frozen (**read in source**: `smoke_grpo.py:22-29,251-252`; `lib/qwen3_5/modeling_qwen3_5.py:508-533`).

Using `Qwen3_5TextConfig` Qwen3.5-9B defaults ($H=4096$, $L=32$: 24 `linear_attention` `Qwen3_5GatedDeltaNet` + 8 `full_attention` `Qwen3_5Attention`, $V=248{,}320$, `rotary_dim=64`) (**read in source**: `lib/qwen3_5/configuration_qwen3_5.py:48,82-117`; **inference**):

1. **32 checkpointed layer inputs — `262,144 B/tok` (`256 KiB/tok`):** Each `Qwen3_5DecoderLayer` subclasses `GradientCheckpointingLayer` (**read in source**: `modeling_qwen3_5.py:847`) with positional `hidden_states` `(1,S,4096)` bf16 and keyword `position_embeddings`, `position_ids`, `attention_mask=None` (**read in source**: `modeling_qwen3_5.py:1277-1286`). `GradientCheckpointingLayer.__call__` binds kwargs in `partial` and passes only `hidden_states` to `checkpoint`, which saves `*args` *before* `_checkpoint_hook`, routing all 32 `hidden_states` to outer `save_on_cpu(pin_memory=True)` (**inference**): $32\times4096\times2=262{,}144\text{ B/tok}$.
2. **Inside linear- and full-attention layers — `0 B/tok` host RAM:** Under `use_reentrant=False`, `_checkpoint_hook` pushes an inner `saved_tensors_hooks`; PyTorch invokes only the innermost hook, so activations inside `Qwen3_5GatedDeltaNet` (`in_proj_*`, `causal_conv1d_fn`, `fla` `chunk_gated_delta_rule`, `Qwen3_5RMSNormGated`), `Qwen3_5Attention`, and `Qwen3_5MLP` are discarded in forward and recomputed on GPU in backward after `save_on_cpu` exits (**read in source**: `smoke_grpo.py:387-391`; `modeling_qwen3_5.py:536-649,762-823`; **inference**).
3. **Final `Qwen3_5RMSNorm` — `32,768 B/tok` (`32 KiB/tok`):** Outside checkpointed layers, inside `save_on_cpu` (**read in source**: `modeling_qwen3_5.py:1288`). Eager forward (`use_kernels` unset, **read in source**: `smoke_grpo.py:249`) upcasts `x.float()` (`16,384 B/tok`) and computes `x * rsqrt(x.pow(2).mean(...)+eps)` (**read in source**: `modeling_qwen3_5.py:833-841`). Both `pow(2)` and `mul` save `x_fp32`, and `save_on_cpu` allocates a new pinned buffer per `pack_hook` call without deduplication (`2×16,384 B/tok`; frozen `weight` saves `16 KiB`) (**inference**).
4. **TRL fused LM head — `8,192 B/tok` (completion) + up to `2.03 GB` fixed:** `_fused_forward` compacts `hidden_states[mask]` (`(N_valid,4096)` bf16 = `8,192 B/tok`) and calls `_ChunkedLogProbFunction.apply(hidden_states[mask], weight, bias, labels[mask], ...)` inside `save_on_cpu` (**read in source**: `lib/trl_trainer_utils.py:1677-1727`). It retains `hidden_states[mask]` plus tiny per-token stats (`<32 B/tok`), and if `lm_head.weight` (`248320×4096×2 = 2.03 GB`) uses `ctx.save_for_backward`, `save_on_cpu` pins a copy too (**inference**).

**Raw total:** **`~303 KiB/tok`** (+ up to `2.03 GB`). At episode 12 (`137,817` model tokens + prompt/env $\approx 142\text{k}$–$145\text{k}$ total), raw saved tensors are **`~43–45 GB`** (**inference**).

### Why `shmem-rss` reached `104.8 GB`

`pin_memory=True` (**read in source**: `smoke_grpo.py:389`) routes every saved tensor through PyTorch's `CUDACachingHostAllocator` (`cudaHostAlloc`), accounted under Linux **`shmem-rss`** (explaining `104.8 GB shmem-rss` vs `2.2 GB anon-rss`), amplifying `43 GB` to `>105 GB` via two mechanisms (**inference**):

1. **Power-of-2 rounding (`PowerOf2Ceil`):** Each layer's `hidden_states` crosses `1.0 GiB` at **$S=2^{17}=131{,}072$ tokens**. Episode 12 (`>131,072`) jumps to the **`2.0 GiB` bucket**: `32×2 GiB = 64 GiB (68.7 GB)`, plus `2×4 GiB = 8 GiB (8.6 GB)` for fp32 `RMSNorm`, plus `2–4 GiB` LM head = **`~74–76 GiB` (`~80–82 GB`)** live (**inference**).
2. **Unfreed per-size cache:** `CachingHostAllocator` retains freed pinned blocks per size class without splitting or releasing to the OS (`empty_cache()` is neither called between micro-steps nor flushes host cache) (**read in source**: `smoke_grpo.py:365-400`; **inference**). Episodes 1–11 (variable lengths summing ~478k) already filled lower buckets (`512 MiB`=`18 GiB`, `256 MiB`=`9 GiB`, `128 MiB`=`4.5 GiB`, plus `36 GiB` if any exceeded `65,536`: **`~30–65 GiB`** idle) unusable for episode 12's `2 GiB`/`4 GiB` allocations. Total `~104–140 GiB` triggers OOM at `104.8 GB shmem-rss` (**inference**). Conversely, **attempt 3** (max `112,146`, total `~117k ≤ 131,072`) and the **122k memtest** (`≤131,072`, single row) stayed in the `1 GiB` bucket and fit in 125 GB (**inference**).

**Could not determine from source:** `/models/Qwen3.5-9B/config.json` (absent), `trl/kernels/chunked_logprob.py` (absent from `lib/`, so `lm_head.weight` saving/stats are inferred), `fla==0.6.1` internals, and exact `CachingHostAllocator` thresholds in the image's `torch==2.14.0+cu130` wheel.

---

## 2. Does `--reentrant-ckpt` Reduce Host RAM?

**No — practically `0 GB` saved** (**inference**).

- **`use_reentrant=False` (default)** (**read in source**: `smoke_grpo.py:342`): saves 32 layer-input `hidden_states` (`256 KiB/tok`) through outer `save_on_cpu` before `_checkpoint_hook` suppresses inner saves (**inference**).
- **`use_reentrant=True` (`--reentrant-ckpt`)** (**read in source**: `smoke_grpo.py:169-170,334-342`): `CheckpointFunction.forward` calls `ctx.save_for_backward(*tensor_inputs)` *inside* outer `save_on_cpu` before running the layer under `torch.no_grad()` (**inference**). The identical 32 layer inputs (`256 KiB/tok`) still go to pinned host RAM; backward recompute runs on GPU after `save_on_cpu` exits (**read in source**: `smoke_grpo.py:387-391`; **inference**). The 122k memtest confirms equal offloading (`48.3` vs `49.2 GiB` GPU delta; OOM `>75.3 GiB` without offload) (**read in source**: `trainer/docs/audits/2026-12-11-unpadded-scoring/memtest-122k-vllm-loaded.txt:5-18`).
- **Outside checkpointed layers (identical in both modes):** Embeddings save `0 B/tok` (frozen; output is layer 0's input) (**read in source**: `smoke_grpo.py:24`; `modeling_qwen3_5.py:1600`); final `RMSNorm` saves `32 KiB/tok` fp32 to host RAM (**read in source**: `modeling_qwen3_5.py:1288,833-841`; **inference**); fused LM head saves `hidden_states[mask]` (`8 KiB/tok`) + possibly `lm_head.weight` (`2.03 GB`) to host RAM while `32,768`-token tiles stay transient on GPU (**read in source**: `lib/trl_trainer_utils.py:1541,1715-1727`; **inference**); GRPO loss runs outside `save_on_cpu` on GPU (`0 B` host RAM) (**read in source**: `smoke_grpo.py:387-400`; `lib/trl_grpo_trainer.py:3203-3467`).

---

## 3. Episode Length Control

**Confirmed — and overshoot reaches `--max-new` + one env report + 1 `<|im_end|>` token.**

`VLLMSwapGenerator` reuses one fixed `SamplingParams(max_tokens=max_new_tokens)` (`65,536`) across all rounds, with `max_model_len = max_total + max_new` (`147,456`) (**read in source**: `smoke_grpo.py:261-262`; `trainer/src/optivibe_trainer/vllm_gen.py:78-79,153-154`). `run_episodes` checks `too_long = len(ep.context()) >= max_total_tokens` only *after* generation and *before* appending env report `rep` (**read in source**: `trainer/src/optivibe_trainer/episode.py:136-141`). At `len(context) == max_total - 1`, `rep` is appended (pushing context past `max_total`), then the next round generates up to `max_new` more tokens (+1 synthetic `<|im_end|>` if truncated, **read in source**: `episode.py:123-125`). TRL does not clip `rollout_func`'s `completion_ids` to `max_completion_length` (**read in source**: `lib/trl_grpo_trainer.py:2353-2360`).

**Changes for a hard `--max-total` cap:**
1. **`episode.py:29,113-141`:** Add optional `max_tokens: list[int] | None = None` to `Generator`. Before appending `rep` (`:140`), set `ep.done = True` if `len(ep.context()) + len(rep) + 1 >= max_total_tokens`. Before `generate` (`:117`), pass per-episode budgets `min(default_max_new, max_total_tokens - len(ep.context()) - 1)` (reserving 1 token for `:125`).
2. **`vllm_gen.py:143-154`:** Accept optional `max_tokens` and pass a per-prompt `list[SamplingParams]` with clamped `max_tokens` to `self.llm.generate(...)` (**inference**).
3. **`rollout.py:88-101`:** Honor per-prompt `max_tokens` in `HFGenerator.__call__`.
4. **`smoke_grpo.py:262`:** Tighten `max_model_len=args.max_total`.

---

## 4. Other Host-RAM & Scaling Fragilities (Run 5 & 4× H200)

1. **Pinned cache stacks with rollout CPU offload:** `begin()` moves the bf16 model to CPU (`~19 GB` 9B; `~54 GB` 27B) (**read in source**: `vllm_gen.py:100`) atop `CachingHostAllocator`'s unfreed prior-step cache (**inference**), consistent with attempt 2 dropping to `56 GB` free RAM during rollouts. Multi-rank 4× H200 multiplies this `4×` (**inference**).
2. **Tokenizer segfault (rc 139, attempt 2):** `Dockerfile:15-16` omits `TOKENIZERS_PARALLELISM=false` (**read in source**: `trainer/docker/Dockerfile:15-16`). Rust `Qwen3_5Tokenizer` shares the process with vLLM (`VLLM_ENABLE_V1_MULTIPROCESSING=0`) (**read in source**: `lib/qwen3_5/tokenization_qwen3_5.py:16,54`; `vllm_gen.py:66`), and TRL calls `batch_decode` on all 48 completions (~2M tokens) though `env_reward_func` ignores `completions` (**read in source**: `lib/trl_grpo_trainer.py:2388-2391`; `rollout.py:77-78`) — a Rayon/PyO3 SIGSEGV hazard (**inference**).
3. **vLLM sleep & `--swap lora`:** Default `--swap merged` uses `sleep(level=2)` (no host weight backup), though `cumem_allocator.cpp:249` crashes on teardown, requiring `os._exit(0)` (**read in source**: `vllm_gen.py:90`; `smoke_grpo.py:219-222`; `memtest-122k-vllm-loaded.txt:7`). `--swap lora` uses `sleep(level=1)` (holds `19–54 GB` base weights in host RAM during training) and leaks `/dev/shm/optivibe-lora-*` across `os._exit(0)` (**read in source**: `vllm_gen.py:90,111-128`; `smoke_grpo.py:222`).
4. **`EnvPool` & multi-GPU:** 12 persistent workers each cache `_TASKS` and `scipy`/`matplotlib`/`vtk` stacks throughout training (**read in source**: `smoke_grpo.py:278`; `env_pool.py:108-124`; `gym_factory.py:31-37`; `Dockerfile:8`); `pool.close_batch` lacks `finally:` (**read in source**: `rollout.py:59`); `smoke_grpo.py` hardcodes `cuda:0` and spawns `workers` per rank (48 on 4 GPUs) (**read in source**: `smoke_grpo.py:263,265,278`; `vllm_gen.py:104`).
5. **Unbounded `episodes.jsonl` read:** Every rollout runs `open(.../episodes.jsonl).readlines()[-len(r):]` (unclosed, loads the entire growing file with full `answer`/`table` text) (**read in source**: `smoke_grpo.py:297-298`; `rollout.py:66`; `episode.py:129`).
6. **LM-head GPU tile floor:** `_CHUNKED_LOGPROB_CHUNK_SIZE=32768` × `248,320` vocab = `30.3 GiB` fp32 on GPU (**read in source**: `lib/trl_trainer_utils.py:1541`; `configuration_qwen3_5.py:82`; **inference**), driving the `48.3 GiB` GPU floor at 122k (**read in source**: `memtest-122k-vllm-loaded.txt:12`).

---

## 5. Recommendations (Smallest First)

1. **`pin_memory=True` → `pin_memory=False` (`smoke_grpo.py:389`, 1-word edit):** Removes power-of-2 doubling and `shmem-rss` retention; drops 142k host RAM from `105–140+ GB` persistent to `~43 GB` transient (**inference**). *Cost:* ~2–4 s sync PCIe copy/episode (~1–2% of 158 s) (**inference**). *Learning:* **Unchanged.**
2. **Set `TOKENIZERS_PARALLELISM=false` (`Dockerfile:15`, 1 env var):** Mitigates Rust Rayon SIGSEGV (**inference**). *Cost:* ~1 s CPU decode/step. *Learning:* **Unchanged.**
3. **Lower `--max-new` (`65536`→`32768`) on CLI (0 code edits):** Keeps soft max `114,688 < 131,072` (`~35 GB` raw, avoiding the `2 GiB` cliff); only 25/427 turns hit 65k and 40 left `</think>` open (**inference**). *Cost:* Truncates 32k–65k turns (`answer_text`→`""`, **read in source**: `episode.py:86-90`). *Learning:* **Changed** (mild truncation on longest ~5–10% of turns).
4. **Drop `--offload-activations` on H200 (141 GB), or on 96 GB once hard-capped ≤80k (remove flag):** Saves `100%` of activation host RAM (`82k` un-offloaded peaked at `68.2 GiB` on 96 GB, **read in source**: `trainer/docs/audits/2026-12-11-unpadded-scoring/README.md:16`). *Cost:* GPU OOM if uncapped. *Learning:* **Unchanged.**
5. **Hard `--max-total` cap (`episode.py`, `vllm_gen.py`, `rollout.py`, `smoke_grpo.py:262`, ~15 lines):** Deterministically bounds episode length at `max_total` and shrinks vLLM `max_model_len` to `max_total` (**read in source**: `smoke_grpo.py:262`). *Cost:* May truncate a late final turn. *Learning:* **Changed** (only episodes previously exceeding `max_total`).
6. **4× H200 hygiene:** Keep `--swap merged`; replace `open(episodes.jsonl).readlines()` (`smoke_grpo.py:297`) with tail-read/in-memory stats; wrap `pool.close_batch` (`rollout.py:59`) in `finally:`; parameterize `cuda:0` and size `EnvPool` per rank. *Cost:* Trivial. *Learning:* **Unchanged.**
