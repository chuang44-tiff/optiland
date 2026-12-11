# Build brief: MTP speculative decoding in the swap generator (small-fix lane, 2026-12-11)

## Why
Owner 2026-12-11 ~16:20: "set mtp k=3" for run 4 (tonight 23:00). Run 3 rounds are dominated by one answer decoding
alone to the 65,536 cap at ~50 tok/s. Qwen3.5-9B ships one MTP layer (15 `mtp.*` tensors); vLLM 0.33 supports
`speculative_config={"method": "mtp", "num_speculative_tokens": K}`. Speculative decoding with rejection sampling keeps
the target distribution, so the sampled tokens and their logprobs still come from the policy.
A GPU bench (b1211-9e05, scratchpad mtp-bench) is measuring speed, acceptance, logprobs and the swap path in parallel;
it decides whether run 4 turns this on. The code must default OFF so nothing changes unless the flag is passed.

## The swap-path catch (must handle)
`VLLMSwapGenerator.sleep()` uses `llm.sleep(level=2)`, which DISCARDS all weights, the drafter's included. `begin()`
reloads only the target (`model_runner.model.load_weights(lora_merged_weights(...))`). With MTP on, the drafter would
wake with garbage weights: output stays correct (rejection sampling) but acceptance collapses and decoding gets SLOWER.
So `begin()` must also reload the drafter from base weights each wake.

## Change (locked)
1. `trainer/src/optivibe_trainer/vllm_gen.py`, `VLLMSwapGenerator.__init__(..., mtp_k=0, ...)`:
   - `mtp_k > 0` -> pass `speculative_config={"method": "mtp", "num_speculative_tokens": mtp_k}` to `LLM(...)`.
   - When `mtp_k > 0` AND `train_model is not None`, read once from the model dir's `*.safetensors` (safetensors
     `safe_open`, CPU) every tensor whose name starts with `mtp.` or ends with `language_model.embed_tokens.weight`,
     and keep them in `self._drafter_host` (a list of (name, tensor)). These are BASE weights: LoRA does not touch
     the MTP layer or the embeddings, and the drafter only proposes; the target decides.
   - `begin()`: after the target `load_weights`, if `self._drafter_host`:
     `loaded = runner.drafter.model.load_weights(iter(self._drafter_host))`; if `loaded` is empty or the attribute
     path is missing, raise RuntimeError (never run MTP with an unloaded drafter silently).
   - Add a `_runner()` helper returning `...driver_worker.model_runner`; `_runner_model()` keeps working.
   - `self.stats` gains nothing new unless cheap: optional.
2. `trainer/scripts/smoke_grpo.py`: `--mtp K` (int, default 0 = off) passed as `mtp_k=args.mtp` to every
   `VLLMSwapGenerator(...)` construction in that script (grep them all; the eval/plain generator too if built there).
3. `scripts/eval_stock.py`: leave untouched.

## Scope
Edit ONLY `trainer/src/optivibe_trainer/vllm_gen.py`, `trainer/scripts/smoke_grpo.py`, and a NEW test file
`trainer/tests/test_mtp_flag.py`. Another session edits `gym/` in this repo: touch nothing else. No git write commands.
No GPU: do not start vLLM on the GPU (the card is booked for a bench); tests are CPU-only with fakes.

## Tests (CPU; mutation-proven)
- With a fake `vllm.LLM` (monkeypatch `vllm.LLM` / `vllm.SamplingParams` so construction records kwargs and
  `sleep`/`wake_up`/`generate` are stubs, plus a fake runner with `.model.load_weights` and `.drafter.model.load_weights`
  recorders), using a tiny temp model dir holding a small safetensors file with a few `mtp.*` tensors, one
  `model.language_model.embed_tokens.weight` and one unrelated tensor:
  - `mtp_k=0`: no `speculative_config` kwarg; no host tensors read; `begin()` never touches a drafter.
  - `mtp_k=3`: kwarg is exactly `{"method": "mtp", "num_speculative_tokens": 3}`; `_drafter_host` holds exactly the
    mtp.* + embed tensors (not the unrelated one); every `begin()` reloads the drafter AFTER the target.
  - drafter `load_weights` returning an empty set -> `begin()` raises.
  - `train_model=None` + `mtp_k=3`: speculative kwarg set, no host read, no drafter reload (nothing ever sleeps).
- `smoke_grpo.py --help` lists `--mtp`; parsing `--mtp 3` reaches the generator (test by importing the parser or by
  checking the construction call site; keep it simple).
Mutations to show RED: drop the drafter reload; reload before the target; skip the empty-load raise; pass k wrong.
Run: `cd trainer && PYTHONPATH=src python3 -m pytest tests/test_mtp_flag.py -q` on the host if deps allow, else in
`optivibe-rl:fla` (CPU, no --gpus):
`docker run --rm -v /media/linuxmachine/SSDVolume1/optivibe-gym:/repo -w /repo/trainer -e PYTHONPATH=/repo/trainer/src:/repo/gym/src:/repo optivibe-rl:fla python3 -m pytest tests/test_mtp_flag.py tests/test_pool_deadline.py tests/test_episode.py -q`
(test_episode may need `-e QWEN_TOKENIZER=/models/Qwen3.8-27B -v /media/linuxmachine/SSDVolume1/models:/models:ro`).

Consult the advisor before the approach and before done. Report: diff summary, exact pytest output, mutation table,
and what this permits (what happens if vLLM's drafter path differs from `model_runner.drafter.model`).
