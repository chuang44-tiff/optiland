# Build brief: runtime-LoRA swap path (owner 2026-12-11 ~17:50; GPU gate 21:00-21:45)

## Why
`VLLMSwapGenerator.begin()` loads `lora_merged_weights(train_model)` (base + LoRA merged and rounded to bf16) into vLLM.
Measured earlier: the bf16 rounding of the merge is ~3.7x the learned LoRA change after 2 steps, so generation is
slightly off-policy early in training. Owner wants it fixed for runs 4 and 5 tonight. Fix: vLLM keeps the bf16 BASE
weights untouched and applies the current LoRA adapter at runtime (vLLM `enable_lora` + `LoRARequest`).
If the GPU gate at 21:00 fails, both runs keep the merged path, so the new path MUST sit behind a flag, default off.

## Facts already checked (do not re-derive; verify only if a test needs it)
- Trainer LoRA targets (peft adapter_config) leaves: q_proj k_proj v_proj o_proj gate_proj up_proj down_proj
  in_proj_qkv in_proj_z out_proj; r=16, alpha=32. vLLM 0.33 `qwen3_5.py`: `SupportsLoRA`, packed mapping
  `in_proj_qkvz: [in_proj_qkv, in_proj_z]`, `qkv_proj`, `gate_up_proj`.
- Sleep level 2 discards weights; `begin()` today reloads merged weights after `wake_up(tags=["weights"])`.
- Image: optivibe-rl:rl4-b9f5d68f (vLLM 0.33.0, peft 0.22, trl 1.19). A real run-3 adapter for testing:
  /home/linuxmachine/optivibe-training/runs/grpo-smoke-20261211T034129-fla/adapter

## Change (locked)
1. `trainer/src/optivibe_trainer/vllm_gen.py`, `VLLMSwapGenerator.__init__(..., swap="merged", lora_rank=16, ...)`:
   - `swap="merged"`: byte-for-byte today's behaviour.
   - `swap="lora"` (requires train_model): `LLM(..., enable_lora=True, max_loras=1, max_lora_rank=lora_rank,
     max_cpu_loras=2)`; sleep uses `level=1` (base weights are offloaded to host and restored on wake, never
     replaced); `begin()` = train_model to CPU, `wake_up()`, save the CURRENT adapter with
     `train_model.save_pretrained(<dir>/v<N>)` (dir under /dev/shm or a tempdir; N increments every begin; delete
     v<N-2> and older), build `LoRARequest(f"policy-v{N}", N, path)`; remove the previous adapter from the engine
     if the API allows (`self.llm.llm_engine.remove_lora(old_id)` or equivalent; if absent, rely on max_loras=1).
     `__call__` passes `lora_request=self._lora` to `generate`. Every generate in lora mode MUST carry the request:
     if `self._lora` is None in lora mode, raise.
   - `end()` unchanged in shape (sleep, train model back to its device).
2. `trainer/scripts/smoke_grpo.py`: `--swap {merged,lora}` (default merged), passed through; `--rank` is passed as
   `lora_rank`. Print one startup line `swap: <mode>`.
3. NEW `trainer/scripts/swap_gate.py` (runs ON THE GPU at 21:00 in the image; must work first time, so keep it simple
   and log every phase with flush):
   - args: --model /models/Qwen3.5-9B --adapter <run-3 adapter dir> --out <dir> --n 4 --new 512 --ctx 2000
   - Load the PEFT policy (base bf16 + adapter) on CPU (as the trainer does), build `VLLMSwapGenerator` twice in
     separate processes is NOT needed: build it once per mode in sequence within one process is risky for GPU memory,
     so the script takes `--mode merged|lora` and is run twice by a shell wrapper.
   - For the mode: generator with that swap mode and train_model=the PEFT model; `begin()`; generate n prompts
     (a fixed realistic prompt of ~ctx tokens, temperature 1.0, seed fixed); record tokens, vLLM logprobs, tok/s;
     `end()`; then score the same token sequences with the PEFT model on the GPU (teacher forcing, bf16, the same
     way the trainer computes logprobs; batch 1 is fine) and report mean |vLLM lp - policy lp|, max, and the mean
     of both.
   - Then a second cycle: `begin()` again (adapter version 2, same weights) and generate once more, to prove
     sleep/wake/adapter re-load works on the second step; report tok/s and |delta lp| again.
   - Write `<out>/gate-<mode>.json` and print a one-line verdict.
   - Gate (decided by the orchestrator, not the script): lora |delta lp| clearly below merged, no NaN, second
     cycle works, tok/s within ~20% of merged.
   - Also `trainer/scripts/swap_gate.sh` wrapper: runs merged then lora, each in its own `docker run` (image tag as
     $1, the out dir as $2), --gpus all, --ipc=host, --user uid:gid, HOME=/tmp, mounts /models ro, the adapter ro,
     the trainer scripts dir ro at /scripts, out rw; `timeout -k 60 900` each.
4. CPU tests `trainer/tests/test_lora_swap.py` with a fake `vllm.LLM`/`LoRARequest` (monkeypatch as the MTP tests did:
   see trainer/docs/audits/2026-12-11-mtp/shelved_test_mtp_flag.py for a working fake pattern) and a tiny PEFT model:
   - merged mode: kwargs/calls identical to today (no enable_lora, level 2, load_weights called).
   - lora mode: enable_lora/max_lora_rank set; sleep level 1; begin() saves adapter vN with N incrementing, never
     calls load_weights; generate receives lora_request with the newest name/id; old versions deleted beyond 2;
     generate without a request in lora mode raises.
   - smoke_grpo parses --swap and passes it (AST or parser check is fine).
   Mutations to show RED: lora mode still calls load_weights; request not passed to generate; N not incremented
   (stale adapter reused); sleep level 2 in lora mode.

## Scope
Edit only vllm_gen.py, smoke_grpo.py, and the NEW swap_gate.py, swap_gate.sh, test_lora_swap.py. Another session edits
gym/: touch nothing there. No git write commands. NO GPU use (the card is serving production until 21:00).
Run tests in the image on CPU:
`docker run --rm -v /media/linuxmachine/SSDVolume1/optivibe-gym/trainer:/t -w /t -e PYTHONPATH=/t/src:/src optivibe-rl:rl4-b9f5d68f python3 -m pytest tests/test_lora_swap.py tests/test_edge_limits_flag.py tests/test_pool_deadline.py -q -p no:cacheprovider`
Also `python3 -m py_compile` the gate script and `bash -n` the wrapper.

Deadline: report by 20:15. Consult the advisor before the approach and before done (state if you could not).
Report: diff summary, exact pytest output, mutation table, and the exact command to run the gate.
