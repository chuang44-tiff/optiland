# Fix brief 2: smoke_grpo.py training memory for 120k-token rows (RL run 2 OOM)

Repo: /media/linuxmachine/SSDVolume1/optivibe-gym, edit ONLY trainer/scripts/smoke_grpo.py. No commit. No GPU.

Facts: run 2 (2026-12-11 03:19) OOMed in the step-1 backward (checkpoint recompute in a LoRA layer, 2.9 GiB
short). Its batch had rows up to 121,663 tokens (mean 48.6k); the memtest only covered 82k (68.2 GiB peak
allocated, no vLLM loaded). The real run has vLLM loaded and asleep (level 2) on the same card.

Make these changes, nothing else:
1. New flag `--offload-activations` (default off). When on, the grad-enabled model call in
   `UnpaddedGRPOTrainer._get_per_token_logps_and_entropies` runs inside
   `torch.autograd.graph.save_on_cpu(pin_memory=True)`; when grad is disabled, no wrapper. Keep the
   no-flag path byte-identical in behaviour.
2. `--memtest` on GPU must measure the real setting: build the vLLM generator exactly as the normal non-dry path
   does (VLLMSwapGenerator, then it sleeps and the HF model goes to cuda), instead of skipping vLLM. Only --dry
   keeps the HFGenerator. Report `torch.cuda.mem_get_info()` free/total before the test as well as the peaks.
   Make sure whatever the normal path does to put vLLM to sleep and move the model to the GPU happens before the test.
3. `--memtest` adds `--memtest-rows` (default 1) is NOT wanted; keep one row.

Test on CPU (dev image), paste exact lines: the existing --dry --memtest 200 command from fix-brief.md, once
without and once with --offload-activations; EXACTNESS must stay ~1e-6 in both. Report the diff.
