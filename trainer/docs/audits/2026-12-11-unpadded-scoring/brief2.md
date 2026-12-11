# Audit brief 2 (lean, read-only): --offload-activations and the vLLM-loaded --memtest
Repo /media/linuxmachine/SSDVolume1/optivibe-gym, file trainer/scripts/smoke_grpo.py, diff in
/tmp/claude-1000/s/477206765196/scratchpad/audit-unpadded/diff2.patch. READ ONLY; no GPU (a test will run on it).
Context: RL run 2 OOMed in the backward (non-reentrant gradient checkpointing recompute, LoRA layer) on rows up to
121k tokens. The fix wraps the grad-enabled model call in torch.autograd.graph.save_on_cpu(pin_memory=True).
Questions (numbered, verdict OK/BUG/RISK, quote lines, measured vs inferred):
1. With transformers' gradient checkpointing (use_reentrant=False, torch 2.14), do the tensors the checkpoint keeps
   between forward and backward (each layer's inputs) actually go through the outer save_on_cpu pack hook, or does
   checkpoint's own saved_tensors_hooks bypass it so that offload saves nothing? Cite torch/utils/checkpoint.py
   (in the image optivibe-rl:fla, `docker run --rm --entrypoint sed optivibe-rl:fla -n A,Bp <file>`).
2. Is the memtest now measuring the same memory situation as training (vLLM asleep, HF model on GPU)?
3. Any correctness bug in the diff. No style notes.
