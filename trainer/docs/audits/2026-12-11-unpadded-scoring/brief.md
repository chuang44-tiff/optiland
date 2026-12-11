# Audit brief: unpadded log-prob scoring in the GRPO trainer (lean team-dev audit, owner-requested)

Repo: /media/linuxmachine/SSDVolume1/optivibe-gym (fork). File under audit: trainer/scripts/smoke_grpo.py.
The change is in /tmp/claude-1000/s/477206765196/scratchpad/audit-unpadded/diff.patch (`git diff`).
READ ONLY. Do not edit, create or delete any file in the repo. Do not run training or anything on the GPU (a run is live).

## What the change is for
GRPO training (TRL 1.19.0, transformers 5.20.2, peft 0.22.0, Qwen3.5-9B hybrid model: 3 linear-attention
(gated delta) layers per full-attention layer, head_dim 256, 16 q heads, 4 kv heads) crashed with CUDA OOM in
the training forward: SDPA fell back to the math kernel because TRL passes an attention_mask (rows are padded to
the batch's longest completion), and that kernel materialises the full attention matrix (26.7 GiB at ~30k tokens).
The fix overrides `GRPOTrainer._get_per_token_logps_and_entropies` to score each row with its padding sliced off
and no attention mask. A `--memtest N` flag runs one synthetic padded row forward+backward and prints peak memory
(and, with --dry on CPU, compares the new path against TRL's own path).

Measured so far: CPU exactness on a tiny random model, 2 rows with different padding: max |dlogp| 1.9e-6, max
|dentropy| 9.5e-7. GPU: 82k-token row, peak 68.2 GiB, fwd+bwd 125 s, finite logps.

TRL's original function is in the container image at
/usr/local/lib/python3.12/dist-packages/trl/trainer/grpo_trainer.py lines 1529-1625. To read it:
`docker run --rm --entrypoint sed optivibe-rl:fla -n 1529,1625p /usr/local/lib/python3.12/dist-packages/trl/trainer/grpo_trainer.py`
(the same image has transformers, at /usr/local/lib/python3.12/dist-packages/transformers/).

## Questions (answer each, numbered; quote the line you mean; say what you measured vs inferred)
1. Is the override exact w.r.t. TRL's path for the inputs GRPO actually passes (left-padded prompt + right-padded
   completion, logits_to_keep = completion width)? Check the shift (`log_probs` has L-1 entries), the label
   masking offset `L - logits_to_keep - a`, and rows whose real tokens start after position L - logits_to_keep.
2. Can a row's real tokens be non-contiguous in this trainer (e.g. env_mask, tool/env tokens, the rollout_func path
   in trainer/src/optivibe_trainer/rollout.py)? The assert guards this; is attention_mask the right mask to slice on?
3. Without an attention_mask, does Qwen3.5 (transformers 5.20.2) compute position ids / mrope positions the same as
   the padded path did for the real tokens? Do the linear-attention layers treat left padding the same way?
4. Does the fallback to `super()` trigger in our runs (sampling_mask, compute_aux_loss, image kwargs)? If it did,
   the OOM comes back silently. Should it raise instead?
5. Anything in `--memtest` that makes its numbers misleading (e.g. gradient checkpointing actually on, model.train(),
   peak excludes vLLM's sleeping memory in the real run)?
6. Any other correctness bug in the diff. Do NOT suggest style changes or extra features; prefer delete/loosen.

Write your answer as a numbered list, each with verdict OK / BUG / RISK and severity.
