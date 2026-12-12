# Audit: the RL training image optivibe-rl:rl45-3b006729 (host-RAM use and episode length)

You are an external auditor. Read the code and report. Do not modify any file you are given. Write your report to
`./image-audit-agy.md` in the current directory and nothing anywhere else.

## What the image is

- Docker image `optivibe-rl:rl45-3b006729`: GRPO training of Qwen3.5-9B with a LoRA (rank 16), vLLM 0.33 for
  rollouts in the same process (put to sleep while training), and an optical-design gym as the environment.
- Its source is a git archive of one commit, at
  `/home/linuxmachine/optivibe-training/src-snapshots/3b006729477d5b7e0141a9eced86579292f1ab00`. The training script is
  `trainer/scripts/smoke_grpo.py`; the episode loop is `trainer/src/optivibe_trainer/episode.py` and `rollout.py`;
  the vLLM generator is `trainer/src/optivibe_trainer/vllm_gen.py`.
- Key library versions: `/tmp/claude-1000/s/477206765196/scratchpad/agy-image-audit/pip-freeze-key.txt`. Copies of library sources from inside the
  image are in `/tmp/claude-1000/s/477206765196/scratchpad/agy-image-audit/lib/`: `trl_trainer_utils.py` (TRL's `add_fused_lm_head`), `trl_grpo_trainer.py`, and the
  transformers `qwen3_5` model folder.
- The run command (run 4):
  `smoke_grpo.py --model /models/Qwen3.5-9B --env gym --steps 8 --tasks 8 --group 6 --max-new 65536 --max-total 81920
  --max-edit-rounds 3 --rank 16 --lr 1e-5 --workers 12 --check-n 8 --offload-activations --budget-min <N> --ckpt-dir /ckpt`
  (the image's default `--model /models/Qwen3.8-27B` comes first; the later flag wins).

## What happened (measured facts)

- The machine has 125 GB of host RAM and one 96 GB GPU.
- Run 4, attempt 1: rollouts finished (48 episodes, 2.0M generated tokens). About 10 minutes into the first training
  backward, the kernel's global OOM killer killed the trainer: anon-rss 2.2 GB, **shmem-rss 104.8 GB**. The 12th
  episode in file order had 137,817 model tokens; episodes 1-11 summed to about 478k tokens.
- Attempt 2 died with a segfault (rc 139) during rollouts, with Rust frames from a tokenizer in the traceback; free
  host RAM had dropped to 56 GB.
- Attempt 3 completed 2 steps; its longest episode was 112,146 tokens.
- An earlier GPU memtest (one synthetic 122k-token row, vLLM asleep) passed with `--offload-activations`, with and
  without `--reentrant-ckpt`; host RAM was not measured then.
- Across run 4's 427 turns: median 7.4k tokens per turn, p90 33k, 25 turns hit the 65,536 per-turn cap, and 40 turns
  ended with the thinking block not closed.

## Questions (answer each, cite file:line for every claim)

1. **Where does the host RAM go?** In the training forward/backward path (`UnpaddedGRPOTrainer` in
   `smoke_grpo.py`, `save_on_cpu`, gradient checkpointing, TRL's fused LM head, the qwen3_5 model's layers, including
   its linear-attention layers), which tensors are saved for backward and end up in host RAM, per token? Estimate
   bytes per token and check it against 104.8 GB at roughly 140k tokens. Say what you could not determine from source.
2. **Does `--reentrant-ckpt` reduce host RAM, and by how much?** Compare non-reentrant checkpointing (the default)
   with `use_reentrant=True` under the outer `save_on_cpu` hook: which tensors still go to host RAM in each case?
   Are there tensors saved outside the checkpointed layers (embeddings, final norm, LM head tiles, the loss)?
3. **Episode length control.** How do `--max-total` and `--max-new` bound an episode today? Confirm or refute: the
   total cap only stops new turns, so the last turn can add up to `--max-new` more tokens. What would a hard total
   cap (the last turn's generation budget = what is left of the total) need to change, and where?
4. **Anything else in the image** that makes host RAM or episode length unbounded or fragile, for run 5 here and for a
   later run on 4x H200 with more and longer episodes: for example pinned-memory caching, vLLM sleep state, the env
   worker pool, the tokenizer segfault in attempt 2.
5. **Recommendations**, smallest first. Prefer deleting or loosening over adding mechanisms. For each: what it saves,
   what it costs (speed, behaviour change), and whether it changes what the model learns.

Label every claim as **read in source** (with file:line) or **inference**. Keep the report under 1,500 words.
