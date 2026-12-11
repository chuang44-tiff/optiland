# RL step size, gradient noise and scaling (2026-12-11)

Written after RL run 3, the first GRPO run on Qwen3.5-9B to finish: 2 steps, no out-of-memory error, run dir
`~/optivibe-training/runs/grpo-smoke-20261211T034129-fla`. The owner asked for it to be kept in the repo. The numbers
are from that run unless marked as an estimate.

## What one step is

- **Task:** one lens problem. The gym takes a patent lens, perturbs it with a random seed, and asks the model to fix
  it in up to 3 rounds of edits (`--max-edit-rounds 3`).
- **Step:** 5 tasks, each tried 8 times (`--tasks 5 --group 8`), so 40 episodes. GRPO scores each attempt against the
  average of the other 7 attempts at the same task. Then it averages the 40 episodes into one gradient step.
- **Run:** `--steps N` draws N x 5 tasks (`task_keys` in `scripts/smoke_grpo.py`). A run may stop early on its time
  budget. Run 3 did 2 steps, so 10 task draws.

## Gradient noise

The gradient is noisy. Published GRPO/DAPO recipes for maths use hundreds of prompts per step with 8-16 samples each,
so thousands of episodes per step (DAPO: 512 x 16, quoted from memory, not re-checked). We use 5 x 8. Each step's
gradient reflects only 5 problems, so the reward moves more with which tasks were drawn than with learning. Run 3's step
1 -> step 2 change in mean reward (-0.03 -> -0.23) was on different tasks and says nothing about learning.

- **What is healthy:** `frac_reward_zero_std` was 0 in both steps. No group had 8 equal rewards, so every episode
  carried signal.
- **What we can do now:** keep the learning rate low (1e-5) and judge progress on a fixed held-out eval set, not on the
  training reward.

## The bigger limit: the data pool

`~/optivibe-training/data/patent_gym_agy_stable` holds **5 patent lenses**:

| family | rows |
|---|---|
| retrofocus | 2 |
| telephoto | 1 |
| tessar | 1 |
| triplet | 1 |
| double-gauss, macro, sonnar | 0 |

Every task is one of these 5 lenses with a different random perturbation. With any amount of compute, a long run would
learn these 5 lenses rather than lens design. More stabilised patent rows are needed before a long, paid run is worth it.
The gym session is working on them.

## More tasks per step, or deeper per task?

From run 3's 80 episodes (2 steps x 40):

- **Rounds used:** 73 of 80 episodes used all 3 edit rounds, so the round limit binds.
- **Score after each round (mean `total`):**

  | round | episodes | mean total |
  |---|---|---|
  | 1 | 80 | 0.372 |
  | 2 | 80 | 0.409 |
  | 3 | 71 | 0.427 |

  Each extra round adds a little, and the gain shrinks.
- **Wasted turns:** 15-24% of turns in each round were malformed or failed (round 1: 17 malformed, 19 failed of 80;
  round 2: 14 and 14; round 3: 11 and 11). Fixing that is cheaper than adding rounds.
- **Episode length:** the mean is 49.7k tokens and the longest 116k, at 3 rounds. Each extra round adds a full thinking
  turn plus an evaluation report, so a 4th or 5th round pushes rows past the 122k memory test on the RTX PRO 6000.

Conclusion:

- **Breadth first.** More tasks per step is the direct fix for gradient noise. On the RTX PRO 6000, 8 tasks x 6
  samples = 48 episodes costs about 20% more than 5 x 8 and covers 60% more tasks per step. On an H200, try 8 x 8 and up.
- **Depth later.** The owner (2026-12-11) may run deeper on the H200. Try 4-5 rounds there (141 GB) once the malformed and failed rate is down. Re-run the memory
  test at the new worst-case row length first.

## Cost per step

| setup | memory, bandwidth | $/h (Runpod list, 2026-12-11) | min/step | $/step | episodes/step |
|---|---|---|---|---|---|
| RTX PRO 6000 (home) | 96 GB, 1.8 TB/s | -- | 85 (measured) | -- | 40 |
| 1x H100 SXM | 80 GB, 3.35 TB/s | ~3-4.4 | ~45 (est.) | ~3 | 40 |
| 1x H200 | 141 GB, 4.8 TB/s | ~3.6-5.3 | ~35 (est.) | ~3 | 40 |
| 1x B200 | 180 GB, 8 TB/s | ~5.9-9 | ~20 (est.) | ~3 | 40 |
| 4x H200 | | ~15-21 | ~25 (est.) | ~8 | 80 |
| 8x H200 | | ~29-42 | ~30 (est.) | ~20 | 128 |

- **What the step time is made of:** run 3 step 1 took 68 min of rollout plus 16 min of training. In the rollout, vLLM
  generated 1.99M tokens in 3843 s, about 517 tokens/s across 40 episodes at once, so about 13 tokens/s per episode on
  average.
- **The longest episode sets the step time.** Splitting the episodes over several vLLM copies speeds each episode up.
  That is the cluster's gain, and why a cluster costs more per episode but turns a step around faster.
- **Estimates:** the single-card rows scale step time by memory bandwidth. Cluster rows are guesses until measured.

## Planned H200 run

1. **Tonight (2026-12-11, 23:00-06:00, booking b1211-6a4e):** run 4 on the RTX PRO 6000 with per-step checkpoints on
   the HDD (`--ckpt-dir`, `--resume last`, which falls back to the newest complete checkpoint).
2. **A 1-hour test on one rented H200:** same code, no changes. Measure the step time at 5 x 8 and 8 x 8.
3. **Split vLLM and training onto separate GPUs** (2+ cards). After each step the trainer hands the new LoRA adapter to
   the vLLM servers, so neither waits on a swap. About a day of work with tests.
4. **The long run** on a multi-H200 node, once the patent pool is bigger than 5 lenses.
