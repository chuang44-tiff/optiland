# How the gym picks its lens tasks, and why runs 4 and 5 get the same ones

A guide for lens designers (2026-12-11). It explains what a training "task" is, how a run picks
its tasks, and which settings keep two runs comparable.

The diagram `artifacts/grpo-step-diagram.html` (PNG beside it) draws one step: 8 broken lenses, 6 tries each, 3 rounds per try, the GRPO comparison and the update.

## Terms (fixed 2026-12-12; use these words in docs, logs and the paper)

| term | what it is | run 5 numbers |
|---|---|---|
| **lens** | one row of the dataset: one design from a patent | 94 lenses from 50 patents |
| **task** | one lens plus one breakage seed: a specific broken lens to repair | 8 per step |
| **attempt** (try) | one independent try by the model at one task, from the broken lens to its final design. TRL calls it a completion; RL papers call it a rollout or episode | 6 per task (`--group 6`), so 48 per step |
| **LLM call** | the smallest unit: one generation by the model. It reads everything so far (the task and every earlier round's edits and reports) and writes its thinking plus one set of edits | one per round |
| **round** | one LLM call plus what follows it: the optimizer polishes the edited lens and the gym returns its ray-trace report | up to 3 per attempt (`--max-edit-rounds 3`); every run-4 attempt used all 3 |
| **group** | the 6 attempts at one task. GRPO scores each attempt against the others in its group, so a group whose 6 scores are all equal teaches nothing | 8 per step |
| **step** | one training update, made from 8 tasks × 6 attempts | 8 steps in run 5 |
| **run** | one training job from start to its last step, with its own seed and checkpoints | run 5: 64 tasks, 384 attempts |

The reward belongs to an attempt: the gym scores the attempt's final design (the design after its last round).

**From smallest to largest:** LLM call → round (call + optimizer + gym report) → try (up to 3 rounds) →
group (6 tries at one broken lens) → step (8 groups, one training update) → run (8 steps).
Run 5 in LLM calls: 8 steps × 8 lenses × 6 tries × 3 rounds = up to 1,152 calls.

**One LLM call, one optimization call.** Every round pairs one LLM call with one optimizer call: the model
decides the edits, then the optimizer polishes the edited lens before the gym scores and reports it. The model
never runs the optimizer more than once per round and never tunes it; its job is the decisions. (A malformed
edit is rejected before the optimizer, so that round costs an LLM call and no optimization.) Run 5 therefore
makes up to 1,152 optimizer calls as well, on CPU, beside the GPU.

**Try vs round, in one line:** a *try* (attempt) is one whole repair of one broken lens; a *round* is one
edit-and-feedback cycle inside that try. Each step: 8 broken lenses, 6 tries each, up to 3 rounds per try.

**Why tries have rounds.** A designer does not fix a lens in one blind move: they change something, look at the
analysis, and correct. Rounds give the model the same loop. After each edit the optimizer polishes and the gym
returns a ray-trace report, so the next round can react to evidence instead of guessing. It also lets the model
recover from a malformed or failed edit (run 4: about a quarter of rounds were malformed). Rounds are capped at 3
so the model cannot simply search by trial and error until something scores well; the reward goes to the final
design, so the model gains by making good decisions in few rounds.

## What a task is

A task is **one reference lens plus one breakage seed**.

- **The lens.** It is one row of the dataset, a design taken from a patent. The run 4/5 training
  set holds 94 lenses from 50 patents (`rl45-data/train`, see `splits/rl45-split.json`). One
  patent often gives several lenses, for example several embodiments.
- **The breakage seed.** It is a number from 0 to 9,999. It decides how the lens gets broken
  before the model sees it. The model's job, in fix mode, is to repair the broken lens.

A task is written as a key, `"<lens id>|fix|<breakage seed>"`. There are 94 × 10,000 = 940,000
possible keys. A run of 8 steps × 8 tasks uses 64 of them.

**The 94 lenses do not limit the number of tasks.** Each lens yields thousands of different repair
problems, so a run of tens of steps meets almost no repeated task. What the 94 lenses (50 patents)
do limit is how many kinds of lens the model learns to repair. The held-out patents measure that:
whether repairing these lenses carries over to lenses the model never trained on.

## How a lens is broken

`gym/src/optivibe_gym/perturb.py` stacks **two** changes on the lens:

1. **One structural change**, picked at random from:
   - remove an uncemented element, keeping the axial length;
   - move the stop at least a quarter of the lens away;
   - split a cemented doublet into two singlets with a small air gap;
   - merge a cemented doublet into one singlet of its first glass;
   - insert a weak stray singlet into an air gap.
2. **One more change** from the full list. That is the five changes above plus:
   - change two or three radii by 40-100 percent;
   - swap one element between crown-like and flint-like glass;
   - stretch or shrink one inner air gap by 1.5-3 times.

  The second change is never the same kind as the first.

The breakages are deliberately large, so the model has to make design decisions, not just small
touch-ups. Some changes use a random amount, such as a scale factor or a gap size. So two seeds on
the same lens can pick the same two kinds of change and differ only in how much. Those are close
variants of one problem, not repeats.

**The breakage is reproducible.** The random generator is seeded with a SHA-256 hash of
`"<lens id>|<seed>"` (`perturb.rng_for`). The same key gives the same broken lens in every
process and on every machine, with no clock or process randomness involved.

## How a run picks its tasks

`task_keys` in `trainer/scripts/smoke_grpo.py` builds the whole task list before training starts:

1. It sorts the patents and seeds a random generator with the run seed (`--seed`, default 0).
2. For each task slot, it picks a patent at random, then one of that patent's lenses at random.
   It picks by patent first so that a patent with ten near-identical lenses is not drawn ten times
   as often as one with a single lens.
3. It draws a breakage seed from 0 to 9,999 for that lens.

Two seeds are involved, and they do different jobs:

| seed | how many | what it fixes |
|---|---|---|
| run seed (`--seed`) | one per run | the order in which lenses are drawn, and every breakage seed below it |
| breakage seed | one per task | how that lens is broken |

The list is drawn in order. So a longer run with the same run seed starts with exactly the same
tasks as a shorter run, then carries on with new ones.

## Seed policy

| run | run seed | why |
|---|---|---|
| run 4 and run 5 | 0 for both | the same 64 tasks (same lenses, same breakages), so the only difference is the edge-limit scoring |
| 12-hour follow-on (if run 4 is healthy, after run 5) | 0, with more `--steps` | it resumes run 4 and continues with new draws, without repeating the first 64 |
| Runpod big run | a new random seed, picked once and recorded in the run's pin file | a fresh task order on the bigger dataset; recording the seed keeps the run reproducible and auditable |

## What keeps runs 4 and 5 comparable

- **The data is the same.** Both runs read one frozen data folder, checked against its SHA256SUMS
  before the run starts.
- **The run seed and length are the same:** seed 0, 8 steps, 8 tasks per step.
- **`--edge-limits` changes scoring only.** It is read in `scoring.py`, never in `perturb.py`. Both
  runs start from the same broken lenses and are scored differently on the model's answers.
- **The check.** After both runs, the task keys logged at each step are compared between the two
  runs. They must match exactly.

## What the model never trains on

The held-out set has 18 lenses from 6 patents: US20060285230, US4338001, US6384987, US6580568,
US7209300 and US8363333. It lives in a separate folder, `rl45-data/heldout`, which no training run
reads. No patent appears in both the training and held-out sets. Whatever the seed, these lenses
are used only to score the model before and after training.
