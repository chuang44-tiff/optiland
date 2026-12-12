# RL for lens design, compared with RL for coding and computer use

A positioning note (2026-12-12), for collaborators and for the paper's introduction.

**Inspiration.** The project's framing came from a YouTube video on reinforcement learning for computer use that the
owner watched. That line of work trains a model to act in an environment and scores the result with a checkable
reward. This project applies the same idea to optical design. (For the paper, cite primary computer-use and coding
RL papers, not the video.)

## The short version

Structurally, this is agentic RL, like coding and computer-use RL. A model acts, an environment responds, and a
reward that does not depend on a human judge scores the outcome. The methods carry over. What is new is the
domain, the reward, and the shape of the episodes.

| | Coding RL | Computer-use RL | This project |
|---|---|---|---|
| Task source | real repositories, often with injected bugs | websites and apps, scripted goals | patent lenses with injected breakages |
| What the model does | edits code, runs tests | clicks and types, many small steps | edits the lens prescription, reads a ray-trace report |
| Turns | many short tool calls | dozens to hundreds of actions | few turns (3), each with long thinking |
| Reward | mostly pass/fail unit tests | mostly task done or not | a continuous score: form, performance, design principles |
| Who finishes the job | the model alone | the model alone | the model decides, then an optimizer polishes |
| Cost of one check | seconds | seconds | about a minute of CPU (optimizer polish) |

## What is the same

- **Tasks are made by breaking good examples.** Coding work injects bugs into working repositories; we break patent
  lenses (remove an element, move the stop, split a doublet...). That is why 94 lenses give thousands of distinct
  tasks. See `../task-sampling.md`.
- **Reward hacking is the main risk.** Code models learn to game weak tests. A lens model could game the merit
  function, for example by stretching the lens. The track-length cap and the glass-map rule play the role that
  hardened tests play in coding.
- **The held-out set is split by source:** by repository in coding, by patent here.

## What is different

1. **A graded reward, not pass/fail.** "Better" has many levels and several criteria that trade off against each
   other, as in real design. GRPO compares the 6 attempts on each task, so a graded score gives it a signal even when
   no attempt is perfect. The cost is noise: two designs a designer would rate equally can score differently, and
   the weighting of the criteria shapes what the model learns.
2. **We reward the decision, not the whole execution.** The optimizer does the fine numerical work. The model is
   scored on whether its structural choices let the optimizer get closer to the patent lens. Coding agents have no
   such polishing partner.
3. **The reasoning is about physics:** aberrations, glass choice, power distribution. The base model knows this only
   partly, so each turn needs long thinking. A coding agent thinks briefly and calls tools often; this model thinks
   for 7-60k tokens and then acts once per turn. That shape, not the number of turns, is what drives memory use in
   training (run 4, 2026-12-11).
4. **Real data is scarce.** Coding has millions of repositories; lens design has a few thousand good patents. The
   breakage generator and a clean held-out split matter more here.

## Why pass/fail is not an option, and what to report instead

Owner's view (2026-12-12): a pass/fail reward such as "the model reproduced the patent lens" is not realistic. A
model is unlikely ever to match a patent prescription exactly. It might get within some range, but we are not
confident even of that. So training keeps the continuous score.

For reporting, a **threshold metric** can sit beside the continuous score without changing training. An example is
the share of held-out tasks where the model's polished design comes within a set margin of the patent's score. That
gives readers a pass-rate-like number. The margin must be fixed before the held-out evaluation, not chosen
afterwards.

**Noise to measure before the paper:**
- how much the score varies when the same design is polished and scored twice (is the optimizer deterministic?);
- how much it varies across the 6 attempts on one task versus across tasks;
- whether the step-to-step reward changes in runs 4 and 5 are larger than that noise.

## Consequence for scope

Because the domain is harder than code (scarce data, graded noisy reward, physics reasoning), the paper narrows to
one lens family: **microscope objectives**. Their form is known, they are mostly spherical, glass choice matters and
the field is small. See `../publication-plan.md`.
