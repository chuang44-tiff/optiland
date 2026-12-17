# Experiment plan: optical-design RL (checklist)

Goal: a paper for an optical conference plus an open-source release of the optical RL
pipeline (gym + trainer). The claim to support: **RL teaches a small model better
engineering decisions about what to change, so its optimizer gets closer to the patent
lens, and the gain has not saturated with compute or data**, so a larger run (27B on a
cluster) is justified.

Venue and domain (owner, 2026-12-11): an optics journal (Optics Express first), on microscope
objectives, starting after runs 4/5 as the baseline. See `publication-plan.md` for the
reasoning, the hardware trade-off and the gating items (partial dispersion first).

Key point (owner): we reward the engineer's decisions, not the optimizer's. The student
uses the optimizer as its own tool; the ultimate goal is to reproduce the patent lens.
Headline metric: the gain the student's decisions give its optimizer toward the patent
lens, compared with the same optimizer on the unedited lens.
Second headline number (eval only): the converged gain from `Env.converged_score()`. It
polishes the reference, the unedited start and the model's final design for 200 iterations
under the task's limits, so optimizer time is taken out and only the decisions remain.
It costs about 1-2 min of CPU per episode: use it in held-out evals and paper tables, never
in rollouts. Run it on CPU after the GPU is released, from saved final designs.

All numbers below are on **held-out patent families** unless marked otherwise.

## Stage 0: Baseline (stock models, no training)

- [ ] Stock 9B on fix tasks: pass@1 and pass@8, malformed rate, thinking length.
- [ ] Stock 27B on the same tasks and flags (for the later A/B).
- [ ] Optimizer-only baseline per task (the no-edit fix baseline the reward already uses).
- [ ] Decision: do the 9B's setups (pass@8) clearly improve on the optimizer polishing the unedited lens?
  - Yes: go to Stage 1.
  - No: warm-start first (easier perturbations, or SFT on agy-written fix trajectories), then re-run Stage 0.

## Stage 1: Main RL run (9B, fix mode)

- [ ] Set the real-run config: `epsilon_high`, `scale_rewards`, loss type, LoRA rank (smoke default r16/alpha 32 on text
      linear layers; pilot 16 vs 32-64); record it in the run dir. Training is LoRA, not full fine-tuning (memory on
      one 96 GB card shared with vLLM). LoRA vs full fine-tuning on hard cemented-fault starts is a later ablation (cluster).
- [ ] Difficulty-weighted sampler; family-level train/test split frozen before training.
- [x] Save a checkpoint every step (`--ckpt-dir`, `--resume last`; fork c8fb1b84, 5e36a007).
- [ ] Step size: more tasks per step before more rounds per task; see `rl-step-size-and-scaling.md`.
- [ ] Swap-path policy precision (owner 2026-12-11: after run 4): swap merges the LoRA into bf16 weights for vLLM, and after
      run 3's 2 steps the merge rounding was ~3.7x the learned change (design.md in audits/2026-12-11-split-gen). Switch
      swap to runtime LoRA in vLLM, as the server path does. Run 4 stays as is.
- [ ] Step sizing on the pod: fill the vLLM servers (episodes per step) without lengthening the step, then as many steps as
      the budget allows; freeze the held-out split by patent first (the pool is small, so watch for memorising lenses).
- [ ] Track cap (owner 2026-12-11): run 4 trains at 1.10x the patent track (`track_frac`), with `track_ratio` and
      `baseline_track_ratio` logged per turn. If run 4 keeps hitting 1.10, reduce it. 1.10 may be loose for long
      lenses (the owner's view), so consider a size-aware cap such as min(1.10 x track, track + a fixed length).
      Afterwards, re-polish run 4's saved designs with no cap on CPU and compare the success rate and lens growth.
- [ ] Log the collapse monitors: reward std per group, entropy, gradient-norm spikes, template drift.
- [ ] Track per-family scores, not only the mean.
- [ ] 3 seeds.

### Standing gate before ANY training run (owner, first-hand, 2026-12-14)

No training run (single card or 4x H200) until the owner has looked at PNGs of:
1. **every ground-truth lens**: the stabilised patent rows, so they can judge the integrity of the GT;
2. **every seed**: each broken lens after the gym optimizer (the seed bench), so they can inspect the breakages.
Owner's rule for gym and optiland work: "show me (human) png". The gym session makes the GT contact sheets per lens
class once stabilise (real ray aiming, floating stop, objectives reversed) is settled and the data is regenerated;
llmtrainer supplies the seed-bench rows and their PNGs from the regenerated data. New data = new sheets = a new look.
Sheet format (agreed with the gym session 12-14; one shared drawing function from the gym, called by both sides):
one PNG per class, pages of at most 12 lenses (4 x 3), 80 dpi; optiland `Optic.draw` with real aiming, fields
0/0.7/1.0, 3 rays per field, clear-rim dots (v = 0.7) and the stop plane marked; a two-line title per lens (id, class,
stop source; WFE at v = 0.7, minimum glass/air edge and centre air, MTF10 axis and 0.7 field, kept/dropped and why).
GT cell: as printed | stabilised. Seed cell: GT | broken | reoptimized, same axis limits within a cell. Problem rows
first. Names `<gt|seed>-<class>-p<page>.png`.

### Run 5 stopped (owner 2026-12-12 21:57)

Stopped during step 5, at 21:58. Checkpoints 1-4 are kept in /media/linuxmachine/Dataset1/optivibe-ckpt/rl5-20261212/,
and the GPU was released at 21:59. Reason: with `--edge-limits` (first used in run 5), the edge-thickness operands make
the gym's 20-iteration polish diverge on lenses whose printed rims fail the limit. The rims are measured at an
unvignetted full-field rim, and optimize() keeps the last iterate rather than the best one, so references and tries
on those lenses were scored through a broken polish (gym session diagnosis, 12-12). Run 4 had edge limits off.
Owner: no training before Monday, when they set proper vignetting in OptiLand with the gym session. Steps 1-4 stay as
a record (all healthy: no crash or OOM, entropy 0.63-0.66). The optimizer monitor's data is saved beside the run log
(optmon.jsonl, optmon.py).

### What run 5 must answer (owner 2026-12-12)

Run 5 runs longer than 8 steps if its first 8 are clean (extension to Mon 12-14 05:40, up to 24 steps). By its end we
should know:
1. **Does RL work here, in ballpark?** Reward, round-1 score and held-out score trending up, not flat or collapsing.
2. **Which knobs matter:** tasks per step, tries per task, rounds, token caps, learning rate.
3. **Can one card do it?** Whether a week-long run on the single 96 GB GPU is stable (memory, crashes, resume) and
   worth it, since a cluster is not affordable now.

### Questions to answer when run 5 ends (owner 2026-12-12)

**Optimizer quality (owner's priority).** The model only decides edits; a 20-iteration damped-least-squares polish
(`opt_iters=20`, merit = RMS wavefront at the field points) does the numbers. If the polish is weak, the reward
measures the optimizer as much as the model.
1. **Is one polish converged?** Re-polish a sample of final designs with the evaluation-only chained polish
   (`converged_score`): how much score is left on the table after 20 iterations? If a lot, rewards are noisy because
   the polish stops early, and longer polishing may matter more than any RL knob.
2. **Does the polish damage good lenses?** The reference is the patent lens after the same polish. Across the 23
   run-5 tasks seen so far its RMS wavefront has a median of 3.7 waves; only 5 are under 1 wave and 8 are over 5
   (one at 191). Check the raw patent before and after polish: is the patent itself that poor at d-line over the
   full field, or does the polish (or the merit) push it somewhere worse?
3. **Model vs optimizer alone.** The reward already compares with the broken lens polished with no edits. How often
   does the optimizer alone get most of the way, and how much do the model's edits add on top?
4. **Independent check.** Take 5-10 final designs and polish them in OpticStudio (the owner's licence, one seat):
   does a professional optimizer agree on which designs are better? This is the outside oracle the paper needs.
5. **Cost.** Time per polish and failed polishes per step (the GPU sits idle while the CPU polishes; see the
   utilization dips).

**Did RL work?**
6. Reward per step with a trend line, and the same per lens family. Held-out lenses before vs after (checkpoint 0
   vs last).
7. Round-1 score per step (the target) and the pivot signal (round 2->3 change; best design in the last round).
8. Malformed-edit rate per step: the first thing that should fall if the model learns the gym's format.

**Which knobs.**
9. Groups with no spread per step; tries cut at the token caps; thinking length per step (does it grow or shrink?).
10. Which breakage kinds the model fixes and which it never does (remove element, move stop, split doublet...).
11. The two broken references (ref_total 0: US4099850-ex2, US4241983-ex1): fix or drop before run 6.

**One card for a week?**
12. Host and GPU memory over the whole run, step time drift, any crash or resume.

### Before run 6: bench Qwen3.5-4B (owner 2026-12-12)

Two questions:
1. **Can 4B do the gym at all?** Run the untrained 4B on the same tasks as run 5's first step(s), 6 tries each, and compare
   with the untrained 9B: malformed rate, share of positive tries, mean reward, groups with spread. A model that
   mostly writes malformed edits or never beats the broken lens gives GRPO nothing to learn from.
2. **Should we move to 4B to train faster?** Measure step time and memory at the same settings. If 4B learns at all, a
   faster loop means more experiments for the paper on this one card. The owner's worry: a smaller model may not hold
   enough optics knowledge to start from. The bench answers that before any training run is spent on it.

**Run 6 gym change (owner 2026-12-12): optimize each patent before breaking it.** Patent writers often detune a
prescription on purpose so it cannot be copied one to one, so the as-printed lens is not an optimum. Today the gym
breaks the as-printed lens and scores against it after one 20-iteration polish (US4690517-ex1: 9.5 waves as printed,
4.3 after one polish, 3.0 converged). Change: polish each patent to convergence under the gym's merit (stop, focus,
EFL and limits held), use that as the reference AND as the lens that is broken, and keep the as-printed lens and the
drift on record. Sent to the gym session (optilandGYM) 12-12.

**How to read runs 4 and 5 (owner 2026-12-12).** Their reward compares the model's design with the broken lens
polished the same way with no edits (the no-edit baseline): that comparison stands, since both sides get the same
optimizer. They must NOT be compared with the raw (as-printed) patent: the gym's one polish makes 9 of the first 15
patents worse than printed (optmon, e.g. US4241983-ex1 0.07 -> 34.8 waves), so a polished design will look worse than
the printed patent for reasons that are the optimizer's, not the model's. Comparisons with the patent wait for run 6's
monotonic stabilise (never worse than printed; gym session plan, 12-12).

### Run 6 options (decide from run 5 and the 4B bench)

- More lenses per step (agy research, `research/group-size-research-agy.md`: 16 x 6 suggested for the H200 run).
- 2 rounds instead of 3, if run 5 keeps showing round 3 adding nothing (see the rounds decision below).

### Run 6 = microscope objectives, "add one element" (owner 2026-12-15, SUPERSEDES the camera plan below)

The owner narrowed run 6 to prove one point before a bigger task: one design decision, likely fewer steps than
learning every kind of breakage. The camera set and its multi-kind schedule move to the later, bigger run; the
machinery built for it carries over (polish fixes, task-start cache, baseline floor, 1% gain threshold, hang drop).

- **Data:** the 85 microscope objectives (35 patents; 60 immersion, 25 dry; mostly 16-19 elements), held out by
  patent. Re-stabilised on the new gym code (objective flip, external stop), and their reference times measured.
- **Breakage:** remove ONE element, chosen at random; any element is fair (owner). A singlet is removed; one
  element of a cemented doublet leaves a singlet; one of a cemented triplet leaves a doublet. One breakage only.
- **The model's move:** add ONE element: a singlet in an air gap, or cemented onto a singlet (making a doublet) or
  onto a doublet (making a triplet). It chooses where and the glass (nd/vd) and a starting shape; the optimizer
  then polishes. Any other edit is rejected. **3 rounds** per try, report after each; aim for round 1.
- **What the model sees each round:** the brief (NA, EFL, field number, immersion/dry, tube lens); a per-surface
  third-order (Seidel) table; real-ray angle of incidence of the marginal and chief ray on every surface, at three
  fields (axis, 0.7, 1.0). The system prompt and all task text are drafted by agy, and say exactly what the model
  may do: add one element, as a singlet, or cemented to make a doublet or a triplet.
- **Reward:** unchanged rules: gap to the patent closed vs the no-edit baseline (broken objective polished), with
  the baseline floor and the 1% threshold. Log the reward by the removed element's position and type.
- **Tiered reward (owner 2026-12-15).** Scored on the final design; each tier includes the ones below it:
  - none: no gain over the baseline -> the gap-closed score as now (0 or negative);
  - **Low:** performed better (gap closed > 1%) -> the gap-closed score;
  - **Mid:** Low AND the EXACT location of the removed element (a singlet in the same air gap; or cemented to the
    same neighbour element on the same side) -> gap-closed + 0.25;
  - **High:** Mid AND the right glass -> gap-closed + 0.5.
  The gap-closed score stays inside every tier, so tries within a tier still differ (GRPO signal), and a bonus
  needs a real improvement first. The trainer clip rises from 1.2 to 1.5. Log every try's tier.
  **Glass match:** the owner's key is the dispersion region of the glass map (crown vs flint, gated much closer).
  **Decided (owner 2026-12-15): the SCHOTT Abbe-diagram areas.** Match = the inserted glass lands in the same area
  of SCHOTT's nd-vd diagram as the removed glass (19 areas, traced from SCHOTT's June 2025 PDF:
  `artifacts/schott_abbe_areas.json`, map `artifacts/glass-map-schott-areas-traced.png`). A glass outside every
  drawn area takes the nearest area. **Generous on lines (owner: "ball park right"):** a glass within 0.5 vd or
  0.005 nd of a boundary belongs to every area it touches, and it matches if any of them matches. The SCHOTT data
  only scores the reward; it is never shown to the model.
- **Order (owner):** the gym session finishes its current work first (polish fixes, camera re-stabilise, the
  stabilise settle rule), then pivots; the objective work is a small subset of it. Training waits.
- **Polish cap (owner 12-16):** stabilise and task-start polishes both run the settle rule (10-cycle rounds, stop
  when a round improves < 1e-3 relative, 15-min hang guard) with a 500-cycle cap (was 50 for task starts, 160 for
  stabilise). Converged starts still stop early; the in-episode optimizer is unchanged (gym 86625900).
- **Schedule:** balanced by patent (every patent once per round), lenses cycled within a patent, the removed
  element drawn at random. Steps: decided from the patent count once the set is frozen.
- Still behind the standing PNG gate: GT sheets of the 85 objectives and seed sheets with the removed element marked.
- **One element per answer, everywhere (owner 2026-12-16).** The prompt says exactly one element, and the SAME
  wording is used in training, in the two-step test and in the Claude sidecar. The gym enforces it: an answer that
  adds more than one element is rejected and scores as a failed try. The prompt never says an element was removed
  ("add one element to improve this design", not "restore the missing one"), so it fits a build-up as well as a
  repair, and the model reads the tables instead of hunting for a gap.
- **Two-step test, run-6 evaluation only, no training change (owner 2026-12-16).** Purpose: check that the add-one
  skill builds a lens up by repeated calls, where in-progress lenses look further from finished than the training
  starts. Held-out objectives only. Remove TWO elements; the model adds one, the optimizer polishes, the model sees the
  new tables and adds another. Report after each step: gap closed (vs the two-removed lens polished with no edits),
  and whether each pick matches EITHER missing location, and the glass area of the one it matches. Same prompt, same
  3 rounds per step. If repeated calls fail, run 6b trains on 2-missing starts with still one element added per
  answer (location matches either missing element; reward = share of the gap closed).
- **Audit gate before run 6 (owner 2026-12-16).** After the objectives work lands and before any GPU time:
  1. **agy deep audit of the gym and trainer code**, out of family. Scope: breakage and add-one move, location and
     glass matching, tiered reward and clip, Seidel/AOI tables, task-start build and cache, hang drop, schedule,
     held-out split and aliases. agy runs in a scratch dir; `git status --porcelain` before and after.
  2. **Fable reviewer as an optical engineer, on the gym.** Does the physics hold: Seidel sums and signs, marginal and
     chief ray AOI at the three fields, objective orientation and stop, immersion, element removal and insertion
     (cemented vs air), glass-area match, polish merit and limits, whether a "right" answer is really right.
  Findings go to the owner; fixes go through the gym session's brief/audit loop. Then the PNG gate, then training.
- **Rule baselines and every evaluation arm:** see "Run 6 evaluation arms" below (owner 2026-12-16).
- **Publication evaluation (owner 2026-12-16, tentative).** Claude Code drives an end-to-end OptiVibe objective
  design with the 9B as a sidecar advisor ("where should I spend my element budget"). Three arms on the same held-out
  briefs and element budget: Claude alone; Claude + stock 9B advisor; Claude + trained 9B advisor. Several trials
  per brief. Claude drives only at inference; nothing it writes becomes training data.

### Run 6 evaluation arms (owner 2026-12-16)

All arms run on the same held-out objectives, with the same legal sites (every air gap -> singlet; either face of
a singlet -> doublet; either outer face of a doublet -> triplet; never onto a triplet), the same default start (weak
element, about 10% of system power, neutral bending), the same polish and the same tiered reward. The test set is
never used to choose a training checkpoint.

**A. Run-6 evaluation (the core result)**

| # | Arm | Where it puts the element | Glass | Tries per lens | Trained? | Cost | What it answers |
|---|---|---|---|---|---|---|---|
| A0 | Optimizer only | Nothing added; broken lens polished | n/a | 1 polish | n/a | cheap (already computed) | The zero line: reward is gap closed beyond this |
| A1 | Untrained Qwen 9B | Own pick from the brief + Seidel table + AOI table | own nd/vd | 3 rounds | no | GPU, short | The base model before training |
| A2 | Trained Qwen 9B (run 6) | Same inputs and prompt as A1 | own nd/vd | 3 rounds | yes (RL) | GPU | The result |
| R2 | Seidel rule | Hot surface = largest contributor to the largest Seidel total; site by the rule below | glass table | top 3 surfaces | no | CPU, 3 polishes | Does the model read the Seidel table better than a designer's first-order reflex? |
| R3 | AOI rule | Hot surface = steepest marginal or chief ray at axis, 0.7 or 1.0 field; site by the rule below | glass table | top 3 surfaces | no | CPU, 3 polishes | Does the model beat "split the hardest-working surface"? |
| R4 | N-BK7 location sweep | Every legal site | N-BK7, weak positive start (polish may flip it) | every site (about 30-60 polishes) | no | CPU, slow | Is the model just a location search? Report its polish count against the model's 3 |

**Site rule for R2 and R3 (approved 12-16).** From the hot surface:
- dominant aberration is axial or lateral colour -> cement onto the element that owns the hot surface (singlet ->
  doublet, doublet -> triplet; if it is already a triplet, a singlet in the adjacent gap);
- anything else (spherical, coma, Petzval, astigmatism, distortion) -> a singlet in the air gap the hot surface faces.
Picks 2 and 3: the next-worst surfaces through the same steps, skipping sites already used.

**Glass table for R2 and R3.** Each area resolves to the glass used most in that area across the TRAINING objectives.

| Dominant aberration | Power sign | SCHOTT area |
|---|---|---|
| Axial or lateral colour | positive; a cemented element takes the opposite sign to its neighbour | FK/PK; SF if negative |
| Spherical or coma | positive | LAK/LASF |
| Petzval | negative | K/BK |
| Astigmatism or distortion | positive | BK/K |

**B. Two-step build-up test (evaluation only).** Remove 2 elements; add one, polish, re-read the tables, add another.
Runs for A1, A2, R2, R3. R4: optional (about 30-60 polishes per step), owner's call pending. Scored after each step:
gap closed against the two-removed lens polished with no edits; whether the pick matches either missing location;
the glass area of the one it matches.

**C. Publication comparison (tentative).** Claude Code drives OptiVibe end to end on the same held-out briefs and
element budget, several trials per brief: C1 Claude alone; C2 Claude + untrained 9B sidecar; C3 Claude + trained 9B
sidecar. Claude drives only at inference; nothing it writes becomes training data.

**Reported for every arm:** gap-closed distribution; tier counts (none / low / location / location + glass);
location hit rate; glass-area hit rate; polishes and wall-clock; seeds.

### Run 6 data and schedule (owner 2026-12-15) -- camera plan, superseded; kept for the later bigger run

- **Decided (owner 2026-12-15): insert_element is no longer a breakage kind** for the camera run. Adding an element
  only gives the polish more freedom, so it is a weak break (telephoto check: polished back to 2.3 waves vs the
  patent's 1.6, score 0.90). Structural kinds left: remove element, move stop, split doublet, merge doublet. The gym
  drops it from `perturb.STRUCTURAL`; the trainer's schedule reads that list, so it follows with no change.

- **Camera only** (owner): the rl45 set, 94 train + 18 held-out, same split by patent, every row re-stabilised on the
  new gym code (floating stop, real ray aiming, stop source order). The 19 rows with no stated or drawn stop may be
  dropped after the owner's PNG review. Purpose: confirm the reward works before adding classes.
- **Balanced task schedule** (replaces pure random draws): shuffled rounds over the patents, every patent once per
  round before any repeats; within a patent, cycle its lenses. The structural breakage kind rotates per patent across
  rounds (only kinds that apply to that lens); the second change and the amounts stay random. Needs a forced-kind
  option in the gym's perturb (gym session) and a new `task_keys` (trainer).
- **Length: 13 steps** (8 tasks/step, about 2 patent rounds, ~1 day on one card). **If it runs well, 13 more**
  (owner): the list is prefix-stable, so the extension continues into rounds 3-4 with the next breakage kinds.
- **Are two breakages too hard? (owner question).** Run 5 (old scoring, 32 groups): 22 groups had at least one
  try better than the no-edit baseline; only 3 had all 6 tries equal, and all 3 started from a broken lens that
  rays could not trace (start_total -1.0), not from a hard repair. By first kind, positive tries: merge 14/36,
  insert 14/36, move stop 12/42, remove 11/48, split 5/30 (split is the hardest). Keep two changes; log reward per
  kind; decide on a redraw rule for untraceable broken lenses (owner).
- **Decided (owner 2026-12-15): ONE breakage per lens, not two.** After looking at PNGs of two-breakage lenses the
  owner judged them too much to recover ("I cannot recover those"). Each task now breaks only the scheduled structural
  kind (`build_task_cache.py --n-changes 1`, the default; recorded in plan.json and guarded on resume). The radii,
  glass and air-gap changes no longer appear as breakages; the optimizer largely undoes those anyway.
- **Decided (owner 2026-12-15): stabilise every broken lens before the model sees it, and redraw untraceable ones.**
  Per task: break -> run the gym optimizer (optimize-mode stabilise) on the broken lens -> if rays still cannot be
  traced, redraw the breakage seed -> hand the stabilised broken lens to the model. The model then starts where the
  optimizer gets stuck, so its reward measures design decisions, not gains the optimizer would make anyway; the
  no-edit baseline is that same stabilised lens. The task list is fixed in advance, so all tasks are precomputed
  offline on CPU (once per task, not per try) into a frozen, checksummed task cache. That cache is also what the
  seed PNG sheets show (GT | broken | stabilised), so the owner inspects the exact starting lenses the model gets.
- **Reward rules for run 6 (owner 2026-12-15, gym brief amendments 2-3):**
  - baseline = max(start_total, the start re-polished as often as the model's design), both logged, so optimizer
    drift alone never earns reward;
  - each starting lens is polished to its local minimum (stop until a round gains < 1e-3 relative; owner 12-15, was 1e-4), and the entry
    records whether it converged;
  - a gain counts only when the fraction of the gap closed exceeds 0.01; losses are not thresholded; each try logs
    raw closed, the threshold and whether it counted. The threshold lives in the env; the trainer clip [-1, 1.2]
    is unchanged. Watch: tries under the threshold tie, so check the zero-variance group rate.

### H200 run plan (owner 2026-12-15)

Still behind the standing PNG gate, and the pod is created only on the owner's go with the live price shown
(4x H200 SXM secure read 2026-12-15: $5.29/GPU/h, $21.16/h for 4).

- **Card: 4x H200 SXM**, chosen over RTX PRO 6000 ($2.69/GPU/h). The PRO 6000 has about 2.5x less memory
  bandwidth, uses PCIe with no NVLink, and has 96 vs 141 GB. Our step is mostly generation (about 73% in run 5),
  which is bandwidth-bound, so the hourly saving would likely be lost per step.
- **Shape: 16 lenses x 6 tries x 3 rounds** = 96 tries per step, up to 288 LLM calls and 288 optimizer calls
  (run 5: 8 x 6 x 3). Pilot first, per agy's research: 12 x 8, then check that 6 tries rank like 8. If not, use 16 x 8.
- **Layout, stage A first: colocated on all 4 cards, TP=1 (data parallel 4).** Each card runs its own vLLM engine and
  trainer copy, as in run 5. A 9B model in bf16 (about 18 GB) fits one H200 with room for the KV cache, so TP=4 would
  only add per-layer all-reduce traffic and cut throughput. TP=2 is worth a test only if the long-try tail dominates
  the step, since TP lowers the per-token latency of a single long try. For 27B, TP=2 becomes the default.
- **Then stage C, if the pilot shows large straggler idle:** split + async (AsyncGRPOTrainer), 3 vLLM cards + 1 trainer
  card, rollouts one step stale. A split without async (stage B) is worse than A and is skipped.
- **CPU:** the gym optimizer runs on the CPU. Check the pod's vCPU count against run 5's per-call cost before booking.

### Run 6: things to try (after runs 4 and 5)

Runs 4 and 5 stay identical except `--edge-limits`, so these wait for run 6.

- [x] **Edit rounds: decided 2026-12-12 (owner): keep 3 rounds**, for run 6 and the H200 run. Raise the cap only if the
      model learns to pivot, i.e. a later round improves on an earlier one more often than it damages it.
      **The aim is round 1:** a good designer gets the repair right in the first move, and rounds 2-3 are a safety net.
      Measured before deciding (runs 4 and 5 step 1, 192 tries): nearly all tries used all 3 rounds; the round 1->2 and
      2->3 changes had a median of about 0; round 3 was worse than round 2 in 42 of 75 tries; the best round was split
      about evenly between 1, 2 and 3. The untrained model does not yet use the feedback.
      **Track per step:** (1) the round-1 score (the main target); (2) the round 2->3 change and the share of tries
      whose best design is in the last round (the pivot signal). Cost note kept: every round adds the report and the
      model's thinking to the same 81,920-token budget.
- [ ] **Runtime LoRA swap, retested** (`--swap lora`). The 2026-12-11 22:00 gate could not tell lora from merged: every
      vLLM-vs-policy difference sat at the ~0.017 nats floor, because the gate's adapter was barely trained. Retest with run
      4's trained checkpoint before switching.

## Stage 2: Evidence that RL works and would scale

- [ ] **Learning curve:** held-out gap closed vs GPU-hours, from the saved checkpoints;
      optimizer-only as a flat line; train-set curve on the same axes. Shows whether it
      is still rising at the end of budget.
- [ ] **pass@k:** pass@1 *and* pass@8 before vs after RL. pass@8 rising = new capability
      (strongest scaling argument); only pass@1 rising = sharpening.
- [ ] **Data scaling:** train on 25% / 50% / 100% of training families, same held-out set.
- [ ] **Difficulty:** gain over the optimizer vs perturbation size (surfaces broken, magnitude).
- [ ] **Model size (optional on one GPU):** a smaller sibling with the same recipe, if time allows.
- [ ] Error bars from seeds on every curve; no claims smaller than the seed spread.

## Stage 3: Comparisons and ablations

Framing (owner): the optimizer is the shared tool, not the competitor. What is compared
is the judgment of what to set up and change before the same optimizer polishes it.

- [ ] Arms on matched tasks and budget, every arm followed by the same optimizer:
  - [ ] optimizer alone on the unedited lens (sanity check, not the headline);
  - [ ] random valid edits (floor);
  - [ ] rule-of-thumb edits: split the strongest element, achromatizing glass pair,
        move the stop toward symmetry (the "handbook engineer" baseline);
  - [ ] retrieval + optimizer;
  - [ ] LensDesigner-style prompted agent rebuilt on optiland;
  - [ ] stock 9B; RL 9B.
- [ ] Headline: RL 9B vs rule-of-thumb edits on held-out families.
- [ ] Reasoning analysis from the logged answer heads and env reports: does the stated
      diagnosis match the measured report, does the edit target it, does the gain land
      where predicted? Count agreement before vs after RL; a few annotated traces.
- [ ] Later (design-mode work, after a good checkpoint): edit ops for "what to optimize",
      e.g. FREEZE R<i>, field weighting, constraints.
- [ ] Reward ablation: three-level vs continuous gap reward (SAFTAC question).
- [ ] Forgetting check: general reasoning / tool-calling probe before vs after RL.
- [ ] Contamination and provenance notes (patent sources; agy-written prompts; no Claude text in training data).

## Stage 4: Scale-up to 27B (cluster)

- [ ] Expand the training set (more patents, systems beyond microscope objectives).
- [ ] Package the pipeline for a cluster run (images, configs, data manifest).
- [ ] Argument for 27B: the stock 27B's tool calling is already strong (tested); RL adds
      the optical-design judgment. Same recipe as the 9B, with the 9B curves as the case for it.
- [ ] Re-run Stage 2 curves at 27B where budget allows.
- [ ] Shelved, cluster only (owner, 2026-12-10): "engineer + technician" mode. Qwen gives
      optimizer setup in plain language (what to vary or freeze, field weights, iterations);
      a coding agent (opencode on a different Qwen model) writes and runs the optiland Python.
      Reward stays on Qwen's judgment, scored by the gym's fixed score, so Python writing is
      never rewarded. Long-horizon task (about a 30-minute free session per episode). Needs
      3 models served at once (policy, coder, coder's backend), so not on the one-GPU box.
      Open points: translator read-back to Qwen, translator failures logged apart from bad
      decisions, frozen translator for consistent noise.

## Stage 5: A/B design challenge

- [ ] Fix the challenge set: held-out briefs/broken lenses, written before either model trains on them.
- [ ] Two models head to head (e.g. stock 27B vs RL 27B, or RL 9B vs RL 27B), matched
      tool budget and optimizer budget, blind scoring by the gym scorer.
- [ ] Tool-calling transfer: run the RL checkpoint through the real OptiVibe MCP on a
      handful of lenses (adapter or short SFT on the tool schema if needed).

## Stage 6: Release and paper

- [ ] Open-source gym + trainer: README, install, one-command reproduce of a small run.
- [ ] Release checkpoints and eval logs if licensing allows.
- [ ] Figures: learning curve, pass@k bars, data-scaling, difficulty, A/B table.
- [ ] Wording: "has not saturated", no power-law extrapolation from 3–4 points.
