# Plan (2026-12-10)

## 1. Goal

Teach a local 27B Qwen model (served by vLLM) lens-design knowledge that transfers to Zemax and CODE V through MCP tools. The model outputs a tool-neutral prescription table, never optiland code. optiland is only the scorer.

## 2. Data pipeline

- Patent JSONL: one row per embodiment, one folder per lens class (17 classes incl. zoom).
- Pilot: 11 microscope rows (7 dry, 3 immersion, 1 tube lens). All load; printed EFL matches to <= 9e-4.
- Gaps: no stop stated anywhere, no semi-diameters, no wavelengths, conjugate (infinity vs finite) unclear on some rows. 3 rows look wrong (15-47 waves).
- Ruling (owner, relayed via the training session): first stabilise each patent lens in optiland. Fix setup only: stop from agy cross-checked by the gym's stop scan, conjugate/tube lens, wavelengths, semi-diameters. Never re-optimize the patent lens. Save it. Then apply the 2-wave quality gate (approved).
- Stabilise CLI: not built.

## 3. Task types (owner, relayed via the training session)

- DESIGN: design from a spec. Reward = final score + 0.1 x improvement since round 1 - 0.02 per extra round.
- FIX: the env breaks the patent lens (seeded, big changes incl. remove element and move stop; logged). Reward = fraction of the gap closed between a no-edit baseline and the patent lens, minus round cost.
- No-edit baseline = the broken start optimized as many times as the model's design was (approved for fix mode).
- Edits that change nothing are malformed.
- Trainer clips reward to [-1, 1.2].
- Dashboard shows design score and engineering score separately.
- Design/fix mix: about 50/50 is a suggestion, not ruled.

## 4. Round format and edit grammar (owner, relayed via the training session)

- Design: round 1 is a full JSON table. Then up to max_edit_rounds=5 edit rounds (10 possible on rented hardware).
- Fix: edit rounds only.
- K=3 edit points per round. INSERT ELEMENT, REMOVE ELEMENT, MOVE STOP cost 2. SET R/T and GLASS cost 1. (Config: max_edit_cost=3.)
- Edits apply to the optimized result of the previous round, which the report shows.
- DONE ends early.
- The exact edit text grammar is defined in `gym/src/optivibe_gym/edits.py` and the model-facing wording in `phrases.json` (agy writes it). Not restated here.

## 5. Scoring and reward

After each round the design gets a short optimization: 20 trf iterations, holding EFL. Then:

total = 0.25 structure + 0.20 principles + 0.45 performance + EFL gate penalty

- Weights sum to 0.90 until the sensitivity term (low weight) exists. Not built.
- Performance = RMS wavefront relative to the patent lens (owner, relayed).
- Form and performance weighted equally (owner, direct).
- Sensitivity: low weight, uncapped, scored only when the patent lens is a valid reference (owner, direct).
- EFL is held during optimization (efl_weight=10 per 0.1% EFL error). The gate penalty starts when EFL is more than 2% off target (efl_tol=0.02) and reaches -1 at 4%.
- Reward formulas: see section 3. Round cost default 0.02; improvement bonus default 0.1.
- Smoke-only speed cuts (owner, relayed): vary radii and air gaps only; fewer rays while optimizing (`ScoreConfig.smoke()`). Full settings for the big run.

## 6. Optimization budget and measured timings

Measured 2026-12-10, one core, Ryzen 5900X:
- About 0.5 s/iteration for a 6-element Double Gauss (18 variables).
- About 1.9 s/iteration for a roughly 10-element objective (43 variables).
- So about 10-40 s per short optimization.
- About 5-17 min engine time per GRPO step of 64 episodes x 5 rounds on 12 cores. Roughly double with no-edit baselines.
- The trainer pipelines env work behind generation.
- Timeout per optimization: opt_timeout_s=120.

## 7. Hardware plan (owner, relayed via the training session)

- Smoke test on this box (one GPU).
- Real RL on rented hardware (RunPod mentioned). RL runs at night.
- The gym is pip-installable on any Linux box; data path via `PATENT_GYM_DATA`.
- Optimization is single-threaded; one worker per core.
- Stack: GRPO with TRL 1.19.0, LoRA via peft 0.22.0, vLLM 0.33.0.
- Rented-hardware spec and budget: not stated. Open item.

## 8. Roles

- "optilandGYM" session (this repo's gym author): builds `gym/`.
- "llmtrainer" session: builds `trainer/` (GRPO, TRL, LoRA, vLLM).
- Windows "LLMTraining" session and "science officer" session: supply patent data.
- agy (another agent): places aperture stops from chief-ray drawings; writes ALL model-facing wording (`phrases.json`). Owner rule: no Claude-written prose is shown to the trained model.
- Git (owner, relayed): each session commits only its own folders; nobody pushes until the owner says.
- Owner: rules on open questions (see STATUS.md).
