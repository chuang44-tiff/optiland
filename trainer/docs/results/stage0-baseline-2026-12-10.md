# Stage 0 baseline: stock Qwen3.5-9B, fix mode (2026-12-10)

Plan: `../experiment-plan.md`, Stage 0. The question it answers: do the stock 9B's setups,
taken pass@8, clearly improve on the optimizer polishing the unedited lens?

No episode scored exactly 0.3 or 0.5, so "> 0.3" and "≥ 0.3" give the same counts here.
All numbers below were computed from `episodes.jsonl` and `summary.json` of the two runs
listed in Setup, with the Python standard library. "Reward" means the unclipped
`raw_reward` (the field `summary.json` uses) unless marked "clipped".

## 1. Summary

**Verdict: Stage 0 passes, on the uncapped run.**

- **The model's changes beat the optimizer alone on every patent.** On the uncapped run,
  13/40 episodes (32.5%) have reward > 0, which means the optimizer reached further from
  the model's edited lens than from the unedited broken lens with the same number of
  polishes. This is a per-start pass@1. Every one of the 5 patents has at least one of
  its 8 starts beaten (5/5). That is best-of-8 *different starts*, not the plan's pass@8
  (8 tries on one start), which is not measured yet.
- **Some of the gains are large.** 5/40 episodes (12.5%) close at least 30% of the gap
  to the patent reference that the optimizer alone left open; 3/40 close at least 50%. The
  best closes 69% (US3774991 and US3622227). 4 of 5 patents have at least one start
  beaten by ≥ 0.3.
- **Giving the model room to think moved the results.** Paired on the same 40 starts, the
  uncapped run beat the 12k-cap run on 21 and did worse on 15 (4 equal), as turns cut off
  by the cap fell from 45/120 (37.5%) to 3/120 (2.5%). The pipeline responds to a change
  in the policy's behaviour, which is what Stage 1 needs.

Each patent's 8 episodes also run from a clear gain to a clear loss, but those are 8
different broken starts, not 8 rollouts of one start (see 3.5 and Caveats): per patent,
some starts are fixable; whether rollouts of one start differ enough for a GRPO advantage
is not yet measured. A crude same-start number: 18/40 starts were beaten in at least one
of the two runs, against 13/40 in the uncapped run alone (a rough per-start pass@2, crude
because the two runs used different caps).

This is a pass on the best of 8 starts per patent, not on the typical episode: the median episode scores −0.04
(no traced change; see 4.2) and the mean is −1.00, pulled down by a few very large
negatives (Caveats). The 12k-token run did worse at thresholds 0, 0.3 and 0.5 (it had the single best
episode, 0.811, and the only one above 0.7), mostly because the
cap cut off 37/40 first turns before they produced an answer.

## 2. Setup

- **Model:** stock Qwen3.5-9B, no training. vLLM, bfloat16, MTP-2 speculative decoding,
  one RTX PRO 6000 (96 GB); 12 CPU optimizer workers.
- **Tasks:** fix mode, 5 patents from `~/optivibe-training/data/patent_gym_agy_stable`:
  US8422143 (retrofocus, 13 elements), US3622227 (retrofocus, 9), US3774991 (telephoto, 6),
  US3994576 (triplet, 5), US4213674 (tessar, 4). 8 samples each = 40 episodes. Sample k uses
  seed k, and the seed sets the breakage, so **each of the 8 samples of a patent starts from
  a different broken lens**. Both runs use the same 40 broken starts (paired by task and seed).
- **Breakage:** two faults per start, drawn from split_cemented, merge_doublet,
  remove_element, insert_element (a stray singlet), move_stop, swap_glass, scale_air_gap,
  scale_radii; every start has at least one structural fault.
- **Episode:** up to 3 edit rounds; 7-op edit grammar (SET R, SET T, GLASS, INSERT ELEMENT,
  REMOVE ELEMENT, MOVE STOP, CEMENT), at most 3 cost points per round. Instruction phrases
  written by agy (Gemini).
- **Optimizer:** optiland trust-region least squares, 20 iterations per polish; radii, air
  gaps and glass thicknesses vary; glass types locked; per-lens limits from the patent
  (EFL held, back focal ≥ 95%, track ≤ 105%).
- **Reward (fix mode):** fraction of the gap closed, (score of the model's last traced
  design − score of the unedited start after the same number of polishes) / (reference
  score − that baseline), minus 0.02 per round after the first. Reward > 0 means the model's
  changes let the optimizer reach further than it could alone. A round whose edits are
  rejected or whose lens does not trace leaves the previous design in place. An episode with
  no traced round scores 0 − 0.04 = −0.04. Rewards are unclipped here; the trainer clips to
  [−1, …] in training.
- **Runs:**
  1. 12k cap: `~/optivibe-training/runs/eval-stock-20261210T180644-Qwen3.5-9B/`
     (per-turn cap 12,288 tokens, episode cap 40,000).
  2. Uncapped: `~/optivibe-training/runs/eval-stock-20261210T184412-Qwen3.5-9B/`
     (per-turn cap 65,536, episode cap 81,920).
- A 27B run was started at the 12k cap and stopped before it saved anything (owner's choice
  to re-run the 9B uncapped instead). There are no 27B numbers.

## 3. Results

### 3.1 12k cap vs uncapped (40 episodes each)

| Metric | 12k cap | Uncapped |
|---|---|---|
| Reward mean (unclipped) | −0.781 | −1.001 |
| Reward median | −0.040 | −0.040 |
| Reward mean, clipped at −1 | −0.267 | −0.263 |
| Reward max | 0.811 | 0.693 |
| pass@0 (reward > 0) | 8/40 (20.0%) | 13/40 (32.5%) |
| pass@0.3 | 2/40 (5.0%) | 5/40 (12.5%) |
| pass@0.5 | 1/40 (2.5%) | 3/40 (7.5%) |
| pass@0.7 | 1/40 (2.5%) | 0/40 |
| Patents with ≥ 1 of 8 starts > 0 | 5/5 | 5/5 |
| Patents with ≥ 1 of 8 starts > 0.3 | 2/5 | 4/5 |
| Patents with ≥ 1 of 8 starts > 0.5 | 1/5 | 2/5 |
| Patents with reward spread (across starts) | 5/5 | 5/5 |
| Episodes with reward < −1 | 11/40 | 10/40 |
| Episodes with no traced round (reward −0.04) | 14/40 | 7/40 |
| Turns with thinking closed | 77/120 (64.2%) | 113/120 (94.2%) |
| Turns cut off by the per-turn cap | 45/120 (37.5%) | 3/120 (2.5%) |
| Malformed-round rate (summary.json) | 66.7% | 47.5% |
| Mean tokens per turn | 7,544 | 14,452 |

Paired by start (same task and seed), the uncapped run scored higher on 21/40, equal on 4,
lower on 15. 18/40 starts were beaten (reward > 0) in at least one of the two runs, but only
3/40 in both: which starts get fixed varies a lot from one sample to the next.

The unclipped mean is worse uncapped (−1.00 vs −0.78) only because of one episode
(US8422143 seed 6, −12.38); the clipped means are equal (−0.263 vs −0.267) and every pass
threshold except 0.7 is better uncapped.

### 3.2 Per-patent sorted rewards (unclipped, 8 episodes each, best first)

| Patent (class) | 12k cap | Uncapped |
|---|---|---|
| US8422143 (retrofocus) | 0.811, −0.009, −0.04 ×5, −1.392 | 0.498, 0.258, 0.058, −0.04 ×3, −0.085, −12.381 |
| US3622227 (retrofocus) | 0.495, −0.04 ×4, −0.068, −0.126, −2.372 | 0.692, 0.541, −0.022, −0.04 ×3, −0.768, −2.239 |
| US3774991 (telephoto) | 0.155, 0.073, −0.04, −0.640, −2.099, −2.983, −3.977, −4.269 | 0.693, 0.143, −0.384, −0.773, −1.138, −1.759, −2.084, −2.181 |
| US3994576 (triplet) | 0.010, −0.014, −0.04 ×3, −0.322, −1.156, −6.087 | 0.124, 0.095, 0.050, 0.043, −0.04, −0.552, −2.561, −6.535 |
| US4213674 (tessar) | 0.242, 0.176, 0.127, −0.017, −0.04, −1.263, −1.357, −4.602 | 0.382, 0.246, −0.124, −0.156, −0.392, −0.822, −4.221, −4.409 |

### 3.3 Per-patent best and pass counts

| Patent | 12k: best / >0 / ≥0.3 / median | Uncapped: best / >0 / ≥0.3 / median |
|---|---|---|
| US8422143 | 0.811 / 1/8 / 1/8 / −0.040 | 0.498 / 3/8 / 1/8 / −0.040 |
| US3622227 | 0.495 / 1/8 / 1/8 / −0.040 | 0.692 / 2/8 / 2/8 / −0.040 |
| US3774991 | 0.155 / 2/8 / 0/8 / −1.369 | 0.693 / 2/8 / 1/8 / −0.956 |
| US3994576 | 0.010 / 1/8 / 0/8 / −0.040 | 0.124 / 4/8 / 0/8 / 0.002 |
| US4213674 | 0.242 / 3/8 / 0/8 / −0.028 | 0.382 / 2/8 / 1/8 / −0.274 |

### 3.4 Difficulty view (both runs pooled, 16 episodes per patent)

| Patent | > 0 | > 0.3 | > 0.5 | Best | Median |
|---|---|---|---|---|---|
| US3622227 (retrofocus) | 3/16 | 3/16 | 2/16 | 0.692 | −0.040 |
| US8422143 (retrofocus) | 4/16 | 2/16 | 1/16 | 0.811 | −0.040 |
| US3774991 (telephoto) | 4/16 | 1/16 | 1/16 | 0.693 | −0.956 |
| US4213674 (tessar) | 5/16 | 1/16 | 0/16 | 0.382 | −0.140 |
| US3994576 (triplet) | 5/16 | 0/16 | 0/16 | 0.124 | −0.040 |

Ranked by how often the baseline is beaten (> 0): tessar = triplet (5/16) > US8422143 =
telephoto (4/16) > US3622227 (3/16). Ranked by best reward: US8422143 (0.811) > telephoto
(0.693) ≈ US3622227 (0.692) > tessar (0.382) > triplet (0.124). The two rankings disagree. By how often the model beats the baseline at all, the tessar and
triplet come first (5/16 each). By how much of the gap it closes, they come last: the
triplet never reaches 0.3, the tessar once. The two retrofocus lenses give the large
gains. The telephoto has one large gain and the worst median.

Difficulty follows the **start's gap** (reference score − start score, after one polish)
more than the patent. Gaps per patent's 8 starts: US3622227 0.21–1.49, US3774991
0.14–1.57, US3994576 0.07–1.90, US4213674 0.11–0.51, US8422143 0.13–1.55.

| Start gap | Starts | >0 (12k / unc) | ≥0.3 (12k / unc) | < −1 (12k / unc) |
|---|---|---|---|---|
| < 0.2 (optimizer alone nearly there) | 11 | 0 / 3 | 0 / 1 | 7 / 6 |
| 0.2 – 0.35 | 7 | 1 / 1 | 0 / 0 | 3 / 1 |
| 0.35 – 0.6 | 16 | 6 / 6 | 1 / 2 | 1 / 3 |
| ≥ 0.6 | 6 | 1 / 3 | 1 / 2 | 0 / 0 |

On small-gap starts the reward divides any loss by a small number, so a modest regression
becomes −2 to −12; on large-gap starts the large gains are available. "Hard" in this data
means a start where the optimizer alone already does well, so the model's edits have little
room to help and a lot of room to hurt.

### 3.5 What "spread" means here

The 8 episodes of a patent start from 8 different broken lenses. "5/5 patents with reward
spread" is spread across starts of the same patent, not the spread of a GRPO group, where
every rollout shares one start. What the data supports: per patent, some starts are
fixable by the stock model. Whether 8 rollouts of the *same* start show enough spread for
a GRPO advantage is not measured yet (see Next steps).

### 3.6 By fault type

Each start has **two** faults, so the table below shows association, not attribution:
an episode counts under both of its faults, and a gain may come from fixing the other one.
Fix per the gym: split_cemented by CEMENT; merge_doublet by INSERT then CEMENT;
remove_element by INSERT; insert_element (a stray singlet) by REMOVE.

| Fault | Episodes | 12k: >0 / ≥0.3 / best | Uncapped: >0 / ≥0.3 / best |
|---|---|---|---|
| split_cemented | 10 | 1 / 0 / 0.127 | 6 / 3 / 0.693 |
| merge_doublet | 13 | 2 / 1 / 0.495 | 2 / 1 / 0.382 |
| remove_element | 12 | 3 / 1 / 0.811 | 6 / 1 / 0.692 |
| insert_element (stray singlet) | 13 | 3 / 1 / 0.495 | 2 / 0 / 0.095 |
| move_stop | 11 | 2 / 0 / 0.242 | 4 / 2 / 0.541 |
| swap_glass | 8 | 3 / 0 / 0.242 | 4 / 2 / 0.693 |
| scale_air_gap | 7 | 0 / 0 / −0.040 | 1 / 1 / 0.541 |
| scale_radii | 6 | 2 / 1 / 0.811 | 1 / 0 / 0.095 |

Use of the canonical fix, counted from edit lines in `answer_head` (only the first 600
characters of each turn are logged, so these are lower bounds):

| Fault | Episodes | Used the fix, 12k | Used the fix, uncapped |
|---|---|---|---|
| split_cemented → CEMENT | 10 | 1 | 4 |
| merge_doublet → INSERT + CEMENT | 13 | 0 | 0 (INSERT alone: 1) |
| remove_element → INSERT | 12 | 0 | 1 |
| stray singlet → REMOVE | 13 | 1 | 0 |

### 3.7 Cemented faults (highlighted)

**Owner's view:** cemented breakages (a doublet split into singlets, a doublet merged
into a singlet) are "the ultimate design challenges that typically a human cannot do; if
we can do this, we're gold."

21/40 starts carry a cemented fault (10 split, 13 merge; 2 carry both). Positive episodes
on those starts, with the edits of every round (traced = the lens traced and was polished;
untraceable; rejected):

| Run | Start | Faults | Reward | Edits by round | CEMENT used in a traced round? |
|---|---|---|---|---|---|
| 12k | US3622227 s5 | stray singlet + merge | 0.495 | R1 empty; R2 traced: MOVE STOP 16, SET R1 2.0; R3 empty | no |
| 12k | US4213674 s4 | split + remove | 0.127 | R1 traced: MOVE STOP 3, SET R1 0.40; R2 traced: CEMENT 4, SET R1 0.9; R3 empty | yes (split) |
| 12k | US4213674 s7 | merge + swap_glass | 0.176 | R1 empty; R2 traced: MOVE STOP 3, SET R1 0.36; R3 traced: CEMENT 2, SET R5 2.5 | yes (but merge needs INSERT first) |
| unc | US8422143 s0 | split + merge | 0.258 | R1 traced: SET T17 0, CEMENT 17; R2, R3 untraceable | yes (split) |
| unc | US8422143 s3 | split + remove | 0.058 | R1 untraceable; R2 traced: SET R1 80.0, MOVE STOP 13; R3 untraceable | no |
| unc | US8422143 s5 | move_stop + split | 0.498 | R1 untraceable; R2 traced: MOVE STOP 11, SET T11 15.0; R3 traced: MOVE STOP 12, SET T12 5.0 | no |
| unc | US3622227 s0 | remove + split | 0.692 | R1 untraceable: MOVE STOP 1, GLASS 10; R2 rejected (unchanged); R3 traced: REMOVE ELEMENT 14, GLASS 10 1.8467/23 | no |
| unc | US3774991 s0 | split + swap_glass | 0.693 | R1–R3 traced, GLASS + MOVE STOP each round | no |
| unc | US4213674 s4 | split + remove | 0.246 | R1 rejected: CEMENT 4 + GLASS 5; R2 traced: CEMENT 4, GLASS 3 1.7847/25.8; R3 traced: MOVE STOP 1, GLASS 1 | yes (split) |
| unc | US4213674 s7 | merge + swap_glass | 0.382 | R1 traced: GLASS 3, MOVE STOP 5; R2 traced: CEMENT 4, SET R1 0.42; R3 DONE | yes (but merge needs INSERT first) |

What this shows:

- **Split doublets: partly.** Uncapped, 6/10 split-doublet starts were beaten and 3/10
  reached ≥ 0.3, the best rate of any fault. But in 3 of 3 split starts at ≥ 0.3 (0.693,
  0.692, 0.498) the model did *not* cement; the gain came from MOVE STOP, GLASS and
  spacing changes that the optimizer could use, or from the other fault. The episodes that
  did CEMENT a split start scored 0.258 and 0.246 (uncapped) and 0.127 (12k). Whether the
  CEMENT targeted the split surface is not checked here (the perturbation log's surface
  numbering and the model's are not reconciled).
- **Merged doublets: no.** INSERT then CEMENT, the fix for a merged doublet, appears in 0/26
  merge-start episodes over both runs. INSERT ELEMENT appears in 2 answer lines in total
  over 240 turns. The merge-start gains come from other edits.
- So the stock model does not yet do the owner's "gold" task. The cemented-fault starts are
  where RL has a clear target: the reward is there when the fix works (CEMENT made a lens
  untraceable in 0/15 accepted uncapped answers, 1/7 at 12k), and the model rarely tries the full fix.

## 4. Behaviour

### 4.1 Op usage

Op keywords at the start of a line in each turn's `answer_head` (first 600 characters).
"All turns" counts every turn, including rejected ones, and some prose answers repeat their
edit lines, so it over-counts; "Accepted" counts only turns whose edits were applied (the
lens traced or was reported untraceable).

| Op | 12k all turns | 12k accepted | Uncapped all turns | Uncapped accepted | Uncapped: accepted answers untraceable / traced |
|---|---|---|---|---|---|
| MOVE STOP | 51 | 41 | 73 | 62 | 24 / 38 |
| GLASS | 53 | 38 | 64 | 48 | 21 / 23 |
| SET R | 35 | 32 | 54 | 50 | 14 / 29 |
| SET T | 16 | 15 | 20 | 18 | 6 / 12 |
| CEMENT | 8 | 7 | 20 | 15 | 0 / 15 |
| REMOVE ELEMENT | 3 | 3 | 7 | 4 | 0 / 4 |
| INSERT ELEMENT | 0 | 0 | 2 | 2 | 1 / 1 |

MOVE STOP, GLASS and SET R dominate. The structural ops that the faults call for are rare:
INSERT 2 lines in 240 turns, REMOVE 10, CEMENT 28. GLASS swaps make the lens untraceable
in 21 of 44 accepted answers, CEMENT in 0 of 15.

### 4.2 Failure modes (report categories, 120 turns per run)

| Report | 12k | Uncapped |
|---|---|---|
| Traced and polished | 40 | 62 |
| Rays could not be traced | 23 | 33 |
| Empty answer (turn cut off before answering) | 45 | 3 |
| Parse error (bad edit line / no valid edit) | 5 | 7 |
| Invalid target (no such surface, cannot cement / remove / GLASS there) | 1 | 7 |
| Over the per-round cost budget | 3 | 4 |
| Edits left the lens unchanged | 3 | 3 |
| DONE | 0 | 1 |

At the 12k cap the dominant failure is truncation: 37/40 first turns hit 12,288 tokens and
gave an empty answer, so most 12k episodes effectively had 2 rounds. Uncapped, the
dominant failure is an untraceable lens (33/120 turns): the edits parse and apply, but the
result does not trace. Episodes with no traced round at all, which score exactly −0.04:
14/40 at 12k, 7/40 uncapped.

The large negatives (reward < −1: 11/40 and 10/40) come from a last traced design that is
worse than the baseline on a start with a small gap. In 4 of the 10 uncapped ones the last
design also violates the EFL gate (EFL error 2.5% to 57%). Because the reward uses the
*last* traced design, a good round followed by a bad one is scored as bad (e.g.
US8422143 s5, whose engineering fell from 0.677 after round 2 to 0.538 after round 3).

### 4.3 Turn tokens

| | 12k: p10 / median / p90 / max | Uncapped: p10 / median / p90 / max |
|---|---|---|
| Round 1 | 12,288 / 12,288 / 12,288 / 12,288 | 14,071 / 20,955 / 50,222 / 65,536 |
| Round 2 | 1,854 / 3,967 / 10,184 / 12,288 | 3,502 / 5,784 / 13,031 / 21,192 |
| Round 3 | 2,449 / 4,741 / 12,288 / 12,288 | 2,370 / 5,871 / 22,424 / 31,154 |
| Episode total (median / max) | 21,612 / 34,104 | 40,031 / 98,409 |

The first turn, where the model reads the brief and the broken lens, takes 3-4 times the
tokens of later turns. Its uncapped median (20,955) is well above the 12k cap; a 32k cap would still have cut 10/40 uncapped first turns, and a 24k cap 17/40 (p90 is 50k). The episode cap is
checked after a turn, so two episodes generated more than the 81,920 cap (92,427 and
98,409 tokens).

### 4.4 Three annotated best episodes (uncapped)

Engineering = fraction of the gap closed after that round, before round cost.

1. **US3774991 s0, telephoto, split doublet + glass swap, reward 0.693.** The start
   fails badly (score −0.673).
   R1 (26,491 tokens): `GLASS 4 1.5168/64.1`, `MOVE STOP 3` → traced, WFE 13.9 waves,
   engineering 0.723. R2: `MOVE STOP 8`, `GLASS 3 1.5168/64.1` → traced but EFL 106.8 mm
   vs 300 mm (EFL gate −1), engineering 0.007. R3: `GLASS 3 1.744/44.9`, `MOVE STOP 3` →
   back to 12.0 waves, EFL 300.06 mm, engineering 0.733. A glass swap plus a stop move did
   the work; the model undid its own round-2 regression.
2. **US3622227 s0, retrofocus, removed element + split doublet, reward 0.692.** Start
   score −0.587. R1: `MOVE STOP 1`, `GLASS 10 1.8467/23` → untraceable. R2: `MOVE STOP 10`,
   `GLASS 10 1.7847/26.1` → rejected as unchanged. R3: `REMOVE ELEMENT 14`,
   `GLASS 10 1.8467/23` → traced, 1.85 waves, engineering 0.732. Note the model *removed*
   an element on a start that was missing one, and still gained. Our inference, not
   checked: the optimizer made use of a simpler, traceable form, rather than the model
   restoring the patent's form.
3. **US8422143 s5, retrofocus, stop moved + split doublet, reward 0.498.** R1: `MOVE STOP 2`,
   `SET T2 5.0` → untraceable. R2: `MOVE STOP 11`, `SET T11 15.0` → traced, 0.58 waves,
   engineering 0.677. R3: `MOVE STOP 12`, `SET T12 5.0` → 0.68 waves, engineering 0.538
   (the reward keeps the last design, so round 3 cost 0.14). The model found the stop
   fault but not the split doublet.

Pattern across the 13 positive uncapped episodes: the gains come from MOVE STOP, GLASS and
SET R/T, often combined; CEMENT appears in 5 of them; INSERT in none.

## 5. Cost

| | 12k cap | Uncapped |
|---|---|---|
| Rollout batch (40 episodes, incl. optimizer) | 962 s | 2,805 s (46.8 min) |
| Wall time incl. vLLM start (≈ 210 s) | 1,172 s | 3,016 s |
| Generated tokens | 905,311 | 1,734,234 |
| Aggregate throughput | ≈ 941 tok/s | ≈ 618 tok/s |

One GRPO step with 5 tasks × 8 rollouts is about this whole run: ≈ 47 min of rollout at
uncapped lengths, before the gradient update and the weight sync to vLLM (not measured).
100 steps would be ≈ 78 h of rollout alone on this GPU. Uncapped thinking roughly
doubles tokens and triples rollout time against the 12k cap, and it is what made the pass
rates usable. The long tail (first turns up to 65k tokens) sets the batch time, since the
batch waits for its slowest episode.

## 6. Owner's reading

**Owner's reading (verbatim idea):** "the hard ones barely get done; the easier ones can
be done. So RL will likely hit a plateau, and we will probably need more resources to get
past it."

What the data says:

- **Which are hard.** By the gap-closed measure, the triplet (US3994576: 0/16 episodes at
  ≥ 0.3, best 0.124) and the tessar (US4213674: 1/16, best 0.382) are the hard patents, and
  the telephoto (US3774991: 1/16, median −0.96) is close behind. Across patents, the hard
  starts are the small-gap ones: of 11 starts where the optimizer alone gets within 0.2 of
  the reference, 0 were beaten at 12k and 3 uncapped, 1 at ≥ 0.3, while 6-7 of 11 scored
  below −1. On those, a stock-model edit is more likely to hurt than help.
- **How many hard-task successes there are to learn from.** Few. Over both runs, on the
  three hard patents: 2 episodes at ≥ 0.3 out of 48 (US4213674 s7 0.382, US3774991 s0
  0.693; none on the triplet). On small-gap starts: 1 at ≥ 0.3 out of 22 episodes. On
  merged doublets, the canonical fix was never tried (0/26). GRPO can only reinforce what
  it samples, so on these tasks the gradient is mostly "avoid the large negatives", not
  "do this fix". That supports the owner's expectation of an early plateau on the easy
  tasks with little movement on the hard ones.
- **Levers to push past a plateau:**
  - More samples per hard task (16-32 rollouts of the same start instead of 8), so a rare
    success appears in the group often enough to be learned from.
  - Difficulty-weighted sampling or a curriculum: spend rollouts on starts with a
    mid-range pass rate; walk the gap size and fault type from easy (single fault, large
    gap) to hard (cemented faults, small gap).
  - The env's optional `ray_report` (per-surface real-ray block) and `optimizer_report`
    (optimizer settings) context blocks. Both are off in this run. Untraceable lenses are
    the top failure (33/120 turns), so per-surface ray data is the obvious first one to
    try.
  - A larger model (27B). Not measured here; the stopped 27B run left no numbers.
  - Longer runs, judged by the learning curve rather than assumed.
- **Tie to the plan's scaling argument.** Stage 2 asks for held-out gap closed vs GPU-hours
  and pass@8 before vs after RL. This run gives no true pass@8 baseline (its 8 samples are
  8 different starts); the same-start eval in Next steps produces it. The owner's reading
  predicts a specific shape: pass@1 rises on the large-gap starts (sharpening what the
  model can already do) and same-start pass@8 on
  the hard and cemented starts stays flat. If so, that is the plateau, and the case for
  more resources (27B, more samples per hard task) rests on showing pass@8 on the hard
  set moving at all. Report the hard subset (small-gap starts, cemented faults) as its own
  curve, with this baseline: pass@0.3 on small-gap starts 0/11 (12k), 1/11 (uncapped);
  canonical fix for merged doublets 0/26.

## 7. Caveats

- **5 patents, one set of 40 starts, one sample per start.** Each start was run once per
  configuration. Only 3/40 starts were beaten in both runs, so per-start outcomes are
  noisy; per-patent numbers rest on 8 episodes.
- **"Groups" are not GRPO groups.** The 8 samples per patent use seeds 0-7 and so start
  from 8 different broken lenses. "Reward spread in 5/5 groups" is spread across starts. It
  does not show that 8 rollouts of one start differ enough to give a GRPO advantage.
- **Unclipped rewards are dominated by a few large negatives.** Uncapped: mean −1.00,
  median −0.04; the 5 worst episodes sum to −30.1 of the run's total −40.0, and one episode
  (−12.38) moves the mean by 0.3. They come from small-gap starts, where the reward divides
  by a small gap. Clipped at −1 the two runs are level (−0.267 vs −0.263). Read the median
  and the pass rates, not the mean.
- **The reward scores the last traced design, not the best one.** A late regression costs
  the whole episode.
- **No converged score yet.** `final_table` is logged for all 40 episodes of both runs;
  `converged_score_for` (200-iteration polish of reference, unedited start and final
  design) can be run offline on CPU (about 1-2 min per episode). Until then, gains may
  partly reflect the 20-iteration polish budget rather than the decisions.
- **The edit-line counts are lower bounds** (first 600 characters of each turn only), and
  "All turns" op counts can double-count repeated lines.
- **27B not measured.**
- Instruction phrases are agy-written. The family-level train/held-out split is not
  frozen yet (a Stage 1 item), so these 5 patents are not certified held-out.

## 8. Next steps

1. Same-start eval: 8 rollouts sharing one seed per patent (several seeds), to measure the
   real GRPO group spread and the true pass@8 baseline that Stage 2 compares against.
2. Run `converged_score_for` on CPU over the logged `final_table`s of both runs.
3. Stock 27B at the uncapped settings, same 40 starts, for the later A/B.
4. A/B the `ray_report` block on the same starts (target: the untraceable rate).
5. Decide the per-turn cap for training (32k would still cut 10/40 first turns; weigh that against rollout time).
6. Build the difficulty-weighted sampler from per-start pass rates; track small-gap and
   cemented-fault starts as their own subset.
7. Consider scoring the best traced design (or a smaller clip) if the last-design rule
   keeps producing large late-regression negatives.

## 9. Addendum: offline re-score under the patent-agreement score (gym e03c48ce)

Both runs' 80 logged final tables were re-scored on CPU with `converged_score_for` after the gym replaced
`structure` with the patent-agreement score (weights agreement 0.35, principles 0.15, performance 0.50) and added
the +0.3 re-cementing bonus. 39 of 40 starts rebuild identically at e03c48ce; US3622227 seed 4 now redraws
differently and is excluded (39 episodes per run). Output: `~/optivibe-training/runs/stage0-rescore-e03c48ce/`.

| | 12k cap | Uncapped |
|---|---|---|
| Traced on all three sides | 38/39 | 37/39 |
| Converged gap closed > 0 | 10 | 11 |
| Converged gap closed >= 0.3 | 4 | 5 |
| Median / best converged closed | -0.01 / 0.68 | -0.02 / 0.70 |
| Starts with a broken cemented layout | 21 | 21 |
| ... final lens has the patent's cemented pairs again | 1 | 2 |
| ... re-cementing bonus would be paid (traces, closed >= 0) | 1 | 2 |

The bonus-eligible episodes are all US4213674 (tessar): seed 4 (split_cemented + remove_element, closed 0.11 / 0.28)
and seed 7 (merge_doublet + swap_glass, closed 0.35, uncapped). So the stock 9B restores a broken cemented layout
in 1-2 of 21 starts: this is the "before" number for the re-cementing target.

The converged result (optimizer time removed) keeps the picture of sections 3-4: roughly a quarter of episodes
beat the unedited lens, about one in eight close 30% or more. The gain is the decisions', not extra optimizer time.

Caveat on agreement: median agreement with the patent is 0.83 for the broken start and 0.63-0.65 for the model's
final lens, and only 1-2 of 39 final lenses agree more than their start. The start figure is the unpolished broken
lens while the final is polished, so the two are not strictly comparable; a polished-baseline agreement is needed
before concluding that the edits move lenses away from the patent.
