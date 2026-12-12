# Publication plan: RL for microscope objective design

Owner decision, 2026-12-11. **Status: not started.** Work begins after runs 4 and 5, which are the
baseline. This plan sets the paper's domain, venue and scope. The stages, metrics and checklists
are in `experiment-plan.md`, and this plan does not repeat them.

## Target

- **Venue:** an optics journal, Optics Express first. The readers are optical designers, so the
  paper argues in optical terms: aberrations, correction classes, wavefront error. ML vocabulary is
  kept to what the argument needs.
- **The point to make:** a small open model, trained by RL with a physics-based reward (a real
  ray-trace, no human judge), makes better design decisions when repairing microscope objectives,
  and this holds on patents it never trained on. The headline metrics come from
  `experiment-plan.md`: the gain the model's decisions give the optimizer, and the converged gain.

## Why microscope objectives

The owner's reasons, as a biomedical engineer:

1. **The form is known.** Objective layouts are well-established, so the task is correcting a
   known form, not inventing one, and the patent design is a natural reference to score against.
2. **They are mostly spherical,** which suits the gym's surface model and the patents' tables.
3. **Glass choice matters.** Colour correction is the central design decision, which makes it a
   meaningful test of the model's decisions.
4. **The field is limited,** so the problem is dominated by aperture (NA) aberrations, not wide-field ones.

Supporting points:

- **There is a natural difficulty ladder:** achromat, then plan achromat, then plan apochromat;
  dry, then immersion. It gives a curriculum and a results table by correction class.
- **There is a well-accepted target.** Near-diffraction-limited performance is judged by RMS
  wavefront and Strehl (Maréchal criterion: 0.07 waves RMS). The gym already polishes on RMS
  wavefront and handles object NA and the tube lens (`patent_loader.py`: 180 mm tube lens, field
  number 22 for immersion objectives).
- **The patent literature is deep,** with decades of designs from the major makers.
- **The audience fits:** biomedical imaging and computational pathology readers, and the
  University of Rochester's optics community.

## The trade-off: limited hardware

We know what experiment we want, but GPU time is the constraint. Today that is one 96 GB card,
shared between training and generation, for a 9B model trained with LoRA. So:

- **Scope the claims to what one card can show.** The paper claims a clear, held-out gain at 9B
  scale. It does not claim a scaling law or a state-of-the-art designer.
- **Spend the GPU on the comparisons the claim needs:** the stock model, the trained model and the
  optimizer-only baseline, on the same held-out tasks. Skip ablations that are nice to have.
- **Do CPU work on the CPU.** Converged-gain scoring and re-polishing run from saved designs after
  the GPU is released (`experiment-plan.md`).
- **More compute:** the Runpod 4×H200 run (to be costed, owner's go required), and a possible
  collaboration with University of Rochester CS for H100/H200 time (draft held at
  `~/optivibe-training/outreach/`, to be sent after runs 4 and 5).

## Gating items before the microscope set becomes the paper's dataset

1. **Partial dispersion in the glass model (blocking for apochromats).** The gym describes each
   glass by its index and Abbe number only (`gym/src/optivibe_gym/design.py`, `Glass(n, v)`).
   That is enough for achromats. Apochromats depend on anomalous partial dispersion (ΔPgF), so
   with today's model a fluorite-type glass looks like an ordinary crown, and secondary colour
   cannot be modelled or scored. Add partial dispersion (ΔPgF, or full dispersion coefficients)
   to the glass model, the patent loader and the colour scoring.
2. **Immersion oil and coverslip.** Confirm that the scoring models the immersion medium and the
   coverslip exactly as the patent prescribes. The patent table supplies them, and the model does
   not write them (`table_parser.py`).
3. **Held-out split by patent,** frozen before training, as done for wave 3
   (`splits/rl45-split.json`). Keep enough held-out patents in each correction class to report
   per-class numbers.
4. **The run seed is recorded** for every run reported in the paper (`task-sampling.md`).

## Order of work

1. **Runs 4 and 5 (now).** The baseline: how the model and the optimizer behave on lens tasks,
   with edge limits off versus on, on the same 64 tasks.
2. **Read the results.** Pick the edge-limit setting and decide on the 12-hour follow-on run.
3. **Close the gating items** above, on CPU, while the GPU runs other work.
4. **Build the microscope dataset** (seeds from the microscope knowledge base and patents), with
   its own held-out split.
5. **Main runs,** on the 96 GB card or rented or collaborator GPUs: stock versus trained versus
   optimizer-only, on held-out patents, broken down by correction class.
6. **Write the paper.** The first draft is due after step 5.

## Rules that carry over

- Training material is Gemini/agy-written or local-model-written only, never Claude-written.
- GPU time goes through gpu-book and vllmManager. Any billable cloud create waits for the owner's
  explicit go, with the live price shown.
