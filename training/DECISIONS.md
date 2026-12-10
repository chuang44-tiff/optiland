# Decision log

Source values: "owner, direct" = said to a session by the owner. "owner, relayed via the training session" = reported by the training session.

| Date | Topic | Decision | Source |
|---|---|---|---|
| 2026-12-10 | Optimizer settings shown to the model | The model is told its optimizer's settings per task (iterations, merit, EFL held, variables, the task's limits; EnvConfig.optimizer_report) so it sets up changes that work for the optimizer instead of bending lenses to hit the EFL, which the optimizer already holds. Important for the long-horizon design mode | owner, direct |
| 2026-12-10 | Model context: baseline first | Tonight's stock baseline runs with the current prompt as the absolute baseline. Only if it falls short is more lens context added, as an optional report block: per-surface third-order (Seidel) sums plus real-ray data per surface (marginal and chief ray height and angle of incidence; AOI matters for spherical), so the model sees which surface causes what. Real-ray data in text is preferred to a PNG layout; a PNG stays optional (needs a vision checkpoint) | owner, direct |
| 2026-12-10 | Default optimizer variables | The optimizer varies every radius, every air gap and every glass thickness; glass types (nd/vd) stay frozen, so glass choice is only the student's. Radius and gap edits matter as basin-choosing moves; a basin test on the camera set is measuring the size threshold | owner, direct |
| 2026-12-10 | Per-lens optimizer limits | Each lens gets its own optimizer limits from its own patent values: EFL held, image clearance (back focal distance) >= 95% of the patent's, total track <= 105% of the patent's, thinnest glass follows the lens's scale (0.3 mm, or half its thinnest glass if smaller). Same limits for the no-edit baseline and every model design of that task. Margins chosen by the gym session | owner, direct (limits per lens: EFL, image clearance, track); margins by the gym session |
| 2026-12-10 | Key point: what is rewarded | Optical-engineer RL: the reward is for the engineer's decisions (glass, add/remove element, stop, which radius or space to change), not the optimizer's work. The student uses the optimizer too, like a real engineer; the same optimizer polishes every setup. Ultimate goal: reproduce the patent lens | owner, direct |
| 2026-12-10 | Focus subset | Microscope objectives are the headline subset (paper focus); the 9B model trains on that one subset. A bigger microscope crawl runs first; the other classes keep being added to the dataset as they come | owner, direct |
| 2026-12-10 | Patent pipeline | The gym session owns the patent pipeline (crawl, agy two-reader transcription, conversion, stabilise) at ~/optivibe-pipeline/; eyepieces parked (no field printed, failed checks, curved image surfaces) | owner, direct |
| 2026-12-10 | Eyepiece aperture | For an eyepiece, the aperture is the stop outside the system: the eye's pupil at the exit pupil. Model the eyepiece reversed (light from the eye side, object at infinity), with a flat stop surface at the eye relief, sized by the exit pupil diameter; field = apparent half-angle | owner, direct (stop outside the system); modelling details by the gym session |
| 2026-12-10 | Camera quality gate | Camera lenses are gated by MTF, not waves: scaled to a full-frame image circle, focused for MTF on-axis and at 0.7 field, kept when on-axis MTF10 >= 0.5 and the 0.7-field T/S mean MTF10 >= 0.4. Other classes keep the 2-wave gate | owner, direct |
| 2026-12-10 | Data provenance | Gym rows (reward targets) may come only from local-model transcriptions; the Claude-transcribed pilot was deleted and purged from git history | owner, direct |
| 2026-12-10 | Performance metric | RMS wavefront, relative to the patent lens | owner, relayed via the training session |
| 2026-12-10 | Form vs performance | Weighted equally (form is noisy) | owner, direct |
| 2026-12-10 | Sensitivity term | Low weight, uncapped (less sensitive than the patent lens is better), only when the patent lens is a valid reference | owner, direct |
| 2026-12-10 | Performance scoring | Scored after a short optimization, not on the raw table | owner, direct |
| 2026-12-10 | Patent lens setup | Stabilise each patent lens in optiland first (fix setup only, never re-optimize), save it, then apply the 2-wave quality gate | owner, relayed via the training session |
| 2026-12-10 | Fix-mode baseline | No-edit baseline = broken start optimized as many times as the model's design was | owner, relayed via the training session (approved for fix mode) |
| 2026-12-10 | Optimization budget | 20 trf iterations per round, EFL held ("maybe 20 steps") | owner, relayed via the training session |
| 2026-12-10 | Task types | DESIGN and FIX as described in PLAN.md; edits that change nothing are malformed | owner, relayed via the training session |
| 2026-12-10 | Round format | Round 1 full JSON (design); up to 5 edit rounds (10 on rented hardware); K=3 edit points; structural cost 2, SET R/T and GLASS cost 1; edits apply to the optimized result; DONE ends early | owner, relayed via the training session |
| 2026-12-10 | Smoke speed cuts | Vary radii and air gaps only; fewer rays (ScoreConfig.smoke()). Full settings for the big run | owner, relayed via the training session |
| 2026-12-10 | Hardware | Smoke on this box (one GPU); real RL on rented hardware (RunPod mentioned); runs at night | owner, relayed via the training session |
| 2026-12-10 | Model-facing text | agy writes ALL model-facing wording (phrases.json); no Claude-written prose is shown to the trained model | owner, relayed via the training session |
| 2026-12-10 | Stop placement | agy places stops from chief-ray drawings; cross-checked by the gym's stop scan | owner, relayed via the training session |
| 2026-12-10 | Git | Each session commits only its own folders; nobody pushes until the owner says | owner, relayed via the training session |
| 2026-12-10 | Output format | Model outputs a tool-neutral prescription table, never optiland code | owner, direct |
| 2026-12-10 | Design/fix mix | About 50/50 is a suggestion, NOT ruled | open |
