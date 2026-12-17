# Related work: LLMs and RL for engineering design with simulator rewards

Positioning notes for the paper "RL makes a 9B open model better at optical lens design: fixing
broken patent lenses inside a simulator gym". Compiled 2026-12-10 by web search plus reading the
papers. Each reference carries a **verification level**:
- **full text**: the PDF was read; a copy is in `~/optivibe-training/papers/`.
- **abstract**: the arXiv abstract or HTML page was read.
- **snippet**: seen only in search results. Do not cite it in the paper until someone reads it.

---

## 1. What is new in our work, and the closest prior work

### Update 2026-12-17: we are not the first (owner's position)

A second, fully local literature search (31 sources, 53 claims, 49 supported, 3 refuted, 1 unclear; report kept in the session scratchpad, not in git) found prior work on our *exact idea*: RL that adds elements to microscope objectives. The owner's position: **the idea is out there and we are not the first.** The paper claims a narrower, measured contribution (see "What we can claim" below, rewritten). The closest prior works are now these four:

**Yow, Zhang, Nobis, Wong, Menke, Wolleschensky, Török, "Deep reinforcement learning-based lens design", Optics Express 34(12):22785-22807 (published 11 Jun 2026), DOI 10.1364/OE.599246. Full text read 2026-12-17** (the owner's PDF). NTU Singapore with Carl Zeiss AG and Zeiss Microscopy.
- **Task:** build a refractive lens from nothing for object at infinity, NA 0.25, field 2°, aperture stop radius 5 mm fixed at the front. Spherical surfaces only. "In this work we only consider monochromatic aberrations and so the dispersion of glass (Abbe number) is not included." "Mechanical limits and manufacturing constraints are currently not considered."
- **State:** element vectors [c1, c2, t, nd], back focal distance from a marginal-ray trace, and the vignetting fractions plus RMS transverse ray aberration (TVA) for an on-axis and an off-axis bundle. No Seidel or AOI data.
- **Action:** SAC with a hybrid action: a discrete choice of glass element or air gap, plus continuous curvatures (±0.1 mm⁻¹), thickness (2-10 mm glass, 0-5 mm air) and nd in [1.48749, 1.75513] (the N-FK5 to N-SF4 range). Elements are **appended in sequence**, up to Tmax = 10 steps, so this is a build-up, not insertion into an existing design. Nothing is said about cemented elements.
- **Not fully optimizer-free:** "the curvature of the final glass surface is symbolically solved with a Python-based solver" to meet the NA. There is no Zemax and no DLS.
- **Reward:** −10 for a trace failure; +5 for at least 2 lenses and no vignetting (−5 otherwise); then 0.5·tva_on + 0.5·tva_off, with tva = 5/e^(b·TVA) + 5; and +10 when TVA_on + TVA_off < V_thres (50, 25, 15 µm). A later "progressive" version adds more reward as the sum falls, reaching < 10 µm; at 5 µm training failed. NA is deliberately left out of the reward.
- **Compute:** one RTX 4090 and a 64-core CPU; 20k-160k episodes, 5.7-54.8 h of training. Network 512-256-128-64.
- **Evaluation:** 100 designs per model; the reported figures are counts by element number (mostly 3-4 lenses at < 10 µm), training and inference time, and TVA. **There are no baselines**: no optimizer-only arm, no human or patent design, no random policy. Quality is geometric TVA only, with no Strehl, MTF or wavefront. Mean TVA sum 7.3-8.7 µm at the 10 µm threshold, against an Airy radius of about 1.3 µm at NA 0.25, so the designs are not diffraction limited.
- **Inference time rises with the threshold:** 0.5 min per design at 50 µm, 16 min at 15 µm, 49-56 min at 10 µm. This reads as sampling until a design passes, and no per-attempt success rate is given (our reading, not stated).
- About 20% of the 160k-episode designs meet TTL 45-60 mm with WD ≥ 10 mm (a "typical microscope objective"). Structure is analysed by cosine similarity of marginal-ray slope profiles, following Côté 2022; the designs put negative lenses near the stop and low-AOI front surfaces, without being told to.
- **One task.** Every model is trained on one spec (NA 0.25, field 2°, one wavelength); only the TVA threshold varies between models. The state has **no NA or field angle**, so the spec reaches the design only through the last-curvature solver. The objective box (TTL, WD) is a filter applied afterwards, not a target. "Diverse designs" means 100 samples for one spec. The authors conclude that "successful model optimisation requires explicitly inclusion of task requirements during training".
- **Outside the training conditions** (NA 0.30-0.45, field 3-5°): designs still come out, with TVA sums of 28-43 µm.
- Data "not publicly available". The authors list as future work: polychromatic design, more element types, multi-objective reward.
- **Claims to be "the first hybrid model-free RL approach implemented for automatic generation of refractive lens designs".**
- **Lineage, all checked in its reference list:**
  - [20] Yow, Zhang, Menke et al., "Microscope objective lens design generation with reinforcement learning", Proc. SPIE 13019, 130191H (2024). An RL agent "using three plane glasses" at NA 0.25 / 2°, 10 designs, usually a biconvex plus a positive meniscus; also tried at NA 0.35 and 0.45.
  - [14] Yow et al., "Artificial intelligence in optical lens design", Artif. Intell. Rev. 57(8):193 (2024): the review our search cited as [17].
  - [19] Onyszkiewicz et al., "Exploration of observation space extensions for RL in automated optics design", SPIE 13375 (2025). Not read.
  - [17] Yang, Cheng, Wang, "Designing freeform imaging systems based on RL", Opt. Express 28(20) (2020). Not read.
- **Why it matters:** same lens class, RL, element addition, and Zeiss microscopy co-authors. It is our nearest neighbour.
- **Where we differ:**
  - we repair real patents; they build from nothing;
  - we are polychromatic, with glass by Abbe area; they are monochromatic with nd only;
  - our state includes Seidel and AOI; theirs has neither;
  - we run baselines; they have none;
  - our policy is a language model.

**Côté, Zhang, Menke, Lalonde, Thibault, "Inferring the solution space of microscope objective lenses using deep learning", Optics Express 30(5):6531-6545 (published 14 Feb 2022), DOI 10.1364/OE.451327. Full text read 2026-12-17** (the owner's PDF). Université Laval with Carl Zeiss AG; Zhang and Menke are also co-authors of Yow et al.
- **Data:** the microscope-objective database of Zhang & Gross, "Systematic design of microscope objectives" parts I-III, Adv. Opt. Technol. 8(5) (2019): 448 patent entries, 0.5-250×, NA 0.025-1.70. They use **34** of them: 10-20×, NA 0.15-0.5, infinite conjugate, spherical surfaces only. Example patents shown include US6128139, which is **also in our objective set** (gym/docs/stabilise.md, the US6128139-ex2 reference).
- **Model:** a transformer encoder (deep-learning "lens design extrapolation"). The input is the spec (EPD and HFOV at unit EFL) **plus the lens sequence**; the output is K = 8 full lenses per input (curvatures, thicknesses, glass). **The model does not choose the element count or layout: the sequence is an input.** They enumerate all 7,432 sequences of up to 6 components (singlet, cemented doublet or cemented triplet; 5-10 glass elements; every stop position). The review's "differing numbers of elements" means this enumeration. (Correction to the secondhand note.)
- **Polychromatic, with continuous glass:** C, d, F and g lines; each glass is a 4-vector of PCA-transformed indices, penalised by its distance to the nearest of 698 Schott and Ohara glasses. A paraxial image solve sets the back distance, and the last curvature is solved.
- **Training:** unsupervised loss (geometric RMS spot at fields 0 / 0.7 / 1, ray failures, element shape, glass distance, a WD target, TTL ≤ 6 EFL), plus a supervised loss that reproduces the 34 references, plus three structure losses. Structure is measured by the slopes of the paraxial marginal ray (51 samples), so the K branches cover retrofocus, Lister and double-Gauss families. 500k steps, 22 h on one A100; 1 s to infer all 59,456 designs.
- **Results** (nominal 20×/0.40, HFOV 3.57°, EFL 10 mm): per-branch distributions of on-axis RMS spot (many above the Airy disk; the best near it), WD, and the spot-versus-WD trade-off. The designs are presented as **starting points**. There is no downstream optimizer in the paper, no held-out-patent test in the main text, and no baseline against a designer or optimizer. Ablations are in the supplement (not read). Data not public.
- **Why it matters:**
  - It is the "chart" argument in learned form: a map of known objective families (retrofocus, Lister, double Gauss) that hands the designer a starting point.
  - It used real patent objectives, was polychromatic and handled glass, so we claim none of those as new.
- **Where we differ:**
  - we change one thing in an existing design; Côté et al. generate a whole design from spec plus sequence;
  - our model picks *where* to add an element; their sequence is given;
  - our glass is a discrete choice of Abbe area, theirs continuous near a catalog glass;
  - we run optimizer-only and rule baselines on held-out patents; they have none.

**Lux Lens 4B (Fickel and Zhou, project page and GitHub release, verified "Dec 11 2026"; https://yavinfickel.com/work/lux-lens, github.com/yav-fi/lux-lens-4b). Project page and README read 2026-12-17.**
- Qwen3.5-4B (thinking off), rank-16 LoRA, GRPO, 64 updates, one seed (17), $51.61 of compute.
- Task: pick 1 of 8 candidate air-spaced spherical doublets or triplets; Optiland 0.6.3 then refines the pick under fixed bounds (25 trials; glass, stop and element count fixed). Score: simulated manufacturing yield over 128 builds.
- 96 confirmation briefs from 24 synthetic parents, frozen before scoring.
- Yield: untouched Qwen 78.43%, nominal RL 82.19%, manufacturing-aware RL 83.97%, and **a deterministic physics heuristic 85.81%**, which beats the trained model.
- No structural edits, no glass choice.
- **V3.1 scientific readout (read 2026-12-17; PDF in `~/optivibe-training/papers/`), confirmation-panel yield:**
  - uniform random pick 69.23%;
  - maximum air clearance 65.80%;
  - untouched Qwen 78.43%;
  - nominal RL 82.19%;
  - manufacturing RL 83.97% (vs nominal +1.78 pp, CI [0.56, 3.08], p = 0.046, 16 of 24 parents positive);
  - physics heuristic 85.81%;
  - same-draw oracle 98.49%.
- **Methods we should copy:** a frozen protocol and confirmation panel; paired, lineage-level tests with a parent bootstrap; checkpoint chosen on a separate calibration set (update 32; update 64 was worse); yield split into validity × feasibility × quality; a "Claim strength" section separating supported, suggestive and unsupported. It states outright that superiority over the heuristic is unsupported.
- **No "optimizer on a default start" arm:** the question our A0 asks is not asked here.
- **Why it matters:** the only matched control with the optimizer held fixed that we found, and a hand-written rule won. Our R2/R3 rule baselines exist for exactly this reason.

**Transdimensional MCMC** (CMU imaging group, SIGGRAPH Asia 2025, https://dl.acm.org/doi/abs/10.1145/3757377.3763850). Non-learned. Add-singlet, remove-singlet, cement and split moves, sampled uniformly (uniform did about as well as Smith's heuristic rules). Glass selection is listed as future work.

### Earlier closest prior works (2026-12-10)

**OptiAgent (Geng et al., arXiv:2602.23761, Feb 2026). Full text.**
This is the only prior work we found that RL-trains an LLM for lens design.
- **Setup:** Qwen3-4B, trained with SFT and then DrGRPO (G = 16 rollouts per prompt).
- **Reward:** a "lexicographic" reward that multiplies format, structure-rule and paraxial EFFL terms, then gates in a worst-field RMS-spot term only after first-order targets are met. All terms come from the authors' own differentiable paraxial tracer plus spot sampling. Zemax is used only at inference, to run local optimization on the generated start point.
- **Data:** OptiDesignQA has 711 whole-design and 124 masked-prescription-completion training tasks and 80 test tasks. The designs come from textbooks plus synthetic designs from the group's QGSO global optimizer. No patents are used.
- **Interaction:** the policy appears to be single-shot generation. We found no multi-turn simulator interaction in the paper.
- **Results:** 90.1% success (parseable and physically viable), 1.0% EFFL error, initial RMS 672 µm. Zemax DLS then brings the final RMS to 41 µm, so the policy mostly supplies starting points.
- **Baselines:** GPT-5.2, Claude Sonnet 4.5, Qwen3-4B and Qwen3-235B, all few-shot.

**LensDesigner (Sun et al., arXiv:2609.30450, Sep 2026). Full text.**
This is from the same group as OptiAgent. It is an agent framework, not a trained model.
- **Learning:** it learns through a JSON "skill library" injected into prompts, and the paper states it makes no weight updates.
- **Simulator:** an in-house paraxial tracer handles retrieval and quick checks. **Zemax OpticStudio via ZOS-API/pythonnet** runs DLS and is the stated source of truth for the final metrics.
- **Retrieval library:** LensLib100K, about 180k designs generated by an enhanced QGSO run. None come from patents.
- **Benchmark:** LensArena, 120 tasks in 3 difficulty tiers. A task succeeds when the final RMS spot falls below a per-task threshold.
- **Results:** 87.5 / 83.3 / 80.0% success with Gemini-3.0-flash. In-context learning alone gets 37.5 / 36.3 / 26.7%, and the LensNet, QGSO and DeepLens baselines all score lower.
- **Leakage:** the paper gives **no dedup or split protocol** between library and benchmark. It says only that about 70% of queries are out of distribution.
- **Further LensArena caveats (local research, 2026-12-17, quotes from arXiv 2609.30450v1):** the success threshold "varies dynamically based on the specific problem difficulty"; Avg RMS is "averaged only over the subset of successful designs", so the non-LLM LensNet (3.89 µm at 50% success) is level with LensDesigner (3.7 µm at 87.5%) on the easy tier; the 70% out-of-distribution figure leaves about 30% of tasks in distribution with the agent's own retrieval library; Table 2 ablations use Gemini-2.5 while Table 1 uses Gemini-3.0-flash. We found no published critique of OptiAgent or LensDesigner, and no benchmark with a "retrieved seed + DLS, no LLM" arm.

**SLIC (Xu et al., arXiv:2611.13452, NeurIPS 2026). Full text.**
This is the closest *non-optics* template, and it is almost structurally identical to our setup.
- **Training:** a small open model (Qwen3.5-4B; the same pipeline is also run on **Qwen3.5-9B** and Qwen3-8B) is trained with SFT on filtered teacher rollouts, then with **multi-turn GRPO** in which every turn is a simulator call (ngspice for training, Cadence Spectre and a commercial PDK for evaluation).
- **Actions and reward:** actions are discretized *relative* parameter updates, and the reward is domain- and success-gated.
- **Task construction:** tasks vary the **initial circuit state** and the target specs on fixed topologies.
- **Splits:** 35 training topologies and 6 held-out topologies, with transfer to 5 unseen technology nodes. SFT data is split by episode, so no episode crosses splits.
- **Metric:** Pass@1 within an 8-turn (and 32-turn) budget.
- **Results:** 87.1% Pass@1 in distribution and 72.6% on held-out topologies. The in-distribution figure is 48.5 points above a 763B open model.

### What we can claim, and in what words

Do **not** say "first RL for LLM lens design": OptiAgent is prior. Do **not** say "first RL that adds elements" (Yow 2024, 2026), "first to use patents" (Côté 2022) or "first fixed-optimizer control" (Lux Lens). The paper's claim is a measurement, not a first:

> With the optimizer held fixed, does a small language model trained by RL pick *where* to add an element and *which glass area* better than the optimizer alone, the untrained model, and simple Seidel, AOI and N-BK7-sweep rules, on held-out patent microscope objectives?

**Owner's argument against from-scratch generation (2026-12-17).** A designer does not start from nothing. The standard chart of lens forms by aperture and field (the "bubble chart"; source to cite still to be checked, likely Smith's *Modern Lens Design*) already gives a starting form: a Cooke triplet, a double Gauss, a microscope objective type. From-scratch generators mostly rediscover these forms:
- Yow et al.'s designs show negative lenses near the stop and low-AOI front surfaces;
- Côté et al. 2022 explicitly map the known objective families (retrofocus, Lister, double Gauss) and offer them as starting points;
- Lux Lens's model only *picks* among candidate starting forms, and a rule beats it.

So generating a start point is a weak test. The skilled, costly step is the next one: given a known form that falls short, decide *what to change*. That is the decision run 6 trains and measures, which is why our tasks start from real patent designs.

**Thesis (owner 2026-12-17): the model works *with* the optimizer, not instead of it.** A human designer does not compete with DLS. They make the discrete decisions DLS cannot make (add an element here, use this glass area), then let DLS polish. The prior learned work either replaces the optimizer or only picks its starting point:
- Yow et al. build without one;
- Côté et al. generate starting points;
- Lux Lens picks a start from 8 candidates (a learned version of the chart) and never asks whether the pick beats the optimizer working on a default start.

**Approach (owner 2026-12-17): leverage the language model's pretrained knowledge and adapt it with LoRA.** Yow et al. and Côté et al. train networks from random weights and learn optics from scratch. Lux Lens and OptiAgent start from pretrained 4B models, but use them to pick or write whole starting designs. LensDesigner changes no weights. We keep a pretrained 9B's optics knowledge and train a small LoRA adapter, by RL in the gym, on the structural decision. A1 (untrained 9B) measures what pretraining alone gives; A2 − A1 measures what the LoRA adds.

**Aim (owner 2026-12-17):** a lab or company builds a gym around its own designs and trains its own small model for one specific task, on its own GPUs, to supplement a frontier model. The frontier model drives the design; the small model is a specialist advisor. Demonstrated by arms C1-C3 (Claude Code alone, plus untrained 9B, plus trained 9B).

**Contribution (owner 2026-12-17): an end-to-end patent-to-seed workflow,** a tool for later research in its own right. It runs: find patents → transcribe (agy/Gemini Flash; no Claude-written data) → PNG check by a person → convert to the gym schema with alias-merged families → stabilise (re-optimize so the reference is a local optimum) → cached break-and-repair task starts. No prior work publishes such a path. Yow uses no designs; Côté's 34 come from the Zhang & Gross database and are not released; the LLM agents use synthetic designs. What can be released (code, transcriptions, stabilised references) is still to be decided.

Our loop is the designer's loop: read the Seidel and AOI tables, make one structural change, let the fixed optimizer polish, read again. The measure is the gain over the optimizer alone (arm A0).

Differences from Yow et al. that we can defend: (a) the policy is a language model reading the Seidel and AOI tables, so its choice can be read and used as advice beside a human or a larger agent; (b) it repairs real patent designs, held out by alias-merged patent, rather than building from nothing; (c) it is polychromatic, with glass chosen by Abbe-diagram area, which Yow et al. leave out; (d) the gain is measured against an optimizer-only arm and rule arms, so it can be attributed.

The earlier list below (2026-12-10) still holds where it does not conflict with this. Phrase each as "we found no prior work that ...".
1. **Repair or improve a real, perturbed design, not synthesize one from a spec.** Our starting points are real patent prescriptions that have been broken.
   - OptiAgent's completion task masks numbers in textbook or synthetic designs and fills them in one shot.
   - SWE-smith (software) and SLIC (varied initial states) are the nearest analogues of "break a known-good artifact, then ask for a fix". We found no optics equivalent.
2. **The reward comes from a full lens simulator inside a multi-turn loop.** OptiAgent's training reward is paraxial plus spot sampling from its own tracer. LensDesigner uses Zemax but trains no weights. If our reward uses real ray-traced merit, with the agent calling the simulator per turn, that is the gap.
3. **The improvement lives in the weights of an open 9B model,** not in a prompt or skill library (LensDesigner) and not in a downstream DLS pass that carries most of the gain (OptiAgent). SLIC shows the same pattern for analog circuits at 4-9B.
4. **Patent data with a split by patent or family.** Neither optics agent paper describes a leakage-controlled split. A split by patent family, with held-out lens types, would mirror SLIC's held-out topologies and SAFTAC's held-out circuit types. Prompt-to-prescription retrieves patent-derived designs (lens-designs.com) but trains nothing.
5. **Metric choice.** Reporting improvement relative to the unbroken patent design (gap closed), with pass@k at a turn budget, follows the "relative to reference" convention of KernelBench, AlgoTune and Kevin. The optics papers report raw RMS and threshold success.

---

## 2. Findings by domain

### 2.1 LLMs and ML for optical and lens design

**LLM-based work.**
- **OptiAgent, LensDesigner:** see section 1.
- **Prompt-to-prescription** (Maman et al., arXiv:2602.13893, full text):
  - Claude Sonnet 4.5 with RAG over lens-designs.com, about 1,700 prescriptions largely derived from patents and historical publications. The model proposes "design seeds".
  - DiffOptics (differentiable ray tracing) refines the seeds, and the results are exported to Zemax for validation.
  - Covers metrology, IR objectives and aspheric mobile lenses.
  - The model is prompted, not trained. One example shows the refined design beating its retrieved reference patent on RMS spot.
- **LensCopilot** (Zhu, Wang, Zhang, CITA 2025, snippet): a knowledge-grounded LLM that compiles natural-language intent into a staged optimization program, with a curriculum over FoV and aperture.
- **ImagingBench** (Chung et al., arXiv:2607.07189, abstract): 20 computational-imaging tasks, including ray and wave optics. Agentic VLMs consistently trail specialized methods, and their outputs look plausible but are physically inaccurate.

**Non-LLM learning and global search.**
- **Curriculum learning for ab initio deep-learned refractive optics** (Yang, Fu, Heidrich; Nat. Commun. 2024; arXiv:2302.01089; full text): differentiable ray tracing, starting from random surfaces, with a curriculum that widens aperture and FoV. This is the "DeepLens" baseline in LensDesigner.
- **QGSO** (Gao et al., IEEE TCI 2025, arXiv:2404.19201, abstract): uses SA, GA and Adam to search for diverse initial structures, then jointly optimizes them with reconstruction networks. It generated OptiAgent's synthetic data and LensLib100K.
- **OptiNeuro** (Gao et al., arXiv:2510.09979, abstract): a large pool of start points, progressive pruning, then gradient refinement.
- **LensNet / DNN starting points** (Côté, Lalonde, Thibault; Optics Express 29(3), 2021; snippet): a network that maps first-order specs to a full prescription, trained on designs extrapolated from 80 lens structures.
- **Classic RL on lens optimization** (Fu, Stollenwerk, Holly; SPIE 12227, 2022, DOI 10.1117/12.2632425; snippet): a non-LLM RL agent picks which Cooke-triplet curvatures to vary, and least squares does the rest. Optiland's documentation also ships an RL tutorial for aspheric singlets (snippet).

**Takeaway:** the field has moved from learned start points (2020-21), through differentiable or global search (2023-25), to LLM agents (2026). Only one paper, OptiAgent, updates LLM weights with a physics reward, and it uses a paraxial tracer.

### 2.2 RL with simulator rewards in other design domains

**Analog circuits.** This is the most mature analogue.
- **SLIC:** see section 1.
- **SAFTAC** (Huang et al., arXiv:2611.08543, NeurIPS 2026, full text):
  - Qwen3-8B with 3-stage SFT plus GRPO on a SPICE reward of −1/0/+1 (−1 for a failed topology check, +1 when all specs are met).
  - 8,626 tasks over 10 circuit types, derived from 114 netlists. Targets come from Bayesian-optimization Pareto points. The test set has 64 instances per type, and circuit types are held out for OOD evaluation.
  - **Ablation: a partial-credit reward (fraction of specs met) did worse than the binary reward.** Worth testing against our continuous merit reward.
- **TL-GRPO** (Li et al., arXiv:2601.16480, abstract): turn-level GRPO for iterative analog sizing. A trajectory's value is set by its *best turn*, not by a sum. It beats GRPO and Bayesian optimization at an equal simulation budget with a 30B model.
- **AutoCircuit-RL** (arXiv:2506.03122, snippet): instruction tuning, then RL, for topology generation.

**Digital hardware (RTL).**
- **CodeV-R1** (arXiv:2505.24183, snippet): distillation, then DAPO RL with a rule-based testbench equivalence reward against golden Verilog. It filters out tasks the distilled model already solves 5 times out of 5, leaving about 3.1k. The 7B model reaches about 69% / 73% pass@1 on VerilogEval v2 / RTLLM.

**Chip placement.**
- **ChiPBench** (arXiv:2407.15026, snippet) and **An updated assessment of RL for macro placement** (arXiv:2302.11014, snippet) are cautionary: proxy rewards do not track end-to-end PPA. This argues for a full-simulator reward rather than a paraxial proxy.
- LLM and VLM floorplanning work is emerging (PDAgent-Bench arXiv:2606.17253, snippet) but is not RL-trained.

**CAD.**
- **CAD-Coder** (Guan et al., arXiv:2505.19713, NeurIPS 2025, abstract): SFT, then GRPO on CadQuery scripts, with a reward of Chamfer distance to the target plus format. Uses about 110k text-code-shape triplets.
- **CAD-RL** (arXiv:2508.10118, snippet): rewards for executability, geometry and external evaluation.

**GPU kernels and code optimization.** This is the closest analogue for scoring.
- **Kevin** (Baronio et al., arXiv:2507.11948, ICLR 2026, full text):
  - Multi-turn RL from QwQ-32B. Per-kernel score S = 0.3·1[correct] + speedup·1[correct].
  - Per-turn returns are discounted sums of future scores; γ = 0.4 worked best over 8 turns.
  - Correctness improves from 56% to 82%, and mean speedup from 0.53× to 1.10×.
  - Documents **reward hacking** (for example copying the reference), and a 7B distilled model failed to learn.
- **KernelBench** (Ouyang et al., arXiv:2502.10517, full text): see section 3.

**Molecules, proteins and materials.** In these domains the oracle is a learned surrogate or an expensive simulator.
- **Molecules:** RePO (arXiv:2603.05900), C-MORAL (arXiv:2604.23061) and DrugR (arXiv:2602.08213) apply GRPO-style RL to LLM molecular optimization against property or docking oracles (all snippet).
- **Proteins:** ProteinZero (arXiv:2506.07459, snippet) runs online RL on inverse folding with ESMFold and ddG rewards plus a diversity regularizer against mode collapse.
- **Materials:**
  - CrystalGym (Govindarajan et al., arXiv:2509.23156, abstract) is a DFT-reward RL environment. No algorithm solves all of its tasks, and it includes an LLM-RL case study.
  - Reinforcement fine-tuning for materials (arXiv:2504.02367, snippet) uses an ML interatomic potential as a cheap surrogate for DFT.

**Photonics and antennas.**
- Mostly agentic pipelines that do no RL training of the LLM: the metamaterial agent (arXiv:2506.06935), LLM4Laser (arXiv:2104.12145, where GPT wrote the FDTD and deep-RL code), and LADS antenna design (arXiv:2504.18271). All snippet level.

### 2.3 Gym-style benchmarks and how they score

| Benchmark | Score | Relevance to us |
|---|---|---|
| **KernelBench** (2502.10517, full text) | **fast_p**: the fraction of tasks that are correct *and* faster than the PyTorch reference by a factor p. fast_0 is plain correctness. 250 tasks in 3 levels. | A template for "fraction of patents restored to within x% of the original merit". |
| **Kevin** (2507.11948, full text) | Correctness rate, mean speedup vs reference, best-of-k over parallel × serial turns. | Serial refinement scaled better than parallel sampling. |
| **AlgoTune** (2507.15887, abstract) | Harmonic mean of speedup over reference solvers (1.0 = no gain). | A relative-to-reference aggregate. |
| **EngDesign** (Guo et al., 2509.16204, NeurIPS 2025 D&B, full text) | 101 tasks in 9 domains, 473 gradable items. Each task's simulator- or script-based evaluator returns pass/fail plus a 0-100 partial-credit score. | A multi-domain engineering benchmark with no optics tasks. Frontier models score low. |
| **MLGym** (Nathani et al., 2502.14499, abstract and HTML) | Performance profiles: the fraction of tasks within ratio τ of the best method. **AUP** is the area under that profile. Methods that fail to beat the baseline are pinned just behind it. | A robust way to aggregate heterogeneous per-patent merit scales. |
| **SLIC** (full text) | Pass@1 under a fixed turn budget, reported in distribution, on held-out topologies and on unseen nodes. | Matches our turn-budgeted repair loop. |
| **LensArena** (full text) | Success = RMS below a per-task threshold. Average RMS is reported over successful runs only. | The current optics yardstick. It has no relative-to-reference score and no split protocol. |
| **OptiDesignQA** (full text) | Success rate, EFFL relative error, initial and final RMS, each averaged over 10 samples. | Test set of 80 tasks. |

"Gap closed", (broken − agent) / (broken − reference), is not standard in the papers we read. The closest equivalents are speedup relative to a reference and fast_p. Defining it explicitly, together with pass@k at threshold levels of gap closed, would be a contribution.

### 2.4 How tasks are constructed from real data, and how splits avoid leakage

**Perturb a known-good artifact, then ask for a repair.**
- **SWE-smith** (Yang et al., 2504.21798, NeurIPS 2025 D&B, full text): builds the execution environment first, then breaks code in 4 ways: LM Modify, LM Rewrite, procedural AST edits, and combining bugs or mirroring real PRs. A task is kept only if it breaks existing tests. The result is 50k tasks from 128 repos, and a 32B model trained on it reaches 40.2% on SWE-bench Verified. This is the direct methodological analogue of perturbing a patent lens and asking for a fix.
- **SLIC:** fixed topologies with varied initial sizing and target specs.
- **OptiAgent:** masks 0/50/100% of prescription values and ablates the masking ratio. This is the only optics instance of partial-information repair.
- **CodeV-R1:** a round trip (code → NL → code) with an equivalence filter, plus difficulty filtering that drops tasks already solved 5 out of 5. This is useful for curriculum: drop perturbations the base model already fixes.

**Dataset sizes.**

| Dataset | Size |
|---|---|
| OptiDesignQA | 835 train / 80 test |
| LensArena | 120 tasks |
| LensLib100K | about 180k synthetic designs |
| lens-designs.com | about 1.7k designs |
| SAFTAC | 8,626 tasks from 114 netlists |
| SLIC | 41 topologies; 6,981 SFT samples |
| Kevin | about 180 KernelBench L1-L2 training tasks |
| SWE-smith | 50k tasks |

**Leakage control.**
- **SLIC:** structural holdout (unseen topologies) plus a different technology node, and an SFT split *by episode*.
- **SAFTAC:** held-out circuit types.
- **Kevin:** built an extra unseen eval set because KernelBench is small.
- **LensDesigner:** only an OOD argument, with no dedup.
- **OptiAgent:** no explicit split protocol described.

Recommendation for us: split by **patent family**, so that continuations and divisionals stay on one side, and hold out **lens types** (for example all microscope objectives of one form). Report in-family vs held-out-family results, as SLIC does, and dedup near-identical prescriptions across patents.

---

## 3. Reference list

V = verification level: F = full text read (PDF in `~/optivibe-training/papers/`), A = abstract or HTML read, S = search snippet only.

| # | Title | Authors | Year | ID | URL | V | Relevance |
|---|---|---|---|---|---|---|---|
| 1 | OptiAgent: A Physics-Driven Agentic Framework for Automated Optical Design | Geng, Sun, Gao, Hu, Yi, Qian, Hu, Bai, Wang | 2026 | arXiv:2602.23761 | https://arxiv.org/abs/2602.23761 | F | Closest: RL (DrGRPO) on Qwen3-4B for lens design, paraxial reward |
| 2 | LensDesigner: A Self-Improving Agent for Optical Lens Design | Sun, Liang, Xu, Gao, Geng, Gu, Wang, Paudel, Van Gool | 2026 | arXiv:2609.30450 | https://arxiv.org/abs/2609.30450 | F | Zemax/ZOS-API agent, LensArena, prompt-level learning |
| 3 | SLIC: Reinforcement Fine-Tuning Small LMs for Multi-Turn Analog Circuit Optimization | Xu, Gao, Ko, Hong, Lu, Yu, Zhang, Boning, Han | 2026 | arXiv:2611.13452 | https://arxiv.org/abs/2611.13452 | F | Closest template: multi-turn GRPO, 4-9B, held-out topologies |
| 4 | Prompt-to-prescription: towards generative design of diffraction-limited refractive optics | Maman, Ohana, Engelberg, Levy | 2026 | arXiv:2602.13893 | https://arxiv.org/abs/2602.13893 | F | LLM + RAG over patent-derived designs + DiffOptics; no training |
| 5 | SAFTAC: Simulation-Augmented Fine-Tuning of Open-Source LLMs for Analog Circuit Design | Huang, Sun, Zhang, Wei, Liu, Molter, Hanumolu, Rosenbaum, Hu, Zhang | 2026 | arXiv:2611.08543 | https://arxiv.org/abs/2611.08543 | F | SFT+GRPO on SPICE reward; binary beat partial reward |
| 6 | Kevin: Multi-Turn RL for Generating CUDA Kernels | Baronio, Marsella, Pan, Guo, Alberti | 2025 | arXiv:2507.11948 | https://arxiv.org/abs/2507.11948 | F | Multi-turn RL, discounted per-turn reward, reward hacking |
| 7 | KernelBench: Can LLMs Write Efficient GPU Kernels? | Ouyang, Guo, et al. | 2025 | arXiv:2502.10517 | https://arxiv.org/abs/2502.10517 | F | fast_p relative-to-reference metric |
| 8 | SWE-smith: Scaling Data for Software Engineering Agents | Yang et al. | 2025 | arXiv:2504.21798 | https://arxiv.org/abs/2504.21798 | F | Break-then-repair task synthesis at scale |
| 9 | Toward Engineering AGI: Benchmarking the Engineering Design Capabilities of LLMs (EngDesign) | Guo, Hu, et al. | 2025 | arXiv:2509.16204 | https://arxiv.org/abs/2509.16204 | F | Simulator-graded engineering design benchmark |
| 10 | Curriculum learning for ab initio deep learned refractive optics | Yang, Fu, Heidrich | 2024 | arXiv:2302.01089; DOI 10.1038/s41467-024-50835-7 | https://arxiv.org/abs/2302.01089 | F | Differentiable ray-tracing lens design ("DeepLens") |
| 11 | TL-GRPO: Turn-Level RL for Reasoning-Guided Iterative Optimization | Li, Li, et al. | 2026 | arXiv:2601.16480 | https://arxiv.org/abs/2601.16480 | A | Best-turn return for iterative design RL |
| 12 | Exploring Quasi-Global Solutions to Compound Lens Based Computational Imaging Systems (QGSO) | Gao, Jiang, Gao, Sun, Yang, Wang | 2024/2025 | arXiv:2404.19201 | https://arxiv.org/abs/2404.19201 | A | Global lens search; source of OptiAgent/LensLib data |
| 13 | Neuro-inspired automated lens design (OptiNeuro) | Gao, Sun, et al. | 2025 | arXiv:2510.09979 | https://arxiv.org/abs/2510.09979 | A | Automated aspheric lens design |
| 14 | Does AI Understand Imaging? (ImagingBench) | Chung, Zheng, Tan, Li, Zhang, Chen | 2026 | arXiv:2607.07189 | https://arxiv.org/abs/2607.07189 | A | Agents trail specialist optics/imaging methods |
| 15 | MLGym: A New Framework and Benchmark for Advancing AI Research Agents | Nathani et al. | 2025 | arXiv:2502.14499 | https://arxiv.org/abs/2502.14499 | A | Gym framing; AUP / performance profiles |
| 16 | AlgoTune: Can Language Models Speed Up General-Purpose Numerical Programs? | (see paper) | 2025 | arXiv:2507.15887 | https://arxiv.org/abs/2507.15887 | A | Harmonic-mean speedup vs reference |
| 17 | CAD-Coder: Text-to-CAD Generation with Chain-of-Thought and Geometric Reward | Guan, Wang, Xing, Zhang, Xu, Yu | 2025 | arXiv:2505.19713 | https://arxiv.org/abs/2505.19713 | A | GRPO with geometric (Chamfer) reward |
| 18 | CrystalGym: A New Benchmark for Materials Discovery Using RL | Govindarajan, Reymond, Clavaud, Phielipp, Miret, Chandar | 2025 | arXiv:2509.23156 | https://arxiv.org/abs/2509.23156 | A | DFT-reward gym; LLM-RL case study |
| 19 | QiMeng-CodeV-R1: Reasoning-Enhanced Verilog Generation | (see paper) | 2025 | arXiv:2505.24183 | https://arxiv.org/abs/2505.24183 | S | Testbench-equivalence reward; difficulty filtering |
| 20 | AutoCircuit-RL | (see paper) | 2025 | arXiv:2506.03122 | https://arxiv.org/abs/2506.03122 | S | RL refinement of circuit topology generation |
| 21 | ProteinZero: Self-Improving Protein Generation via Online RL | (see paper) | 2025 | arXiv:2506.07459 | https://arxiv.org/abs/2506.07459 | S | Structure-predictor reward + diversity regularizer |
| 22 | RePO (instruction-based molecular optimization) | (see paper) | 2026 | arXiv:2603.05900 | https://arxiv.org/abs/2603.05900 | S | GRPO + reference guidance, molecules |
| 23 | Reinforcement Fine-Tuning for Materials Design | (see paper) | 2025 | arXiv:2504.02367 | https://arxiv.org/abs/2504.02367 | S | MLIP surrogate reward instead of DFT |
| 24 | Benchmarking End-To-End Performance of AI-Based Chip Placement Algorithms (ChiPBench) | (see paper) | 2024 | arXiv:2407.15026 | https://arxiv.org/abs/2407.15026 | S | Proxy reward vs end-to-end metric gap |
| 25 | An Updated Assessment of RL for Macro Placement | (see paper) | 2023 | arXiv:2302.11014 | https://arxiv.org/abs/2302.11014 | S | Critique of RL placement claims |
| 26 | Deep learning-enabled framework for automatic lens design starting point generation | Côté, Lalonde, Thibault | 2021 | Optics Express 29(3):3841 | (DOI not verified) | S | Learned lens start points (LensNet) |
| 27 | Reinforcement learning for guiding optimization processes in optical design | Fu, Stollenwerk, Holly | 2022 | DOI 10.1117/12.2632425 | https://doi.org/10.1117/12.2632425 | S | Classic (non-LLM) RL in lens optimization |
| 28 | LensCopilot is all you need | Zhu, Wang, Zhang | 2025 | CITA 2025 | https://zhang-lab-thu.github.io/publication/lenscopilot-is-all-you-need-leveraging-a-knowledge-grounded-llm-for-automated-high-performance-lens-design | S | Knowledge-grounded LLM lens-design agent |
| 29 | Large Language Model-Based Intelligent Antenna Design System (LADS) | (see paper) | 2025 | arXiv:2504.18271 | https://arxiv.org/abs/2504.18271 | S | LLM-controlled antenna EM optimization |
| 30 | An Agentic Framework for Autonomous Metamaterial Modeling and Inverse Design | (see paper) | 2025 | arXiv:2506.06935 | https://arxiv.org/abs/2506.06935 | S | Agentic photonic inverse design (no RL) |

Downloaded PDFs (open access, arXiv), in `/home/linuxmachine/optivibe-training/papers/`:

```
2602.23761-optiagent.pdf
2609.30450-lensdesigner.pdf
2602.13893-prompt-to-prescription.pdf
2611.13452-slic.pdf
2611.08543-saftac.pdf
2507.11948-kevin.pdf
2502.10517-kernelbench.pdf
2504.21798-swe-smith.pdf
2509.16204-engdesign.pdf
2302.01089-curriculum-deeplens.pdf
```
| 30 | Deep reinforcement learning-based lens design | Yow, Zhang, Nobis, Wong, Menke, Wolleschensky, Török | 2026 | DOI 10.1364/OE.599246 | https://opg.optica.org/oe/fulltext.cfm?uri=oe-34-12-22785 | F | Nearest neighbour: SAC appends elements/air gaps, NA 0.25, no Zemax/DLS (last curvature solved), monochromatic, no baselines |
| 31 | Microscope objective lens design generation with reinforcement learning | Yow et al. | 2024 | DOI 10.1117/12.3011969 | https://doi.org/10.1117/12.3011969 | S | Same group's earlier RL start points for microscope objectives |
| 32 | Inferring the solution space of microscope objective lenses using deep learning | Côté, Zhang, Menke, Lalonde, Thibault | 2022 | DOI 10.1364/OE.451327 | https://doi.org/10.1364/OE.451327 | F | Transformer: spec + given lens sequence → 8 designs; 34 objectives from 448 patents (Zhang & Gross 2019); polychromatic, continuous glass |
| 39 | Systematic design of microscope objectives, parts I-III | Zhang, Gross | 2019 | Adv. Opt. Technol. 8(5):313-402 | (not looked up) | S | 448-patent microscope-objective database; possible cross-check for our 85 objectives |
| 33 | Lux Lens 4B | Fickel, Zhou | 2026 | project page | https://yavinfickel.com/work/lux-lens | A | Fixed-optimizer control: physics heuristic 85.81% beats RL 83.97% |
| 34 | Automated design of compound lenses with discrete-continuous optimization | CMU imaging group | 2025 | SIGGRAPH Asia 2025 | https://dl.acm.org/doi/abs/10.1145/3757377.3763850 | A | Transdimensional MCMC: add/remove/cement/split moves; glass is future work |
| 35 | HyperLens: Behavior-Guided Exploration of Optical Design Spaces | (see paper) | 2026 | arXiv:2612.13732 | https://arxiv.org/html/2612.13732v1 | A | Seidel-guided quality-diversity search; glass fixed per run; no structural moves |
| 36 | Does AI Understand Imaging? (ImagingBench), Lens System Design task | Chung et al. | 2026 | arXiv:2607.07189 | https://arxiv.org/abs/2607.07189 | A | Every agent fails lens design (best on-axis Strehl 0.023) |
| 37 | Combined rule-based and generative AI in the automated design of optical systems | Zoric et al. | 2025 | Optics Continuum 4(9):2233 | https://opg.optica.org/viewmedia.cfm?uri=optcon-4-9-2233&seq=0&html=true | A | GPT-4 writes optimizer macros; glass replaced by hand-coded rules |
| 38 | Automatic search for cemented doublets using the saddle point construction method | (see paper) | 2026 | JEOS 2026 | https://jeos.edpsciences.org/articles/jeos/full_html/2026/01/jeos20250093/jeos20250093.html | A | Non-learned automatic glass choice from a 34-glass Schott map |
