# Data mixture, curriculum and retention for domain RL on a ~9B model

Research note, 2026-12-10. The question: GRPO-style RL with verifiable simulator rewards on a ~9B open model,
with one target task family (microscope objectives) and a minority of related auxiliary families (camera,
telephoto, eyepiece, ...). Every paper cited below was opened (arXiv abstract and, where noted, the full text)
while writing this note. Numbers quoted come from those papers. Where a recommendation is an engineering
default rather than a result from the literature, the text says so.

## 1. Executive recommendation

| Topic | Recommendation | How well the literature supports it |
|---|---|---|
| Mixture | Start at about **75% target / 25% auxiliary**, sampled per batch. Run one cheap ablation: 100% target against 75/25, scored on **held-out microscope patents**. Keep the mix that wins on held-out target tasks. | **Weak.** No RLVR paper gives a target-vs-auxiliary ratio. The 75/25 split is a default, not a result. The evidence available says mixing domains raises the average across domains and can lower the peak on any single domain. [2507.17512] |
| Effective mixture | Log the mixture **after** filtering. Zero-variance filtering removes more prompts from hard families, so the mixture the gradient actually sees drifts away from the nominal one. | Measured drift: one family ran at 20.5% of completions against a 10% target. [2604.02007] |
| Difficulty filter | Drop groups whose rewards all match (reward std ≈ 0). Retire a task/seed once its rolling pass rate is ≥ 0.9. Weight sampling toward intermediate difficulty, e.g. probability ∝ (1 − success rate) with a floor. | **Strong** and consistent across reports. [2503.14476, 2510.13786, 2504.03380, 2501.12599] |
| Curriculum | Start with easier perturbations (milder specs or nearer starting points) and fade them out instead of holding them. Within each stage, mix difficulties instead of training on a single level. An online bandit over (family × difficulty) is optional. | **Moderate.** Gains are shown mostly on 1.5B-7B models and on puzzles and math. [2506.06632, 2604.18381, 2505.14970, 2507.17512] |
| Retention | Use on-policy RL with no SFT on the domain, or a small format-only SFT. Use **LoRA on all linear layers, MLP included**, with LR about 10× the full-fine-tuning LR. KL to the reference can be small or zero. Measure forgetting directly on a small general eval suite at every checkpoint. | **Strong** that RL forgets less than SFT and that LoRA is enough for RL. **Weak** on how much general data to mix in. [2509.04259, 2510.18874, 2507.00432, 2405.09673, LoRA Without Regret] |
| Task count | 50-300 base tasks, each with many perturbation seeds, is within the range where RLVR has worked. Reuse across many epochs is fine. The risk is **entropy collapse / memorization**, not too few gradient steps. Fresh perturbations every step are the remedy. **Hold out whole patents, not seeds.** | **Moderate-strong.** One example gave large math gains [2504.20571]. Qwen3's reasoning RL used 3,995 prompts. Reuse is effective [2509.25300]. Limited problem sets collapse entropy [2508.14029]. |
| Evidence of scaling | Report learning curves against compute at two or more model sizes, with a sigmoid fit. Report pass@1 **and** pass@k on held-out tasks, and the base model's pass@k as the ceiling. Run several seeds. | Method from [2510.13786, 2509.25300, 2504.13837]. |

The one experiment worth running first is a 2×2 at small scale: {100% target, 75/25} × {flat sampling, pass-rate-weighted
sampling}. Score it on held-out microscope patents plus a small general eval. Nothing published answers this for an
optical-design task, so this run gives the answer for this project.

## 2. Findings by topic

### 2.1 Mixture ratio and whether auxiliary tasks help

- **Combining domains trades peak for breadth.** On Qwen2.5-7B, Li et al. trained with GRPO on math, code and
  logic puzzles alone and in combination [2507.17512]. Training on all three gave the best overall average (56.57),
  above the best pair (50.89). The puzzle domain alone scored 61.98 on its own tasks. Adding other domains pulled it
  down: 55.15 with code, 49.78 with math, 49.73 with all three. Some pairs interfered strongly: math+puzzle cut the
  code average by about 22 points. Single-domain training sometimes transferred (puzzle training raised base MATH500
  from 56.4 to 68.4) and sometimes hurt (code training on the base model lowered math).
  - Our reading: the auxiliary lens families (camera, telephoto, eyepiece) are much closer to microscope objectives
    than code is to math. They share the simulator, the action vocabulary and the merit logic. Close relatives are
    more likely to transfer than to conflict, but this has to be measured.
- **The paper did not tune ratios.** It equalised the datasets at about 10k samples each, so no ratio can be taken from it.
- **Mixtures drift under filtering.** Apriel-Reasoner (15B) set a target mix of 40/25/15/10/10 across five domains
  and found that the realised share of completions drifted far from it, because domains differ in rollout length
  and difficulty [2604.02007]. Zero-advantage filtering then skews the mix further, since harder domains lose more
  groups. They added an adaptive sampler to hold the target ratio. They did not report a matched static-sampler
  run, so the accuracy effect of the sampler is unproven.
- **Mixture optimisation exists, but at a cost.** MoDoMoDo (2505.24871, found in search but not fetched in full)
  fits a predictor of RL outcome from mixture weights. That is overkill at our scale.
- **No published number for target-vs-auxiliary ratio in RLVR.** The 75/25 default is chosen to keep the target
  family dominant in each batch while auxiliary families still appear in nearly every batch at typical batch sizes.

### 2.2 Curriculum, ordering and difficulty filtering

- **Remove zero-signal groups.** With group-relative advantages, a group whose samples all get the same reward
  contributes no gradient. DAPO oversamples and keeps only prompts with mixed outcomes ("dynamic sampling") and
  reports no large wall-clock penalty [2503.14476]. ScaleRL drops such groups from the loss. It also removes a
  prompt for good once its historical pass rate reaches 0.9 ("no-positive-resampling") [2510.13786].
  With a continuous simulator reward, the equivalent test is reward std across the group falling below a small epsilon.
- **Intermediate difficulty is where learning happens.** Bae et al. show that expected improvement is lower-bounded
  by the variance of per-task success, which peaks at mid difficulty. Their balanced online filter gave up to +12% in
  under half the GRPO steps on math [2504.03380].
- **Prioritised and curriculum sampling.** Kimi k1.5 estimates difficulty as the pass rate of 10 samples from the
  SFT model. It starts with easier problems and samples each problem in proportion to 1 − its success rate. It also
  removes prompts that can be guessed without reasoning [2501.12599]. That last filter matters for us: drop
  perturbations the model can "solve" with a trivial action.
- **Easy-to-hard, then fade the easy tasks.** E2H Reasoner (1.5B-3B models) finds that easy tasks help early,
  but must be scheduled out to avoid overfitting. Small models failed under vanilla RL on hard tasks alone [2506.06632].
  In Li et al., staged easy-to-hard puzzle training beat mixed training (97.29 vs 94.29). Resetting the reference
  model and optimizer at each stage pushed it to 99.71 [2507.17512].
- **In low-data regimes, mix difficulties.** On procedurally generated tasks, mixed-complexity training sets gave
  up to 5× sample efficiency compared with easy-only sets, and skills learned on lower complexity carried over to
  higher complexity [2604.18381]. This fits our setup, where perturbation seeds give a difficulty knob.
- **Learned curricula.** SEC treats (category × difficulty) as bandit arms, rewarded by mean absolute advantage, and
  reports better balance when several domains train together [2505.14970]. This becomes worth doing when the families
  learn at visibly different rates.
- **Reward shape interacts with difficulty.** Li et al. found that binary rewards worked best on easy puzzles and
  that partial-credit rewards worked better on hard ones [2507.17512]. That supports keeping a graded simulator
  reward for hard microscope specs.

### 2.3 Keeping general capability

- **RL forgets much less than SFT.** RL's Razor: at matched new-task performance, RL keeps prior capability far
  better. Forgetting tracks the KL between the fine-tuned and base policy on the new task, and on-policy RL is
  implicitly biased toward low-KL solutions [2509.04259]. Retaining by Doing (Llama and Qwen) traces the effect to
  **on-policy data** itself, not to the explicit KL penalty or the advantage estimator [2510.18874]. Huan et al.
  trained Qwen3-14B on math only: RL transferred to other domains and SFT eroded them, with SFT showing large drift
  in representations and outputs [2507.00432]. SFT Memorizes, RL Generalizes agrees, and adds that a light SFT is
  still useful to stabilise the output format before RL [2501.17161].
- **KL penalty.** DAPO and the R1-Zero analysis drop the KL term for long reasoning RL [2503.14476, 2503.20783].
  ProRL keeps KL control and periodically resets the reference policy for long runs [2505.24864]. Because on-policy
  data does most of the anti-forgetting work [2510.18874], a small KL coefficient (or none) is fine if forgetting is
  measured directly. Add or raise the KL coefficient only if the general eval drops.
- **LoRA vs full fine-tuning.** For SFT, LoRA learns less and forgets less than full fine-tuning [2405.09673]. For
  policy-gradient RL, the Thinking Machines study reports that LoRA matches full fine-tuning even at rank 1, because
  each episode carries little information. It needs LoRA on **all** layers (MLP included; attention-only was worse)
  and an LR about 10× the full-FT LR [LoRA Without Regret, 2025]. Tina got strong reasoning gains with LoRA-RL on a
  1.5B model for a few dollars [2504.15777]. LoRA is therefore the right default: it costs little in RL and adds
  some retention margin.
- **Mixing in general data.** Large reports run a separate general-RL stage instead (Qwen3 used 20+ task types with
  rule-based and model-based rewards [2505.09388]). For a narrow domain adapter, no paper found gives a
  general-data ratio. Recommendation: measure first. Mix in general prompts only if the general eval regresses.

### 2.4 How many distinct tasks are enough

- One example raised Qwen2.5-Math-1.5B from 36.0% to 73.6% on MATH500, and two examples matched a 1.2k-example
  set. The gains held on 7B and Llama-3B models, and test accuracy kept improving after training accuracy saturated
  [2504.20571]. An entropy bonus was important.
- LIMR: 1,389 selected samples matched or beat the full 8,523 [2502.11886]. Qwen3's reasoning RL used only
  **3,995** query-verifier pairs, chosen to be learnable, as hard as possible, and broad in sub-domain [2505.09388].
  DAPO used 17k [2503.14476].
- Reuse is effective: across Qwen2.5 sizes, final performance depended mostly on total optimisation steps, not on
  how many unique samples were used [2509.25300].
- The risk with a small set is that **entropy collapses and pass@k plateaus**. The policy learns to repeat memorised
  solutions. SvS fixes this by synthesising variant problems with the same answers online, and gained +18 to +23
  points pass@32 on AIME [2508.14029]. Re-perturbing each patent with fresh seeds is the same idea, so draw new seeds
  every epoch rather than freezing a seed list.
- Diversity matters more than count: small diverse, mixed-difficulty sets beat larger homogeneous ones [2604.18381].
- **Conclusion:** 50-300 patent-derived tasks is a workable range if perturbations are fresh. It is at the low end,
  so diversity across design forms matters more than adding near-duplicates. Hold out about 15-20% of patents
  (by patent family, never just by seed) as the test set. Otherwise memorisation looks like generalisation.

### 2.5 Presenting 7-9B results as evidence that scales

- **Compute curves with fitted asymptotes.** ScaleRL fits sigmoids of reward against compute. It showed that fits
  from the early part of a run predict later performance, and that many recipe choices change efficiency rather
  than the asymptote [2510.13786]. The study ran on an 8B dense model and a 17B×16 MoE, so this is the accepted way
  to argue from small runs.
- **Several model sizes.** Tan et al. ran RL across Qwen2.5 sizes and found that larger models learn more
  efficiently per step and per sample, though the advantage shrinks with scale [2509.25300]. Showing the same trend
  at two sizes (e.g. ~4B and ~9B, plus 27B eval-only) is stronger evidence than one size.
- **Pass@k honesty.** Yue et al. show that RLVR mostly sharpens sampling of what the base model can already do: the
  base model overtakes at large k [2504.13837]. ProRL argues that long RL with resets can push past the base
  model's boundary [2505.24864]. Report pass@1 and pass@k on held-out tasks, with the base model's curve alongside.
- **Distillation caveat.** DeepSeek-R1 found that RL on Qwen-32B-Base (AIME 47.0) lost to distilling R1 into the
  same base (72.6), and that small models gain more from distillation [2501.12948]. A paper should present small-model
  RL as evidence about the **environment and reward**, not as the most efficient way to build a small model.
- **Multiple training seeds and held-out tasks.** These are standard in the cited reports and are cheap at 9B.

## 3. References (all fetched)

| # | Title | Authors | Year | arXiv | Relevance |
|---|---|---|---|---|---|
| 1 | Can One Domain Help Others? A Data-Centric Study on Multi-Domain Reasoning via RL | Y. Li, Z. Pan, H. Lin, M. Sun, C. He, L. Wu | 2025 | [2507.17512](https://arxiv.org/abs/2507.17512) | The main multi-domain RLVR study at 7B. Mixing domains raises the average and can lower a specialist domain. Also covers staged curriculum and binary vs partial rewards. |
| 2 | DAPO: An Open-Source LLM RL System at Scale | Q. Yu et al. | 2025 | [2503.14476](https://arxiv.org/abs/2503.14476) | Dynamic sampling (drop all-0/all-1 groups), clip-higher, token-level loss, no KL. |
| 3 | Understanding R1-Zero-Like Training: A Critical Perspective (Dr. GRPO) | Z. Liu, C. Chen, W. Li, P. Qi, T. Pang, C. Du, W. S. Lee, M. Lin | 2025 | [2503.20783](https://arxiv.org/abs/2503.20783) | A GRPO normalisation bias that inflates length, and the fix. Minimal 7B recipe. |
| 4 | Online Difficulty Filtering for Reasoning Oriented RL | S. Bae, J. Hong, M. Y. Lee, H. Kim, J. Nam, D. Kwak | 2025 | [2504.03380](https://arxiv.org/abs/2504.03380) | Theory and evidence that intermediate-difficulty prompts maximise learning. |
| 5 | Kimi k1.5: Scaling RL with LLMs | Kimi Team | 2025 | [2501.12599](https://arxiv.org/abs/2501.12599) | Pass-rate difficulty estimation, curriculum sampling, sampling ∝ 1 − success, removing prompts that can be guessed. |
| 6 | Curriculum RL from Easy to Hard Tasks Improves LLM Reasoning (E2H) | S. Parashar et al. | 2025 | [2506.06632](https://arxiv.org/abs/2506.06632) | Easy-to-hard scheduling with the easy tasks faded out, on 1.5-3B models. |
| 7 | Self-Evolving Curriculum for LLM Reasoning | X. Chen et al. | 2025 | [2505.14970](https://arxiv.org/abs/2505.14970) | A bandit curriculum over categories, rewarded by absolute advantage. Balances several domains. |
| 8 | Learning from Less: Measuring the Effectiveness of RLVR in Low Data and Compute Regimes | J. Bauer et al. | 2026 | [2604.18381](https://arxiv.org/abs/2604.18381) | Low-data RLVR: mixed difficulty gives up to 5× sample efficiency, and diversity beats size. |
| 9 | Apriel-Reasoner: RL Post-Training for General-Purpose and Efficient Reasoning | R. Pardinas, E. Kamalloo, D. Vazquez, A. Drouin | 2026 | [2604.02007](https://arxiv.org/abs/2604.02007) | A concrete 5-domain mix (40/25/15/10/10) and measured mixture drift under filtering. |
| 10 | RL's Razor: Why Online RL Forgets Less | I. Shenfeld, J. Pari, P. Agrawal | 2025 | [2509.04259](https://arxiv.org/abs/2509.04259) | Forgetting tracks KL to the base model. RL implicitly prefers low-KL solutions. |
| 11 | Retaining by Doing: The Role of On-Policy Data in Mitigating Forgetting | H. Chen, N. Razin, K. Narasimhan, D. Chen | 2025 | [2510.18874](https://arxiv.org/abs/2510.18874) | On-policy data, not the KL penalty, is what limits forgetting. |
| 12 | Does Math Reasoning Improve General LLM Capabilities? | M. Huan et al. | 2025 | [2507.00432](https://arxiv.org/abs/2507.00432) | On Qwen3-14B with math-only training, RL keeps and transfers general ability while SFT erodes it. |
| 13 | SFT Memorizes, RL Generalizes | T. Chu et al. | 2025 | [2501.17161](https://arxiv.org/abs/2501.17161) | RL generalises out of distribution. SFT before RL still helps fix the output format. |
| 14 | LoRA Learns Less and Forgets Less | D. Biderman et al. | 2024 | [2405.09673](https://arxiv.org/abs/2405.09673) | For SFT, LoRA forgets less and learns less than full fine-tuning. |
| 15 | LoRA Without Regret (blog, not arXiv) | J. Schulman and Thinking Machines | 2025 | [thinkingmachines.ai/blog/lora](https://thinkingmachines.ai/blog/lora/) | For RL, LoRA matches full FT even at rank 1. Needs all layers and about 10× the LR. |
| 16 | Tina: Tiny Reasoning Models via LoRA | S. Wang et al. | 2025 | [2504.15777](https://arxiv.org/abs/2504.15777) | Low-cost LoRA-RL on 1.5B reaches strong reasoning gains. |
| 17 | RL for Reasoning in LLMs with One Training Example | Y. Wang et al. | 2025 | [2504.20571](https://arxiv.org/abs/2504.20571) | One or two examples give large RLVR gains. Entropy bonus matters. Test accuracy keeps rising after training saturates. |
| 18 | LIMR: Less is More for RL Scaling | X. Li, H. Zou, P. Liu | 2025 | [2502.11886](https://arxiv.org/abs/2502.11886) | 1,389 selected samples match 8.5k. Selection beats quantity. |
| 19 | Qwen3 Technical Report | Qwen Team | 2025 | [2505.09388](https://arxiv.org/abs/2505.09388) | Reasoning RL on 3,995 curated pairs, a separate general-RL stage, and distillation for small models. |
| 20 | Scaling Behaviors of LLM RL Post-Training: An Empirical Study in Mathematical Reasoning | Z. Tan et al. | 2025 | [2509.25300](https://arxiv.org/abs/2509.25300) | Qwen2.5 0.5B-72B: larger models learn more efficiently, and reusing data is effective. |
| 21 | Beyond Pass@1: Self-play with Variational Problem Synthesis Sustains RLVR | X. Liang et al. | 2025 | [2508.14029](https://arxiv.org/abs/2508.14029) | A small fixed problem set leads to entropy collapse. Fresh variant problems fix it, which is the analogue of re-perturbing with seeds. |
| 22 | The Art of Scaling RL Compute for LLMs (ScaleRL) | D. Khatri et al. | 2025 | [2510.13786](https://arxiv.org/abs/2510.13786) | Sigmoid compute curves fitted on early runs predict larger ones. Covers zero-variance filtering and retiring prompts at pass rate ≥ 0.9. |
| 23 | Does RL Really Incentivize Reasoning Capacity Beyond the Base Model? | Y. Yue et al. | 2025 | [2504.13837](https://arxiv.org/abs/2504.13837) | Base models win at large k. Report pass@k alongside pass@1. |
| 24 | ProRL: Prolonged RL Expands Reasoning Boundaries | M. Liu et al. | 2025 | [2505.24864](https://arxiv.org/abs/2505.24864) | KL control with reference resets and a diverse task suite. Long RL can go past the base model. |
| 25 | DeepSeek-R1 | DeepSeek-AI | 2025 | [2501.12948](https://arxiv.org/abs/2501.12948) | RL on a 32B base lost to distillation into the same base. Language-consistency reward. |

Local PDFs (outside git): `/home/linuxmachine/optivibe-training/papers/` holds 2507.17512, 2503.14476,
2504.03380, 2509.04259, 2510.18874, 2405.09673, 2504.20571, 2508.14029 and 2510.13786.
