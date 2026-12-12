> agy research, 2026-12-12 (Gemini; not yet checked line by line). Erratum: section 6 says "beyond 5 unique lenses"; the run 4/5 pool is 94 lenses from 50 patents. Links are agy's; verify before citing.

# GRPO Group Size ($G$) Research for 4× H200 Optical-Design RL

*Every claim below is labeled **sourced** (primary link or internal doc/setup) or **inference**.*

## 1. What Published Work Says About GRPO Group Size ($G$)

- **DeepSeekMath** introduced GRPO with **$G = 64$**, max length 1,024 tokens, and training batch size 1,024 (**sourced**, [arXiv:2402.03300](https://arxiv.org/abs/2402.03300)). That large $G$ was cheap only because completions were ≤1k tokens (**inference**).
- **DeepSeek-R1** adopted the same group-normalized advantage $(r_i - \mu)/\sigma$ without publishing a systematic $G$-sweep in its technical report (**sourced**, [arXiv:2501.12948](https://arxiv.org/abs/2501.12948)).
- **DAPO** (Qwen2.5-32B long-CoT RL) used **512 prompts × $G = 16$** (8,192 rollouts/step; 16 mini-batch updates of 512) (**sourced**, [arXiv:2503.14476](https://arxiv.org/abs/2503.14476)).
- **Dr. GRPO** showed dividing by per-group $\text{std}$ introduces question-level difficulty bias (over-weighting low-spread prompts) and per-response length division inflates wrong-answer length; removing both ($\hat{A}_i = r_i - \mu$) improved token efficiency and stability (**sourced**, [arXiv:2503.20783](https://arxiv.org/abs/2503.20783)).
- **RLOO** (leave-one-out mean baseline, no $\text{std}$ division) showed **$k = 2$–$4$** rollouts per prompt outperformed PPO and RAFT ($k=4$) on continuous reward-model tasks (**sourced**, [arXiv:2402.14740](https://arxiv.org/abs/2402.14740)).
- **2-GRPO** tested minimal $G$ and found **$G = 2$** kept ~97.6% of $G = 16$ performance at 12.5% of rollouts and ~21% of training time, interpreting GRPO as contrastive variance reduction (**sourced**, [arXiv:2510.00977](https://arxiv.org/abs/2510.00977)).
- **ScaleRL** swept **$G \in \{8, 16, 24, 32\}$** at a fixed total rollout budget and found the $G$-vs-prompt split barely changed compute-scaling curves, while **larger global batch size** (up to 2,048 prompts) raised the asymptotic performance ceiling (**sourced**, [arXiv:2510.13786](https://arxiv.org/abs/2510.13786)).

**Takeaway:** The literature moved down from $G=64$ to $G=4$–$16$ (even $G=2$ on clean tasks); above the variance/collapse floor, $G$ is second-order compared to total batch scale (**inference**).

---

## 2. Fixed Rollout Budget: More Tasks ($B$) vs. Larger $G$

For a fixed rollout budget $N = B \times G$ per step:

1. **Task-level gradient noise (favors $B$):** In run 3 ($B = 5$), step-to-step reward swings reflected task sampling rather than learning (**sourced**, [rl-step-size-and-scaling.md](./rl-step-size-and-scaling.md)). ScaleRL confirmed small global batches plateau at lower asymptotic accuracy (**sourced**, [arXiv:2510.13786](https://arxiv.org/abs/2510.13786)). Raising $B$ from 8 to 16–24 cuts between-task gradient variance ~2–3× (**inference**).
2. **Task diversity (favors $B$, bounded by pool size):** At a fixed rollout budget in multi-turn agent RL, RAGEN (Table 1) found higher task diversity with smaller $G$ (e.g., $G = 4$) generalized better than larger $G$, as long as $G > 1$ (**sourced**, [arXiv:2504.20073](https://arxiv.org/abs/2504.20073)). However, our stabilized dataset had only 5 base patent lenses (**sourced**, [rl-step-size-and-scaling.md](./rl-step-size-and-scaling.md)); pushing $B$ far past the unique-lens count yields diminishing diversity until the pool expands (**inference**).
3. **Advantage-baseline variance (favors $G$, diminishing returns):** Group-mean standard error scales as $\sigma / \sqrt{G}$: $2 \to 6$ cuts error ~42%, whereas $6 \to 12$ cuts it only ~29% further (**inference**).
4. **Zero-variance groups (currently non-binding for us):** On binary pass/fail tasks, small $G$ produces all-0/all-1 zero-gradient groups (**sourced**, [arXiv:2503.14476](https://arxiv.org/abs/2503.14476)) and misses rare successes (**sourced**, [arXiv:2510.07431](https://arxiv.org/abs/2510.07431)). Our `frac_reward_zero_std` was 0% in run 3 (**sourced**, [rl-step-size-and-scaling.md](./rl-step-size-and-scaling.md)) and 0% in run 5 step 1 (14/48 positive, setup data), so zero-variance waste does not justify large $G$ today (**inference**).

**Takeaway:** At $B = 8$ and 0% zero-std groups, spend new budget on **$B$ before $G$** (**inference**).

---

## 3. Continuous, Noisy Reward vs. Pass/Fail

Our continuous, noisy reward (-1 to 1.2 from optimizer + physics simulator) alters the answer in two ways:

- **Eliminates the binary zero-variance floor:** Continuous scores rarely tie, so $G = 4$–$6$ retains full gradient signal without needing $G \ge 16$ (**inference**). RLOO succeeded at $k = 2$–$4$ on continuous rewards (**sourced**, [arXiv:2402.14740](https://arxiv.org/abs/2402.14740)).
- **Makes per-group $\text{std}$ division hazardous and $G=2$ riskier:** *Noise-corrected GRPO* proves noisy rewards attenuate gradients and make observed $\sigma_{\text{noisy}}$ mismatch clean $\sigma_{\text{clean}}$, biasing updates under per-group $\text{std}$ scaling (**sourced**, [arXiv:2510.18924](https://arxiv.org/abs/2510.18924)). Paired with Dr. GRPO's low-spread amplification result (**sourced**, [arXiv:2503.20783](https://arxiv.org/abs/2503.20783)), dividing by a small-group $\text{std}$ can blow up pure simulator noise when tries are close (**inference**).
- **TRL mitigation:** `GRPOConfig` supports `scale_rewards="batch"` (used by ScaleRL) and `scale_rewards="none"` with `loss_type="dr_grpo"` (**sourced**, [TRL GRPO Docs](https://huggingface.co/docs/trl/main/en/grpo_trainer); [arXiv:2510.13786](https://arxiv.org/abs/2510.13786)). Keeping **$G = 6$–$8$** averages down baseline noise ($\sigma_{\text{noise}}/\sqrt{G}$), while disabling per-group $\text{std}$ scaling avoids amplifying noise (**inference**).

---

## 4. Long, Multi-Turn, Agentic RL Papers

Agentic RL uses smaller $G$ ($4$–$16$) than DeepSeekMath ($64$) because long multi-turn contexts strain KV-cache memory, environment calls are slow, and straggler trajectories dominate step time (**inference**):

| System | Domain | Reported $B$ & $G$ | Citation |
|---|---|---|---|
| **SWE-RL** | Coding (continuous patch-similarity reward) | $B = 32$, $G = 16$ (512 rollouts/step) | **sourced**, [arXiv:2502.18449](https://arxiv.org/abs/2502.18449) |
| **Search-R1** | Multi-turn search + reasoning | Total batch 512; $G = 5$ per prompt | **sourced**, [arXiv:2503.09516](https://arxiv.org/abs/2503.09516); [arXiv:2505.10978](https://arxiv.org/abs/2505.10978) |
| **GiGPO** | ALFWorld / WebShop / Search QA | $B = 16$, $G = 8$ (WebShop); $G = 5$ (Search) | **sourced**, [arXiv:2505.10978](https://arxiv.org/abs/2505.10978) |
| **RAGEN (StarPO)** | Multi-turn agents | Prefers smaller $G = 4$ to raise $B$ | **sourced**, [arXiv:2504.20073](https://arxiv.org/abs/2504.20073) |

With mean ~45k and max ~131k tokens per episode, our context cost exceeds Search-R1/GiGPO, supporting **$G = 4$–$8$** to preserve task breadth (**inference**).

---

## 5. Related Techniques Worth Knowing

1. **Asynchronous / pipelined generation (highest impact for us):** **AReaL** decouples rollout and learner workers with staleness handling for up to 2.77× speedup (**sourced**, [arXiv:2505.24298](https://arxiv.org/abs/2505.24298)); **PipelineRL** pushes in-flight weights mid-generation for ~2× speedup on long sequences (**sourced**, [arXiv:2509.19128](https://arxiv.org/abs/2509.19128)). Since ~73% of our step is generation (80/110 min) governed by 131k-token stragglers (**sourced**, [rl-step-size-and-scaling.md](./rl-step-size-and-scaling.md)), splitting vLLM and trainer GPUs plus bounded-staleness async rollouts directly attacks our main bottleneck (**inference**).
2. **Dynamic sampling / prompt retirement:** **DAPO** filters $\text{std}=0$ groups and resamples to a fixed effective batch (**sourced**, [arXiv:2503.14476](https://arxiv.org/abs/2503.14476)); **ScaleRL** retires mastered prompts (pass rate ≥ 0.9) (**sourced**, [arXiv:2510.13786](https://arxiv.org/abs/2510.13786)). Unneeded at 0% zero-std today, but mastering-threshold retirement will help once easy lenses saturate (**inference**).
3. **Over-sampling then sub-selecting (PODS):** Generates $n$ rollouts and trains on the max-variance $m$ subset ($\ge 1.7\times$ faster convergence when training/backward dominates) (**sourced**, [arXiv:2504.13818](https://arxiv.org/abs/2504.13818)). Low priority while generation (80 min) dominates training (25 min), unless 131k-token backward passes bottleneck memory/time (**inference**).
4. **Adaptive / heterogeneous $G$ (Knapsack RL):** Assigns variable $G_i$ per prompt via knapsack optimization (~50% compute savings) (**sourced**, [arXiv:2509.25849](https://arxiv.org/abs/2509.25849)). Useful once we have a larger, difficulty-stratified lens pool (**inference**).

---

## 6. Recommendation for 4× H200 and Pilot Plan

Earlier estimates put 4× H200 at ~80–128 tries/step in ~25–30 min (**sourced**, [rl-step-size-and-scaling.md](./rl-step-size-and-scaling.md)). Spend that budget primarily on **$B$** (**inference**):

- **Default target:** **$B = 16$ tasks × $G = 6$ (96 tries/step)** — doubles task breadth vs. 8×6, halving between-task gradient variance while keeping our proven $G=6$ baseline (**inference**).
- **Trade-off alternatives** (**inference**):
  - **$16 \times 8 = 128$:** Choose if the pilot shows reward noise degrades $G=6$ advantage rankings and step latency stays acceptable.
  - **$24 \times 4 = 96$:** Choose *only if* reward noise is low **and** the lens pool has grown well beyond 5 unique lenses.
- **Pair with TRL reward scaling:** A/B `scale_rewards="batch"` (or `"none"` + `loss_type="dr_grpo"`) vs. `"group"` to prevent noise blow-up (**inference**, from [arXiv:2503.20783](https://arxiv.org/abs/2503.20783), [arXiv:2510.18924](https://arxiv.org/abs/2510.18924), [TRL GRPO Docs](https://huggingface.co/docs/trl/main/en/grpo_trainer)).

### Short Pilot (~10 steps, ~4–5 h on 4× H200)

1. **Collect 5 steps at $12 \times 8$ (96 tries/step), then offline bootstrap-subsample** each group to $G \in \{2, 4, 6\}$ (**inference**):
   - Measure **advantage rank correlation** and **sign-flip rate** vs. $G=8$, plus group-mean standard error. If $G=6$ holds Spearman $\rho > 0.92$ and $<10\%$ sign flips, lock in **$16 \times 6$**; if $G=4$ also holds, test **$24 \times 4$** (**inference**).
2. **Track during the pilot:**
   - **Held-out eval score** on fixed lenses (not training reward) (**sourced**, [rl-step-size-and-scaling.md](./rl-step-size-and-scaling.md)).
   - **Reward SNR & positivity:** within-group reward std, fraction of groups with zero positive tries, and simulator noise floor (re-score 5–10 identical rollouts if non-deterministic) (**inference**).
   - **Stability & stragglers:** step-to-step gradient norm variance under `"group"` vs. `"batch"`/`"none"`, plus p50 vs. p99 token length and vLLM straggler idle time to size the vLLM/trainer GPU split (**inference**).
