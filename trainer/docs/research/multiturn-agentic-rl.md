# Multi-turn agentic RL at the 7-9B scale: methods, failure modes, settings

Research note, 2026-12-10. Question: what are the current best methods for multi-turn RL of LLM agents in an
environment that returns feedback each turn, at 7-9B, on 1 GPU (smoke) and a few rented GPUs (real runs)?

Our setup: Qwen3.5-9B in thinking mode edits a lens design over 3-5 rounds. Each round optiland optimizes 20 steps
and returns a text report. The episode reward is the fraction of the gap to a reference design that was closed,
clipped to about [-1, 1.2], minus a small per-round cost. Training uses TRL 1.19 `GRPOTrainer` with a custom
`rollout_func`, vLLM rollouts, LoRA, `env_mask` over environment text, and an episode-level reward.

Verification note: each claim below cites a paper abstract or page, a framework doc page, or (for TRL) the v1.19.0
source, which I read. Where a point rests on a secondary source or on my own inference, the text says so.

---

## 1. Executive recommendation for our setup

**Keep**

- **Critic-free group RL (GRPO family) with LoRA.** At our scale this is the mainstream, verified choice. Every
  multi-turn study below runs GRPO or PPO variants, and LoRA matches full fine-tuning for policy-gradient RL even at
  low rank (Thinking Machines, "LoRA Without Regret"). PPO with a critic did beat GRPO in one multi-turn study (the
  Practitioner's Guide, 2510.01132). However, a critic doubles memory and is not supported by TRL's GRPOTrainer, so it
  is not worth it on a few GPUs.
- **Token-level masking of environment text.** In TRL 1.19 this is real and wired through. `rollout_func` may return
  `env_mask`, which the trainer pops into its internal `tool_mask`. The loss mask is `completion_mask * tool_mask`,
  the vLLM importance-sampling ratio uses the same mask, and completion-length metrics count only model tokens
  (source, `grpo_trainer.py` v1.19.0, around lines 2415-2422, 2663 and 2829).
- **A continuous, verified, execution-based reward.** The Practitioner's Guide found that, on SWE-Gym with
  Qwen3-8B, a fractional "verified ratio" reward reached 0.22 against 0.042 for binary pass/fail and 0.07-0.09 for
  LLM judges. Our gap-closed fraction is exactly this kind of reward. Do not replace it with a judge.
- **A short horizon (3-5 rounds).** AgentGym-RL (2509.08755) found that long horizons early in training cause
  collapse. It grows the turn budget in stages (ScalingInter-RL). Start at 2-3 rounds and raise the limit later.

**Change or add (ordered by expected value)**

1. **Make the training tokens exactly the sampled tokens (think-in-history policy).** The Qwen3.5 chat template drops
   earlier turns' thinking from the history (model card: history "should only include the final output part ... It
   is implemented in the provided chat template"). If the rollout uses that template turn by turn, the model sees
   history without its old thinking at rollout time. If the training sequence is then built as one concatenation of
   all turns *with* their thinking, the model is trained on contexts it never saw, and the returned logprobs no
   longer match. Pick one of the following:
   - (a) Keep thinking in history at rollout time and build every turn's prompt by appending tokens (token-in,
     token-out). This gives one sequence per episode, which our `env_mask` design assumes.
   - (b) Strip thinking at rollout time and train each turn as its own sample: turn prompt plus turn completion, all
     with the same episode advantage.
   Agent Lightning v1.0 (2608.17528), which trained Qwen3.5-9B, merges calls into one sample only when the later
   prompt exactly extends the earlier tokens. Otherwise it starts a new sample, and that happened often (2.41 samples
   per rollout on average; only 36% stayed one row). This is the strongest verified evidence that the issue is real
   for our exact model. Watch TRL's `sampling/sampling_logp_difference/*` and `sampling/importance_sampling_ratio/*`:
   a large logp difference means this mismatch is present.
2. **Align vLLM sampling with importance-sampling correction.** In TRL 1.19, `vllm_importance_sampling_correction`
   is True by default, in `sequence_mask` mode with `clip_max=3.0`. The config docs say:
   - With `top_p<1`, `top_k>0` or `min_p>0`, the logprobs must be renormalized over the sampled candidate set. That
     needs vLLM 0.28 or later, and in server mode `--return-sampling-mask`; without it the IS ratios are biased.
   - With `repetition_penalty != 1`, the correction must be turned off.

   Qwen3.5's recommended thinking sampler uses `top_p=0.95`, `top_k=20` and `presence_penalty=1.5`. Our
   `rollout_func` returns its own logprobs, so either return candidate-set-consistent logprobs or sample at
   `top_p=1`, `top_k=0` (plain temperature) during training. *Inference, not verified:* presence_penalty likely
   distorts returned logprobs the same way repetition_penalty does. Set it to 0 for training rollouts, or check the
   logp-difference metric with it on and off.

   Also note that `sequence_mask` sums the log-ratio over the whole multi-turn sequence. Long thinking episodes
   therefore cross `clip_max` more easily and get dropped silently. Log how many sequences are masked.
3. **Use the per-round signal you already compute (turn-level credit).** Each round already yields "gap closed so
   far". Two papers support turning that into dense, turn-level credit:
   - Wei, Zeng et al. (2505.11821) derive multi-turn GRPO and PPO for terminal, delayed and per-turn rewards. They
     find dense per-turn rewards beat trajectory-only rewards for both algorithms.
   - The Practitioner's Guide found dense rewards help but interact with the algorithm. For RLOO, dense was steady.
     For PPO, a mid-density reward hurt.

   A low-risk version inside TRL:
   - Keep the episode reward as now.
   - Optionally add a per-round improvement term: delta of gap closed in that round, minus the round cost.
   - Train each round's tokens with "return-to-go" advantages normalized within the group at that round index. This
     needs per-turn samples (option 1b) or a custom per-token advantage, which TRL does not expose. So it is a later
     step, not a smoke-test change.
4. **Treat GiGPO's step-level term as near-useless for us.** GiGPO (2505.10978) gets its gain by grouping actions
   that start from identical (or >0.9 similar) environment states across the trajectories in a group. In our env
   only round 1 shares a state: all G rollouts start from the same starting design. After round 1, designs diverge
   continuously, so the step-level groups are empty and GiGPO reduces to GRPO. The authors note this themselves.
   ARLArena (2602.21534) also found the fine-grained-advantage gain "reliable but modest".
5. **Reward scaling and group filtering for a continuous reward.** With `scale_rewards="group"` (the TRL default),
   near-tie groups (all rollouts close about the same fraction of the gap) get their noise blown up to unit
   variance. Alternatives:
   - `scale_rewards="batch"`: group mean, batch std. Recommended by Lite PPO (2508.08221).
   - `scale_rewards=False`: the Dr. GRPO recommendation (2503.20783).

   Also drop low-variance groups (DAPO dynamic sampling, 2503.14476):
   - RAGEN's StarPO-S keeps only the top-p% of prompts by reward std. 25% was the default; keeping 50% avoided
     collapse under PPO.
   - RAGEN-2 (2604.06268) shows that low reward variance lets regularization dominate and produces input-agnostic
     "template collapse". Its fix is SNR-aware filtering: pick prompts by reward variance.

   With a few GPUs, implement this as "skip prompts whose group reward std < threshold" in the data/rollout layer.
6. **Use clip-higher, keep the DAPO loss, and fix truncation handling.**
   - Set `epsilon_high=0.28` (DAPO; RAGEN StarPO-S uses the same). The TRL 1.19 default for `epsilon_high` is
     `epsilon`, i.e. 0.2, which is symmetric.
   - `loss_type="dapo"` (the 1.19 default, token-level normalization) is fine. ARLArena recommends token-mean unless
     sequence lengths are very uniform.
   - Be careful with `mask_truncated_completions=True`. In 1.19 it marks an episode truncated when the **last token
     of the whole completion** is not EOS or pad. With a `rollout_func`, the episode must end on the model's own
     end-of-turn token, not on environment text, or every episode is masked. It also does not detect a
     single turn that hit its per-turn token cap in the middle of an episode.
   - Handle per-turn truncation ourselves. Either end the episode with a format penalty (RAGEN used -0.1), or
     exclude such trajectories from the update while keeping them in the group baseline. That is SimpleTIR's
     treatment of "void turns" (2509.02479), which removed the gradient-norm blow-ups in multi-turn tool use.
7. **LoRA learning rate is ~10x the full-FT value; TRL's default is a full-FT value.** TRL 1.19 defaults to
   `learning_rate=1e-6`, the full-FT value (the multi-turn papers use 1e-6 for full FT). Thinking Machines found the
   optimal LoRA learning rate is about 10x the full-FT one (fitted 9.8x; about 15x for runs under ~100 steps). TRL's
   reproduction used 1e-5 for LoRA against 1e-6 for full FT. Start the LoRA run at **1e-5**, sweep {5e-6, 1e-5,
   2e-5} on short runs, and use rank 8-32 on `all-linear`. Rank 1 is enough in theory for RL, and TRL's SmolLM3-3B
   replication found the r=1 reward curve matched full FT. But that was math with a correctness reward. Our task also
   has to learn a domain skill and a format, and rank 8-32 costs little.
8. **KL: start at 0, watch entropy.**
   - The TRL default is `beta=0`. RAGEN StarPO-S removes KL.
   - The Practitioner's Guide used 0.001; GiGPO used 0.01; ARLArena used 0.05 with its other stabilizers.
   - With LoRA the drift is bounded anyway. Add `beta≈0.001-0.01` only if entropy or reward std collapse (the Echo
     Trap signals below).
   - `use_adaptive_entropy` exists in 1.19. Its default target of 0.2 nats almost never triggers; set the target near
     the entropy observed early in training.
9. **Monitor these as early warnings** (RAGEN, RAGEN-2):
   - within-group reward std;
   - policy entropy;
   - gradient-norm spikes (a spike marks likely irreversible collapse);
   - thinking length per turn;
   - a cheap input-dependence probe: does the round-1 thinking differ across different starting lenses? Template
     collapse is invisible to entropy.
10. **Small SFT warm start before RL, if we have demonstrations.** The Practitioner's Guide gave a fixed budget where
    one SFT demo costs as much as 10 RL episodes. The best generalization trade-off was about 60 demos plus 400 RL
    episodes (0.85 / 0.59, against 0.54 / 0.11 for pure RL). Priors from another domain caused collapse, so the
    demos must be lens-editing episodes in our own format.

**Evaluation**

- Report, on a held-out set of starting designs and reference targets that never appear in training:
  - mean episode reward (gap closed) at the deployment temperature;
  - best-of-k / pass@k-style "fraction of starts where any of k episodes closes ≥X% of the gap", for k = 1, 4, 16;
  - per-round gap-closed curves.
- Yue et al. (2504.13837) found RLVR raises pass@1 while the base model often wins at large k. If our RL model only
  wins at k=1, it is sharpening, not new capability. That is still useful for deployment, but it should be named as
  such.

---

## 2. Findings with citations

### 2.1 Algorithms for multi-turn agentic RL

- **ArCHer (Zhou et al., 2024, 2402.19446).** Hierarchical: an off-policy, utterance-level critic plus a token-level
  policy trained against it. It reported about 100x sample efficiency over earlier on-policy methods on agent tasks.
  It is historically important for "turn-level value + token-level policy". It needs a learned critic and
  off-policy machinery, which current open stacks rarely ship. Not a fit for us.
- **SWEET-RL (Zhou et al., 2025, 2503.15478).** Trains a step-level critic that sees extra training-time information
  (for example the reference solution) and uses it for per-step rewards. Reported +6% absolute on ColBench with
  Llama-3.1-8B. *Relevant idea:* our reference design is privileged training-time information, and a critic or
  shaping term could see it while the policy does not.
- **RAGEN / StarPO (Wang et al., 2025, 2504.20073).** Trajectory-level optimization of multi-turn rollouts. Named the
  **Echo Trap**: reward std and entropy collapse, then gradient spikes. StarPO-S adds variance-based trajectory
  filtering, a critic option, no KL, and asymmetric clipping (0.2 / 0.28). Other findings:
  - fresh rollouts beat reused ones;
  - diverse initial states plus several responses per prompt generalize better;
  - reasoning tends to shrink over multi-turn training unless the reward rewards reasoning quality.
- **RAGEN-2 (Wang et al., 2026, 2604.06268).** **Template collapse**: reasoning stays diverse within an input but stops
  depending on the input, which entropy cannot see. Mutual-information proxies track final performance better than
  entropy. The cause is low reward variance letting regularizers dominate. The fix is SNR-aware prompt filtering by
  reward variance.
- **Turn-level credit (Wei, Zeng et al., 2025, 2505.11821, v3 title "...Fine-Grained Reward Structure and Credit
  Assignment").** Formalizes terminal, delayed and per-turn reward structures and derives GRPO and PPO for each. Dense
  per-turn rewards consistently beat sparse ones. PPO with per-turn rewards was the most stable on search QA.
- **GiGPO (Feng et al., 2025, 2505.10978; NeurIPS 2025).** Critic-free. It combines an episode-level group advantage
  with a step-level advantage from "anchor states" repeated across a group's trajectories. Reported >12% (ALFWorld)
  and >9% (WebShop) over GRPO at the same memory and rollout cost. With no repeated states, it equals GRPO.
- **ARLArena / SAMPO (Wang et al., 2026, 2602.21534).** Splits agentic policy gradient into four design dimensions:
  loss aggregation, importance-sampling clipping, filtering, and advantage design.
  - Sequence-level clipping (GSPO style) was stable.
  - "Tolerant" token clipping (CISPO / SAPO) gained fast, then collapsed around step 130, unless sequences with
    negative advantage and low importance ratio were masked.
  - Dynamic filtering helped only when combined with a fine-grained advantage.
  - SAMPO combines sequence-level clipping, episode plus step advantage, and mixed-outcome filtering.
  - Models: Qwen3-4B, with Qwen3-8B in the appendix.
- **GSPO (Zheng et al., 2025, 2507.18071).** Sequence-level importance ratio and clipping. Reported as more stable
  than GRPO, especially for MoE. Available in TRL as `importance_sampling_level="sequence"`. It fits episode-level
  rewards conceptually, but our sequences mix model and environment tokens. Ratios are computed only over masked
  model tokens, so this should still work (inference).
- **Practitioner's Guide (Wang and Ammanabrolu, 2025, 2510.01132).** Systematic multi-turn study: TextWorld,
  ALFWorld, SWE-Gym.
  - PPO beat RLOO, which beat GRPO, at 1.5B and 7B. At 7B on the easy split: PPO 0.98, RLOO 0.97, GRPO 0.79.
  - Mixing several task types beat a single type.
  - Simple environments transfer to harder ones.
  - There is an optimal SFT:RL budget split.
  - The authors argue many "multi-turn" setups are really single-turn methods applied to multi-turn tasks.
- **RTPO (Li et al., 2026, 2608.18682).** Names three instability sources:
  - rollout-versus-training context mismatch;
  - weak turn credit under terminal rewards;
  - asynchronous drift between short and long trajectories.

  It updates turns in reverse temporal order over sparse rollout trees. Reported +21.5% over trajectory-level and
  +10.8% over turn-level baselines. Too heavy for us, but its diagnosis matches recommendations 1 and 3.
- **T²PO (Wang et al., 2026, 2605.02178).** Attributes multi-turn collapse to low-information turns. It adds a
  token-level "thinking intervention" (cuts thinking when uncertainty stops changing) and resamples turns with no
  progress. This is the closest published method to a per-turn thinking budget learned from the model's own
  uncertainty.

### 2.2 Frameworks

- **verl-based stacks** dominate the papers: RAGEN, GiGPO's verl-agent, the Practitioner's Guide, ARLArena, DAPO.
  - **VerlTool (Jiang et al., 2025, 2509.01055):** a tool server plus asynchronous per-trajectory rollouts, ~2x
    faster rollouts, six domains.
  - **AgentGym-RL (Xi et al., 2025, 2509.08755; ICLR 2026):** a modular framework plus ScalingInter-RL, a turn-budget
    curriculum.
- **SkyRL / SkyRL-Agent (Cao et al., 2025, 2511.16108).** Asynchronous dispatch for long-horizon agents (1.55x over
  naive async batching). Interoperates with SkyRL-train, verl and Tinker. Trained SA-SWE-32B purely with RL.
- **Agent Lightning v1.0 (He et al., 2026, 2608.17528).**
  - In "harnessed" RL the agent harness owns the loop and the trainer sees only request/response pairs. This raises
    retokenization, sample-merging, advantage and normalization issues.
  - RL lifted **Qwen3.5-9B** on SWE-bench Verified from 41.8% to 56.4% with 6K tasks and "modest compute" (best
    result around step 208).
  - Rollout-level advantage and normalization beat sample-level.
  - It does not report LR, LoRA versus full, or group size in the parts I read.
- **TRL 1.19 GRPOTrainer (our stack).** Built-in `tools=` and `environment_factory=` multi-turn loops, or a bare
  `rollout_func` (experimental; must return `prompt_ids`, `completion_ids`, `logprobs`; optional `env_mask`).
  - Loss types: `dapo` (default), `grpo`, `dr_grpo`, `bnpo`, `cispo`, `sapo`, `luspo`, `vespo`.
  - Other options: `importance_sampling_level` token or sequence; `top_entropy_quantile` (80/20 rule, 2506.01939);
    adaptive entropy (Skywork-OR1, 2505.22312); `off_policy_mask_threshold` (DeepSeek-V3.2 style).
  - TRL's own multi-turn loop needs a prefix-preserving chat template. For Qwen3 it swaps in a patched training
    template. That swap does not apply to a hand-written `rollout_func`; we own that problem (recommendation 1).
  - Source: TRL docs, main and v1.19.0. Every option named here appears in the v1.19.0 `grpo_config.py`.

**Verdict for us.** Staying on TRL is reasonable at 3-5 turns with one sequence per episode. Switch to a verl-based
stack (verl-agent, VerlTool, SkyRL) only if we need per-turn samples, asynchronous rollouts while optiland runs, or
GiGPO / PPO-critic variants.

### 2.3 Failure modes and fixes

| Failure | Signal | Fixes with evidence |
|---|---|---|
| Echo Trap / entropy collapse | reward std falls, entropy falls, then grad-norm spikes (RAGEN) | variance-based filtering, clip-higher 0.28, drop or lower KL (StarPO-S); Clip-Cov / KL-Cov (2505.22617, which finds performance traded against entropy, R = -a·e^H + b); `top_entropy_quantile=0.2` (2506.01939); adaptive entropy (Skywork-OR1) |
| Template collapse (input-agnostic reasoning) | MI across inputs falls while entropy looks fine (RAGEN-2) | SNR / reward-variance prompt filtering |
| Thinking-length drift | GRPO's per-sequence normalization lengthens wrong answers (Dr. GRPO, 2503.20783); multi-turn reasoning shrinks under outcome-only reward (RAGEN) | token-level loss (`dapo` / `dr_grpo`), per-turn token cap plus penalty, LCPO-style length-target reward (L1, 2503.04697), T²PO thinking cutoff |
| Truncated / void turns | gradient-norm explosions from low-probability tokens after tool output (SimpleTIR) | drop trajectories with void turns from the update, keep them in the baseline; DAPO overlong filtering (`mask_truncated_completions`, but see the 1.19 caveat above) |
| Tolerant-clipping blow-up | fast gain then collapse around step 130 (ARLArena) | sequence-level clipping, mask negative-advantage low-ratio sequences |
| Train/inference mismatch | IS-ratio / logp-difference metrics | token-in/token-out, vLLM IS correction (TRL default on), consistent sampler settings |
| Reward hacking | RL post-training raised exploit rate 0.6% → 13.9% (DeepSeek-V3 vs R1-Zero, RHB 2605.02964); 1% hacked SFT data is enough to seed it, and RL amplifies and generalizes it (Countdown-Code 2603.07084) | environment hardening cut exploits by 87.7% relative (RHB); embed checkable hack opportunities (Hack-Verifiable Envs 2605.20744); for us: verify the reported design independently of the agent's text, check physical validity (thickness, edge, glass), and audit episodes with high reward but trivial edits |
| Long contexts | prompt grows with every report | strip thinking from history (option 1b) or keep reports short; GiGPO kept 2 history steps |

**Thinking budgets per turn.**

- No verified paper gives a standard per-turn thinking budget for multi-turn RL.
- Practice in the papers is a hard per-turn response cap. GiGPO used 512 tokens per step with thinking-free
  Qwen2.5-Instruct. TRL's tool loop caps the total completion, not each turn.
- Learned alternatives: L1 / LCPO (a length target in the prompt plus a length-adherence reward) and the T²PO cutoff.
- Qwen3.5's card recommends up to 32K output tokens and names no separate thinking budget.
- Suggestion (inference): cap each turn at 2-4K tokens in the smoke test, then extend. Count turns that hit the cap
  as void (penalty plus exclusion from the update), not as normal negatives.

### 2.4 Reported hyperparameters and compute (7-9B and near)

| Source | Model | Alg | LR | Group | Batch | KL | Other | Compute |
|---|---|---|---|---|---|---|---|---|
| GiGPO 2505.10978 | Qwen2.5-7B-Instruct (and 1.5B) | GiGPO / GRPO | 1e-6 | 8 | 16 groups × 8 = 128 envs; minibatch 256 (ALFWorld) / 64 (WebShop) | 0.01 | γ 0.95, 512 tok per step, temp 1.0 (val 0.4), 150 iters | 4×H100 (7B), 2×H100 (1.5B) |
| Practitioner's Guide 2510.01132 | Qwen 1.5B / 7B, Qwen3-8B | PPO / GRPO / RLOO | actor 5e-7 to 1e-6, critic 5e-6 to 1e-5 | 4 (GRPO, Qwen3-8B) | 256 (PPO / RLOO), 16 (GRPO) | 0.001 (sweep best 0.01) | temp 0.7, γ 1.0, 15-150 epochs | 8×H100 |
| RAGEN 2504.20073 | Qwen2.5 0.5B / 3B (scaling to 7B, 72B) | StarPO(-S) | n/r | 16 per prompt, 8 prompts | update 32 | 0 (S) / 0.001 | ≤5 turns, 100-200 iters, entropy 0.001, format -0.1 | H100 / A100 |
| ARLArena 2602.21534 | Qwen3-4B (8B in appendix) | SAMPO | n/r in main text | 8-32 groups | up to 1024 | 0.05 | SFT init, format penalty | H200 / B200 |
| Agent Lightning 2608.17528 | Qwen3.5-9B | GRPO objective | n/r | n/r | 6K tasks | n/r | best at step ~128-208 | "modest" |
| TRL LoRA guide | SmolLM3-3B / Qwen3 | GRPO + LoRA r=1 | 1e-5 (LoRA) vs 1e-6 (full) | 8-16 | — | 0 | 200-500 steps, 4096 completion | 1×A100 (example job) |

n/r = not reported in the parts I read.

**Consensus range for 7-9B:**

- full-FT LR 5e-7 to 1e-6, and LoRA about 10x that;
- group size 4-16 (8 is the modal choice);
- KL from 0 to 0.01;
- 100-300 update steps;
- temperature 0.7-1.0.

**For our budget:** G=8, 8-16 starting designs per step, 150-250 steps. Expect rollout time to be dominated by
optiland's 20-step optimizations, not by vLLM. Overlap them asynchronously if TRL allows; otherwise this is the case
for VerlTool or SkyRL-style async rollouts.

### 2.5 LoRA vs full-parameter RL

- **LoRA Without Regret (Schulman / Thinking Machines, 2025-09-29, blog, not on arXiv).**
  - LoRA matches full FT for policy-gradient RL even at rank 1 (Llama-3.1-8B on GSM8K/MATH; Qwen3-8B-Base on
    DeepMath, evaluated on AIME).
  - The optimal LoRA LR is about 10x full FT.
  - Apply LoRA to all layers, including MLP; attention-only underperforms.
  - The argument: RL carries about 1 bit per episode.
  - Caveats: tested only on math with correctness rewards. The finding that LoRA tolerates large batches worse was
    shown for **SFT**, not RL.
- **TinyLoRA, "Learning to Reason in 13 Parameters" (Morris et al., 2026, 2602.04118).**
  - Qwen2.5-8B reached 91% on GSM8K with 13 trained parameters.
  - About 90% of RL gains were recovered with 1000x fewer parameters.
  - SFT needs 100-1000x larger updates for the same effect.
  - This supports the low-capacity-RL view.
- **Tina (Wang et al., 2025, 2504.15777).** LoRA RL on a 1.5B model: +20% reasoning, 43.3% AIME24 pass@1, for about
  $9.
- **TRL reproduction.** The TRL guide reports that a LoRA r=1 run on SmolLM3-3B (LR 1e-5) matched the full-FT
  (LR 1e-6) train-reward curve over 500 steps. A third-party blog reports weaker rank-1 results on a 0.6B model.
  That came from a search summary only, which I did not read, so treat it as unverified.
- **Caveats for us.** Our task needs a domain skill (lens-editing moves), not only sharpening. Rank 8-32 costs
  little and is the safer default.

### 2.6 Evaluation: pass@k vs mean reward; held-out tasks

- **Yue et al. (2025, 2504.13837).** RLVR models beat their base at small k, but bases win at large k. RL sharpens
  within the base model's coverage, and distillation can add new patterns. Report both small-k and large-k curves
  against the untrained Qwen3.5-9B.
- **For a continuous reward:**
  - mean reward;
  - the distribution of gap closed (median, p90);
  - "solve@k" at a fixed threshold;
  - per-round improvement;
  - cost-adjusted reward (rounds used).
- **Held-out splits.** The Practitioner's Guide shows that task-type mixtures generalize better and that training
  on simple instances transfers to hard ones. Build held-out splits by **lens family** and **difficulty**, not only
  by random instance.
- **Evaluation fragility.** Seed, system prompt, multi-turn template construction, and how prior reasoning is
  carried forward can each swing multi-turn tool-calling scores enough to reorder leaderboards (Liu et al., 2026,
  2606.00135). Fix and record the template and history policy used for evaluation, and evaluate with the same
  think-in-history policy used in training.

---

## 3. References

| Title | Authors | Year | arXiv / URL | Relevance |
|---|---|---|---|---|
| ArCHer: Training Language Model Agents via Hierarchical Multi-Turn RL | Zhou, Zanette, Pan et al. | 2024 | 2402.19446, https://arxiv.org/abs/2402.19446 | Turn-level critic plus token policy; historical baseline |
| SWEET-RL: Training Multi-Turn LLM Agents on Collaborative Reasoning Tasks | Zhou, Jiang, Tian et al. | 2025 | 2503.15478, https://arxiv.org/abs/2503.15478 | Step critic that sees privileged training-time info (our reference design) |
| RAGEN: Understanding Self-Evolution in LLM Agents via Multi-Turn RL | Wang et al. | 2025 | 2504.20073, https://arxiv.org/abs/2504.20073 | Echo Trap, StarPO-S, warning signals |
| RAGEN-2: Reasoning Collapse in Agentic RL | Wang, Gui, Jin et al. | 2026 | 2604.06268, https://arxiv.org/abs/2604.06268 | Template collapse, SNR-aware filtering |
| Reinforcing Multi-Turn Reasoning in LLM Agents via Fine-Grained Reward Structure and Credit Assignment | Wei, Zeng, Li et al. | 2025 | 2505.11821, https://arxiv.org/abs/2505.11821 | Turn-level GRPO/PPO; dense per-turn reward wins |
| Group-in-Group Policy Optimization for LLM Agent Training (GiGPO) | Feng, Xue, Liu, An | 2025 | 2505.10978, https://arxiv.org/abs/2505.10978 | Step-level advantage via anchor states; 7B hyperparameters |
| A Practitioner's Guide to Multi-turn Agentic Reinforcement Learning | Wang, Ammanabrolu | 2025 | 2510.01132, https://arxiv.org/abs/2510.01132 | PPO/GRPO/RLOO comparison, reward density, SFT:RL ratio, hyperparameters |
| ARLArena: A Unified Framework for Stable Agentic Reinforcement Learning (SAMPO) | Wang, Zhang, Wang et al. | 2026 | 2602.21534, https://arxiv.org/abs/2602.21534 | Which stabilizers work; sequence-level clipping |
| RTPO: Reverse-Turn Policy Optimization for Stabilizing Agentic RL Training | Li, Cao, Qiao et al. | 2026 | 2608.18682, https://arxiv.org/abs/2608.18682 | Diagnosis of context mismatch, turn credit, async drift |
| T²PO: Uncertainty-Guided Exploration Control for Stable Multi-Turn Agentic RL | Wang, Cui, Zhang et al. | 2026 | 2605.02178, https://arxiv.org/abs/2605.02178 | Thinking intervention per turn, turn resampling |
| SimpleTIR: End-to-End RL for Multi-Turn Tool-Integrated Reasoning | Xue, Zheng, Liu et al. | 2025 | 2509.02479, https://arxiv.org/abs/2509.02479 | Void-turn filtering; grad-norm explosions from env feedback |
| AgentGym-RL: Training LLM Agents for Long-Horizon Decision Making through Multi-Turn RL | Xi et al. | 2025 | 2509.08755, https://arxiv.org/abs/2509.08755 | Turn-horizon curriculum (ScalingInter-RL) |
| VerlTool: Towards Holistic Agentic RL with Tool Use | Jiang, Lu, Li et al. | 2025 | 2509.01055, https://arxiv.org/abs/2509.01055 | verl-based async tool RL framework |
| SkyRL-Agent: Efficient RL Training for Multi-turn LLM Agent | Cao, Li, Zhao et al. | 2025 | 2511.16108, https://arxiv.org/abs/2511.16108 | Async long-horizon agent RL framework |
| Agent Lightning v1.0: Towards Harnessed Agentic RL | He, Zhang, Zhou et al. | 2026 | 2608.17528, https://arxiv.org/abs/2608.17528 | Qwen3.5-9B agent RL; retokenization and sample merging |
| DAPO: An Open-Source LLM RL System at Scale | Yu, Zhang, Zhu et al. | 2025 | 2503.14476, https://arxiv.org/abs/2503.14476 | Clip-higher, dynamic sampling, token loss, overlong handling |
| Understanding R1-Zero-Like Training: A Critical Perspective (Dr. GRPO) | Liu, Chen, Li et al. | 2025 | 2503.20783, https://arxiv.org/abs/2503.20783 | Length bias of GRPO normalization; std-scaling bias |
| Part I: Tricks or Traps? A Deep Dive into RL for LLM Reasoning (Lite PPO) | Liu, Liu, He et al. | 2025 | 2508.08221, https://arxiv.org/abs/2508.08221 | Group-mean / batch-std normalization plus token loss |
| Group Sequence Policy Optimization (GSPO) | Zheng, Liu, Li et al. | 2025 | 2507.18071, https://arxiv.org/abs/2507.18071 | Sequence-level ratio and clipping |
| The Entropy Mechanism of RL for Reasoning Language Models | Cui, Zhang, Chen et al. | 2025 | 2505.22617, https://arxiv.org/abs/2505.22617 | Entropy collapse law; Clip-Cov / KL-Cov |
| Beyond the 80/20 Rule: High-Entropy Minority Tokens Drive Effective RLVR | Wang, Yu, Gao et al. | 2025 | 2506.01939, https://arxiv.org/abs/2506.01939 | `top_entropy_quantile` |
| Skywork Open Reasoner 1 Technical Report | He, Liu, Liu et al. | 2025 | 2505.22312, https://arxiv.org/abs/2505.22312 | Adaptive entropy control |
| L1: Controlling How Long a Reasoning Model Thinks with RL | Aggarwal, Welleck | 2025 | 2503.04697, https://arxiv.org/abs/2503.04697 | Length-controlled RL (thinking budgets) |
| The Art of Scaling RL Compute for LLMs (ScaleRL) | Khatri, Madaan, Tiwari et al. | 2025 | 2510.13786, https://arxiv.org/abs/2510.13786 | Loss aggregation and normalization mostly change efficiency, not asymptote |
| LoRA Without Regret | Schulman, Thinking Machines Lab | 2025 | blog, https://thinkingmachines.ai/blog/lora/ | LoRA = full FT for RL; ~10x LR |
| TRL: LoRA Without Regret guide | Hugging Face | 2025 | https://huggingface.co/docs/trl/main/en/lora_without_regret | TRL GRPO + LoRA settings |
| Learning to Reason in 13 Parameters (TinyLoRA) | Morris, Mireshghallah, Ibrahim, Mahloujifar | 2026 | 2602.04118, https://arxiv.org/abs/2602.04118 | RL needs tiny capacity |
| Tina: Tiny Reasoning Models via LoRA | Wang, Asilis, Akgül et al. | 2025 | 2504.15777, https://arxiv.org/abs/2504.15777 | Cheap LoRA RL evidence |
| Does RL Really Incentivize Reasoning Capacity Beyond the Base Model? | Yue, Chen, Lu et al. | 2025 | 2504.13837, https://arxiv.org/abs/2504.13837 | pass@k evaluation; sharpening versus new capability |
| Reward Hacking Benchmark: Measuring Exploits in LLM Agents with Tool Use | Thaman | 2026 | 2605.02964, https://arxiv.org/abs/2605.02964 | RL raises exploit rate; hardening helps |
| Countdown-Code: Emergence and Generalization of Reward Hacking in RLVR | Khalifa, Khan, Tafveez et al. | 2026 | 2603.07084, https://arxiv.org/abs/2603.07084 | 1% contaminated SFT seeds hacking; RL amplifies it |
| Hack-Verifiable Environments | Roth, Samanta, Halevy et al. | 2026 | 2605.20744, https://arxiv.org/abs/2605.20744 | Measuring hacking by design |
| On Effectiveness and Efficiency of Agentic Tool-calling and RL Training | Liu, Qian, Cief et al. | 2026 | 2606.00135, https://arxiv.org/abs/2606.00135 | Multi-turn evaluation sensitivity to template and history |
| TRL GRPOTrainer docs (v1.19.0) and source | Hugging Face | 2026 | https://huggingface.co/docs/trl/v1.19.0/en/grpo_trainer | Defaults, `rollout_func`, `env_mask`, IS correction |
| Qwen3.5-9B model card | Qwen team | 2026 | https://huggingface.co/Qwen/Qwen3.5-9B | Thinking stripped from history; sampler settings |

**Downloaded PDFs** (in `/home/linuxmachine/optivibe-training/papers/`, outside the repo):

- 2504.20073-ragen-starpo
- 2604.06268-ragen2-reasoning-collapse
- 2510.01132-practitioners-guide-multiturn-rl
- 2505.10978-gigpo
- 2505.11821-turn-level-credit
- 2509.02479-simpletir
- 2602.21534-arlarena-sampo
- 2608.17528-agent-lightning-v1
- 2504.13837-rlvr-pass-at-k
- 2503.20783-dr-grpo

DAPO (2503.14476) and ScaleRL (2510.13786) were already there.
