"""GRPO smoke run on one GPU: Qwen3.8-27B + LoRA, vLLM rollouts swapped with the training copy, gym envs in a pool.

    python smoke_grpo.py --data <patent_gym dir> --out <run dir> [--steps 6 --tasks 2 --group 4]
    python smoke_grpo.py --dry --data ... --out ...      # CPU, tiny random model of the same architecture

Each step: `tasks` patent tasks x `group` episodes (one GRPO group per task), fix mode by default (--modes).
Writes <out>/episodes.jsonl, <out>/renders/*.png, <out>/adapter/ and a GPU-console job file (~/.gpu-console/jobs).
Stops cleanly at --steps or when --budget-min runs out (the step in flight finishes first).
"""
import argparse
import contextlib
import functools
import glob
import json
import os
import random
import re
import threading
import time

from optivibe_trainer.schedule import load_aliases, patent_id  # noqa: F401 (re-exported; test_task_sampling uses them)

T0 = time.time()
TARGET_LEAVES = ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj",
                 "gate_proj", "up_proj", "down_proj")
NOT_TEXT = re.compile(r"(visual|vision|vit|image|mm_projector|merger|lm_head|embed|mtp)", re.I)


def text_targets(model):
    return [n for n, m in model.named_modules()
            if n.rsplit(".", 1)[-1] in TARGET_LEAVES and not NOT_TEXT.search(n) and type(m).__name__.endswith("Linear")]


class Job:
    """GPU-console job file (~/vllm-dash/JOB-SCHEMA.md, kind "rl"), rewritten on every change and every 20 s."""

    def __init__(self, path, **fixed):
        self.path, self.d, self.lock = path, {"kind": "rl", "algo": "grpo", "owner": "llmtrainer",
                                              "pid": os.getpid(), "started": int(T0), "history_rl": [], **fixed}, threading.Lock()
        if path:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            threading.Thread(target=self._beat, daemon=True).start()

    def set(self, **kv):
        with self.lock:
            self.d.update(kv)
        self.write()

    def write(self):
        if not self.path:
            return
        with self.lock:
            self.d["updated"] = int(time.time())
            tmp = self.path + ".tmp"
            with open(tmp, "w") as fh:
                json.dump(self.d, fh)
            os.replace(tmp, self.path)

    def _beat(self):
        while True:
            time.sleep(20)
            self.write()


def tiny_model(model_path):
    """Random-weight model of the real architecture (hybrid linear/full attention), small enough for CPU tests."""
    import torch
    from transformers import AutoConfig, AutoModelForImageTextToText
    cfg = AutoConfig.from_pretrained(model_path)
    t = cfg.text_config
    t.num_hidden_layers = 4
    t.layer_types = t.layer_types[:4]
    t.hidden_size, t.intermediate_size, t.head_dim = 64, 128, 16
    t.num_attention_heads, t.num_key_value_heads = 4, 1
    t.linear_num_key_heads, t.linear_num_value_heads = 2, 4
    t.linear_key_head_dim = t.linear_value_head_dim = 16
    if hasattr(t, "mtp_num_hidden_layers"):
        t.mtp_num_hidden_layers = 0
    v = cfg.vision_config
    v.depth, v.hidden_size, v.intermediate_size, v.num_heads, v.out_hidden_size = 1, 32, 64, 2, 64
    if hasattr(v, "deepstack_visual_indexes"):
        v.deepstack_visual_indexes = []
    torch.manual_seed(0)
    return AutoModelForImageTextToText.from_config(cfg, dtype=torch.float32)


def task_keys(data_dir, n_steps, tasks_per_step, group, seed, modes=("fix",)):
    """Prompt keys "task|mode|seed", one per task slot; TRL repeats each `group` times. Modes cycle through
    `modes` (default fix only: the owner's optimization route first, no blind end-to-end design yet).
    A patent is drawn uniformly, then a row of it uniformly: up to 10 rows of one patent are near-duplicates, so a
    row-uniform draw overweights them."""
    from optivibe_gym.patent_loader import load_dataset
    rows = load_dataset(data_dir)
    aliases = load_aliases(data_dir)
    by_patent = {}
    for r in rows:
        by_patent.setdefault(patent_id(r.id, aliases), []).append(r)
    patents = sorted(by_patent)
    fam = {}
    for r in rows:
        fam[r.lens_class] = fam.get(r.lens_class, 0) + 1
    print(f"tasks: {len(rows)} rows, {len(patents)} patents, families {dict(sorted(fam.items()))}", flush=True)
    rng = random.Random(seed)
    keys = []
    for i in range(n_steps * tasks_per_step):
        r = rng.choice(by_patent[rng.choice(patents)])
        keys.append(f"{r.id}|{modes[i % len(modes)]}|{rng.randrange(10_000)}")
    return keys


def missing_files(path):
    """Files a resumable Trainer checkpoint needs. Trainer's save is not atomic (trainer_state.json is written
    last) and its load skips a missing optimizer/scheduler/trainer_state with only a warning, i.e. restarts
    from step 0, so an incomplete checkpoint must never be loaded."""
    return [f for f in ("adapter_model.safetensors", "optimizer.pt", "scheduler.pt", "rng_state.pth",
                        "trainer_state.json") if not os.path.isfile(os.path.join(path, f))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/media/linuxmachine/SSDVolume1/models/Qwen3.8-27B")
    ap.add_argument("--data", default=None, help="patent_gym dir (required for --env gym)")
    ap.add_argument("--env", choices=["gym", "toy"], default="gym",
                    help="toy = trainer's FakeEnv number task, no patent data (GPU bug checks)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry", action="store_true", help="CPU, tiny random model, transformers generate")
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--tasks", type=int, default=2, help="tasks (GRPO groups) per step")
    ap.add_argument("--group", type=int, default=4, help="episodes per task (G)")
    ap.add_argument("--max-edit-rounds", type=int, default=3)
    ap.add_argument("--modes", default="fix", help="fix (optimization route, default) and/or design (blind end-to-end)")
    ap.add_argument("--max-new", type=int, default=3072, help="token cap per model turn (thinking + answer)")
    ap.add_argument("--max-total", type=int, default=14000, help="token cap per episode (prompt + all turns)")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--env-item-timeout", type=float, default=1200,
                    help="seconds per item in an env worker's share before the worker is killed and respawned; "
                         "its items are DROPPED (no score, no gradient), never scored -1. Keep it above the gym's "
                         "opt_timeout_s (900) so a slow but live measurement is not killed first (0 = no deadline)")
    ap.add_argument("--edge-limits", action="store_true",
                    help="gym scoring with the edge-thickness limits ON (ScoreConfig.edge_limits=True); default off")
    ap.add_argument("--task-cache", default=None,
                    help="dir from build_task_cache.py: the prompt keys come from its plan.json and the env starts "
                         "fix episodes from its precomputed starts (needs --env gym, --modes fix, the same "
                         "--edge-limits as the build)")
    ap.add_argument("--allow-gym-sha", default=None,
                    help="with --task-cache, when git cannot give the gym sha (docker): the sha the cache was built "
                         "at; it must equal the cache's gym_git_sha")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--swap", choices=["merged", "lora"], default="merged",
                    help="how vLLM gets the policy: merged = push base+LoRA merged weights each step (default); "
                         "lora = keep bf16 base weights and apply the current adapter at runtime")
    ap.add_argument("--gpu-util", type=float, default=0.80)
    ap.add_argument("--eager", action="store_true", help="vLLM without CUDA graphs (faster load, slower decode)")
    ap.add_argument("--budget-min", type=float, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--check-n", type=int, default=32, help="reasoning-check problems before and after (0 = skip)")
    ap.add_argument("--memtest", type=int, default=0,
                    help="GPU memory test (vLLM loaded and asleep as in a real run; --dry: HF generator): one padded synthetic row of this many tokens, forward+backward, exit")
    ap.add_argument("--offload-activations", action="store_true",
                    help="run the grad-enabled scoring forward inside save_on_cpu(pin_memory=True) (saved activations go to host RAM)")
    ap.add_argument("--offload-pageable", action="store_true",
                    help="with --offload-activations: offload to pageable host RAM (pin_memory=False), which the kernel can swap out, instead of pinned")
    ap.add_argument("--reentrant-ckpt", action="store_true",
                    help="gradient checkpointing with use_reentrant=True (its saved inputs go through save_on_cpu's hook)")
    ap.add_argument("--ckpt-dir", default=None,
                    help="save a full Trainer checkpoint (adapter, optimizer, scheduler, RNG, trainer_state) here after every step")
    ap.add_argument("--resume", default=None,
                    help="checkpoint dir to resume from, or 'last' = newest checkpoint-* in --ckpt-dir")
    ap.add_argument("--job-file", default=os.path.expanduser("~/.gpu-console/jobs/llmtrainer-grpo-smoke.json"))
    args = ap.parse_args()
    if args.resume == "last":
        if not args.ckpt_dir:
            ap.error("--resume last needs --ckpt-dir")
        found = sorted(glob.glob(os.path.join(args.ckpt_dir, "checkpoint-*")),
                       key=lambda d: int(d.rsplit("-", 1)[1]) if d.rsplit("-", 1)[1].isdigit() else -1)
        found = [d for d in found if os.path.isdir(d) and d.rsplit("-", 1)[1].isdigit()]
        if not found:
            ap.error(f"--resume last: no checkpoint-* in {args.ckpt_dir}")
        # Fall back to the newest COMPLETE checkpoint (a save cut short leaves the newest one incomplete).
        args.resume = None
        skipped = []
        for d in reversed(found):
            miss = missing_files(d)
            if not miss:
                args.resume = d
                break
            skipped.append((d, miss))
        if args.resume is None:
            ap.error(f"--resume last: no complete checkpoint in {args.ckpt_dir} "
                     f"(newest {os.path.basename(found[-1])} is missing {', '.join(skipped[0][1])})")
        if skipped:
            print(f"resume: {os.path.basename(skipped[0][0])} incomplete (missing {skipped[0][1][0]}), "
                  f"falling back to {os.path.basename(args.resume)}", flush=True)
    elif args.resume and not os.path.isdir(args.resume):
        ap.error(f"--resume: {args.resume} is not a directory")
    elif args.resume:
        # An explicit PATH is refused when incomplete (the user named it).
        missing = missing_files(args.resume)
        if missing:
            ap.error(f"--resume: {args.resume} is incomplete (a save cut short?), missing {', '.join(missing)}")
    args.cache_keys = args.task_starts = None
    if args.task_cache:
        if args.env != "gym" or args.modes != "fix":
            ap.error("--task-cache needs --env gym and --modes fix")
        import shutil

        from optivibe_trainer import task_cache
        from optivibe_trainer.task_cache import CacheError, load_cache
        try:
            args.cache_keys, args.task_starts = load_cache(args.task_cache, args.steps * args.tasks, args.edge_limits)
            task_cache.check_gym_sha(args.task_cache, task_cache.gym_tree_sha(os.path.dirname(task_cache.__file__)),
                                     args.allow_gym_sha)
        except CacheError as exc:
            ap.error(f"--task-cache: {exc}")
        # the warmed reference measurements go where the env reads them (<out>/gym-cache): no reference is re-measured
        warmed = os.path.join(args.task_cache, task_cache.GYM_CACHE)
        if not os.path.isdir(warmed):
            ap.error(f"--task-cache: {warmed} is missing (a cache built before the warmed references)")
        os.makedirs(args.out, exist_ok=True)
        shutil.copytree(warmed, os.path.join(args.out, "gym-cache"), dirs_exist_ok=True)
        print(f"task cache: {len(task_cache.gym_cache_files(args.task_cache))} warmed reference files copied to "
              f"{os.path.join(args.out, 'gym-cache')}", flush=True)
    if args.memtest and args.dry and args.memtest < 40:
        ap.error("--memtest with --dry needs N >= 40")
    if args.memtest and not args.dry and args.memtest < 8000:
        ap.error("--memtest on GPU needs N >= 8000 (the 4000-token prompt must fit inside N)")
    os.makedirs(args.out, exist_ok=True)
    model_name = os.path.basename(os.path.normpath(args.model))  # the model actually loaded (argparse keeps the last --model)
    job = Job(None if args.dry else args.job_file, name=f"GRPO {model_name} (optiland gym)", model=model_name,
              note=f"{args.tasks} tasks x G={args.group}, {args.max_edit_rounds} edit rounds, smoke scorer",
              group_size=args.group, rollouts_per_step=args.tasks * args.group, total_steps=args.steps,
              state="loading", phase="idle")
    try:
        run(args, job)
        job.set(state="done", phase="idle")
        # skip interpreter teardown: vLLM's sleep-mode allocator raises a CUDA error there (2026-12-10 GPU check)
        import sys
        sys.stdout.flush(); sys.stderr.flush()
        os._exit(0)
    except BaseException as exc:
        job.set(state="failed", note=f"{type(exc).__name__}: {exc}"[:200])
        raise


def run(args, job):
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer, TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    from optivibe_trainer.env_pool import EnvPool
    from optivibe_trainer.gym_factory import make_gym_env
    from optivibe_trainer.reasoning_check import make_problems, run_check
    from optivibe_trainer.rollout import HFGenerator, env_reward_func, make_rollout_func

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if args.dry:
        model = tiny_model(args.model)
    else:
        from transformers import AutoModelForImageTextToText
        # load on CPU: vLLM must claim its memory on an empty card first, then sleeps and hands the card back
        model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, device_map={"": "cpu"})
    targets = text_targets(model)
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.0,
                                             target_modules=targets, bias="none", task_type="CAUSAL_LM"))
    print(f"[{time.time()-T0:.0f}s] model ready, {len(targets)} LoRA targets", flush=True)
    print(f"swap: {args.swap}", flush=True)

    if args.dry:
        gen = HFGenerator(model, tok, max_new_tokens=args.max_new)
    else:
        from optivibe_trainer.vllm_gen import VLLMSwapGenerator
        job.set(note=job.d["note"] + " | loading vLLM")
        gen = VLLMSwapGenerator(args.model, model, max_new_tokens=args.max_new, gpu_util=args.gpu_util,
                                max_model_len=args.max_total + args.max_new, max_num_seqs=args.tasks * args.group,
                                enforce_eager=args.eager, seed=args.seed, device="cuda:0",
                                swap=args.swap, lora_rank=args.rank)
        model.to("cuda:0")
    print(f"[{time.time()-T0:.0f}s] generator ready", flush=True)

    if args.env == "toy":
        from optivibe_trainer.fake_env import FakeEnv
        factory = FakeEnv
    else:
        factory = functools.partial(make_gym_env, args.data, smoke=True, max_edit_rounds=args.max_edit_rounds,
                                    max_edit_cost=3, cache_dir=os.path.join(args.out, "gym-cache"),
                                    edge_limits=args.edge_limits, task_starts=args.task_starts)
        from optivibe_trainer.gym_factory import score_config
        sc = score_config(True, args.edge_limits)
        print(f"score: edge_limits={sc.edge_limits} track_frac={sc.track_frac}", flush=True)
    pool = EnvPool(factory, n_workers=args.workers, item_timeout_s=args.env_item_timeout or None)
    G, B = args.group, args.tasks * args.group

    # phase tracking for the console: the rollout is "generate" (includes env steps), the rest is "train"
    inner = make_rollout_func(None, gen, tok, num_generations=G, max_rounds=args.max_edit_rounds + 2,
                              max_total_tokens=args.max_total, log_path=os.path.join(args.out, "episodes.jsonl"),
                              pool=pool, render_dir=os.path.join(args.out, "renders"))
    def rollout(prompts, trainer):
        job.set(state="running", phase="generate")
        g0 = dict(getattr(gen, "stats", {}))
        t = time.time()
        out = inner(prompts, trainer)
        st = getattr(gen, "stats", {})
        toks = st.get("gen_tokens", 0) - g0.get("gen_tokens", 0)
        secs = st.get("gen_s", 0) - g0.get("gen_s", 0)
        r = out["env_reward"]
        mean = sum(r) / len(r)
        std = (sum((x - mean) ** 2 for x in r) / len(r)) ** 0.5
        lens = [sum(m) for m in out["env_mask"]]
        turns = [t for row in open(os.path.join(args.out, "episodes.jsonl")).readlines()[-len(r):]
                 for t in json.loads(row).get("turns") or []]
        if turns:
            print(f"   thinking: closed {sum(t['think_closed'] for t in turns)}/{len(turns)}, empty "
                  f"{sum(t['empty_think'] for t in turns)}, cut off {sum(not t['ended'] for t in turns)}, "
                  f"mean {sum(t['think_chars'] for t in turns) / len(turns):.0f} chars", flush=True)
        print(f"[{time.time()-T0:.0f}s] rollout {time.time()-t:.0f}s ({secs:.0f}s generating {toks} tok, "
              f"swap {st.get('swap_s', 0):.0f}s total) reward mean {mean:.3f} std {std:.3f} rewards "
              f"{[round(x, 2) for x in r]}", flush=True)
        job.set(phase="train", reward_mean=round(mean, 4), reward_std=round(std, 4),
                completion_len_mean=round(sum(lens) / len(lens)), gen_tok_s=round(toks / secs, 1) if secs else None)
        return out

    class Progress(TrainerCallback):
        def on_log(self, a, state, control, logs=None, **kw):
            logs = logs or {}
            if "loss" not in logs:
                return
            step = state.global_step
            elapsed = time.time() - T0
            hist = job.d["history_rl"] + [{"step": step, "reward_mean": job.d.get("reward_mean"),
                                           "reward_std": job.d.get("reward_std"), "loss": logs.get("loss"),
                                           "kl": logs.get("kl")}]
            job.set(step=step, loss=logs.get("loss"), kl=logs.get("kl"), history_rl=hist[-600:],
                    eta_s=round(elapsed / max(step, 1) * (args.steps - step)))
            print(f"[{elapsed:.0f}s] step {step}: " + json.dumps({k: v for k, v in logs.items()
                                                                     if isinstance(v, (int, float))}), flush=True)

        def on_step_end(self, a, state, control, **kw):
            if (time.time() - T0) / 60 > args.budget_min:
                print(f"time budget {args.budget_min} min reached after step {state.global_step}", flush=True)
                control.should_training_stop = True

    if args.env == "toy":
        keys = [f"toy{i}|design|{i}" for i in range(args.steps * args.tasks)]
    elif args.cache_keys is not None:
        keys = list(args.cache_keys)
        print(f"task cache: {len(keys)} keys from {args.task_cache}, {len(args.task_starts)} precomputed starts", flush=True)
    else:
        keys = task_keys(args.data, args.steps, args.tasks, G, args.seed, tuple(args.modes.split(",")))
    if args.reentrant_ckpt:
        model.enable_input_require_grads()  # reentrant checkpointing needs inputs that require grad
    save_kw = dict(save_strategy="steps", save_steps=1) if args.ckpt_dir else dict(save_strategy="no")
    cfg = GRPOConfig(output_dir=args.ckpt_dir or os.path.join(args.out, "trainer"), per_device_train_batch_size=1,
                     gradient_accumulation_steps=B, num_generations=G, max_steps=args.steps,
                     learning_rate=args.lr, lr_scheduler_type="constant", beta=0.0, logging_steps=1,
                     **save_kw, report_to=[], max_completion_length=args.max_total, shuffle_dataset=False,
                     bf16=not args.dry, use_cpu=args.dry, gradient_checkpointing=True,
                     gradient_checkpointing_kwargs={"use_reentrant": args.reentrant_ckpt}, seed=args.seed)
    def dir_mb(path):
        return sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(path) for f in fs) / 2**20

    class UnpaddedGRPOTrainer(GRPOTrainer):
        """Score each row with its padding cut off and no attention mask.

        TRL pads every row to the longest completion in the batch, and any mask makes SDPA fall back to the
        math kernel, which holds the full attention matrix (26.7 GiB at ~30k tokens; OOM in run 1). A row's real
        tokens are contiguous (left-padded prompt, right-padded completion), so cutting them out and passing no
        mask is mathematically equivalent (the RoPE offset is relative; linear-attention pad states are zeroed)
        and lets SDPA use its flash or memory-efficient kernel. Measured against TRL on a tiny CPU model
        (2026-12-11): 1.9e-6 max |dlogp|, 9.5e-7 max |dentropy|; bf16/GPU kernels may differ by rounding.
        Text-only; no sampling mask, aux loss or extra kwargs (re-entering TRL's padded path is the known OOM)."""

        def _save_checkpoint(self, model, trial):
            """Stock save (adapter, optimizer, scheduler, RNG, trainer_state), timed: one line per save for run.log."""
            t = time.time()
            super()._save_checkpoint(model, trial)
            path = os.path.join(self.args.output_dir, f"checkpoint-{self.state.global_step}")
            print(f"ckpt step {self.state.global_step} -> {path} ({dir_mb(path):.0f} MB, {time.time()-t:.1f} s)",
                  flush=True)

        def _get_per_token_logps_and_entropies(self, model, input_ids, attention_mask, logits_to_keep,
                                               batch_size=None, compute_entropy=False, compute_aux_loss=False,
                                               sampling_mask=None, **kw):
            if sampling_mask is not None:
                raise NotImplementedError("UnpaddedGRPOTrainer: sampling_mask is not supported")
            if compute_aux_loss:
                raise NotImplementedError("UnpaddedGRPOTrainer: compute_aux_loss is not supported")
            for k, v in kw.items():
                if v is not None:
                    raise NotImplementedError(f"UnpaddedGRPOTrainer: extra argument {k!r} is not supported")
            L = input_ids.size(1)
            logps, ents = [], []
            for i in range(input_ids.size(0)):
                idx = attention_mask[i].nonzero().flatten()
                a, b = int(idx[0]), int(idx[-1]) + 1
                assert int(attention_mask[i, a:b].sum()) == b - a, "padding inside a row"
                ids = input_ids[i:i + 1, a:b]
                assert a < L - logits_to_keep, (
                    f"row {i} starts inside the completion (first real token {a}, completion begins at "
                    f"{L - logits_to_keep}): its first score would be dropped")
                labels = ids.clone()
                labels[:, :L - logits_to_keep - a] = -100
                with contextlib.ExitStack() as stack:
                    if args.offload_activations and torch.is_grad_enabled():
                        stack.enter_context(torch.autograd.graph.save_on_cpu(pin_memory=not args.offload_pageable))
                    stack.enter_context(self.accelerator.autocast())
                    out = model(input_ids=ids, labels=labels, fused_lm_head=True)
                # the model's outputs are shifted: entry j scores token j + 1, so a full row has L - 1 entries
                lp = out.log_probs.new_zeros((1, L - 1))
                lp[:, a:b - 1] = out.log_probs
                logps.append(lp[:, -logits_to_keep:])
                if compute_entropy:
                    en = out.entropy.new_zeros((1, L - 1))
                    en[:, a:b - 1] = out.entropy
                    ents.append(en[:, -logits_to_keep:])
            return torch.cat(logps), (torch.cat(ents) if compute_entropy else None), None

    trainer = UnpaddedGRPOTrainer(model=model, reward_funcs=env_reward_func, args=cfg,
                          train_dataset=Dataset.from_list([{"prompt": k} for k in keys]),
                          processing_class=tok, rollout_func=rollout, callbacks=[Progress()])
    if args.memtest:
        dev = "cpu" if args.dry else "cuda:0"
        n, pad_l, pad_r = args.memtest, (7 if args.dry else 700), (3 if args.dry else 300)
        prompt = n // 4 if args.dry else 4000
        if not getattr(model, "is_gradient_checkpointing", False):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": args.reentrant_ckpt})
            model.enable_input_require_grads()
        if args.dry:  # exactness: the unpadded path must match TRL's padded one
            ids = torch.randint(10, tok.vocab_size - 10, (2, pad_l + n + pad_r))
            mask = torch.zeros_like(ids)
            mask[0, pad_l:pad_l + n] = 1
            mask[1, pad_l + 2:pad_l + n - 4] = 1
            keep = n - prompt + pad_r
            with torch.no_grad():
                a = trainer._get_per_token_logps_and_entropies(model, ids, mask, keep, compute_entropy=True)
                b = GRPOTrainer._get_per_token_logps_and_entropies(trainer, model, ids, mask, keep,
                                                                   compute_entropy=True)
            m = mask[:, -keep:] == 1
            print(f"EXACTNESS max |dlogp| {float((a[0] - b[0])[m].abs().max()):.2e}, "
                  f"max |dent| {float((a[1] - b[1])[m].abs().max()):.2e}", flush=True)
        ids = torch.randint(1000, min(200000, tok.vocab_size - 10), (1, pad_l + n + pad_r), device=dev)
        mask = torch.zeros_like(ids)
        mask[:, pad_l:pad_l + n] = 1
        keep = n - prompt + pad_r
        if not args.dry:
            free, total = torch.cuda.mem_get_info()
            print(f"MEMTEST before: cuda free {free / 2**30:.1f} GiB / total {total / 2**30:.1f} GiB, "
                  f"allocated {torch.cuda.memory_allocated() / 2**30:.1f} GiB, offload {args.offload_activations}",
                  flush=True)
            torch.cuda.reset_peak_memory_stats()
        t = time.time()
        model.train()
        lp, en, _ = trainer._get_per_token_logps_and_entropies(model, ids, mask, keep, compute_entropy=True)
        (lp * mask[:, -keep:]).sum().backward()
        if not args.dry:
            torch.cuda.synchronize()
        elapsed = time.time() - t
        peak = 0.0 if args.dry else torch.cuda.max_memory_allocated() / 2**30
        reserved = 0.0 if args.dry else torch.cuda.max_memory_reserved() / 2**30
        print(f"MEMTEST len {n}: peak allocated {peak:.1f} GiB, peak reserved {reserved:.1f} GiB "
              f"(excludes vLLM weights and optimizer state), "
              f"{elapsed:.0f}s fwd+bwd, logp finite {bool(torch.isfinite(lp).all())}, "
              f"entropy mean {float(en[mask[:, -keep:] == 1].mean()):.2f}", flush=True)
        import resource
        print(f"MEMTEST host: peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.1f} GiB "
              f"(includes pinned and pageable offload), offload {args.offload_activations}, "
              f"pageable {args.offload_pageable}, reentrant {args.reentrant_ckpt}", flush=True)
        pool.shutdown()
        return
    problems = make_problems(args.check_n)
    checks = {}

    def check(tag):
        job.set(state="running", phase="eval")
        t = time.time()
        checks[tag] = run_check(gen, tok, problems)
        print(f"[{time.time()-T0:.0f}s] reasoning check {tag} ({time.time()-t:.0f}s): {json.dumps(checks[tag])}",
              flush=True)
        with open(os.path.join(args.out, "reasoning_check.json"), "w") as fh:
            json.dump(checks, fh, indent=1)

    if args.check_n:
        check("before")
    job.set(state="running", phase="generate")
    try:
        trainer.train(resume_from_checkpoint=args.resume)
    finally:
        pool.shutdown()
    job.set(state="saving", phase="idle")
    model.save_pretrained(os.path.join(args.out, "adapter"))
    if args.check_n:
        check("after")
        b, a = checks["before"], checks["after"]
        print("reasoning before -> after: " + ", ".join(f"{k} {b[k]:.3g} -> {a[k]:.3g}" for k in b if k != "n"),
              flush=True)
        job.set(note=job.d["note"] + f" | quiz acc {b['accuracy']:.2f}->{a['accuracy']:.2f}, "
                                     f"empty think {b['empty_think']:.2f}->{a['empty_think']:.2f}")
    print(f"[{time.time()-T0:.0f}s] done; adapter saved", flush=True)


if __name__ == "__main__":
    main()
