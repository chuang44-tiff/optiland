"""Stock-model pass rate on gym tasks: can the model do the task at all before RL? (no training)

    python eval_stock.py --model <path> --data <patent_gym dir> --out <dir> [--samples 8 --modes fix]
    python eval_stock.py --model <path> --env toy --out <dir>          # plumbing check, no patent data

Every task x mode runs --samples episodes at temperature 1 (what RL would see). Writes:
  <out>/episodes.jsonl   every episode: rewards, score breakdown per round, thinking stats per turn
  <out>/summary.json     per task x mode and overall: mean / max reward, pass rate at each threshold,
                         malformed-round rate, thinking health; plus the model and settings
RL needs groups whose rewards differ: summary also counts tasks where at least one sample passed.
"""
import argparse
import functools
import json
import os
import statistics
from collections import Counter
import time

T0 = time.time()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default=None)
    ap.add_argument("--env", choices=["gym", "toy"], default="gym")
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=8)
    # owner 2026-12-10: the optimization route (fix mode: improve a given, broken lens) first; blind
    # end-to-end design from the spec stays off until they ask for it
    ap.add_argument("--score", choices=["full", "smoke"], default="full",
                    help="full = the owner's default optimizer (radii, air gaps, glass thicknesses vary; glass types "
                         "frozen); smoke = faster, glass thicknesses frozen, for smoke tests only")
    ap.add_argument("--modes", default="fix", help="comma list of fix,design (design = blind end-to-end)")
    ap.add_argument("--max-tasks", type=int, default=0, help="0 = every task in --data")
    ap.add_argument("--max-edit-rounds", type=int, default=3)
    ap.add_argument("--max-new", type=int, default=4096)
    ap.add_argument("--max-total", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=64, help="episodes in flight at once")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--gpu-util", type=float, default=0.90)
    ap.add_argument("--thresholds", default="0,0.3,0.5,0.7")
    ap.add_argument("--budget-min", type=float, default=50, help="stop starting new batches after this")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mtp", type=int, default=0,
                    help="speculative decoding with the model's own MTP head, N draft tokens (eval only: same output "
                         "distribution, faster; RL rollouts keep it off until their logprobs are verified)")
    ap.add_argument("--dry", action="store_true", help="CPU: tiny random model of --model's architecture")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    from transformers import AutoTokenizer

    from optivibe_trainer.env_pool import EnvPool
    from optivibe_trainer.episode import Episode, run_episodes
    from optivibe_trainer.vllm_gen import VLLMSwapGenerator

    if args.env == "toy":
        from optivibe_trainer.fake_env import FakeEnv
        factory, task_ids = FakeEnv, [f"toy{i}" for i in range(args.max_tasks or 4)]
    else:
        from optivibe_gym.patent_loader import load_dataset

        from optivibe_trainer.gym_factory import make_gym_env
        rows = load_dataset(args.data)
        task_ids = [r.id for r in rows][: args.max_tasks or None]
        factory = functools.partial(make_gym_env, args.data, smoke=args.score == "smoke", max_edit_rounds=args.max_edit_rounds,
                                    max_edit_cost=3, cache_dir=os.path.join(args.out, "gym-cache"))
    modes = args.modes.split(",")
    jobs = [(t, m, args.seed + k) for t in task_ids for m in modes for k in range(args.samples)]
    print(f"[{time.time()-T0:.0f}s] {len(task_ids)} tasks x {modes} x {args.samples} samples = {len(jobs)} episodes",
          flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    pool = EnvPool(factory, n_workers=args.workers)
    if args.dry:
        from smoke_grpo import tiny_model

        from optivibe_trainer.rollout import HFGenerator
        gen = HFGenerator(tiny_model(args.model), tok, max_new_tokens=args.max_new)
        gen.stats = {"gen_tokens": 0}
    else:
        gen = VLLMSwapGenerator(args.model, None, max_new_tokens=args.max_new, gpu_util=args.gpu_util,
                                max_model_len=args.max_total + args.max_new, max_num_seqs=args.batch,
                                seed=args.seed,
                                **({"speculative_config": {"method": "mtp", "num_speculative_tokens": args.mtp}}
                                   if args.mtp else {}))
    print(f"[{time.time()-T0:.0f}s] vLLM ready", flush=True)
    log = open(os.path.join(args.out, "episodes.jsonl"), "a", encoding="utf-8")
    done, hid = [], 0
    try:
        for i in range(0, len(jobs), args.batch):
            if (time.time() - T0) / 60 > args.budget_min:
                print(f"budget reached: {len(done)}/{len(jobs)} episodes run", flush=True)
                break
            eps = []
            for t, m, s in jobs[i:i + args.batch]:
                eps.append(Episode(t, m, s, hid=hid))
                hid += 1
            t0 = time.time()
            run_episodes(eps, tok, gen, max_rounds=args.max_edit_rounds + 2, max_total_tokens=args.max_total,
                         envs=pool)
            tables = pool.table_batch([e.hid for e in eps])  # final designs, for converged_score_for on CPU later
            lenses = pool.lenses_batch([e.hid for e in eps])  # reference/start/baseline/final, for re-grading
            pool.close_batch([e.hid for e in eps])
            for e, table, lens in zip(eps, tables, lenses, strict=True):
                rec = {"task": e.task_id, "mode": e.mode, "seed": e.seed, "rounds": e.rounds,
                       "raw_reward": e.raw_reward, "reward": e.reward, "truncated_turns": e.truncated_turns,
                       "breakdowns": e.breakdowns, "turns": e.turns, "info": e.info, "final_table": table, "lenses": lens,
                       "dropped": e.dropped, "dropped_where": e.dropped_where, "final_error": e.final_error}
                log.write(json.dumps(rec, default=str) + "\n")
                done.append(rec)
            log.flush()
            r = [e.raw_reward for e in eps if not e.dropped] or [0.0]  # a hang is not a score: dropped tries leave the means
            print(f"[{time.time()-T0:.0f}s] batch {i // args.batch + 1}: {len(eps)} episodes in {time.time()-t0:.0f}s "
                  f"({sum(bool(e.dropped) for e in eps)} dropped on a hang), "
                  f"reward mean {statistics.mean(r):.3f} max {max(r):.3f}; {gen.stats['gen_tokens']} tokens so far",
                  flush=True)
    finally:
        pool.shutdown()
        log.close()
    summary = summarize(done, [float(x) for x in args.thresholds.split(",")])
    summary["settings"] = vars(args)
    summary["wall_s"] = round(time.time() - T0)
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    print(json.dumps(summary["overall"], indent=1), flush=True)
    # skip interpreter teardown: vLLM's sleep-mode allocator raises a CUDA error there (2026-12-10 GPU check)
    import sys
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0)


def is_malformed(b):
    return isinstance(b, dict) and any(str(k).startswith(("issue", "error", "malformed")) for k in b)


def summarize(recs, thresholds):
    """Means, pass rates and spread over the tries that were SCORED. A try dropped on a hang (rec["dropped"]) carries
    no reward: it is counted in overall["dropped"] / ["dropped_by_where"] and in "dropped_per_task", never averaged."""
    dropped = [r for r in recs if r.get("dropped")]
    recs = [r for r in recs if not r.get("dropped")]
    def stats(rs):
        rew = [r["raw_reward"] for r in rs]
        turns = [t for r in rs for t in (r["turns"] or [])]
        rounds = [b for r in rs for b in (r["breakdowns"] or [])]
        out = {"episodes": len(rs), "reward_mean": statistics.mean(rew), "reward_max": max(rew),
               "reward_std": statistics.pstdev(rew)}
        for th in thresholds:
            out[f"pass@{th}"] = sum(x > th for x in rew) / len(rew)
        out["malformed_round_rate"] = (sum(is_malformed(b) for b in rounds) / len(rounds)) if rounds else None
        if turns:
            out["think_closed"] = sum(t["think_closed"] for t in turns) / len(turns)
            out["empty_think"] = sum(t["empty_think"] for t in turns) / len(turns)
            out["cut_off"] = sum(not t["ended"] for t in turns) / len(turns)
            out["mean_turn_tokens"] = statistics.mean(t["tokens"] for t in turns)
        return out

    groups = {}
    for r in recs:
        groups.setdefault(f"{r['task']}|{r['mode']}", []).append(r)
    per = {k: stats(v) for k, v in sorted(groups.items())}
    overall = stats(recs) if recs else {}
    overall["dropped"] = len(dropped)
    overall["dropped_by_where"] = dict(sorted(Counter(r.get("dropped_where") for r in dropped).items(), key=str))
    overall["final_errors"] = sum(bool(r.get("final_error")) for r in recs)
    dropped_per_task = dict(sorted(Counter(f"{r['task']}|{r['mode']}" for r in dropped).items()))
    for th in thresholds:
        overall[f"groups_with_a_pass@{th}"] = sum(v[f"pass@{th}"] > 0 for v in per.values())
    overall["groups"] = len(per)
    overall["groups_with_reward_spread"] = sum(v["reward_std"] > 1e-6 for v in per.values())
    by_mode = {}
    for m in sorted({r["mode"] for r in recs}):
        by_mode[m] = stats([r for r in recs if r["mode"] == m])
    return {"overall": overall, "by_mode": by_mode, "per_task": per, "dropped_per_task": dropped_per_task}


if __name__ == "__main__":
    main()
