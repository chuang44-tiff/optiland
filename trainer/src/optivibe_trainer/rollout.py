"""Glue between the episode runner and TRL's GRPOTrainer (trl 1.19, rollout_func + env_mask).

A dataset row's "prompt" is a task key "task_id|mode|seed"; the environment writes the real first message in
reset(). TRL's sampler already repeats each key num_generations times (verified on trl 1.19; its docstring says
otherwise), so rollout_func makes ONE episode per incoming key; the repeats share task, mode and seed and form one
GRPO group (tests/test_grpo_cpu.py checks this). It runs them and returns token ids, per-token sampling logprobs (NaN on env tokens), env_mask and the env
reward. The env reward reaches GRPO through env_reward_func, which reads the forwarded "env_reward" field.
"""
import json
import os

from optivibe_trainer.episode import Episode, assign_dropped_rewards, run_episodes


def parse_key(key):
    if isinstance(key, list):  # conversational prompt: take the text of the last message
        key = key[-1]["content"]
    task_id, mode, seed = key.split("|")
    return task_id, mode, int(seed)


def make_rollout_func(env_factory, generate, tokenizer, num_generations, max_rounds=6, max_total_tokens=None,
                      log_path=None, pool=None, render_dir=None, render_every=1):
    """env_factory makes a local env per episode (tests); pool (env_pool.EnvPool) runs envs in worker processes.

    render_dir: if set and a pool is used, the first episode of each group is rendered (model vs reference PNG)
    every render_every steps, for the dashboard.
    """
    counter = {"hid": 0}

    def rollout_func(prompts, trainer):
        # trl 1.19 passes prompts ALREADY repeated num_generations times by its RepeatSampler (despite the
        # docstring), so one episode per entry; repeats carry the same key, hence the same task, mode and seed.
        episodes = []
        for key in prompts:
            task_id, mode, seed = parse_key(key)
            ep = Episode(task_id, mode, seed, env=None if pool else env_factory())
            if pool:
                ep.hid = counter["hid"]
                counter["hid"] += 1
            episodes.append(ep)
        if hasattr(generate, "begin"):   # e.g. VLLMSwapGenerator: hand the GPU to vLLM for this rollout
            generate.begin()
        try:
            run_episodes(episodes, tokenizer, generate, max_rounds=max_rounds, max_total_tokens=max_total_tokens,
                         envs=pool)
        finally:
            if hasattr(generate, "end"):
                generate.end()
        n_drop, n_drop_groups = assign_dropped_rewards(episodes, num_generations)
        n_final_err = sum(bool(ep.final_error) for ep in episodes)
        step = getattr(getattr(trainer, "state", None), "global_step", None)
        if n_drop or n_final_err:
            print(f"step {step}: dropped {n_drop} of {len(episodes)} tries in {n_drop_groups} of "
                  f"{max(1, len(episodes) // num_generations)} groups (hang: no gradient); "
                  f"{n_final_err} final_reward errors (scored -1)", flush=True)
        renders = {}
        if pool is not None:
            if render_dir and step is not None and step % render_every == 0:
                os.makedirs(render_dir, exist_ok=True)
                firsts = [next((ep for ep in episodes[i:i + num_generations] if not ep.dropped), None)
                          for i in range(0, len(episodes), num_generations)]
                firsts = [ep for ep in firsts if ep is not None]
                paths = pool.render_batch([(ep.hid, os.path.join(render_dir, f"step{step:05d}-{ep.task_id}-{ep.mode}"
                                                                 f"-s{ep.seed}.png")) for ep in firsts])
                renders = {ep.hid: p for ep, p in zip(firsts, paths)}
            pool.close_batch([ep.hid for ep in episodes])
        if log_path:
            with open(log_path, "a", encoding="utf-8") as fh:
                for ep in episodes:
                    fh.write(json.dumps({"step": step, "task": ep.task_id, "mode": ep.mode, "seed": ep.seed,
                                         "rounds": ep.rounds, "truncated_turns": ep.truncated_turns,
                                         "reward": ep.reward, "raw_reward": ep.raw_reward,
                                         "breakdowns": ep.breakdowns, "turns": ep.turns, "info": ep.info,
                                         "model_tokens": sum(ep.env_mask), "render": renders.get(ep.hid),
                                         "dropped": ep.dropped, "dropped_where": ep.dropped_where,
                                         "final_error": ep.final_error},
                                        default=str) + "\n")
        return {"prompt_ids": [ep.prompt_ids for ep in episodes],
                "completion_ids": [ep.completion_ids for ep in episodes],
                "logprobs": [ep.logprobs for ep in episodes],
                "env_mask": [ep.env_mask for ep in episodes],
                "env_reward": [ep.reward for ep in episodes]}
    return rollout_func


def env_reward_func(prompts, completions, env_reward=None, **kwargs):
    return list(env_reward)


class HFGenerator:
    """CPU/GPU generator on a transformers model, for tests: samples one completion per prompt, returns token
    ids and their logprobs under the sampling distribution (temperature 1)."""

    def __init__(self, model, tokenizer, max_new_tokens=64):
        self.model, self.tok, self.max_new = model, tokenizer, max_new_tokens

    def __call__(self, prompts):
        import torch
        out = []
        eos = self.tok.convert_tokens_to_ids("<|im_end|>")
        for p in prompts:
            ids = torch.tensor([p], device=self.model.device)
            with torch.no_grad():
                g = self.model.generate(ids, max_new_tokens=self.max_new, do_sample=True, temperature=1.0,
                                        top_k=0, top_p=1.0, eos_token_id=eos, pad_token_id=eos,
                                        output_scores=True, return_dict_in_generate=True)
            new = g.sequences[0, len(p):].tolist()
            lps = [torch.log_softmax(s[0].float(), -1)[t].item() for s, t in zip(g.scores, new)]
            out.append((new, lps))
        return out
