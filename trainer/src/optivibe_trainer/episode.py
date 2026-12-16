"""Token-exact multi-turn episodes for GRPO.

An episode is built by CONCATENATING token ids, never by re-rendering the conversation with the chat template:
    prompt_ids   = chat template of the first user turn, ending "<|im_start|>assistant\\n<think>\\n"
    completion   = gen_1 [+ <|im_end|>] + report_1 + gen_2 [+ <|im_end|>] + report_2 + ... + gen_k [+ <|im_end|>]
    report_i     = "\\n<|im_start|>user\\n{report}<|im_end|>\\n<|im_start|>assistant\\n<think>\\n"
env_mask is 1 on tokens the model generated and 0 on everything the environment wrote (the reports and any
<|im_end|> we had to append to a truncated turn), so GRPO's loss covers only the model's own tokens. The
concatenation was checked against the Qwen3.8-27B chat template's multi-turn render (2026-12-10): identical.

The generator and the environment are injected, so the same code runs with vLLM on the GPU or a tiny HF model on CPU.
"""
from dataclasses import dataclass, field
from typing import Callable, Protocol

from optivibe_trainer.env_pool import drop_marker, is_drop, is_hang

REPORT_PREFIX = "\n<|im_start|>user\n"
REPORT_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n"
# logprob placeholder for tokens the env wrote: TRL turns NaN into "no importance-sampling correction" there
ENV_LOGP = float("nan")


class Env(Protocol):
    def reset(self, task_id: str, mode: str, seed: int) -> str: ...          # first user message
    def step(self, model_text: str) -> dict: ...                              # {report_text, done, score_breakdown}
    def final_reward(self) -> float: ...


# generate(list of prompt-id lists) -> list of (completion_ids, logprobs); one sample per prompt
Generator = Callable[[list[list[int]]], list[tuple[list[int], list[float]]]]


@dataclass
class Episode:
    task_id: str
    mode: str
    seed: int
    env: object = None            # a local env object (LocalEnvs), or None when the env lives in a worker pool
    hid: int = -1                 # handle of this episode's env in the env batch
    prompt_ids: list[int] = field(default_factory=list)
    completion_ids: list[int] = field(default_factory=list)
    logprobs: list[float] = field(default_factory=list)
    env_mask: list[int] = field(default_factory=list)
    rounds: int = 0
    done: bool = False
    truncated_turns: int = 0
    breakdowns: list = field(default_factory=list)
    turns: list = field(default_factory=list)       # per model turn: thinking stats (reasoning-health check)
    info: dict = field(default_factory=dict)
    raw_reward: float = 0.0
    reward: float = 0.0
    dropped: str | None = None         # "hang": a measurement hung, so this try carries no gradient (see assign_dropped_rewards)
    dropped_where: str | None = None   # reset | reset(group) | step | final
    final_error: str | None = None     # a non-hang exception in final_reward (the try keeps the -1 floor)

    def context(self) -> list[int]:
        return self.prompt_ids + self.completion_ids


class LocalEnvs:
    """Env batch over env objects held in this process (tests, FakeEnv). Same interface as env_pool.EnvPool."""

    def __init__(self, envs):
        self.envs = list(envs)

    def reset_batch(self, items):          # [(hid, task_id, mode, seed)] -> [(text, info) | drop marker]
        out = []
        for h, t, m, s in items:
            try:
                out.append((self.envs[h].reset(t, m, s), dict(getattr(self.envs[h], "info", {}) or {})))
            except Exception as exc:
                if not is_hang(exc):
                    raise
                out.append(drop_marker("reset"))
        return out

    def step_batch(self, items):           # [(hid, text)] -> [result dict | drop marker]
        out = []
        for h, x in items:
            try:
                out.append(self.envs[h].step(x))
            except Exception as exc:
                if not is_hang(exc):
                    raise
                out.append(drop_marker("step"))
        return out

    def final_batch(self, hids):           # [hid] -> [float | drop marker | {"final_error": ...}]
        out = []
        for h in hids:
            try:
                out.append(float(self.envs[h].final_reward()))
            except Exception as exc:  # same as the pool worker: a hang drops, anything else is the -1 floor, logged
                out.append(drop_marker("final") if is_hang(exc) else
                           {"final_error": f"{type(exc).__name__}: {exc}"[:300]})
        return out


def _drop(ep, reason, where):
    ep.dropped, ep.dropped_where, ep.done = reason, where, True


def assign_dropped_rewards(episodes, group_size):
    """A hang carries no gradient. What holds, exactly:
    - a dropped try's reward is the mean reward of the non-dropped tries of its group; an all-dropped group gets 0
      for every try. Never removes an item (TRL needs group_size items per group).
    - so under mean-centred advantages (r - group mean) a dropped try's advantage is exactly 0 and the live tries'
      advantages are unchanged. If the trainer also divides by the group std, the dropped tries add zero deviation
      to it, so the live tries' advantages are scaled up by about sqrt(group_size / live tries).
    - run_episodes zeroes a dropped try's env_mask, so none of its tokens is in the loss or in a token-count
      denominator (whether a given TRL loss_type normalises by mask tokens is not verified here).
    Groups are consecutive runs of group_size episodes (TRL's grouping).
    Returns (dropped tries, groups with a drop)."""
    n_tries = n_groups = 0
    for i in range(0, len(episodes), group_size):
        grp = episodes[i:i + group_size]
        live = [e.reward for e in grp if not e.dropped]
        dropped = [e for e in grp if e.dropped]
        if not dropped:
            continue
        fill = sum(live) / len(live) if live else 0.0
        for e in dropped:
            e.raw_reward = e.reward = fill
        n_tries += len(dropped)
        n_groups += 1
    return n_tries, n_groups


def _append(ep, ids, lps, mask_value):
    ep.completion_ids += ids
    ep.logprobs += lps
    ep.env_mask += [mask_value] * len(ids)


def think_stats(text, n_tokens, ended):
    """Reasoning health of one model turn: did the think block close, how long was it, was it empty."""
    closed = "</think>" in text
    think = text.split("</think>", 1)[0] if closed else text
    return {"tokens": n_tokens, "ended": ended, "think_closed": closed, "think_chars": len(think.strip()),
            "empty_think": closed and not think.strip()}


def answer_text(text, ended):
    """What the env sees: the text after the think block. A turn cut off by the token cap gives ""."""
    if not ended:
        return ""
    return text.split("</think>", 1)[1] if "</think>" in text else text


def run_episodes(episodes, tokenizer, generate: Generator, max_rounds=6, max_total_tokens=None, envs=None,
                 reward_clip=(-1.0, 1.2), decode=None):
    """Advance all episodes in lock-step rounds: one batched generate call per round for the open episodes, then
    one batched env step (in parallel when envs is a worker pool).

    max_rounds is a safety cap; the env normally ends an episode itself (done) after its configured rounds.
    envs: an env batch (LocalEnvs or env_pool.EnvPool); if None, a LocalEnvs over each episode's .env.
    """
    if envs is None:
        envs = LocalEnvs([ep.env for ep in episodes])
        for i, ep in enumerate(episodes):
            ep.hid = i
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    decode = decode or (lambda ids: tokenizer.decode(ids, skip_special_tokens=True))
    firsts = envs.reset_batch([(ep.hid, ep.task_id, ep.mode, ep.seed) for ep in episodes])
    text_of = {}  # (task, mode, seed) -> a first message from a try that reset fine (identical across the group)
    for ep, first in zip(episodes, firsts):
        if is_drop(first):
            _drop(ep, first["dropped"], first.get("where", "reset"))
        else:
            text_of.setdefault((ep.task_id, ep.mode, ep.seed), first[0])
    hung = {(ep.task_id, ep.mode, ep.seed) for ep in episodes if ep.dropped}
    for ep in episodes:  # a hang in reset drops every try of that task: no sibling spends an episode on it
        if not ep.dropped and (ep.task_id, ep.mode, ep.seed) in hung:
            _drop(ep, "hang", "reset(group)")
    for ep, first in zip(episodes, firsts):
        if is_drop(first):
            msg = text_of.get((ep.task_id, ep.mode, ep.seed), f"[dropped: {ep.task_id} did not reset]")
        else:
            ep.info, msg = first[1], first[0]
        text = tokenizer.apply_chat_template([{"role": "user", "content": msg}], tokenize=False,
                                             add_generation_prompt=True)
        ep.prompt_ids = list(tokenizer(text, add_special_tokens=False)["input_ids"])
        if ep.dropped and ep.rounds == 0 and not ep.completion_ids:
            _append(ep, [im_end], [ENV_LOGP], 0)  # one fully masked token, so TRL never sees an empty completion
    for _ in range(max_rounds):
        open_eps = [ep for ep in episodes if not ep.done]
        if not open_eps:
            break
        outs = generate([ep.context() for ep in open_eps])
        answers = []
        for ep, (ids, lps) in zip(open_eps, outs):
            ids, lps = list(ids), list(lps)
            _append(ep, ids, lps, 1)
            ended = bool(ids) and ids[-1] == im_end
            if not ended:  # hit the per-turn cap: close the turn ourselves, masked
                ep.truncated_turns += 1
                _append(ep, [im_end], [ENV_LOGP], 0)
            ep.rounds += 1
            text = decode(ids)
            ans = answer_text(text, ended)
            ep.turns.append({**think_stats(text, len(ids), ended), "answer_head": ans[:600], "answer": ans})
            answers.append(ans)
        results = envs.step_batch([(ep.hid, a) for ep, a in zip(open_eps, answers)])
        for ep, res in zip(open_eps, results):
            if is_drop(res):
                _drop(ep, res["dropped"], res["where"])
                ep.breakdowns.append(None)
                ep.turns[-1]["dropped"] = res["dropped"]
                continue
            ep.breakdowns.append(res.get("score_breakdown"))
            ep.turns[-1]["report_head"] = (res.get("report_text") or "")[:400]
            ep.turns[-1]["table"] = res.get("table")  # polished lens after this round (EnvPool); None elsewhere
            too_long = max_total_tokens is not None and len(ep.context()) >= max_total_tokens
            if res.get("done") or ep.rounds >= max_rounds or too_long:
                ep.done = True
            else:
                rep = tokenizer(REPORT_PREFIX + res["report_text"] + REPORT_SUFFIX, add_special_tokens=False)["input_ids"]
                _append(ep, rep, [ENV_LOGP] * len(rep), 0)
    lo, hi = reward_clip
    live = [ep for ep in episodes if not ep.dropped]  # a dropped try is never re-measured (that could hang again)
    for ep, r in zip(live, envs.final_batch([ep.hid for ep in live])):
        ep.done = True
        if is_drop(r):
            _drop(ep, r["dropped"], r["where"])
            continue
        if isinstance(r, dict):  # {"final_error": "Type: msg"}: keeps the floor, logged
            ep.final_error, r = r["final_error"], -1.0
        ep.raw_reward = float(r)
        ep.reward = max(lo, min(hi, ep.raw_reward))
    for ep in episodes:
        ep.done = True
        if ep.dropped:  # no token of a dropped try reaches the loss or its denominator
            ep.env_mask = [0] * len(ep.env_mask)
    return episodes
