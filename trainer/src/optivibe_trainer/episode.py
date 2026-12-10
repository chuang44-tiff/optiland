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
    env: object
    prompt_ids: list[int] = field(default_factory=list)
    completion_ids: list[int] = field(default_factory=list)
    logprobs: list[float] = field(default_factory=list)
    env_mask: list[int] = field(default_factory=list)
    rounds: int = 0
    done: bool = False
    truncated_turns: int = 0
    breakdowns: list = field(default_factory=list)
    reward: float = 0.0

    def context(self) -> list[int]:
        return self.prompt_ids + self.completion_ids


def _append(ep, ids, lps, mask_value):
    ep.completion_ids += ids
    ep.logprobs += lps
    ep.env_mask += [mask_value] * len(ids)


def run_episodes(episodes, tokenizer, generate: Generator, max_rounds=5, max_total_tokens=None,
                 decode=None):
    """Advance all episodes in lock-step rounds: one batched generate call per round for the still-open episodes.

    episodes must already hold env and (task_id, mode, seed); prompt_ids are filled here from env.reset().
    """
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    decode = decode or (lambda ids: tokenizer.decode(ids, skip_special_tokens=True))
    for ep in episodes:
        first = ep.env.reset(ep.task_id, ep.mode, ep.seed)
        text = tokenizer.apply_chat_template([{"role": "user", "content": first}], tokenize=False,
                                             add_generation_prompt=True)
        ep.prompt_ids = list(tokenizer(text, add_special_tokens=False)["input_ids"])
    for _ in range(max_rounds):
        open_eps = [ep for ep in episodes if not ep.done]
        if not open_eps:
            break
        outs = generate([ep.context() for ep in open_eps])
        for ep, (ids, lps) in zip(open_eps, outs):
            ids, lps = list(ids), list(lps)
            _append(ep, ids, lps, 1)
            ended = bool(ids) and ids[-1] == im_end
            if not ended:  # hit the per-turn cap: close the turn ourselves, masked
                ep.truncated_turns += 1
                _append(ep, [im_end], [ENV_LOGP], 0)
            ep.rounds += 1
            text = decode(ids)
            # the env sees only the answer after the think block
            answer = text.split("</think>", 1)[1] if "</think>" in text else ("" if not ended else text)
            res = ep.env.step(answer if ended else "")
            ep.breakdowns.append(res.get("score_breakdown"))
            too_long = max_total_tokens is not None and len(ep.context()) >= max_total_tokens
            if res.get("done") or ep.rounds >= max_rounds or too_long:
                ep.done = True
            else:
                rep = tokenizer(REPORT_PREFIX + res["report_text"] + REPORT_SUFFIX, add_special_tokens=False)["input_ids"]
                _append(ep, rep, [ENV_LOGP] * len(rep), 0)
    for ep in episodes:
        ep.done = True
        ep.reward = float(ep.env.final_reward())
    return episodes
