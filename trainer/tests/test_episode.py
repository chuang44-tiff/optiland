"""CPU tests for the token-exact episode builder (real Qwen3.8-27B tokenizer, scripted generator)."""
import math
import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from optivibe_trainer.episode import REPORT_PREFIX, REPORT_SUFFIX, Episode, run_episodes  # noqa: E402
from optivibe_trainer.fake_env import FakeEnv  # noqa: E402

TOK_PATH = os.environ.get("QWEN_TOKENIZER", "/media/linuxmachine/SSDVolume1/models/Qwen3.8-27B")


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(TOK_PATH)


def scripted(tok, answers, end=True):
    """A generator whose k-th call answers every open episode with answers[k]; logprob -0.5 per token."""
    calls = {"n": 0}

    def gen2(prompts):
        text = answers[min(calls["n"], len(answers) - 1)]
        calls["n"] += 1
        ids = tok(f"thinking {calls['n']}\n</think>\n\n{text}", add_special_tokens=False)["input_ids"]
        if end:
            ids = ids + [tok.convert_tokens_to_ids("<|im_end|>")]
        return [(ids, [-0.5] * len(ids)) for _ in prompts]
    return gen2


def test_masks_and_template_equivalence(tok):
    env = FakeEnv()
    ep = Episode("t1", "design", 0, env)
    run_episodes([ep], tok, scripted(tok, ["10", "60", "DONE"]), max_rounds=5)
    assert ep.rounds == 3 and ep.truncated_turns == 0
    assert len(ep.completion_ids) == len(ep.logprobs) == len(ep.env_mask)
    # the model's tokens carry their logprob, the env's carry 0 and mask 0
    for m, lp in zip(ep.env_mask, ep.logprobs):
        assert (m == 1 and lp == -0.5) or (m == 0 and math.isnan(lp))
    # decoding only the env tokens gives back exactly the reports
    env_text = tok.decode([t for t, m in zip(ep.completion_ids, ep.env_mask) if m == 0])
    assert env_text.count("<|im_start|>user") == 2 and "direction=" in env_text
    # the whole token sequence equals the chat template's render of the same conversation
    full = tok.decode(ep.context())
    msgs = [{"role": "user", "content": env.reset("t1", "design", 0)}]
    reports = full.split(REPORT_PREFIX)[2:]  # [0] = system, [1] = the first user turn, then the reports
    turns = full.split("<|im_start|>assistant\n<think>\n")[1:]
    for k, turn in enumerate(turns):
        think, rest = turn.split("\n</think>\n\n", 1)
        content = rest.split("<|im_end|>", 1)[0]
        msgs.append({"role": "assistant", "content": content, "reasoning_content": think})
        if k < len(reports):
            msgs.append({"role": "user", "content": reports[k].split("<|im_end|>", 1)[0]})
    ref = tok.apply_chat_template(msgs, tokenize=False)
    assert full == ref.rstrip("\n")


def test_truncated_turn_is_closed_and_masked(tok):
    env = FakeEnv()
    ep = Episode("t2", "design", 1, env)
    run_episodes([ep], tok, scripted(tok, ["50"], end=False), max_rounds=2)
    assert ep.truncated_turns == 2
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    # the model never produced <|im_end|>, so every one in the sequence was appended by us and is masked out
    ends = [m for t, m in zip(ep.completion_ids, ep.env_mask) if t == im_end]
    assert len(ends) >= 2 and all(m == 0 for m in ends)
    assert env.rounds == 2  # a truncated turn still costs a round


def test_group_shares_task_and_seed(tok):
    eps = [Episode("t3", "fix", 7, FakeEnv()) for _ in range(4)]
    run_episodes(eps, tok, scripted(tok, ["DONE"]), max_rounds=3)
    assert len({e.env.target for e in eps}) == 1
    assert len({tuple(e.prompt_ids) for e in eps}) == 1


def test_reward_clipped(tok):
    env = FakeEnv(round_cost=10.0)
    ep = Episode("t4", "design", 0, env)
    run_episodes([ep], tok, scripted(tok, ["1", "2", "3"]), max_rounds=3)
    assert -1.0 <= ep.reward <= 1.2
