"""Env worker pool: same results as in-process envs, and a real gym episode end to end on a pilot patent."""
import functools
import json
import os

import pytest

from optivibe_trainer.env_pool import EnvPool
from optivibe_trainer.episode import Episode, run_episodes
from optivibe_trainer.fake_env import FakeEnv

TOK_PATH = os.environ.get("QWEN_TOKENIZER", "/media/linuxmachine/SSDVolume1/models/Qwen3.8-27B")
PILOT = os.environ.get("PATENT_GYM_DATA",
                       os.path.expanduser("~/optivibe-training/data/patent-gym-pilot/patent_gym"))


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(TOK_PATH)


def scripted(tok, answers_for):
    """Generator: the k-th call answers each prompt with answers_for(k), wrapped as a closed think + answer."""
    calls = {"n": 0}
    end = tok.convert_tokens_to_ids("<|im_end|>")

    def gen(prompts):
        text = answers_for(calls["n"])
        calls["n"] += 1
        ids = tok(f"ok\n</think>\n\n{text}", add_special_tokens=False)["input_ids"] + [end]
        return [(ids, [-0.1] * len(ids)) for _ in prompts]
    return gen


def test_pool_matches_local(tok):
    answers = ["10", "55", "DONE"]
    local = [Episode("p1", "design", s, FakeEnv()) for s in range(6)]
    run_episodes(local, tok, scripted(tok, lambda k: answers[min(k, 2)]), max_rounds=4)
    pool = EnvPool(FakeEnv, n_workers=3)
    try:
        remote = [Episode("p1", "design", s, hid=i) for i, s in enumerate(range(6))]
        run_episodes(remote, tok, scripted(tok, lambda k: answers[min(k, 2)]), max_rounds=4, envs=pool)
    finally:
        pool.shutdown()
    assert [e.reward for e in local] == [e.reward for e in remote]
    assert [e.completion_ids for e in local] == [e.completion_ids for e in remote]


@pytest.mark.slow
@pytest.mark.skipif(not os.path.isdir(PILOT), reason="pilot data not unpacked")
def test_real_gym_episode_in_pool(tok, tmp_path):
    from optivibe_gym.patent_loader import load_dataset
    from optivibe_gym.table_parser import design_to_table
    from optivibe_gym.to_optiland import as_d_line

    from optivibe_trainer.gym_factory import make_gym_env

    rows = load_dataset(PILOT)
    row = min(rows, key=lambda r: len(r.design.surfaces) if hasattr(r.design, "surfaces") else 99)
    ref_table = json.dumps(design_to_table(as_d_line(row.design)))
    factory = functools.partial(make_gym_env, PILOT, smoke=True, max_edit_rounds=1, max_edit_cost=3,
                                cache_dir=str(tmp_path / "cache"), task_ids=[row.id])
    pool = EnvPool(factory, n_workers=2)
    try:
        eps = [Episode(row.id, "design", 0, hid=i) for i in range(2)]
        # round 1: submit the reference table itself; round 2: stop
        run_episodes(eps, tok, scripted(tok, lambda k: ref_table if k == 0 else "DONE"), max_rounds=3, envs=pool)
        paths = pool.render_batch([(eps[0].hid, str(tmp_path / "r.png"))])
    finally:
        pool.shutdown()
    for ep in eps:
        assert ep.rounds >= 1 and ep.info.get("lens_class")
        assert -1.0 <= ep.reward <= 1.2
        assert ep.breakdowns[0] is not None
    assert eps[0].raw_reward == eps[1].raw_reward  # same task and seed -> same score
    # the reference's own table must score near the top (0.90 total - one 0.02 round cost); regression for the
    # EFL-weight bug fixed in gym 715a5781
    assert eps[0].breakdowns[0]["total"] > 0.85 and eps[0].raw_reward > 0.8, eps[0].breakdowns[0]
    assert os.path.exists(paths[0]), paths[0]
    print("task", row.id, "reward", eps[0].raw_reward, "breakdown", eps[0].breakdowns[0])
