"""A hang carries no gradient: pool workers return a drop marker, an episode that saw a hang stops, its reward is the
mean of its group's live tries (advantage 0), and the group keeps its num_generations items."""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hang_envs  # noqa: E402
from optivibe_gym.env import MeasureHang  # noqa: E402
from optivibe_gym.task_start import ReferenceMeasureFailed  # noqa: E402

from optivibe_trainer.env_pool import EnvPool  # noqa: E402
from optivibe_trainer.episode import Episode, LocalEnvs, assign_dropped_rewards, run_episodes  # noqa: E402
from optivibe_trainer.fake_env import FakeEnv  # noqa: E402
from optivibe_trainer.rollout import make_rollout_func  # noqa: E402

IM_END = 1


class Tok:
    """Tiny tokenizer: one id per character."""
    def convert_tokens_to_ids(self, t):
        return IM_END

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
        return msgs[0]["content"]

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [2 + ord(c) % 90 for c in text]}

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i) for i in ids if i != IM_END)


def say(answers):
    """Generator whose k-th call answers every prompt with answers(k, index) (text the env reads after </think>)."""
    state = {"k": 0, "calls": []}

    def gen(prompts):
        k, state["k"] = state["k"], state["k"] + 1
        state["calls"].append(len(prompts))
        out = []
        for j, _ in enumerate(prompts):
            ids = [ord(c) for c in answers(k, j)] + [IM_END]
            out.append((ids, [-0.1] * len(ids)))
        return out
    gen.state = state
    return gen


class HangEnv(FakeEnv):
    """FakeEnv that hangs in reset / step / final on demand (a MeasureHang from the gym)."""
    def __init__(self, hang_at=None, **kw):
        super().__init__(**kw)
        self.hang_at = hang_at
        self.final_calls = 0

    def reset(self, task_id, mode="design", seed=0):
        if self.hang_at == "reset":
            raise MeasureHang("reset")
        return super().reset(task_id, mode, seed)

    def step(self, text):
        if self.hang_at == "step":
            raise MeasureHang("step")
        return super().step(text)

    def final_reward(self):
        self.final_calls += 1
        if self.hang_at == "final":
            raise MeasureHang("final")
        return super().final_reward()


def group(hangs, task="t1", seed=3):
    return [Episode(task, "fix", seed, HangEnv(h)) for h in hangs]


def reward_of_guess(guess_for_ep):
    return lambda k, j: guess_for_ep[j] if k == 0 else "DONE"


# ---- policy: episode runner + reward fill ----------------------------------------------------------------------------

def test_hang_in_step_drops_the_try_and_its_reward_is_the_mean_of_the_others():
    eps = group([None, None, "step", None])
    target = FakeEnv()
    target.reset("t1", "fix", 3)
    guesses = [str(target.target), str(target.target + 10), "0", str(target.target - 30)]
    run_episodes(eps, Tok(), say(reward_of_guess(guesses)), max_rounds=3)
    assert [e.dropped for e in eps] == [None, None, "hang", None]
    assert eps[2].dropped_where == "step" and eps[2].rounds == 1  # it stopped: no second round
    live = [e.reward for e in eps if not e.dropped]
    assert len(set(live)) == 3  # the live rewards differ, so the mean is meaningful
    assert assign_dropped_rewards(eps, 4) == (1, 1)
    mean = sum(live) / 3
    assert eps[2].reward == pytest.approx(mean) and eps[2].raw_reward == pytest.approx(mean)
    group_mean = sum(e.reward for e in eps) / 4
    assert eps[2].reward - group_mean == pytest.approx(0.0)  # advantage 0
    assert len(eps) == 4


def test_every_try_dropped_gives_the_whole_group_one_equal_reward():
    eps = group(["step"] * 4)
    run_episodes(eps, Tok(), say(lambda k, j: "5"), max_rounds=3)
    assert assign_dropped_rewards(eps, 4) == (4, 1)
    assert [e.reward for e in eps] == [0.0] * 4 and [e.raw_reward for e in eps] == [0.0] * 4


def test_hang_in_reset_drops_every_try_of_that_task_before_any_generation():
    eps = group([None, "reset", None, None], task="tA") + group([None] * 4, task="tB", seed=4)
    gen = say(lambda k, j: "DONE")
    run_episodes(eps, Tok(), gen, max_rounds=3)
    assert [e.dropped for e in eps[:4]] == ["hang"] * 4
    assert [e.dropped_where for e in eps[:4]] == ["reset(group)", "reset", "reset(group)", "reset(group)"]
    assert gen.state["calls"] == [4]  # only group B was ever sent to the generator
    assert all(not e.dropped for e in eps[4:])
    for e in eps[:4]:  # still a well-formed item for TRL: a prompt and a fully masked one-token completion
        assert e.prompt_ids and e.completion_ids == [IM_END] and e.env_mask == [0] and e.rounds == 0
    assert len({tuple(e.prompt_ids) for e in eps[:4]}) == 1  # the siblings share the live try's first message
    assert assign_dropped_rewards(eps, 4) == (4, 1)
    assert [e.reward for e in eps[:4]] == [0.0] * 4
    assert all(e.final_error is None for e in eps)


def test_hang_in_final_drops_the_try_and_it_is_not_re_measured_when_dropped_earlier():
    eps = group([None, "final", "step", None])
    run_episodes(eps, Tok(), say(lambda k, j: "DONE"), max_rounds=3)
    assert [e.dropped_where for e in eps] == [None, "final", "step", None]
    assert eps[2].env.final_calls == 0  # final_reward re-measures: never called on a try that already hung
    assign_dropped_rewards(eps, 4)
    assert eps[1].reward == eps[2].reward == pytest.approx((eps[0].reward + eps[3].reward) / 2)


def test_a_plain_exception_in_final_keeps_the_floor_and_is_logged_with_its_type():
    class Bad(FakeEnv):
        def final_reward(self):
            raise KeyError("baseline")
    eps = [Episode("t1", "fix", 3, Bad()), Episode("t1", "fix", 3, FakeEnv())]
    run_episodes(eps, Tok(), say(lambda k, j: "DONE"), max_rounds=3)
    assert eps[0].reward == -1.0 and eps[0].final_error.startswith("KeyError") and eps[0].dropped is None
    assert eps[1].final_error is None
    assert assign_dropped_rewards(eps, 2) == (0, 0)


def test_rollout_keeps_num_generations_items_logs_drops_and_counts_them(tmp_path, capsys):
    G = 4
    envs = iter([HangEnv(h) for h in [None, None, "step", None] + ["step"] * 4])
    log = tmp_path / "ep.jsonl"
    gen = say(lambda k, j: "DONE")
    roll = make_rollout_func(lambda: next(envs), gen, Tok(), G, max_rounds=3, log_path=str(log))
    out = roll(["t1|fix|1"] * 4 + ["t2|fix|2"] * 4, None)
    assert len(out["env_reward"]) == 8 and all(len(out[k]) == 8 for k in ("prompt_ids", "completion_ids", "env_mask"))
    assert out["env_reward"][4:] == [0.0] * 4
    assert out["env_reward"][2] == pytest.approx((out["env_reward"][0] + out["env_reward"][1] + out["env_reward"][3]) / 3)
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert [r["dropped"] for r in rows] == [None, None, "hang", None] + ["hang"] * 4
    assert rows[2]["dropped_where"] == "step"
    assert "dropped 5 of 8 tries in 2 of 2 groups" in capsys.readouterr().out


def test_reference_measure_failed_stops_the_run_with_the_task_named(tmp_path):
    ended = []
    gen = say(lambda k, j: "DONE")
    gen.end = lambda: ended.append(1)

    class BadRef(FakeEnv):
        def reset(self, task_id, mode="design", seed=0):
            raise ReferenceMeasureFailed(task_id, "no_trace")
    roll = make_rollout_func(BadRef, gen, Tok(), 2, log_path=str(tmp_path / "x.jsonl"))
    with pytest.raises(ReferenceMeasureFailed, match="reference of P9-ex1 does not measure: no_trace"):
        roll(["P9-ex1|fix|1"] * 2, None)
    assert ended == [1] and not (tmp_path / "x.jsonl").exists()  # nothing was logged or trained on


def test_local_envs_mirror_the_pool_markers():
    envs = LocalEnvs([HangEnv("reset"), HangEnv("step"), HangEnv("final")])
    assert envs.reset_batch([(0, "t", "fix", 0)]) == [{"dropped": "hang", "where": "reset"}]
    envs.envs[1].reset("t", "fix", 0)
    assert envs.step_batch([(1, "5")]) == [{"dropped": "hang", "where": "step"}]
    assert envs.final_batch([2]) == [{"dropped": "hang", "where": "final"}]


# ---- the spawned pool worker -----------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def pool():
    p = EnvPool(hang_envs.TriggerEnv, n_workers=2)
    yield p
    p.shutdown()


def test_pool_reset_hang_marks_only_that_item(pool):
    out = pool.reset_batch([(0, "t1", "fix", 0), (2, "hang", "fix", 0), (4, "t1", "fix", 1)])
    assert out[1] == {"dropped": "hang", "where": "reset"}
    assert isinstance(out[0][0], str) and isinstance(out[2][0], str)  # the others on the same worker reset fine
    pool.close_batch([0, 4])


def test_pool_step_hang_is_a_marker_a_plain_exception_is_still_a_failed_round(pool):
    pool.reset_batch([(h, "t1", "fix", 0) for h in range(4)])
    res = pool.step_batch([(0, "HANG"), (1, "BOOM"), (2, "7"), (3, "HANG")])
    assert res[0] == res[3] == {"dropped": "hang", "where": "step"}
    assert res[1]["done"] is True and res[1]["report_text"] == "error=ValueError"  # as today: a failed round
    assert "ValueError" in res[1]["score_breakdown"]["error"] and "dropped" not in res[1]
    assert "dropped" not in res[2] and res[2]["table"] is None
    pool.close_batch([0, 1, 2, 3])


def test_pool_final_hang_is_a_marker_other_errors_carry_their_type(pool):
    pool.reset_batch([(h, "t1", "fix", 0) for h in range(3)])
    pool.step_batch([(0, "XFIN"), (1, "XERR"), (2, "5")])
    out = pool.final_batch([0, 1, 2])
    assert out[0] == {"dropped": "hang", "where": "final"}
    assert out[1]["final_error"].startswith("KeyError") and isinstance(out[2], float)
    pool.close_batch([0, 1, 2])


def test_reference_measure_failed_crosses_a_spawned_worker_typed(pool):
    with pytest.raises(ReferenceMeasureFailed) as e:
        pool.reset_batch([(0, "t1", "fix", 0), (1, "badref", "fix", 0), (2, "t1", "fix", 1)])
    assert type(e.value) is ReferenceMeasureFailed and e.value.task_id == "badref" and e.value.issue == "no_trace"
    # every worker's reply was drained: the next batch is not poisoned by a stale message
    assert isinstance(pool.reset_batch([(0, "t1", "fix", 0), (1, "t1", "fix", 0)])[1][0], str)
    pool.close_batch([0, 1, 2])


def test_a_plain_exception_in_reset_is_still_a_batch_error(pool):
    with pytest.raises(RuntimeError, match="ValueError"):
        pool.reset_batch([(0, "boom", "fix", 0)])


def test_pool_episode_end_to_end_with_a_hang(pool):
    eps = [Episode("t1", "fix", 3, hid=10 + i) for i in range(4)]
    gen = say(lambda k, j: "HANG" if (k == 0 and j == 1) else "DONE")
    run_episodes(eps, Tok(), gen, max_rounds=3, envs=pool)
    pool.close_batch([e.hid for e in eps])
    assert [e.dropped for e in eps] == [None, "hang", None, None]
    assign_dropped_rewards(eps, 4)
    assert eps[1].reward == pytest.approx(sum(e.reward for e in eps if not e.dropped) / 3)


# ---- follow-up round (2026-12-15) -------------------------------------------------------------------------------------

def test_a_dropped_try_has_an_all_zero_mask_so_none_of_its_tokens_is_in_the_loss():
    eps = group([None, None, "step", "final"])
    run_episodes(eps, Tok(), say(lambda k, j: "DONE"), max_rounds=3)
    for e in eps[2:]:
        assert e.dropped and len(e.env_mask) == len(e.completion_ids) > 1 and sum(e.env_mask) == 0
    assert all(sum(e.env_mask) > 0 for e in eps[:2])  # the live tries keep their model tokens


def test_a_pool_worker_timeout_is_a_drop_with_the_group_mean_never_a_minus_one():
    from optivibe_trainer.fake_env import HangingFakeEnv
    pool = EnvPool(HangingFakeEnv, n_workers=2, item_timeout_s=1.5)
    try:
        eps = [Episode("t1", "fix", 3, hid=20 + i) for i in range(4)]
        run_episodes(eps, Tok(), say(lambda k, j: ("HANG" if j == 0 else "50") if k == 0 else "DONE"), max_rounds=3,
                     envs=pool)
        pool.close_batch([e.hid for e in eps])
    finally:
        for p in pool.procs:
            p.kill()
        pool.shutdown()
    # hid 20 hung; hid 22 shares its worker, so its env died too: both dropped, with where="worker_timeout"
    assert [e.dropped_where for e in eps] == ["worker_timeout", None, "worker_timeout", None]
    assert assign_dropped_rewards(eps, 4) == (2, 1)
    live = [e.reward for e in eps if not e.dropped]
    assert eps[0].reward == eps[2].reward == pytest.approx(sum(live) / 2) and eps[0].reward != -1.0


def eval_stock_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "eval_stock_t", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts", "eval_stock.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def rec(task, reward, dropped=None, where=None, final_error=None):
    return {"task": task, "mode": "fix", "seed": 0, "raw_reward": reward, "turns": [], "breakdowns": [],
            "dropped": dropped, "dropped_where": where, "final_error": final_error}


def test_eval_stock_means_leave_out_dropped_tries_and_report_them():
    m = eval_stock_module()
    recs = [rec("A", 0.5), rec("A", 0.7), rec("A", 0.0, "hang", "step"), rec("B", 0.0, "hang", "reset"),
            rec("B", 0.0, "hang", "worker_timeout"), rec("C", -1.0, final_error="KeyError: x")]
    s = m.summarize(recs, [0.3])
    assert s["per_task"]["A|fix"]["reward_mean"] == pytest.approx(0.6) and s["per_task"]["A|fix"]["episodes"] == 2
    assert "B|fix" not in s["per_task"]  # all dropped: nothing to average, and no crash
    assert s["overall"]["dropped"] == 3 and s["overall"]["final_errors"] == 1
    assert s["overall"]["dropped_by_where"] == {"reset": 1, "step": 1, "worker_timeout": 1}
    assert s["dropped_per_task"] == {"A|fix": 1, "B|fix": 2}
    assert s["overall"]["episodes"] == 3
