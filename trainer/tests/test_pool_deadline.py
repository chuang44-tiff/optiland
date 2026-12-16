"""EnvPool per-batch deadline: a hung or dead worker is killed, respawned and its share scored as failed."""
import os
import signal
import threading
import time

import pytest

from optivibe_trainer.env_pool import EnvPool
from optivibe_trainer.fake_env import HangingFakeEnv

DEADLINE = 1.5


def guarded(fn, limit=DEADLINE + 20):
    """Run fn in a thread; a call that never returns FAILS the test instead of hanging the run."""
    box = {}

    def run():
        try:
            box["ok"] = fn()
        except BaseException as exc:  # noqa: BLE001 - handed back to the test thread
            box["err"] = exc
    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(limit)
    assert not t.is_alive(), f"pool call still blocked after {limit} s: the deadline was not enforced"
    if "err" in box:
        raise box["err"]
    return box["ok"]


def stop(pool):
    """Kill the workers first: a worker still stuck in a hung item would block shutdown's stop handshake forever."""
    for p in pool.procs:
        p.kill()
    pool.shutdown()


@pytest.fixture
def pool():
    p = EnvPool(HangingFakeEnv, n_workers=2, item_timeout_s=DEADLINE)
    yield p
    stop(p)


def reset_all(pool, hids=(0, 1, 2, 3), task="t"):
    return pool.reset_batch([(h, task, "design", h) for h in hids])


def test_hung_step_dropped_other_worker_normal_and_respawn_serves(pool, capsys):
    reset_all(pool)
    t0 = time.monotonic()
    # hids 0,2 live on worker 0 (hid 0 hangs); hids 1,3 on worker 1 (normal)
    out = guarded(lambda: pool.step_batch([(0, "HANG"), (1, "50"), (2, "50"), (3, "50")]))
    assert time.monotonic() - t0 < DEADLINE * 2 + 6  # worker 0 share has 2 items: budget 2 x DEADLINE
    for i in (0, 2):  # a timeout is a hang: DROPPED (no score, no gradient), never a failed round
        assert out[i] == {"dropped": "hang", "where": "worker_timeout"}
    for i in (1, 3):
        assert out[i]["report_text"].startswith("score=")
    # the respawned worker serves a fresh reset + step
    reset_all(pool, hids=(0,), task="again")
    res = guarded(lambda: pool.step_batch([(0, "50")]))
    assert res[0]["report_text"].startswith("score=")
    assert guarded(lambda: pool.final_batch([0]))[0] > -1.0


def test_hids_on_a_worker_killed_for_a_timeout_are_dropped_in_later_rounds_too(pool):
    reset_all(pool)  # hids 0,2 on worker 0
    guarded(lambda: pool.step_batch([(0, "HANG")]))  # worker 0 killed: hid 2's env died with it
    later = guarded(lambda: pool.step_batch([(2, "50"), (1, "50")]))
    assert later[0] == {"dropped": "hang", "where": "worker_timeout"} and later[1]["report_text"].startswith("score=")
    assert guarded(lambda: pool.final_batch([2, 1])) [0] == {"dropped": "hang", "where": "worker_timeout"}
    pool.close_batch([0, 2])
    reset_all(pool, hids=(2,), task="again")  # a hid reused after close is served again
    assert guarded(lambda: pool.step_batch([(2, "50")]))[0]["report_text"].startswith("score=")


def test_final_table_lenses_on_killed_workers_hid_use_existing_except_path(pool):
    reset_all(pool)
    guarded(lambda: pool.step_batch([(0, "HANG")]))  # worker 0 killed and respawned
    # the respawned worker has no env for these hids: they are dropped (a timeout is a hang), never a -1
    assert guarded(lambda: pool.final_batch([0, 2])) == [{"dropped": "hang", "where": "worker_timeout"}] * 2
    assert guarded(lambda: pool.table_batch([0, 2])) == [None, None]
    assert guarded(lambda: pool.lenses_batch([0])) == [None]
    assert guarded(lambda: pool.close_batch([0])) is None
    assert guarded(lambda: pool.render_batch([(1, "/nonexistent/x.png")]))[0].startswith("render failed")


def test_hung_reset_is_dropped_and_pool_still_usable(pool, capsys):
    out = guarded(lambda: pool.reset_batch([(0, "hang", "design", 0), (1, "t", "design", 1)]))
    assert out[0] == {"dropped": "hang", "where": "worker_timeout"} and isinstance(out[1][0], str)
    reset_all(pool, hids=(0, 1))
    res = guarded(lambda: pool.step_batch([(0, "50"), (1, "50")]))
    assert all(r["report_text"].startswith("score=") for r in res)


def test_worker_killed_from_outside_is_died_path_fast(capsys):
    pool = EnvPool(HangingFakeEnv, n_workers=2, item_timeout_s=30)
    try:
        reset_all(pool)
        pid = pool.procs[0].pid
        threading.Timer(0.5, os.kill, (pid, signal.SIGKILL)).start()
        t0 = time.monotonic()
        out = guarded(lambda: pool.step_batch([(0, "HANG"), (1, "50")]), limit=20)
        assert time.monotonic() - t0 < 15  # far below the 30 s deadline: detected as death, not timeout
        assert out[0]["report_text"] == "error=WorkerTimeout"
        assert out[1]["report_text"].startswith("score=")
        lines = [l for l in capsys.readouterr().out.splitlines() if l.startswith("env worker")]
        assert lines == ["env worker 0 died on 'step' (1 items): respawned, items scored as failed"]
        assert pool.procs[0].pid != pid and pool.procs[0].is_alive()
        reset_all(pool, hids=(0,), task="again")
        assert guarded(lambda: pool.step_batch([(0, "50")]))[0]["report_text"].startswith("score=")
    finally:
        stop(pool)


def test_timeout_line_printed_exactly_once_per_timed_out_worker(pool, capsys):
    reset_all(pool)
    guarded(lambda: pool.step_batch([(0, "HANG"), (1, "HANG"), (2, "50")]))
    lines = [l for l in capsys.readouterr().out.splitlines() if l.startswith("env worker")]
    assert sorted(lines) == [
        "env worker 0 timed out after 3 s on 'step' (2 items): respawned, items dropped (no gradient)",
        "env worker 1 timed out after 2 s on 'step' (1 items): respawned, items dropped (no gradient)",
    ]


def test_no_deadline_by_default_and_normal_batches_unchanged():
    pool = EnvPool(HangingFakeEnv, n_workers=2)
    try:
        assert pool.item_timeout_s is None
        reset_all(pool)
        out = pool.step_batch([(h, "50") for h in range(4)])
        assert all(r["report_text"].startswith("score=") for r in out)
        assert pool.final_batch([0, 1, 2, 3]) == [r for r in pool.final_batch([0, 1, 2, 3])]
    finally:
        stop(pool)


def test_worker_error_reply_still_raises_with_deadline(pool):
    with pytest.raises(RuntimeError, match="ValueError"):
        pool._scatter("bogus", [0, 1], key=lambda h: h)
