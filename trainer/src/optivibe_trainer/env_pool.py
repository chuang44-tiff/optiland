"""A pool of worker processes that hold gym envs between rounds and step them in parallel.

Each episode's env lives in one worker for the whole episode (its handle hid is pinned to worker hid % n), so the
optimized lens and round state never cross a process boundary. A round's steps are sent to every worker at once
and each worker runs its share sequentially, single-threaded (the gym pins BLAS/OpenMP to 1 thread), so the round
takes about (episodes / workers) x one optimization.

The env factory must be picklable (a module-level function or functools.partial of one): workers are spawned.
"""
import multiprocessing as mp
import os
import sys
import time
import traceback
from multiprocessing.connection import wait as mp_wait

def _gym_is(exc, name):
    """isinstance(exc, optivibe_gym.env.<name>) WITHOUT importing the gym: a gym exception can only exist if the gym's
    env module is already loaded, so a worker running a fake env never pays the (slow) optiland import."""
    mod = sys.modules.get("optivibe_gym.env")
    cls = getattr(mod, name, None) if mod else None
    return cls is not None and isinstance(exc, cls)


def is_hang(exc):
    return _gym_is(exc, "MeasureHang")


def is_ref_failed(exc):
    return _gym_is(exc, "ReferenceMeasureFailed")


DROP_HANG = "hang"


def drop_marker(where):
    """What a worker returns for an item whose measurement hung: no score, no failed round, the try is dropped."""
    return {"dropped": DROP_HANG, "where": where}


def is_drop(x):
    return isinstance(x, dict) and "dropped" in x


def _table(env):
    """The env's current lens as a JSON-shaped table, or None (no design yet, or an env without final_table)."""
    try:
        return env.final_table()
    except Exception:
        return None


def _worker(conn, factory):
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    envs = {}
    while True:
        cmd, payload = conn.recv()
        try:
            if cmd == "reset":
                out = []
                for hid, task_id, mode, seed in payload:
                    env = envs[hid] = factory()
                    try:
                        text = env.reset(task_id, mode, seed)
                    except Exception as exc:
                        if is_hang(exc):  # a hang says nothing about the design: drop this try, never score it
                            envs.pop(hid, None)
                            out.append(drop_marker("reset"))
                            continue
                        if not is_ref_failed(exc):
                            raise
                        # the cache is wrong: the parent re-raises it, typed
                        try:
                            conn.send(("exc", exc))
                        except Exception:  # an exception that will not pickle: fall back to its text
                            conn.send(("err", f"{type(exc).__name__}: {exc}"))
                        break
                    out.append((text, dict(getattr(env, "info", {}) or {})))
                else:
                    conn.send(("ok", out))
                continue
            elif cmd == "step":
                out = []
                for hid, text in payload:
                    try:
                        res = envs[hid].step(text)
                        res["table"] = _table(envs[hid])  # this round's polished lens, for re-grading offline
                        out.append(res)
                    except Exception as exc:  # one bad lens must not kill the batch: score it as a failed round
                        if is_hang(exc):  # but a hang is dropped, never scored as a failed round
                            out.append(drop_marker("step"))
                            continue
                        out.append({"report_text": f"error={type(exc).__name__}", "done": True,
                                    "score_breakdown": {"error": repr(exc)[:300]}})
            elif cmd == "final":
                out = []
                for hid in payload:
                    try:
                        out.append(float(envs[hid].final_reward()))
                    except Exception as exc:
                        if is_hang(exc):  # final_reward can re-measure (_fix_baseline, _baseline_total)
                            out.append(drop_marker("final"))
                            continue
                        # still the -1 floor, but never silent: the type travels to the log
                        out.append({"final_error": f"{type(exc).__name__}: {exc}"[:300]})
            elif cmd == "table":
                out = []
                for hid in payload:
                    try:
                        out.append(envs[hid].final_table())
                    except Exception:  # no design (e.g. malformed first round) or an env without final_table
                        out.append(None)
            elif cmd == "lenses":
                out = []
                for hid in payload:
                    try:
                        out.append(envs[hid].episode_lenses())
                    except Exception:  # no round traced, or an env without episode_lenses
                        out.append(None)
            elif cmd == "render":
                out = []
                for hid, path in payload:
                    try:
                        envs[hid].render(path)
                        out.append(path)
                    except Exception as exc:
                        out.append(f"render failed: {exc!r}"[:200])
            elif cmd == "close":
                out = [envs.pop(hid, None) is not None for hid in payload]
            elif cmd == "stop":
                conn.send(("ok", None))
                return
            else:
                raise ValueError(cmd)
            conn.send(("ok", out))
        except Exception:
            conn.send(("err", traceback.format_exc()))


_FAIL_STEP = {"report_text": "error=WorkerTimeout", "done": True,
              "score_breakdown": {"error": "worker timeout"}, "table": None}
_FAIL_VALUE = {"step": None, "final": -1.0, "table": None, "lenses": None,
               "render": "render failed: worker timeout"}


def _failed_share(cmd, n, timed_out=False):
    """The per-item values for a share whose worker was lost. A TIMEOUT is a hang, so its items are dropped (no score,
    no gradient: the same marker as MeasureHang, where="worker_timeout"), never a -1; a worker that DIED keeps the
    failure shapes the worker uses for an item error."""
    if timed_out and cmd in ("reset", "step", "final"):
        return [drop_marker("worker_timeout") for _ in range(n)]
    if cmd == "step":
        return [dict(_FAIL_STEP, score_breakdown=dict(_FAIL_STEP["score_breakdown"])) for _ in range(n)]
    if cmd == "close":
        return [False] * n
    return [_FAIL_VALUE[cmd]] * n


class EnvPool:
    """item_timeout_s: per-item budget; a worker gets item_timeout_s x len(its share) for one batch, then it is killed,
    respawned and its share scored as failed. None (default) blocks forever, as before."""

    def __init__(self, factory, n_workers=None, item_timeout_s=None):
        self.n = n_workers or max(1, (os.cpu_count() or 2) // 2)
        self.factory = factory
        self.item_timeout_s = item_timeout_s
        self.ctx = mp.get_context("spawn")
        self.conns, self.procs = [], []
        self.live = [set() for _ in range(self.n)]  # hids whose env each worker holds
        self.lost = set()                            # hids whose env died with a worker killed for a timeout
        for _ in range(self.n):
            conn, proc = self._spawn()
            self.conns.append(conn)
            self.procs.append(proc)

    def _spawn(self):
        parent, child = self.ctx.Pipe()
        p = self.ctx.Process(target=_worker, args=(child, self.factory), daemon=True)
        p.start()
        child.close()  # the parent must not hold the worker's end, or a dead worker never shows as EOF
        return parent, p

    def _respawn(self, w):
        proc = self.procs[w]
        proc.terminate()
        proc.join(5)
        if proc.is_alive():
            proc.kill()
            proc.join(5)
        try:
            self.conns[w].close()
        except Exception:
            pass
        self.conns[w], self.procs[w] = self._spawn()

    def _scatter(self, cmd, items, key):
        """Send each worker its share (by hid % n), then gather results back in the original order."""
        shares = [[] for _ in range(self.n)]
        where, pre = [], {}
        for i, it in enumerate(items):
            if cmd in ("step", "final") and key(it) in self.lost:  # its env died with a worker killed for a timeout
                pre[i] = drop_marker("worker_timeout")
                where.append(None)
                continue
            w = key(it) % self.n
            where.append((w, len(shares[w])))
            shares[w].append(it)
        start = time.monotonic()
        for w, share in enumerate(shares):
            if share:
                self.conns[w].send((cmd, share))
        if cmd == "reset":
            for w, share in enumerate(shares):
                self.live[w].update(it[0] for it in share)
                self.lost.difference_update(it[0] for it in share)
        # read EVERY worker's reply before raising, so no stale message is left in a pipe for the next batch
        results, errors, typed = [None] * self.n, [], []
        if self.item_timeout_s is None:
            for w, share in enumerate(shares):
                if share:
                    status, out = self.conns[w].recv()
                    self._note(w, status, out, errors, typed)
                    results[w] = out
        else:
            lost = self._gather(cmd, shares, start, results, errors, typed)
            for w, why in lost:
                timed_out = why.startswith("timed out")
                self._respawn(w)
                if timed_out:
                    self.lost |= self.live[w]  # every env this worker held is gone: later step/final drop them
                self.live[w] = set()
                print(f"env worker {w} {why} on '{cmd}' ({len(shares[w])} items): respawned, items "
                      f"{'dropped (no gradient)' if timed_out and cmd in ('reset', 'step', 'final') else 'scored as failed'}",
                      flush=True)
                if cmd == "reset" and not timed_out:
                    errors.append(f"env worker {w} lost during reset ({why})")
                else:
                    results[w] = _failed_share(cmd, len(shares[w]), timed_out)
        if typed:  # every reply is drained above; a reference that does not measure stops the run, as itself
            raise typed[0]
        if errors:
            raise RuntimeError("\n".join(errors))
        return [pre[i] if loc is None else results[loc[0]][loc[1]] for i, loc in enumerate(where)]

    @staticmethod
    def _note(w, status, out, errors, typed):
        if status == "exc":
            typed.append(out)
        elif status != "ok":
            errors.append(f"env worker {w} failed:\n{out}")

    def _gather(self, cmd, shares, start, results, errors, typed):
        """Read replies as workers finish. Returns [(w, 'timed out after N s' | 'died')] for workers that were lost."""
        budget = {w: self.item_timeout_s * len(sh) for w, sh in enumerate(shares) if sh}
        pending, lost = set(budget), []
        while pending:
            now = time.monotonic()
            for w in [w for w in pending if now >= start + budget[w]]:
                if self.conns[w].poll():  # reply landed at the deadline: take it
                    continue
                pending.discard(w)
                lost.append((w, f"timed out after {budget[w]:.0f} s"))
            if not pending:
                break
            wake = max(0.0, min(start + budget[w] for w in pending) - time.monotonic())
            objs = [self.conns[w] for w in pending] + [self.procs[w].sentinel for w in pending]
            ready = mp_wait(objs, timeout=wake)
            for w in sorted(pending):
                if self.conns[w] in ready or self.procs[w].sentinel in ready:
                    try:
                        if not self.conns[w].poll():  # sentinel fired with nothing to read: the worker died
                            raise EOFError
                        status, out = self.conns[w].recv()
                    except (EOFError, OSError):
                        pending.discard(w)
                        lost.append((w, "died"))
                        continue
                    pending.discard(w)
                    self._note(w, status, out, errors, typed)
                    results[w] = out
        return lost

    def reset_batch(self, items):
        return self._scatter("reset", items, key=lambda it: it[0])

    def step_batch(self, items):
        return self._scatter("step", items, key=lambda it: it[0])

    def final_batch(self, hids):
        return self._scatter("final", list(hids), key=lambda h: h)

    def table_batch(self, hids):
        """Each episode's final design as a JSON-shaped table (None if it has none), for converged_score_for."""
        return self._scatter("table", list(hids), key=lambda h: h)

    def lenses_batch(self, hids):
        """Each episode's reference, start, polished no-edit baseline and final lens (env.episode_lenses), or None."""
        return self._scatter("lenses", list(hids), key=lambda h: h)

    def render_batch(self, items):
        return self._scatter("render", items, key=lambda it: it[0])

    def close_batch(self, hids):
        hids = list(hids)
        self._scatter("close", list(hids), key=lambda h: h)
        for h in hids:
            self.live[h % self.n].discard(h)
            self.lost.discard(h)

    def shutdown(self):
        for c in self.conns:
            try:
                c.send(("stop", None))
                c.recv()
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=5)
