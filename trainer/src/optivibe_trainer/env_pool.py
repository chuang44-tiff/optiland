"""A pool of worker processes that hold gym envs between rounds and step them in parallel.

Each episode's env lives in one worker for the whole episode (its handle hid is pinned to worker hid % n), so the
optimized lens and round state never cross a process boundary. A round's steps are sent to every worker at once
and each worker runs its share sequentially, single-threaded (the gym pins BLAS/OpenMP to 1 thread), so the round
takes about (episodes / workers) x one optimization.

The env factory must be picklable (a module-level function or functools.partial of one): workers are spawned.
"""
import multiprocessing as mp
import os
import traceback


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
                    text = env.reset(task_id, mode, seed)
                    out.append((text, dict(getattr(env, "info", {}) or {})))
            elif cmd == "step":
                out = []
                for hid, text in payload:
                    try:
                        res = envs[hid].step(text)
                        res["table"] = _table(envs[hid])  # this round's polished lens, for re-grading offline
                        out.append(res)
                    except Exception as exc:  # one bad lens must not kill the batch: score it as a failed round
                        out.append({"report_text": f"error={type(exc).__name__}", "done": True,
                                    "score_breakdown": {"error": repr(exc)[:300]}})
            elif cmd == "final":
                out = []
                for hid in payload:
                    try:
                        out.append(float(envs[hid].final_reward()))
                    except Exception:
                        out.append(-1.0)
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


class EnvPool:
    def __init__(self, factory, n_workers=None):
        self.n = n_workers or max(1, (os.cpu_count() or 2) // 2)
        ctx = mp.get_context("spawn")
        self.conns, self.procs = [], []
        for _ in range(self.n):
            parent, child = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(child, factory), daemon=True)
            p.start()
            self.conns.append(parent)
            self.procs.append(p)

    def _scatter(self, cmd, items, key):
        """Send each worker its share (by hid % n), then gather results back in the original order."""
        shares = [[] for _ in range(self.n)]
        where = []
        for i, it in enumerate(items):
            w = key(it) % self.n
            where.append((w, len(shares[w])))
            shares[w].append(it)
        for w, share in enumerate(shares):
            if share:
                self.conns[w].send((cmd, share))
        # read EVERY worker's reply before raising, so no stale message is left in a pipe for the next batch
        results, errors = [None] * self.n, []
        for w, share in enumerate(shares):
            if share:
                status, out = self.conns[w].recv()
                if status != "ok":
                    errors.append(f"env worker {w} failed:\n{out}")
                results[w] = out
        if errors:
            raise RuntimeError("\n".join(errors))
        return [results[w][j] for w, j in where]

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
        self._scatter("close", list(hids), key=lambda h: h)

    def shutdown(self):
        for c in self.conns:
            try:
                c.send(("stop", None))
                c.recv()
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=5)
