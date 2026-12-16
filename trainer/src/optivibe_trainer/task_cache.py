"""Precomputed task cache for run 6: build offline on CPU (build_task_cache.py), verify and read at training time.

Layout of a cache dir: plan.json, task_starts.json, failures.json, gym-cache/ (the warmed reference measurements,
m-<key>.pkl), SHA256SUMS (over those three and every file under gym-cache/).
- plan.json: {"schema", "args", "gym_git_sha" (the TREE hash of gym/: git rev-parse HEAD:gym), "data_sha256sums_sha256", "complete", "plan": [item, ...]}; an item is a
  schedule.balanced_plan item with the FINAL seed, plus "orig_seed" when a failed slot got a replacement seed, and
  "failed": true when no seed built.
- task_starts.json: {"task_id:seed": TaskStart.to_entry(...)}, the mapping `Env(task_starts=...)` takes.
- failures.json: one record per failed try: slot, task_id, seed, first_kind, k, error, attempts.
"""
import concurrent.futures as cf
import hashlib
import json
import os
import random
import subprocess
import time
from collections import Counter

SUM_FILES = ("plan.json", "task_starts.json", "failures.json")
GYM_CACHE = "gym-cache"
MAX_REPLACEMENTS = 3
SCHEMA = 1


class CacheError(Exception):
    """The cache cannot be used (or resumed); the message says why."""


# ---- files -----------------------------------------------------------------------------------------------------------

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def data_hash(data_dir):
    """sha256 of the data dir's SHA256SUMS file (None if the dir has none)."""
    p = os.path.join(data_dir, "SHA256SUMS")
    return sha256_file(p) if os.path.isfile(p) else None


def atomic_write(path, text):
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def dumps(obj):
    return json.dumps(obj, allow_nan=False, default=str, indent=1) + "\n"


def gym_cache_files(cache_dir):
    """Relative posix names of every file under <cache_dir>/gym-cache, sorted."""
    root = os.path.join(cache_dir, GYM_CACHE)
    found = []
    for d, _, files in os.walk(root):
        for f in files:
            found.append(os.path.relpath(os.path.join(d, f), cache_dir).replace(os.sep, "/"))
    return sorted(found)


def write_sums(cache_dir):
    lines = [f"{sha256_file(os.path.join(cache_dir, n))}  {n}\n" for n in SUM_FILES + tuple(gym_cache_files(cache_dir))]
    atomic_write(os.path.join(cache_dir, "SHA256SUMS"), "".join(lines))


def verify_sums(cache_dir):
    """Raise CacheError unless SHA256SUMS lists all three files, each matches, and every file under gym-cache/ is
    listed and matches (a listed file that is gone, or an unlisted one that appeared, is refused)."""
    p = os.path.join(cache_dir, "SHA256SUMS")
    if not os.path.isfile(p):
        raise CacheError(f"{cache_dir}: no SHA256SUMS (build unfinished?)")
    want = {}
    for line in open(p, encoding="utf-8").read().splitlines():
        if line.strip():
            h, _, name = line.partition("  ")
            want[name.strip()] = h.strip()
    for n in SUM_FILES:
        if n not in want:
            raise CacheError(f"SHA256SUMS does not list {n}")
    for extra in gym_cache_files(cache_dir):
        if extra not in want:
            raise CacheError(f"SHA256SUMS does not list {extra}")
    for n in want:
        fp = os.path.join(cache_dir, n)
        if not os.path.isfile(fp):
            raise CacheError(f"{n} is missing")
        if sha256_file(fp) != want[n]:
            raise CacheError(f"checksum mismatch: {n}")


def _load(cache_dir, name):
    with open(os.path.join(cache_dir, name), encoding="utf-8") as f:
        return json.load(f)


# ---- keys ------------------------------------------------------------------------------------------------------------

def start_key(task_id, seed):
    """The Env's task_starts key."""
    return f"{task_id}:{seed}"


def train_key(item):
    """The trainer's prompt key."""
    return f"{item['task_id']}|fix|{item['seed']}"


def replacement_seed(task_id, seed, k):
    """Deterministic seed for try k = 1, 2, 3 of a slot whose original seed was `seed`."""
    return random.Random(f"{task_id}|{seed}|slot{k}").randrange(10_000)


# ---- training side ---------------------------------------------------------------------------------------------------

def load_cache(cache_dir, n_keys, edge_limits):
    """Verify the cache and return (keys, task_starts) for the first `n_keys` plan items.

    Refuses (CacheError) on a checksum mismatch, an edge-limits flag that differs from the one the cache was built
    with, a plan shorter than n_keys, a failed slot, or a key without an entry: an absent key would make the env
    silently fall back to its old random breakage with no floor and no threshold."""
    verify_sums(cache_dir)
    plan = _load(cache_dir, "plan.json")
    built = plan["args"].get("edge_limits")
    if bool(built) != bool(edge_limits):
        raise CacheError(f"edge_limits mismatch: the cache was built with edge_limits={built}, "
                         f"this run has edge_limits={bool(edge_limits)}")
    items = plan["plan"]
    if len(items) < n_keys:
        raise CacheError(f"plan has {len(items)} tasks, the run needs {n_keys}")
    starts = _load(cache_dir, "task_starts.json")
    items = items[:n_keys]
    for i, it in enumerate(items):
        if it.get("failed"):
            raise CacheError(f"plan item {i} ({it['task_id']}) is a failed slot")
        if start_key(it["task_id"], it["seed"]) not in starts:
            raise CacheError(f"plan item {i}: no task start for {start_key(it['task_id'], it['seed'])}")
    return [train_key(it) for it in items], starts


def check_gym_sha(cache_dir, current_sha, allow=None):
    """Refuse (CacheError) unless the cache was built by the gym code this run uses.

    current_sha: HEAD of the training code's checkout, or None when git cannot say (docker); then `allow` (the
    --allow-gym-sha value) must be given and equal the cache's. A cache with no sha is never accepted."""
    built = _load(cache_dir, "plan.json").get("gym_git_sha")
    if not built:
        raise CacheError("the cache records no gym_git_sha, so it cannot be tied to this gym code: rebuild it")
    if current_sha is None:
        if allow is None:
            raise CacheError(f"the gym sha is unavailable here (no git); the cache was built at {built}: "
                             f"pass --allow-gym-sha {built} to run it anyway")
        if allow != built:
            raise CacheError(f"--allow-gym-sha {allow} is not the cache's gym sha {built}")
    elif current_sha != built:
        raise CacheError(f"gym sha mismatch: the cache was built at {built}, this code is at {current_sha}: "
                         "rebuild the cache")
    elif allow is not None and allow != built:
        raise CacheError(f"--allow-gym-sha {allow} is not the cache's gym sha {built}")


# ---- builder side ----------------------------------------------------------------------------------------------------

_W = {}


def _init_worker(data, edge_limits, converge_tol, builder_kw, gym_sha, renice):
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    if renice:
        os.nice(19)
    from optivibe_gym.patent_loader import load_dataset

    from optivibe_trainer.gym_factory import score_config
    _W.update(rows={r.id: r for r in load_dataset(data)}, sc=score_config(True, edge_limits),
              tol=converge_tol, kw=dict(builder_kw or {}), sha=gym_sha)


def _build_one(row_id, seed, kind, ref_measurement=None):
    """One try. Returns plain data (exceptions with custom __init__ do not survive pickling).
    ref_measurement: the task's warmed reference measurement (Env.warm_reference), so no worker re-measures it."""
    from optivibe_gym import task_start
    from optivibe_gym.env import row_limit_scale
    from optivibe_gym.perturb import NotApplicable
    from optivibe_gym.scoring import MeasureHang
    row, t0 = _W["rows"][row_id], time.time()
    try:
        start = task_start.build_task_start(row.design, row.id, seed, kind, converge_tol=_W["tol"],
                                            score_config=_W["sc"], reference_id=row.id,
                                            reference_measurement=ref_measurement,
                                            limit_scale=row_limit_scale(row), **_W["kw"])
        return {"ok": True, "entry": start.to_entry(gym_git_sha=_W["sha"]), "secs": time.time() - t0}
    except task_start.ReferenceMeasureFailed as exc:  # final for the task: another seed measures the same reference
        return {"ok": False, "error": "ReferenceMeasureFailed", "issue": exc.issue, "secs": time.time() - t0,
                "attempts": [{"reason": str(exc)}], "final": True}
    except MeasureHang as exc:  # should not escape build_task_start: a failed try, so a replacement seed is next
        return {"ok": False, "error": "MeasureHang", "attempts": [{"reason": str(exc) or "measurement hang"}],
                "secs": time.time() - t0}
    except task_start.TaskStartFailed as exc:
        return {"ok": False, "error": "TaskStartFailed", "attempts": exc.attempts, "secs": time.time() - t0}
    except NotApplicable as exc:
        return {"ok": False, "error": "NotApplicable", "attempts": [{"reason": str(exc)}], "secs": time.time() - t0,
                "final": True}


class _Inline:
    """workers=0: run in this process (tests; no nice, no pool)."""
    def __init__(self, init, initargs):
        init(*initargs)

    def submit(self, fn, *a):
        f = cf.Future()
        try:
            f.set_result(fn(*a))
        except BaseException as exc:  # noqa: BLE001
            f.set_exception(exc)
        return f

    def shutdown(self, **kw):
        pass


def _warm_env(data, edge_limits, cache_dir):
    """The Env that warms references: the training score config, measurements cached under cache_dir."""
    from optivibe_trainer import gym_factory
    return gym_factory.make_gym_env(data, smoke=True, cache_dir=cache_dir, edge_limits=edge_limits)


def gym_tree_sha(path):
    """The git TREE hash of gym/ at HEAD (`git rev-parse HEAD:gym`), or None when git cannot say. Keyed on the tree,
    not the repo HEAD, so a trainer or docs commit does not invalidate a cache; only a committed change to gym/ does.
    (Uncommitted edits to gym/ are not in it.)"""
    try:
        out = subprocess.run(["git", "-C", path, "rev-parse", "HEAD:gym"], capture_output=True, text=True,
                             timeout=10, check=True)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def _init_warm(data, edge_limits, cache_dir, renice):
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    if renice:
        os.nice(19)
    _W["warm_env"] = _warm_env(data, edge_limits, cache_dir)


def _warm_one(task_id):
    """Plain data (a failed measurement must cross the process boundary as data)."""
    from optivibe_gym.env import MeasureHang, ReferenceMeasureFailed
    try:
        return {"ok": True, "m": _W["warm_env"].warm_reference(task_id)}
    except ReferenceMeasureFailed as exc:
        return {"ok": False, "issue": exc.issue}
    except MeasureHang:  # the gym itself reports a reference hang as ReferenceMeasureFailed(issue="hang")
        return {"ok": False, "issue": "hang"}


def warm_references(task_ids, data, edge_limits, cache_dir, workers=0, log=print):
    """Env.warm_reference for every task, on `workers` processes (nice 19, BLAS threads 1, like the build workers; 0 =
    in this process). Returns ({task_id: Measurement}, {task_id: issue}) only once ALL are done, so no build starts
    before every reference is warmed. A reference that does not measure, or hangs, fails for good: its slots are
    failed, never retried."""
    ok, bad = {}, {}
    initargs = (data, edge_limits, cache_dir, workers > 0)
    if workers > 0:
        ex = cf.ProcessPoolExecutor(max_workers=min(workers, max(1, len(task_ids))), initializer=_init_warm,
                                    initargs=initargs)
    else:
        _init_warm(*initargs[:3], False)
        ex = _Inline(lambda: None, ())
    try:
        futs = {ex.submit(_warm_one, t): t for t in task_ids}
        for f in cf.as_completed(futs) if workers > 0 else futs:
            t, r = futs[f], f.result()
            if r["ok"]:
                ok[t] = r["m"]
            else:
                bad[t] = r["issue"]
            log(f"  warm {t}: {'ok' if t in ok else 'FAILED ' + str(bad[t])}")
    finally:
        ex.shutdown(wait=True)
    return {t: ok[t] for t in task_ids if t in ok}, {t: bad[t] for t in task_ids if t in bad}


def build_cache(data, out, steps, tasks, seed, edge_limits=False, converge_tol=1e-3, workers=4, builder_kw=None,
                repo=None, log=print):
    """Build (or resume) the cache for steps x tasks plan items. Returns the summary dict."""
    from optivibe_gym.patent_loader import load_dataset

    from optivibe_trainer.schedule import balanced_plan, load_aliases
    os.makedirs(out, exist_ok=True)
    rows = load_dataset(data)
    n = steps * tasks
    builder_kw = {"n_changes": 1, **(builder_kw or {})}  # run 6 and the camera plan both use one breakage per lens
    fresh = balanced_plan(rows, load_aliases(data), n, seed)
    sha = gym_tree_sha(repo or os.path.dirname(os.path.abspath(__file__)))
    dhash = data_hash(data)
    args = {"data": os.path.abspath(data), "steps": steps, "tasks": tasks, "seed": seed, "edge_limits": bool(edge_limits),
            "converge_tol": converge_tol, "builder_kw": builder_kw}
    plan_p, starts_p, fail_p = (os.path.join(out, f) for f in SUM_FILES)

    items, starts, failures = [dict(it) for it in fresh], {}, []
    if os.path.isfile(plan_p):  # resume: keep finished slots with their (possibly replaced) seeds
        old = _load(out, "plan.json")
        for k in ("seed", "edge_limits", "converge_tol", "builder_kw"):
            if old["args"].get(k) != args[k]:
                raise CacheError(f"cannot resume: {k} differs (stored {old['args'].get(k)!r}, now {args[k]!r})")
        if old.get("data_sha256sums_sha256") != dhash:
            raise CacheError("cannot resume: the data dir's SHA256SUMS changed")
        if old.get("gym_git_sha") is None or sha is None or old["gym_git_sha"] != sha:
            raise CacheError(f"cannot resume: the gym tree sha differs or is unknown (stored {old.get('gym_git_sha')!r}, "
                             f"now {sha!r}); start a new cache dir")
        for i, o in enumerate(old["plan"][:n]):
            f = fresh[i]
            if (o["task_id"], o["first_kind"], o["round"], o.get("orig_seed", o["seed"])) != \
                    (f["task_id"], f["first_kind"], f["round"], f["seed"]):
                raise CacheError(f"cannot resume: stored plan item {i} differs from the schedule for these args")
            items[i] = dict(o)
        failures = _load(out, "failures.json") if os.path.isfile(fail_p) else []
    if os.path.isfile(starts_p):
        starts = _load(out, "task_starts.json")
    sums_p = os.path.join(out, "SHA256SUMS")
    if os.path.isfile(sums_p):
        os.remove(sums_p)  # unfinished until the final write_sums: a half-built cache is never verifiable

    originals = {(f["task_id"], f["seed"]) for f in fresh}
    done = [bool(it.get("failed")) or start_key(it["task_id"], it["seed"]) in starts for it in items]
    failures = [r for r in failures if r["slot"] < n and done[r["slot"]]]
    secs = {}

    def save(complete):
        ordered = {k: starts[k] for k in (start_key(it["task_id"], it["seed"]) for it in items) if k in starts}
        atomic_write(starts_p, dumps(ordered))  # plan order, so the file does not depend on completion order
        atomic_write(fail_p, dumps(failures))
        atomic_write(plan_p, dumps({"schema": SCHEMA, "args": args, "gym_git_sha": sha, "data_sha256sums_sha256": dhash,
                                    "complete": complete, "plan": items}))

    os.makedirs(os.path.join(out, GYM_CACHE), exist_ok=True)
    save(False)
    # every plan reference is measured ONCE, here, before any start is built; the results land in <out>/gym-cache
    # (shipped with the cache, so training never re-measures) and go to each build as reference_measurement
    refs, bad_refs = warm_references(list(dict.fromkeys(it["task_id"] for it in items)), data, edge_limits,
                                     os.path.join(out, GYM_CACHE), workers, log)
    for i, it in enumerate(items):
        if it["task_id"] in bad_refs and not done[i]:
            it["failed"] = done[i] = True
            failures.append({"slot": i, "task_id": it["task_id"], "seed": it["seed"], "first_kind": it["first_kind"],
                             "k": 0, "error": "ReferenceMeasureFailed", "issue": bad_refs[it["task_id"]],
                             "attempts": [{"reason": f"reference of {it['task_id']} does not measure: "
                                                     f"{bad_refs[it['task_id']]}"}]})
    save(False)
    initargs = (data, edge_limits, converge_tol, builder_kw, sha, workers > 0)
    pool = (cf.ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=initargs)
            if workers > 0 else _Inline(_init_worker, initargs))
    log(f"building {sum(not d for d in done)} of {n} tasks ({sum(done)} already done), workers={workers}")

    def submit(i, k):
        """Submit try k of slot i; replacement seeds that collide with a planned (task, seed) consume their k."""
        it = items[i]
        orig = it.get("orig_seed", it["seed"])
        while True:
            s = orig if k == 0 else replacement_seed(it["task_id"], orig, k)
            if k == 0 or (it["task_id"], s) not in originals:
                break
            k += 1
            if k > MAX_REPLACEMENTS:
                return None
        it["seed"] = s
        if k:
            it["orig_seed"] = orig
        it["tries"] = k + 1
        return pool.submit(_build_one, it["task_id"], s, it["first_kind"], refs[it["task_id"]]), k

    pending = {}
    try:
        for i in range(n):
            if not done[i]:  # (a slot whose reference failed to warm is already done+failed)
                items[i].pop("orig_seed", None)
                items[i]["seed"] = fresh[i]["seed"]
                pending[submit(i, 0)[0]] = (i, 0)
        while pending:
            for fut in cf.as_completed(list(pending)):
                i, k = pending.pop(fut)
                it, r = items[i], fut.result()
                secs[i] = secs.get(i, 0.0) + r["secs"]
                if r["ok"]:
                    key = start_key(it["task_id"], it["seed"])
                    if key in starts:  # a replacement seed hit another slot's final key
                        r = {"ok": False, "error": "SeedCollision", "attempts": [{"reason": f"{key} already built"}]}
                    else:
                        starts[key] = r["entry"]
                        done[i] = True
                if not r["ok"]:
                    failures.append({"slot": i, "task_id": it["task_id"], "seed": it["seed"], "first_kind": it["first_kind"],
                                     "k": k, "error": r["error"], "attempts": r["attempts"],
                                     **({"issue": r["issue"]} if "issue" in r else {})})
                    nxt = None if r.get("final") or k >= MAX_REPLACEMENTS else submit(i, k + 1)
                    if nxt is None:
                        it["failed"] = True
                        done[i] = True
                    else:
                        pending[nxt[0]] = (i, nxt[1])
                save(False)
                state = "FAILED" if it.get("failed") else "ok" if done[i] else "retry"
                log(f"  slot {i} {it['task_id']}:{it['seed']} {state}")
                break
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    save(True)
    write_sums(out)
    return summary(items, starts, secs)


def summary(items, starts, secs):
    built = [starts[start_key(it["task_id"], it["seed"])] for it in items if not it.get("failed")]
    t = sorted(secs.values())
    return {"tasks": len(items), "built": len(built), "failed": sum(bool(it.get("failed")) for it in items),
            "replaced_seeds": sum("orig_seed" in it for it in items),
            "redraws": dict(sorted(Counter(e["redraws"] for e in built).items())),
            "converged": sum(bool(e["converged"]) for e in built),
            "kinds": dict(Counter(str(it["first_kind"]) for it in items)),
            "no_kind_applies": sum(it["first_kind"] is None for it in items),
            "secs_per_task": {"n": len(t), "mean": sum(t) / len(t) if t else None, "min": t[0] if t else None,
                              "max": t[-1] if t else None}}
