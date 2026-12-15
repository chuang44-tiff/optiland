"""Task cache: builder (build_task_start faked, then one real build), checksum / edge-limits guards, smoke_grpo wiring.

CPU only. The fake world: rows are namespaces whose `design` is a frozenset of applicable kinds; `build_task_start` is
replaced by a recorder whose per-(task, seed) behaviour a test sets.
"""
import importlib.util
import json
import os
import shutil
import sys
import types

import pytest

from optivibe_gym import perturb, task_start
from optivibe_trainer import task_cache as tc
from optivibe_trainer.schedule import balanced_plan

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "..", "scripts", "smoke_grpo.py")
BUILDER = os.path.join(HERE, "..", "scripts", "build_task_cache.py")


def mkrow(rid):
    return types.SimpleNamespace(id=rid, design=frozenset(perturb.STRUCTURAL), lens_class="triplet")


ROWS = [mkrow(f"P{p}-ex{e}") for p in range(1, 4) for e in (1, 2)]


class FakeStart:
    def __init__(self, tid, seed, kind):
        self.tid, self.seed, self.kind = tid, seed, kind

    def to_entry(self, gym_git_sha=None):
        return {"task_id": self.tid, "seed": self.seed, "first_kind": self.kind, "redraws": self.seed % 3,
                "converged": True, "gym_git_sha": gym_git_sha}


@pytest.fixture
def world(monkeypatch, tmp_path):
    """Fake dataset + fake builder. world.fail: {(task, seed): n times to raise TaskStartFailed}; world.calls: log."""
    import optivibe_gym.patent_loader as pl
    monkeypatch.setattr(pl, "load_dataset", lambda d: ROWS)
    monkeypatch.setattr(perturb, "applicable_structural_kinds", lambda d: [k for k in perturb.STRUCTURAL if k in d])
    w = types.SimpleNamespace(calls=[], fail={}, data=str(tmp_path / "data"), out=str(tmp_path / "cache"))
    os.makedirs(w.data)
    with open(os.path.join(w.data, "SHA256SUMS"), "w") as f:
        f.write("abc  ./x\n")

    def fake(reference, task_id, seed, first_kind, **kw):
        w.calls.append((task_id, seed, first_kind, kw))
        if w.fail.get((task_id, seed), 0) > 0:
            w.fail[(task_id, seed)] -= 1
            raise task_start.TaskStartFailed([{"attempt": 0, "reason": "no trace", "perturbation": []}])
        return FakeStart(task_id, seed, first_kind)
    monkeypatch.setattr(task_start, "build_task_start", fake)
    w.build = lambda steps=2, tasks=3, **kw: tc.build_cache(w.data, w.out, steps, tasks, kw.pop("seed", 5), workers=0,
                                                            log=lambda *_: None, **kw)
    return w


def plan_of(w):
    return json.load(open(os.path.join(w.out, "plan.json")))


def test_outputs_sums_and_summary(world):
    s = world.build()
    for f in ("plan.json", "task_starts.json", "failures.json", "SHA256SUMS"):
        assert os.path.isfile(os.path.join(world.out, f)), f
    assert not [f for f in os.listdir(world.out) if ".tmp" in f]  # atomic writes leave no temp file
    tc.verify_sums(world.out)
    p = plan_of(world)
    assert p["complete"] and len(p["plan"]) == 6
    assert p["plan"] == [dict(it, tries=1) for it in balanced_plan(ROWS, {}, 6, 5)]
    assert p["args"]["seed"] == 5 and p["args"]["edge_limits"] is False and p["args"]["converge_tol"] == 1e-3
    assert p["data_sha256sums_sha256"] == tc.data_hash(world.data)
    starts = json.load(open(os.path.join(world.out, "task_starts.json")))
    assert list(starts) == [f"{it['task_id']}:{it['seed']}" for it in p["plan"]]
    assert all(e["gym_git_sha"] == p["gym_git_sha"] for e in starts.values())
    assert s["tasks"] == 6 and s["built"] == 6 and s["failed"] == 0 and s["converged"] == 6
    sums = open(os.path.join(world.out, "SHA256SUMS")).read().split()
    assert sums[1::2] == ["plan.json", "task_starts.json", "failures.json"]


def test_builder_passes_the_training_score_config_and_args(world):
    from optivibe_trainer.gym_factory import score_config
    world.build(edge_limits=True, converge_tol=1e-3)
    task, seed, kind, kw = world.calls[0]
    assert kw["score_config"] == score_config(True, True) and kw["converge_tol"] == 1e-3 and kw["reference_id"] == task
    assert kind in perturb.STRUCTURAL


def test_resume_skips_built_keys_and_extends_prefix_stably(world):
    world.build(steps=1, tasks=3)
    first = plan_of(world)["plan"]
    world.calls.clear()
    world.build(steps=2, tasks=3)  # "13 more steps": same list, three new slots
    assert len(world.calls) == 3
    assert [{k: v for k, v in it.items() if k != "tries"} for it in plan_of(world)["plan"][:3]] == \
        [{k: v for k, v in it.items() if k != "tries"} for it in first]
    world.calls.clear()
    world.build(steps=2, tasks=3)
    assert world.calls == []  # nothing left to do
    # an entry lost from task_starts.json is rebuilt, alone
    starts = json.load(open(os.path.join(world.out, "task_starts.json")))
    lost = next(iter(starts))
    del starts[lost]
    open(os.path.join(world.out, "task_starts.json"), "w").write(json.dumps(starts))
    world.build(steps=2, tasks=3)
    assert [f"{c[0]}:{c[1]}" for c in world.calls] == [lost]


def test_resume_refuses_changed_args(world):
    world.build(steps=1, tasks=3)
    with pytest.raises(tc.CacheError, match="seed differs"):
        world.build(steps=1, tasks=3, seed=6)
    with pytest.raises(tc.CacheError, match="edge_limits differs"):
        world.build(steps=1, tasks=3, edge_limits=True)


def test_a_failed_slot_gets_a_replacement_seed_and_order_is_kept(world):
    ref = balanced_plan(ROWS, {}, 6, 5)
    bad = (ref[2]["task_id"], ref[2]["seed"])
    world.fail[bad] = 1
    s = world.build()
    items = plan_of(world)["plan"]
    assert [it["task_id"] for it in items] == [it["task_id"] for it in ref]  # order kept
    assert [it["first_kind"] for it in items] == [it["first_kind"] for it in ref]  # kind kept
    assert items[2]["orig_seed"] == bad[1]
    assert items[2]["seed"] == tc.replacement_seed(bad[0], bad[1], 1)
    assert [it["seed"] for i, it in enumerate(items) if i != 2] == [it["seed"] for i, it in enumerate(ref) if i != 2]
    fails = json.load(open(os.path.join(world.out, "failures.json")))
    assert len(fails) == 1 and fails[0]["task_id"] == bad[0] and fails[0]["seed"] == bad[1] and fails[0]["k"] == 0
    assert fails[0]["attempts"][0]["reason"] == "no trace" and fails[0]["first_kind"] == ref[2]["first_kind"]
    assert s["failed"] == 0 and s["replaced_seeds"] == 1
    keys, _ = tc.load_cache(world.out, 6, False)
    assert keys[2].endswith(f"|fix|{items[2]['seed']}")


def test_resume_keeps_the_replacement_seed(world):
    ref = balanced_plan(ROWS, {}, 6, 5)
    world.fail[(ref[2]["task_id"], ref[2]["seed"])] = 1
    world.build()
    world.calls.clear()
    world.build()
    assert world.calls == []  # the replaced key is recognised, the original is not rebuilt


def test_slot_fails_after_three_replacements_and_the_cache_refuses_it(world):
    ref = balanced_plan(ROWS, {}, 6, 5)
    t, s0 = ref[1]["task_id"], ref[1]["seed"]
    for seed in [s0] + [tc.replacement_seed(t, s0, k) for k in (1, 2, 3)]:
        world.fail[(t, seed)] = 99
    s = world.build()
    items = plan_of(world)["plan"]
    assert items[1]["failed"] and s["failed"] == 1 and sum(1 for c in world.calls if c[0] == t and c[1] in
        {s0, *[tc.replacement_seed(t, s0, k) for k in (1, 2, 3)]}) == 4
    assert len(json.load(open(os.path.join(world.out, "failures.json")))) == 4
    with pytest.raises(tc.CacheError, match="failed slot"):
        tc.load_cache(world.out, 6, False)
    assert tc.load_cache(world.out, 1, False)[0]  # slots before the failure are usable


def test_a_replacement_seed_that_collides_with_a_planned_key_is_skipped(world, monkeypatch):
    ref = balanced_plan(ROWS, {}, 6, 5)
    same_task = [it for it in ref if it["task_id"] == ref[0]["task_id"]]
    other = next((it for it in ref if it is not ref[0] and it["task_id"] == ref[0]["task_id"]), None)
    world.fail[(ref[0]["task_id"], ref[0]["seed"])] = 1
    real = tc.replacement_seed
    # k=1 lands on another planned seed of the same task when there is one, else on the slot's own seed
    target = (other or ref[0])["seed"]
    monkeypatch.setattr(tc, "replacement_seed", lambda t, s, k: target if k == 1 else real(t, s, k))
    world.build()
    items = plan_of(world)["plan"]
    assert items[0]["seed"] == real(ref[0]["task_id"], ref[0]["seed"], 2)
    assert len({(it["task_id"], it["seed"]) for it in items}) == 6
    assert same_task


def test_pool_path_matches_inline(world):
    if "fork" not in __import__("multiprocessing").get_all_start_methods():
        pytest.skip("the fake builder reaches pool workers only by fork")
    tc.build_cache(world.data, world.out, 1, 3, 5, workers=2, log=lambda *_: None)
    p = plan_of(world)
    assert p["complete"] and len(json.load(open(os.path.join(world.out, "task_starts.json")))) == 3
    tc.verify_sums(world.out)


# ---- load_cache / smoke_grpo ------------------------------------------------------------------------------------------

def test_load_cache_ok_and_keys_in_plan_order(world):
    world.build()
    keys, starts = tc.load_cache(world.out, 4, False)
    ref = balanced_plan(ROWS, {}, 4, 5)
    assert keys == [f"{it['task_id']}|fix|{it['seed']}" for it in ref]
    assert len(starts) == 6


def test_checksum_mismatch_refused(world):
    world.build()
    p = os.path.join(world.out, "task_starts.json")
    open(p, "a").write(" ")
    with pytest.raises(tc.CacheError, match="checksum mismatch: task_starts.json"):
        tc.load_cache(world.out, 4, False)


def test_sums_must_list_all_three_files(world):
    world.build()
    p = os.path.join(world.out, "SHA256SUMS")
    lines = open(p).read().splitlines()
    open(p, "w").write("\n".join(lines[:2]) + "\n")
    with pytest.raises(tc.CacheError, match="does not list"):
        tc.load_cache(world.out, 4, False)
    os.remove(p)
    with pytest.raises(tc.CacheError, match="no SHA256SUMS"):
        tc.load_cache(world.out, 4, False)


def test_edge_limits_mismatch_refused(world):
    world.build()
    with pytest.raises(tc.CacheError, match="edge_limits mismatch"):
        tc.load_cache(world.out, 4, True)
    world2 = world.out + "2"
    tc.build_cache(world.data, world2, 2, 3, 5, edge_limits=True, workers=0, log=lambda *_: None)
    assert tc.load_cache(world2, 4, True)[0]
    with pytest.raises(tc.CacheError, match="edge_limits mismatch"):
        tc.load_cache(world2, 4, False)


def test_plan_shorter_than_the_run_refused(world):
    world.build(steps=1, tasks=3)
    with pytest.raises(tc.CacheError, match="plan has 3 tasks, the run needs 4"):
        tc.load_cache(world.out, 4, False)


def test_a_missing_start_is_refused_not_silently_random(world):
    """An absent key would make the env fall back to its old random breakage (no floor, no threshold)."""
    world.build()
    p = os.path.join(world.out, "task_starts.json")
    starts = json.load(open(p))
    del starts[next(iter(starts))]
    open(p, "w").write(json.dumps(starts))
    tc.write_sums(world.out)  # a consistent but incomplete cache
    with pytest.raises(tc.CacheError, match="no task start for"):
        tc.load_cache(world.out, 4, False)


@pytest.fixture(scope="module")
def sg():
    spec = importlib.util.spec_from_file_location("smoke_grpo_cache_test", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class Stop(Exception):
    pass


def run_main(sg, monkeypatch, tmp_path, extra):
    seen = {}
    monkeypatch.setattr(sg, "run", lambda args, job: seen.setdefault("args", args))
    monkeypatch.setattr(sg.os, "_exit", lambda code: (_ for _ in ()).throw(Stop()))
    monkeypatch.setattr(sys, "argv", ["smoke_grpo.py", "--dry", "--out", str(tmp_path / "run")] + extra)
    try:
        sg.main()
    except Stop:
        pass
    return seen.get("args")


def test_smoke_grpo_takes_keys_and_starts_from_the_cache(sg, world, monkeypatch, tmp_path):
    world.build()
    args = run_main(sg, monkeypatch, tmp_path, ["--task-cache", world.out, "--steps", "2", "--tasks", "2"])
    assert args.cache_keys == tc.load_cache(world.out, 4, False)[0]
    assert set(args.task_starts) >= {f"{k.split('|')[0]}:{k.split('|')[2]}" for k in args.cache_keys}


def test_smoke_grpo_exits_on_checksum_mismatch(sg, world, monkeypatch, tmp_path, capsys):
    world.build()
    open(os.path.join(world.out, "plan.json"), "a").write(" ")
    with pytest.raises(SystemExit) as e:
        run_main(sg, monkeypatch, tmp_path, ["--task-cache", world.out, "--steps", "2", "--tasks", "2"])
    assert e.value.code == 2 and "checksum mismatch" in capsys.readouterr().err


def test_smoke_grpo_exits_on_edge_limits_mismatch(sg, world, monkeypatch, tmp_path, capsys):
    world.build()  # built with edge limits off
    with pytest.raises(SystemExit) as e:
        run_main(sg, monkeypatch, tmp_path, ["--task-cache", world.out, "--edge-limits", "--steps", "2", "--tasks", "2"])
    assert e.value.code == 2 and "edge_limits mismatch" in capsys.readouterr().err


def test_smoke_grpo_exits_when_the_plan_is_too_short_or_modes_differ(sg, world, monkeypatch, tmp_path, capsys):
    world.build(steps=1, tasks=3)
    with pytest.raises(SystemExit):
        run_main(sg, monkeypatch, tmp_path, ["--task-cache", world.out, "--steps", "2", "--tasks", "3"])
    assert "plan has 3 tasks" in capsys.readouterr().err
    capsys.readouterr()
    with pytest.raises(SystemExit):
        run_main(sg, monkeypatch, tmp_path, ["--task-cache", world.out, "--modes", "fix,design"])
    assert "--modes fix" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        run_main(sg, monkeypatch, tmp_path, ["--task-cache", world.out, "--env", "toy"])
    assert "--env gym" in capsys.readouterr().err


def test_without_the_flag_task_keys_is_unchanged(sg, monkeypatch):
    """Golden captured from the pre-change smoke_grpo.task_keys (git HEAD efa38cbc) on this pool."""
    ids = [f"US1-ex{i}" for i in range(1, 11)] + [f"US{n}-ex1" for n in (2, 3, 4)] + ["WO5"]
    rows = [types.SimpleNamespace(id=i, lens_class="triplet") for i in ids]
    import optivibe_gym.patent_loader as pl
    monkeypatch.setattr(pl, "load_dataset", lambda d: rows)
    assert sg.task_keys("x", 3, 2, 2, seed=7, modes=("fix", "design")) == [
        'US3-ex1|fix|6468', 'US1-ex2|design|8779', 'US1-ex6|fix|9548', 'US1-ex9|design|3517',
        'US1-ex2|fix|7104', 'US4-ex1|design|3943']


def test_without_the_flag_main_sets_no_cache(sg, monkeypatch, tmp_path):
    args = run_main(sg, monkeypatch, tmp_path, [])
    assert args.cache_keys is None and args.task_starts is None and args.task_cache is None


def test_factory_partial_forwards_task_starts():
    import ast
    tree = ast.parse(open(SCRIPT).read())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and ast.unparse(n.func) == "functools.partial"
             and n.args and ast.unparse(n.args[0]) == "make_gym_env"]
    assert {k.arg: ast.unparse(k.value) for k in calls[0].keywords}["task_starts"] == "args.task_starts"


def test_make_gym_env_passes_task_starts(monkeypatch):
    import optivibe_gym.env as genv
    import optivibe_gym.patent_loader as pl
    from optivibe_trainer import gym_factory
    seen = {}
    monkeypatch.setattr(genv, "Env", lambda **kw: seen.update(kw))
    monkeypatch.setattr(pl, "load_dataset", lambda d: [])
    monkeypatch.setattr(gym_factory, "_TASKS", {})
    gym_factory.make_gym_env("d", task_starts={"a:1": {}})
    assert seen["task_starts"] == {"a:1": {}}
    gym_factory.make_gym_env("d")
    assert seen["task_starts"] is None


def test_builder_script_resolves_its_imports_in_a_subprocess(tmp_path):
    """A real `python script.py` run (scripts/ is on sys.path, not the package): an empty data dir fails at the plan."""
    import subprocess
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    r = subprocess.run([sys.executable, BUILDER, "--data", str(tmp_path), "--out", str(tmp_path / "o"), "--steps", "1",
                        "--tasks", "1", "--workers", "0"], capture_output=True, text=True, env=env, timeout=120)
    assert r.returncode != 0 and "no rows to plan from" in r.stderr, r.stderr[-800:]


def test_builder_cli_runs(world, capsys):
    spec = importlib.util.spec_from_file_location("build_task_cache_cli", BUILDER)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    rc = m.main(["--data", world.data, "--out", world.out, "--steps", "1", "--tasks", "2", "--seed", "5", "--workers", "0"])
    assert rc == 0 and '"tasks": 2' in capsys.readouterr().out
    tc.verify_sums(world.out)
    assert world.calls and all(kw.get("n_changes") == 1 for *_, kw in world.calls)  # owner 12-15: one breakage
    assert json.load(open(os.path.join(world.out, "plan.json")))["args"]["builder_kw"] == {"n_changes": 1}


# ---- one real build ---------------------------------------------------------------------------------------------------

@pytest.mark.slow
def test_real_gym_builds_two_tasks_and_the_env_starts_from_them(tmp_path, monkeypatch):
    """2 tasks for real on one stabilised triplet row (tests/data/triplet_row.jsonl), scoring and polish reduced so it
    runs in about two minutes on a busy CPU; then the env resets from the cache."""
    from optivibe_gym.scoring import ScoreConfig
    from optivibe_trainer import gym_factory
    small = ScoreConfig(opt_iters=2, rings=3, opt_rings=2)
    monkeypatch.setattr(gym_factory, "score_config", lambda smoke=True, edge_limits=False: small)
    monkeypatch.setattr(gym_factory, "_TASKS", {})
    data = tmp_path / "data"
    (data / "triplet").mkdir(parents=True)
    shutil.copy(os.path.join(HERE, "data", "triplet_row.jsonl"), data / "triplet" / "triplet.jsonl")
    (data / "SHA256SUMS").write_text("real  ./triplet/triplet.jsonl\n")
    out = str(tmp_path / "cache")
    s = tc.build_cache(str(data), out, 1, 2, 0, workers=0, builder_kw={"rings": 3, "max_rounds": 1, "polish_iters": 2},
                       log=lambda *_: None)
    assert s["tasks"] == 2 and s["built"] == 2 and s["failed"] == 0, s
    tc.verify_sums(out)
    keys, starts = tc.load_cache(out, 2, False)
    env = gym_factory.make_gym_env(str(data), task_starts=starts)
    tid, _, seed = keys[0].split("|")
    env.reset(tid, "fix", int(seed))
    assert env.info["task_start"]["first_kind"] == starts[f"{tid}:{seed}"]["first_kind"]
    assert env.info["perturbation"] == starts[f"{tid}:{seed}"]["perturbation"]  # episodes.jsonl logs info as is
    assert env.info["start_total"] == pytest.approx(starts[f"{tid}:{seed}"]["start_total"])
