"""balanced_plan: shuffled rounds over the patents, lens and breakage-kind rotation, prefix-stable, unique seeds.

CPU, no gym data: rows are fakes whose `design` is a set of applicable kinds; `applicable_structural_kinds` is
monkeypatched to read it.
"""
import types
from collections import Counter

import pytest

from optivibe_gym import perturb
from optivibe_trainer.schedule import balanced_plan, patent_id

ALL = set(perturb.STRUCTURAL)


def mkrow(rid, kinds=ALL):
    return types.SimpleNamespace(id=rid, design=frozenset(kinds))


@pytest.fixture(autouse=True)
def fake_kinds(monkeypatch):
    monkeypatch.setattr(perturb, "applicable_structural_kinds",
                        lambda d: [k for k in perturb.STRUCTURAL if k in d])


@pytest.fixture
def pool():
    """5 patents; US1 has 10 lenses."""
    return ([mkrow(f"US1-ex{i}") for i in range(1, 11)]
            + [mkrow(f"US{n}-ex1") for n in (2, 3, 4)] + [mkrow("WO5")])


def test_every_patent_once_per_round(pool):
    plan = balanced_plan(pool, {}, 25, seed=3)
    for r in range(5):
        chunk = plan[5 * r:5 * r + 5]
        assert sorted(p["patent"] for p in chunk) == ["US1", "US2", "US3", "US4", "WO5"], r
        assert {p["round"] for p in chunk} == {r}
    assert all(p["mode"] == "fix" for p in plan)


def test_a_round_is_cut_short_not_padded(pool):
    plan = balanced_plan(pool, {}, 7, seed=3)
    assert len(plan) == 7
    assert len({p["patent"] for p in plan[5:]}) == 2  # round 1 so far: 2 distinct patents


def test_lenses_cycle_within_a_patent(pool):
    plan = balanced_plan(pool, {}, 55, seed=1)
    us1 = [p["task_id"] for p in plan if p["patent"] == "US1"]
    assert len(us1) == 11 and len(set(us1[:10])) == 10 and us1[10] == us1[0]


def test_aliases_merge_patents(pool):
    plan = balanced_plan(pool, {"US2": "US1"}, 8, seed=1)
    assert sorted(p["patent"] for p in plan[:4]) == ["US1", "US3", "US4", "WO5"]


def test_kinds_walk_the_applicable_ones_and_skip_the_rest():
    rows = [mkrow("A-ex1", {"remove_element", "merge_doublet", "split_cemented"}), mkrow("B-ex1", ALL)]
    plan = balanced_plan(rows, {}, 10, seed=5)
    a = [p["first_kind"] for p in plan if p["patent"] == "A"]
    b = [p["first_kind"] for p in plan if p["patent"] == "B"]
    assert set(a) <= {"remove_element", "merge_doublet", "split_cemented"}  # inapplicable kinds skipped
    assert sorted(b[:len(ALL)]) == sorted(ALL)  # all applicable: the first len(ALL) rounds take each kind once


def test_kind_cycles_from_position_r():
    """One patent, one lens, only 2 kinds applicable: round r takes the first applicable kind at or after position r."""
    ok = {"move_stop", "split_cemented"}
    plan = balanced_plan([mkrow("A-ex1", ok)], {}, 5, seed=2)
    kinds = [p["first_kind"] for p in plan]
    assert set(kinds) == ok or len(set(kinds)) == 1
    # recompute the order: with all kinds applicable the same seed gives the kind order itself
    order = [p["first_kind"] for p in balanced_plan([mkrow("A-ex1", ALL)], {}, 5, seed=2)]
    for r, k in enumerate(kinds):
        want = next(order[(r + j) % 5] for j in range(5) if order[(r + j) % 5] in ok)
        assert k == want


def test_no_applicable_kind_gives_none():
    plan = balanced_plan([mkrow("A-ex1", set()), mkrow("B-ex1")], {}, 4, seed=1)
    assert [p["first_kind"] for p in plan if p["patent"] == "A"] == [None, None]
    assert all(p["first_kind"] for p in plan if p["patent"] == "B")


def test_prefix_stable(pool):
    long = balanced_plan(pool, {}, 60, seed=4)
    for n in (1, 4, 5, 6, 13, 25, 37, 59):
        assert balanced_plan(pool, {}, n, seed=4) == long[:n], n


def test_unique_task_seed_pairs_even_when_seeds_collide():
    plan = balanced_plan([mkrow("A-ex1")], {}, 3000, seed=1)  # 3000 draws of 10 000: collisions are certain
    pairs = [(p["task_id"], p["seed"]) for p in plan]
    assert len(set(pairs)) == 3000


def test_deterministic_and_seed_sensitive(pool):
    a = balanced_plan(pool, {}, 20, seed=7)
    assert a == balanced_plan(pool, {}, 20, seed=7)
    assert a != balanced_plan(pool, {}, 20, seed=8)
    assert Counter(p["task_id"] for p in a)  # smoke


def test_patent_id_still_here():
    assert patent_id("US8422143-ex12") == "US8422143"
