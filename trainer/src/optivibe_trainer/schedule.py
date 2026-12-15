"""Balanced task schedule for run 6 (owner 2026-12-15): shuffled rounds over the patents.

`balanced_plan` is a pure function of (rows, aliases, seed): the plan for N tasks is the first N items of the plan for
M > N tasks, so "13 more steps" continues the same list. Every random draw happens in an order that does not depend
on `n_tasks` (which only decides where to stop).
"""
import json
import os
import random
import re


def load_aliases(data_dir):
    """<data_dir>/patent_aliases.json: {patent id: canonical id} for one lens published under two numbers. {} if absent."""
    path = os.path.join(data_dir, "patent_aliases.json")
    if not os.path.isfile(path):
        return {}
    with open(path) as f:
        return json.load(f)


def patent_id(row_id, aliases=None):
    """Patent a row came from: the id before "-exN" ("US8422143-ex1" -> "US8422143"); an id without "-ex" is its own
    patent. `aliases` maps a patent id to its canonical id, so one lens under two numbers counts once. Shared by
    task sampling and any later held-out split."""
    pid = re.sub(r"-ex\d+$", "", row_id)
    return (aliases or {}).get(pid, pid)


def balanced_plan(rows, aliases, n_tasks, seed):
    """The first `n_tasks` items of the run's task list, fix mode.

    Item: {"task_id", "mode": "fix", "seed", "first_kind", "patent", "round"}.
    - Round r visits every patent exactly once, in a fresh shuffled order; a patent repeats only after all appeared.
    - A patent's lens order (shuffled once) is cycled: round r uses order[r % n].
    - A patent's structural-kind order (shuffled once) is walked from position r, cycling, to the first kind in
      `perturb.applicable_structural_kinds(lens.design)`; None if no kind applies.
    - The breakage seed is rng.randrange(10_000), redrawn until (task_id, seed) is unique in the plan.
    """
    from optivibe_gym import perturb  # lazy; looked up on the module so a test can patch it

    by_patent = {}
    for r in rows:
        by_patent.setdefault(patent_id(r.id, aliases), []).append(r)
    patents = sorted(by_patent)
    if not patents:
        raise ValueError("no rows to plan from")
    rng = random.Random(seed)
    lens_order, kind_order = {}, {}
    for p in patents:  # all per-patent orders first, in sorted patent order
        lens_order[p] = list(by_patent[p])
        rng.shuffle(lens_order[p])
        kind_order[p] = list(perturb.STRUCTURAL)
        rng.shuffle(kind_order[p])
    applicable = {}  # per row id: applicable_structural_kinds deep-copies the design once per kind

    def kinds_of(row):
        if row.id not in applicable:
            applicable[row.id] = set(perturb.applicable_structural_kinds(row.design))
        return applicable[row.id]

    plan, used, rnd = [], set(), 0
    while len(plan) < n_tasks:
        order = list(patents)
        rng.shuffle(order)
        for p in order:
            if len(plan) >= n_tasks:
                break
            lenses = lens_order[p]
            row = lenses[rnd % len(lenses)]
            kinds, ok = kind_order[p], kinds_of(row)
            first = None
            for j in range(len(kinds)):
                k = kinds[(rnd + j) % len(kinds)]
                if k in ok:
                    first = k
                    break
            s = rng.randrange(10_000)
            while (row.id, s) in used:
                s = rng.randrange(10_000)
            used.add((row.id, s))
            plan.append({"task_id": row.id, "mode": "fix", "seed": s, "first_kind": first, "patent": p, "round": rnd})
        rnd += 1
    return plan
