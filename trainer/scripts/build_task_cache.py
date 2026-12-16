"""Build the run-6 task cache offline on CPU (no GPU, no model).

    python trainer/scripts/build_task_cache.py --data DIR --steps 13 --tasks 8 --seed S --out DIR \
        [--edge-limits] [--converge-tol 1e-3] [--n-changes 1] [--workers 4]

Writes plan.json, task_starts.json, failures.json, gym-cache/ (every plan reference, measured once before any start
is built) and SHA256SUMS to --out; resumes if --out already holds a build (same seed, edge flag, tolerance, data and
gym sha; steps/tasks may grow: the plan is prefix-stable). A reference that does not measure fails all its slots for
good (failures.json, "issue"); no replacement seeds. Train with
`smoke_grpo.py --task-cache DIR` and the SAME --edge-limits flag, from the same gym commit (or, where git is
unavailable, with `--allow-gym-sha <the cache's sha>`).
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):  # before numpy loads, so workers inherit it
    os.environ.setdefault(_v, "1")

import argparse
import json
import sys


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="patent_gym dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--tasks", type=int, required=True, help="tasks per step")
    ap.add_argument("--seed", type=int, default=0, help="the training run's --seed")
    ap.add_argument("--edge-limits", action="store_true", help="must equal the training run's flag")
    ap.add_argument("--converge-tol", type=float, default=1e-3, help="owner 2026-12-15")
    ap.add_argument("--n-changes", type=int, default=1, choices=(1, 2),
                    help="breakages per lens; 1 = only the scheduled structural kind (owner 2026-12-15: two were "
                         "too much to recover)")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    from optivibe_trainer.task_cache import CacheError, build_cache
    try:
        s = build_cache(a.data, a.out, a.steps, a.tasks, a.seed, edge_limits=a.edge_limits,
                        converge_tol=a.converge_tol, workers=a.workers,
                        builder_kw={"n_changes": a.n_changes})
    except CacheError as exc:
        print(f"build_task_cache: {exc}", file=sys.stderr)
        return 2
    print("summary: " + json.dumps(s, indent=1))
    return 1 if s["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
