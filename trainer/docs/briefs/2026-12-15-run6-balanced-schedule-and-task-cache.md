# Build brief: run-6 balanced task schedule and precomputed task cache (trainer)

Date: 2026-12-15. Owner decisions, made first-hand with llmtrainer, are recorded in
`trainer/docs/experiment-plan.md`, sections "Run 6 data and schedule" and "Reward rules for run 6".
The gym side is done in commit 7e3b0093; see `gym/docs/task-starts.md`.

## Scope

Touch ONLY these files:
- `trainer/src/optivibe_trainer/` (a new `schedule.py`; `gym_factory.py` only if the factory must pass `task_starts`);
- `trainer/scripts/smoke_grpo.py`;
- a new `trainer/scripts/build_task_cache.py`;
- `trainer/tests/`.

Do NOT touch `gym/`. Another session has uncommitted work there. Never `git add -A`; stage files by name.
No GPU, no docker training run, no vLLM. CPU tests only.

## 1. Balanced schedule (`schedule.py`)

`balanced_plan(rows, aliases, n_tasks, seed) -> list[dict]`. Each item is
`{"task_id", "mode": "fix", "seed", "first_kind", "patent", "round"}`.

- Group the rows by patent with the existing `patent_id` and aliases logic. Move it out of `smoke_grpo.py` into
  `schedule.py` and keep `smoke_grpo` importing it, so `test_task_sampling.py` stays green. Patents are sorted
  first, then the rng is `random.Random(seed)`.
- **Rounds.** Each round visits every patent exactly once, in a fresh shuffled order. A patent appears again only
  after every patent has appeared.
- **Lens.** Each patent gets a shuffled order of its lenses, fixed once. Round r uses lens `order[r % n]`.
- **First kind.** Each patent gets a shuffled order of `perturb.STRUCTURAL`, fixed once. Round r takes the first
  kind, starting at position r and cycling, that is in `applicable_structural_kinds(lens.design)`. If no kind
  applies, `first_kind = None`; count these and report them.
- **Breakage seed.** `rng.randrange(10_000)`, redrawn until `(task_id, seed)` is unique within the plan.
- **Prefix-stable.** The plan for N tasks must equal the first N items of the plan for M > N tasks. Generate round
  by round, never depending on `n_tasks` except to stop. This is how "13 more steps" continues the same list.

## 2. Cache builder (`build_task_cache.py`)

```
python trainer/scripts/build_task_cache.py --data DIR --steps 13 --tasks 8 --seed S --out DIR \
  [--edge-limits] [--converge-tol 1e-4] [--workers N]
```

- Build the plan for steps x tasks. For each item, call `build_task_start(reference=row.design, task_id, seed,
  first_kind, reference_id=row.id, converge_tol=..., score_config=SC)`.
  - SC must be built by the SAME function training uses: `gym_factory.score_config(...)`, with the same flags.
  - Read `gym/docs/task-starts.md` and `task_start.py` for the other arguments. Do not guess them.
- Run in a `ProcessPoolExecutor` with `os.nice(19)` in each worker and BLAS threads pinned to 1, as `env_pool`
  does. Default workers: 4.
- **On `TaskStartFailed`:** record the failure (task, seed, kind, the exception's `.attempts`). Replace the
  slot's seed deterministically: `random.Random(f"{task_id}|{seed}|slot{k}")`, k = 1, 2, ..., up to 3 tries.
  Keep the kind; if still failing, mark the slot failed. Item order must not change.
- **Outputs** in `--out`:
  - `plan.json`: the final plan, in order, with any replaced seeds, plus the args, the gym git sha
    (`git rev-parse HEAD` of the repo) and the data dir's SHA256SUMS hash;
  - `task_starts.json`: `{"task_id:seed": entry}`, entries from `TaskStart.to_entry(gym_git_sha=...)`;
  - `failures.json`;
  - `SHA256SUMS` over those three.
  - Print a summary: tasks, redraw histogram, failures, converged count, kind counts, and per-task seconds.
- Write atomically: tmp file, then rename. Resume: if `task_starts.json` exists, skip keys already built.

## 3. Training uses the cache (`smoke_grpo.py`)

- Add `--task-cache DIR`. When it is set:
  - verify SHA256SUMS first and exit on a mismatch;
  - keys come from `plan.json` in order (`"task_id|fix|seed"`), truncated to steps x tasks, with an error if the
    plan is shorter;
  - the env factory gets `task_starts` = the loaded mapping (see `Env(..., task_starts=...)` in the gym);
  - the edge-limits flag must equal the one recorded in plan.json args. Refuse on a mismatch, so the score
    config matches the one the cache was built with.
- Without `--task-cache`, behaviour is byte-identical to today: the same `task_keys` output for the same args.
- Make sure each episode's log line (`episodes.jsonl`) still carries `info` with the perturbation, and add the
  new gym fields if the env exposes them (raw closed, threshold, counted, baseline parts). Read `env.py` to see
  what `info` holds; do not invent fields.

## Tests (`trainer/tests/test_schedule.py`, `test_task_cache.py`)

- **Balance:** with a fake pool of 5 patents (one with 10 lenses), each patent appears once in each round of 5 tasks.
- **Kinds:** for one patent over 5 rounds, the kinds cycle through its applicable kinds. Inapplicable kinds are
  skipped. Use fake rows whose `design` drives a monkeypatched `applicable_structural_kinds`.
- **Prefix-stable:** `plan(N) == plan(M)[:N]`.
- **Unique `(task_id, seed)`.** Deterministic for the same seed; a different seed gives a different plan.
- **Builder:** with `build_task_start` monkeypatched (fast fake), check the outputs, the SHA256SUMS, resume
  skipping, and that a `TaskStartFailed` slot gets a replacement seed while order is kept.
- **smoke_grpo:** `--task-cache` keys come from plan.json; a checksum mismatch exits; an edge-limits mismatch
  exits; without the flag, `task_keys` is unchanged. The existing `test_task_sampling.py` stays green.
- **One real-gym smoke test:** build 2 tasks for real on one small fixture row (reduced settings, so it runs in a
  minute or two). Mark it slow if needed.
- **Mutation-prove each new guard:** checksum, edge-limits mismatch, round balance, prefix stability, failure
  replacement. Revert the guard, see red, restore from a byte snapshot. Report the list.

## Run

Use the repo's `.venv` (`/media/linuxmachine/SSDVolume1/optivibe-gym/.venv`). Run `trainer/tests` (CPU) and report
the exact output. Do not run the gym's suite or its mutations: another session may be using the gym tree.
Commit on branch optivibe-gym with explicit paths, message
`feat(trainer): run-6 balanced task schedule and precomputed task cache`, ending with
`Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Do NOT push.

Deliver: the commit sha, the test output, the mutation list, and one example builder command.
