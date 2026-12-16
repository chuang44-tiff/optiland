# Brief: a hung gym test fails loudly (owner 12-16)

Owner 12-16, asked "for test we need hang it loud", chose: "Yes, per-test time limit". Today no gym test has a
time limit, so a test stuck in an optimizer stalls the run silently.

## Change

1. **Dependency.** Add `pytest-timeout` to the gym test extra in `gym/pyproject.toml`
   (`test = ["pytest", "pytest-timeout"]`) and install it into the repo `.venv`. Report the version.
2. **Default limit, whatever rootdir.** pytest is run from the repo root (`pytest gym/tests`), where the
   rootdir config is optiland's root `pyproject.toml`, which this brief must not touch. Apply the default in
   `gym/tests/conftest.py` instead:
   - A `pytest_collection_modifyitems` hook adds `pytest.mark.timeout(GYM_TEST_TIMEOUT_S)` to every gym test
     that has no timeout mark of its own. `GYM_TEST_TIMEOUT_S = 300`.
   - Use `method="thread"` semantics if the default `signal` method would interfere with the gym's own
     `scoring.time_limit` (SIGALRM/setitimer). Check, and say which you chose and why. The thread method dumps
     every thread's stack and kills the run, which is loud. It must not silently disable the gym's hang guard
     in any test.
   - If pytest-timeout is missing, the conftest must FAIL the session with a clear message, not skip the
     limit.
3. **Slow tests.** Measure the slowest tests (`--durations=30` on a full run). Any test that needs more than
   about half the default gets its own explicit `@pytest.mark.timeout(N)` with N at about 3x its measured time,
   and a comment giving the measured time.
4. **Proof.** One test proves the limit fires: e.g. a `pytester` test that runs a tiny inner test which sleeps
   past a small timeout, and asserts the outer run reports it as failed with "Timeout". It must go red when the
   conftest hook is removed.

## Rules

Same as before:
- `PYTHONPATH=gym/src`, CPU only, nice 19, at most 6 workers.
- Run pytest in the foreground; no `pgrep -f` wait loops.
- Never loosen an assertion tolerance; never skip or delete a test.
- Never touch the root `pyproject.toml`, `optiland/`, `tests/` (optiland's) or `trainer/`.
- Commit only your own paths; never push.

Report: the hashes, the full gym/tests summary line, the `--durations` top 10, every per-test timeout you set,
the method chosen, and ruff results.
