# Brief: task-start polish cap 50 -> 500 cycles (owner 12-16)

Owner 12-16, after stabilise moved its cap to 500 ("if it is still improving we may still let it go"; "lift the
cap for the llm run too"), chose: "Task-start polish 50 -> 500". The settle rule, the 10-cycle rounds, the
converge_tol and the 15-min hang guard all stay the same. Only the cap moves. Evidence: vibe-check macro
US20080247058 was rejected as "not converged within 50 cycles".

## Change

- `task_start.POLISH_MAX_CYCLES = 500`.
- Update `gym/docs/task-starts.md`: line 29's example and line 38's "at most 50 in total (5 rounds)" become
  500 (50 rounds).
- Flip `test_task_start_polish_fixes.py:280` (the pinned constants) to `(10, 500)`. The test at :287 ("stops
  at exactly 50 cycles in 5 rounds") must keep testing the cap: make it read the constant (500 cycles, 50
  rounds), or pass `max_cycles=50` explicitly if it is meant to test the mechanism. Say which you chose.
- Grep for any other place that assumes 50 or 5 rounds (gym/src, gym/tests, gym/docs) and list each.
- Regenerate pins only if this changes them, and say which.
- Do not touch trainer/. llmtrainer's task cache is keyed on the gym tree and rebuilds by itself.

## Rules

As before:
- `PYTHONPATH=gym/src`, CPU only, nice 19, at most 6 workers.
- Run pytest in the foreground.
- Never loosen an assertion tolerance.
- Commit only your own paths; never push.

Report: the hash, the full gym/tests summary line, and the list of flips.
