# Amendment 2 to the stabilise-tail brief

This amendment fixes the Codex audit findings on commit f9e3a1a8. The owner said on
2026-12-17: "fix all these are good audit". That covers every item below, including
the older settle bug (item 2). The audit report is in the session scratchpad at
`audit-f9e3a1a8/audit-report.md`. Each item quotes the relevant code.

Files in scope are unchanged: `stabilise.py`, `task_start.py` and the gym tests.
Apply the same rules as before: mutation-prove every new guard and restore files
from a sha256 snapshot.

## Items

1. **Timing survives every return path (HIGH).**
   - **Problem:** a lens that polishes and is then rejected by the camera MTF gate
     or the wave gate loses `polish_s`, `cycles`, `s_per_cycle` and `stop`, and its
     `stop == "time"` is missing from the summary.
   - **Fix:** record the polish timing and status on the report as soon as the
     polish returns, before either gate.
   - **Tests:** a timed-out buildable candidate is rejected by the MTF gate, and
     another by the wave gate. Each keeps `stop == "time"`, its cycles and its
     `polish_s`, and appears in `time_backstop_ids` and in the printed line.

2. **Settle only on polished buildable rounds (pre-existing bug).**
   - **Problem:** the settle check uses `_pick_buildable(cands)`, and that includes
     the start design. A buildable start followed by an unbuildable round with the
     same WFE "settles" after one round, so the unpolished start is kept. In run7
     this happened to JP3397447-ex1.
   - **Fix:** settle requires a buildable candidate in `cands[1:]`. Use one shared
     expression for both the settle branch and the stall branch.
   - **Unchanged:** the final pick is still the lowest-WFE buildable candidate over
     all candidates, so the start can still win.
   - **Task-start:** check its loop for the same pattern. It already uses
     `cands[1:]`; confirm this in the report.
   - **Tests:** the three-candidate replay from the audit (buildable start at
     1 wave, unbuildable round 1 at 1 wave, buildable round 2 at 0.2). Round 2 runs
     and is picked.

3. **The time stop is recorded on coincident stops (MED).**
   - **Fix:** after each completed round has been appended, check elapsed time first.
     If `elapsed >= backstop`, set `stop = "time"` and break, whatever other stop
     would also fire on that round, and even on the final capped round.
   - **Unchanged:** the `settled` boolean is still computed independently, and the
     pick does not change.
   - **Tests:**
     - elapsed exactly equal to the backstop;
     - time coinciding with a settle;
     - time coinciding with a stall;
     - time coinciding with the cap.

     Update the existing cap-precedence test, which expected cap to win.

4. **One timing schema on every report row (MED).**
   - **Fix:** every report row carries `wall_s`, `polish_s`, `cycles`, `s_per_cycle`
     and `stop`. That includes worker-error rows and duplicate rows, with defaults
     0.0, 0, None and None.
   - If an exception happens after the polish, keep the real polish timing and stop:
     keep them in a per-call record that the exception handler can read.
   - **Tests:** the schema on the error path, on the duplicate path, and on a raise
     after the polish.
   - Relax the exact-dict duplicate test to assert these keys as well. Do not drop
     any assertion.

5. **Progress lines for duplicates (LOW).**
   - **Fix:** emit `[k/N] <id> DROP 0s 0cyc - duplicate of X` when dedup resolves a
     row. N counts all input rows, and completed lenses use their original indices.
   - **Test:** two identical rows give two lines and one worker call.

6. **Identity-free dedup key (LOW).**
   - **Problem:** `design_key` currently removes the id and patent substrings from
     the loaded design's flags, which can also delete ordinary loader text.
   - **Fix:** build the key from a row copy whose identity fields (`id` and any
     patent-number field) are set to fixed placeholders before loading. Loader-made
     text must stay untouched.
   - **Tests:**
     - the audit's collision fixture: ids `PLACEHOLDER-ex1` and `US123-ex1` with
       identical designs give equal keys;
     - the existing injected-identity test still passes.

7. **Optimizer errors are not cap hits (MED).**
   - **Fix:** add the stop value `"error"` in both loops for a round whose optimizer
     raises any non-hang exception. Keep the candidates from the earlier rounds.
     - In stabilise, add a flag `polish: optimizer error <Type>` and no cap message.
     - In task-start, the reason becomes `"no buildable round (stop: error)"`, or the
       existing reason with `(stop: error)`.
   - **Tests:** an exception after one successful round, in both loops.

8. **Close the test gaps (MED).** Add to both loops' tests:
   - **Back to unbuildable:** one buildable polished round, then five unbuildable
     rounds with worsening WFE (stabilise) or a falling total (task-start). It must
     not stall. A later better round must run and be picked.
   - **Shortfall arm alone:** a shortfall improvement just above `STALL_SHORTFALL_MM`
     with the failed-limit count unchanged counts as progress. One just below it
     does not.

## Done when

- ruff is clean;
- the full gym suite is green, with exact counts reported;
- a mutation table lists the new guards for items 1–7;
- the new commits sit on top of f9e3a1a8.
