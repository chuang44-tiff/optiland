# Amendment 3 to the stabilise-tail brief

This amendment fixes the Codex re-check of commit b895f55d. The audit report is
`2026-12-17-stabilise-tail-audit-b895f55d.md` in this folder. The owner ruled
"fix all these are good audit" on 2026-12-17; this amendment applies that ruling
to the follow-up findings on the same change.

Files in scope and rules are unchanged from amendment 2.

## Items

1. **A missing-id row must not win dedup (HIGH).**
   - **Problem:** `design_key` fills in an `id` for a row that has none. That row
     can then build a key, become the canonical row, fail in the worker, and
     knock the valid twin out as "duplicate of ?".
   - **Fix:** `design_key` returns None when the row has no `id`, which is the
     same as a row that fails to build. More generally, a row whose original
     form fails to load must never be canonical. Build the key from the
     placeholder copy only after the original row has loaded successfully.
   - **Tests:**
     - the missing-id key is None;
     - both rows are dispatched;
     - the valid row survives into the output JSONL.

2. **Time-backstop flag wording (LOW).**
   - **Fix:** change the flag to `polish: time backstop reached`. The outcome is
     carried by `kept` and `reason`.
   - **Test:** a timed row with no pick has that flag and `kept == False`.

3. **First-round optimizer error in task-start (MED).**
   - **Problem:** when the very first optimizer call raises, the
     `len(cands) < 2` branch records `"polish ran no round"` and loses the cause.
   - **Fix:** append ` (stop: error)` on that branch when the stop is `"error"`.
     The redraw path does not change.
   - **Test:** a first-call exception, observed through `TaskStartFailed.attempts`.

4. **Later-winner pick test (LOW).**
   - **Problem:** the task-start "good round then five bad rounds" test also
     passes for a picker that always returns the first good round.
   - **Fix:** use totals that make a later round the true winner, as the audit
     suggests. Round 1 is 0.7, then five totals falling from 0.6 to 0.2, then
     0.8 twice. Assert that `pick_polished(...)` returns 7.

Mutation-prove items 1 and 3, plus a picker that returns the first good round
against the item-4 test.

## Done when

- ruff is clean;
- the full gym suite is green, with exact counts reported;
- the mutation table is complete.
