# Amendment 1 to the 2026-12-16 stabilise/scale/de-dup brief: Codex audit fixes

The Codex audit of 32d7217e found 9 issues. The owner chose 12-16: "Fix 1-7, flag old bug". The full audit text
is in `~/` scratch (`audit-32d7217e/codex.log`); the quotes below are enough to work from. Line numbers are at
32d7217e.

## Fixes

1. **(HIGH) The de-dup key misses random draws.**
   - `split_cemented` logs only `{"kind", "surface"}`, but draws a random gap (`perturb.py:206-208`). Factors
     are logged rounded to 3 decimals.
   - So two different breakages share a key, and a redraw that might converge is skipped.
   - **Fix:** key the de-dup on the broken lens itself: `design_sha256(broken)` (or the equivalent exact hash of
     the broken Design), not on the log.
   - The log stays as it is; it is metadata and model-facing text must not change.
   - **Test:** two split_cemented draws at the same surface with different gaps are both polished; an identical
     broken design is still skipped; hang stays exempt.

2. **(MED) The scan ignores rim clearance.**
   - Placement moves the plane clear of the rims (`clear_of_rims`, `stabilise.py:1992-1994`). The scan then
     scores 0.5 of the raw gap, but returns the clearance-moved start if the midpoint wins. If another fraction
     wins, it can start inside a rim.
   - **Fix:**
     - Each scan trial, the midpoint included, goes through the same clearance step in traced order.
     - The scan returns exactly the design it evaluated.
     - If every trial fails clearance or tracing, keep the original clear start.

3. **(MED) The aim check runs before the scan, and the reversed index is wrong.**
   - The fatal `unaimable_chief_field` checks (`stabilise.py:2037-2039`, `2316-2318`) can drop a scan-eligible
     row because the midpoint fails, before the fractions that would aim are tried.
   - Also, at `2027-2029` the intermediate row is loaded with automatic objective reversal while the patent-order
     stop index is forced on it. Load it with `reverse=False`.
   - **Fix:**
     - For scan-eligible rows, an unaimable trial is a failed fraction.
     - The row is dropped only if no fraction aims.
     - The chosen position is checked once, in traced order.
   - **Test:** a fake where 0.5 does not aim and 0.7 does keeps the row at 0.7. Also test a reversed objective
     whose stop is inserted at patent index 2.

4. **(MED) Setup-only stabilise uses raw limits.**
   - `limit_scale` is computed and stored only `if optimize` (`stabilise.py:2258`, `2499-2500`, report at
     `2439-2440`).
   - **Fix:** compute and store it always. Only the polish stays optimize-only.
   - **Test:** without optimize, a scale-4 camera row uses the scaled stop minimum and records `limit_scale`.

5. **(MED) A saved task start can be used at a different scale.**
   - `env._precomputed_start` accepts an entry whose geometry hash matches, even if the row's `limit_scale`
     differs from the entry's (`env.py:800-811`).
   - **Fix:** an entry's missing `limit_scale` means 1.0. A mismatch with `row_limit_scale(row)` makes the entry
     stale, the same as a stale reference: do whatever the code does today for a stale reference.
   - **Test:** an entry made at scale 1 is rejected when the row says 4.

6. **(MED) The live and offline converged scores disagree.**
   - Root cause measured by Codex: the offline path parses the logged table, rounded to 6 decimals
     (`table_parser.py:266-267`), while the live path optimizes from full precision. Seed 1: live 0.669319,
     offline 0.665179; with the table at full precision, 0.669319.
   - **Fix (smallest):** the live converged path puts its final design through the same `design_to_table` ->
     `parse_table` round trip before converging, so live and offline start from identical geometry.
   - Restore seed 1 in `test_env.py::test_offline_converged_score_matches_the_live_one` and keep seed 2 as a
     second case (parametrize). The tolerance stays `abs=1e-3`.
   - Regenerate pins only if this changes them, and say which.

7. **(LOW) Two reporting fixes.**
   - **(a)** The scan records the requested fraction. When clamped, the measured one differs (a 0.1 request in a
     0.5 mm gap is 0.2). Record the measured `stop_fraction(trial, stop)`; keep the requested fraction as
     `requested` if needed.
   - **(b)** A scanned row with no buildable candidate loses its scan record. Build the record before the early
     return, include it in the drop report, and set `stop_fraction_final` to null there.

8. **(MED, older bug; added by the owner 12-16: "Yes, add it now") Offline re-scoring ignores saved task
   starts.**
   - `Env.converged_score_for` redraws the start from the seed with `_fix_start` (`env.py` ~964), while `reset`
     uses the saved `task_starts` entry (`env.py` ~453-456).
   - Every run-6 episode starts from a saved entry, so offline "gap closed" would be measured against a
     different broken lens. The run-6 evals score offline.
   - **Fix:** `converged_score_for` uses the same start selection as `reset`: the saved entry when one exists for
     `task:seed` and is valid, including the fix-5 scale rule; otherwise `_fix_start`. Factor the selection into
     one helper that both paths call.
   - **Test:** with a `task_starts` entry loaded, the live and offline converged scores agree on
     `baseline_total` and closed fraction. Removing the shared selection makes the test go red.

## Same rules as the brief

Tests for every fix, each one going red when its fix is removed. Never loosen a tolerance. Commit only your own
paths. Report the hashes, the full pytest summary line, ruff results and any pin changes.
