# Build brief: stabilise optimize mode, fixes from the Codex audit (2026-12-14)

Scope: the uncommitted optimize-mode stabilise and edge-own-rim work
(briefs `2026-12-14-stabilise-optimize-build-brief.md`, `2026-12-14-edge-own-rim-brief.md`).
Codex audited it; the orchestrator re-read every cited line. Fix the items below; each gets
a test that fails on the current code (mutation-proven). Default (non-optimize) stabilise
must stay byte-identical.

## Fix

1. **Infinity-output write-back (Codex HIGH 1).** `_write_back` (stabilise.py ~698) writes
   every lens surface's thickness, including the last one. For an infinity-output design
   (`base.spec.image_at_infinity`, e.g. a microscope objective whose last thickness is
   null and the loader substituted 10.0) this turns the null into 10.0 and the reloaded row
   loses its tube lens (patent_loader.py:235). Never write the last lens surface's
   thickness when the design is image-at-infinity; leave the input value untouched. Test:
   a microscope-dry row with a null last thickness round-trips through optimize mode with
   the last thickness still null and `image_at_infinity` still true on reload.
2. **Focus shift after keep-best (HIGH 2).** Keep writing the MTF gate's focus shift into
   the last gap (it is what the gate verified), but report the lens actually written:
   recompute WFE on the written design and record it as `wfe_after`; keep the candidate's
   value as `wfe_chosen`. Edges and EFL do not depend on the last gap. Test: a camera-class
   round-trip asserts the written last thickness = chosen + focus_shift and `wfe_after` is
   the WFE of the reloaded row.
3. **Non-finite edge (HIGH 3).** In `_violation` treat any non-finite edge (NaN or ±inf)
   as unknown (`return math.inf`). Test: `min_edge_glass=+inf` is not buildable. (The NaN-
   centre half of the finding is not acted on: centres are design thicknesses.)
4. **`as_printed` (MED 4).** Snapshot the input row's surfaces verbatim BEFORE
   `mark_object_row`, `merge_contact_pairs` and `to_headline`, and store that list as
   `as_printed` (all surfaces as given, not only lens rows). Test: a row that is
   headline-scaled keeps its original strings/values in `as_printed`.
5. **Odd aspheres with k != 0 (MED 5).** The owner rule is "k + A6 and up": on a surface
   whose printed k != 0, hold every existing term below r^6 (A3, A4, A5), not only A4.
   Test: an odd asphere with k != 0 and A3..A6 installs variables for k and A6 only.
6. **Eligibility from the printed conic (MED 6).** Which surfaces vary k (and hold low
   terms) is decided by the conic of the design passed into stabilise (the printed lens),
   for every round, not by each round's current value; write-back writes k on those
   surfaces even if it reached 0. Test: a round returning k = 0.0 on a printed k = -0.5
   surface still writes 0.0, and the next round still varies k and holds A4.
8. **`varied` metadata (LOW 8).** Report the variable kinds actually installed in the
   problem (from the problem's variables), not the input surface properties.

Not in scope: Codex MED 7 (convergence only once buildable) is a pending owner decision;
leave it and its test as they are.

The full gym suite must stay green:
`PYTHONPATH=gym/src .venv/bin/python -m pytest gym/tests -q` (headless, `nice -n 19`,
`CUDA_VISIBLE_DEVICES=` empty, at most 4 workers; a 16-worker survey is running).
