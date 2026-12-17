# Re-check of b895f55d against f9e3a1a8

**Five findings fixed, three partly fixed.** The main regression can remove a valid lens from the output.

Paths are relative to `gym/`. S, T, L and R denote `src/optivibe_gym/stabilise.py`, `src/optivibe_gym/task_start.py`, `src/optivibe_gym/patent_loader.py` and `tests/test_stabilise_tail.py`. I applied both amendments to the original brief.

## New defects

### HIGH — A row missing its id can suppress a valid lens

L:573 requires `id=row["id"]`. S:2942–2949 now does `anon = {**row, "id": _KEY_ID}` before `design = row_to_design(anon).design`. This supplies a required field even when absent. The previous version loaded the original first. S:2980–2987 uses `str(work[i][1].get("id", "?"))` and minimizes `(_patent_number(ids[i]) not in granted, ids[i])`.

I removed the id from a copy of `DOUBLET` and paired it with the intact fixture without aliases. The real loader raised `KeyError("id")` on the copy. The new keys compared equal and `_dedup` returned `{1: "?"}`. The missing-id row sorts first. The worker receives that original row and fails to load it (S:2484–2487). The valid `TEST-doublet` gets a duplicate DROP (S:3121–3128). Neither reaches JSONL (S:3181–3184). This violates §5"s failed-load exemption.

**Minimal fix.** Return `None` if `"id" not in row` before constructing the anonymous copy. Test that the missing-id key is None, both rows reach workers and the valid row survives. A real id equal to `KEY-ex1` alone creates no special collision. S:2946–2949 hashes the entire design, including radii (T:278).

### LOW — Coincident timeout and stall can claim a dropped lens was kept

S:1129–1131 now gives time precedence even on the fifth miss. S:2651–2652 appends `"polish: time backstop reached, best so far kept"` before S:2658–2664 checks `if picked is None:` and returns `"kept": False` with `"flags": flags` (S:2691). With an unbuildable start and five frozen misses at exactly the deadline, there is no buildable pick. The flag contradicts the DROP. The wording predates this patch, but this tie previously took the stall branch. Gate rejections can also carry the misleading flag.

**Minimal fix.** Use `"polish: time backstop reached"` and leave the outcome to `kept` and `reason`. Assert the flag on a timed no-pick row. Keep time precedence.

## Previous findings

1. **FIXED — Timing through both quality gates.** S:2639–2646 records `"stop": loop["stop"]` and cycle measurements. S:2733 applies `report.update(timing)` before both `return report` statements (S:2763,2769). The no-pick return includes `**timing` (S:2671). S:3194–3204 selects `if r.get("stop") == "time"` for the sidecar and printed summary. R:901–940 checks both rejected picks, progress and both summaries.

2. **FIXED — Start-only settlement.** S:1124–1135 shares `polished_ok = any(c["buildable"] for c in cands[1:])` between `hit_settled = polished_ok and _settled(...)` and `if not polished_ok:`. A first good result on round five disables stall immediately. Later bad rounds cannot re-enable it. S:1210–1211 still uses `min(good, key=lambda c: c["wfe"])` over all buildable candidates, including the start. R:943–958 covers both winners. T:567–577 already uses `any(c["buildable"] for c in cands[1:])` for convergence and stall.

3. **FIXED — Coincident stops.** S:1118–1135 appends the candidate, records `settled = True` when applicable, then checks `if clock() - t_start >= backstop:` before any competing break, including loop exhaustion. S:2658 uses `picked = _pick_buildable(cands)` regardless of stop. The final completed round remains eligible. R:961–992 covers equality, settle, stall and cap.

4. **FIXED — Timing schema and worker isolation.** S:692–701 defines all five defaults and `_CALL = threading.local()`. Both entry points set `_CALL.timing = None` (S:2860,2890). S:2646 saves the completed timing. S:2906–2912 merges `**TIMING_DEFAULTS`, then `**(getattr(_CALL, "timing", None) or {})` and measures wall time. Duplicates expand `**TIMING_DEFAULTS` (S:3123). No cross-row leak found on serial or reused spawn workers. Each job resets the slot before processing, even if loading fails. R:998–1053 covers stale state and post-polish exceptions.

5. **FIXED — Duplicate progress.** S:3131–3132 counts duplicates with `enumerate(dup_reports, start=1)`. S:3155–3178 passes `printed=len(dup)`, `len(work)` and original indices via `todo[k]` on both paths. S:3029–3032 uses `start=printed + 1` for completion numbers and `sorted(got)` for report order. No repeated numbers or misplaced reports found. R:1067–1073 expects the middle duplicate first and sequential counters.

6. **PARTLY — Identity-free key.** S:2942–2949 replaces identity fields on a copy and returns `reference_sha256(design)` without editing flag text. This fixes the original `PLACEHOLDER` collision (L:488, R:1093 onward). The same change breaks the failed-load contract for missing ids, as reproduced above.

7. **PARTLY — Optimizer exceptions.** S:1108–1112 and T:557–561 now set `stop = "error"` and break before incrementing cycles. S:1145–1155 and T:589–597 return earlier candidates. S:2649–2658 emits, for example, `polish: optimizer error ValueError` and still picks from the full list. Task-start retains its convergence requirement. T:742–757 propagates the error after at least one completed round.

   **MED residual.** If the first optimizer call raises, only the start remains. T:739–741 takes `if len(cands) < 2:` and records `reject(attempt, "polish ran no round", log)` before reading the stop. T:703–704 persists only the reason alongside attempt and perturbation. A first-call ValueError therefore looks like a zero-budget polish. Append ` (stop: error)` on that branch when appropriate, preserving redraw behavior. Add a first-call exception test through `TaskStartFailed.attempts`. R:1166–1181 always supplies two candidates.

8. **PARTLY — Regression tests.** R:1186–1208 exercises a good round followed by five bad ones in both loops. Stabilise asserts `_pick_buildable(cands) is cands[7]`. R:1236–1257 checks `a0 == a1 == b0 == b1 == 1` and eight versus five rounds for gains above and below the threshold in both loops.

   **LOW test gap.** R:1205–1208 uses `totals = [0.9, 1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.8, 0.8, 0.8]` and checks only `out["cands"][7]["buildable"]` and length alongside convergence. T:356–361 ranks by `t > totals[best]`. The actual picker returned 1 in my replay. Round seven loses despite its lower WFE. A picker that always returns the first good round passes this test. Use 0.7 for round one, five falling totals from 0.6 to 0.2, then 0.8 twice. Assert `ts_mod.pick_polished(out["cands"], out["totals"]) == 7` to cover the later winner and tie break.

## Existing fixture edits

**Both are legitimate fixture fixes.** `tests/test_floating_stop.py:531–534` and `tests/test_stop_order_drawing.py:399–402` change only B’s `b["surfaces"][1]["radius"] = "22.02"`. The original triplet has radius `"22.01359"` (`tests/test_stabilise.py:36`). I verified equal keys before and distinct keys after. Both tests need two calls to inspect routing. The reread test still requires `got["A"][-1] == {"A": entry}`, `got["B"][-1] is None` and positional defaults (lines 549–551). The vision test still requires `got["A"]["stop_vision"] == {"A": entry}` and `got["B"].get("stop_vision") is None` (lines 421–422). Skipping B still fails both. R:1076–1087 independently checks one dispatch for identical designs.

## Verification scope

Reviewed the patch and archived sources against the brief and amendments. Ran bytecode-disabled in-memory probes with the archived loader, extracted key, hash, dedup and picker functions, and fixture data. The directory-level consequence was traced in source. I skipped optional pytest to avoid temporary files. No suite or mutation results claimed. The supplied gym checksum manifest showed no mismatches.

**Verdict — Request changes before merge because dedup can silently discard a valid lens.**
