# Amendment 2: finish fix 6 (Codex re-check of b8bd244b)

The Codex re-check of b8bd244b found fixes 1-5, 7 and 8 FIXED and fix 6 PARTIAL, with two new MED bugs, both in
the live converged round trip. They complete the owner-approved fix 6 (owner 12-16: "Fix 1-7, flag old bug", then
fix 8 added).

1. **The live round trip skips the d-line conversion.**
   - `env.py:1038` serialises `design_to_table(ep.base)`, but the logged table is
     `design_to_table(as_d_line(self._ep.base))` (`env.py:885`, `final_table()`).
   - On an e-line patent the live path re-reads raw e-line n/v as d-line glasses, and so converges from a
     different prescription than the offline path.
   - **Fix:** `final = self._parse_final(ep.row, json.dumps(self.final_table()))`, using the one exporter.
   - **Test:** an e-line fix episode with a geometry-only edit; live and offline `model_total` agree within the
     existing `abs=1e-3`.

2. **The live round trip can raise TableError on an accepted episode.**
   - A glass thickness that rounds to 0 at 6 decimals (e.g. 4e-7, accepted by `edits.py:158-160`) gives
     `zero_glass_thickness` when the table is parsed, so `converged_score` raises before scoring.
   - **Fix:** when the gym's own final table fails to parse, both the live and the offline converged paths
     return a failed model evaluation with the existing `ok=False` / model-floor semantics. The reference and
     baseline are still computed. Model-input validation for edits is unchanged.
   - **Test:** live and offline both give the failed-model result for such an episode, and neither raises.

Same rules as the brief: a test per fix that goes red when the fix is removed; never loosen a tolerance; commit
only your own paths; report the hashes, the full gym/tests summary line and ruff results.
