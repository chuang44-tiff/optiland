# Build brief: buildability fix round (2026-12-11, round 2)

Round 1 (the working-tree diff of `scoring.py`, `env.py`, `raydata.py`, `test_buildability.py`,
`test_build_terms.py`, `measure_build_terms.py`, `training/DECISIONS.md`) is uncommitted and
green (116 passed, 1 skipped under `.venv/bin/python`). An external Codex audit is at
`/tmp/claude-1000/s/431763371640/scratchpad/audit-build/codex-out.md`. This round fixes the
findings below. Deadline: everything green by 18:00, because llmtrainer needs the commit for
run 4 tonight.

Run everything from the repo root with `PYTHONPATH=gym/src .venv/bin/python` (never the
anaconda `python`, which imports a stale site-packages optiland; never `uv run` inside gym/).

## Owner ruling (2026-12-11, direct)

**F0. `ScoreConfig.edge_limits` defaults to `False` for run 4.** The owner's words: "off for run4 i
want data to show the without these it will be bad then in run5 saturday night we will pu them
in". The four min-thickness values are still logged every turn. Update the DECISIONS.md 0-0d row
to say the default is off for run 4, on for run 5 (Saturday 2026-12-13), and why. Tests that
need the operands must pass `edge_limits=True` explicitly.

## Fixes (audit findings, verified)

**F1. Never cache a timeout.** `env.py` `_measure` caches whenever `m.error is None`, and a
timeout `Measurement` has `error=None`, so a timeout under load is cached forever (pre-existing,
but tonight every reference re-polishes because the cache key changed). Do not write the disk
cache, and do not memo, when `m.issue == "timeout"`.

**F2. A failed reference must not crash scoring.** `score()` computes
`math.log10(model.wfe_total / max(ref.wfe_total, 1e-6))`; with `ref.wfe_total = inf` and a
finite model this is `log10(0)` → `ValueError`, raised from `reset()` in fix mode, which aborts
the trainer's worker batch (pre-existing). When `not ref.ok`, `score()` returns the failed
breakdown with an extra `"ref_failed": 1.0` key, and never raises. Test: a successful model
against a timed-out reference scores, and does not raise; mutate the guard and see it raise.

**F3. Timeouts inside the rim trace.** `_set_rim_apertures`/rim trace catches `Exception`, which
also catches `_Timeout`, so the alarm is swallowed and the polish can run past the deadline.
Re-raise `_Timeout` there. Run the always-on `edge_thicknesses(...)` diagnostic inside the time
limit or make its failure log nan (it must never raise and never run unbounded). One time budget
for the whole measure: move `time_limit(cfg.opt_timeout_s)` outside the retry loop.

**F4. Retry only when edge operands were actually installed.** Today the retry fires whenever
`edge_ops` was requested, even if the rim trace failed and no operand was built. Retry only if
`_build_problem` installed at least one edge operand.

**F5. Ratios against the raw patent track (the cap's denominator).** `track_ratio` and
`baseline_track_ratio` divide by the polished patent's track; the cap uses the raw patent's.
Divide both by `_track(row.design)` (the raw patent, the same number `limits_from` uses).
`baseline_track_ratio` is nan when that baseline measurement is not `ok`. Include
`baseline_track_ratio` on fix-mode turns that are malformed / DONE / failed too, where it is
known.

**F6. No NaN in breakdowns.** The trainer writes breakdowns with `json.dumps`, which emits bare
`NaN` (invalid JSON for strict readers). Leave a diagnostic key OUT of the breakdown when its value
is undefined (no internal air gap, failed rim trace). Document that "absent = undefined" in
the DECISIONS row.

**F7. An undefined edge must not vanish from a minimum.** In the edge minimum, if any edge of
that kind is undefined (nan), the minimum for that kind is undefined (omitted per F6). Test it.

**F8. Field order.** Put the new `ScoreConfig` fields (`edge_limits`, `w_aoi`, `w_sensitivity`,
`aoi_span`, `sens_span`) and the new `Measurement` fields (`min_*`) AFTER all pre-existing
fields, so positional callers keep their meaning. `optimize()`'s `edge_ops` default comes from
`cfg.edge_limits`, not `True`.

## Test fixes (tests that pass for the wrong reason)

- **T1.** The track-ratio tests must fail if the denominator is the polished patent, if the
  ratio is a constant 1.0, or if `baseline_track_ratio` always uses `chain[0]`. Use two edits
  in fix mode and a candidate whose track differs from the patent's.
- **T2.** The no-cap block test must check the track slot itself (the rendered track line), not
  `"none" in block`, which the footer already satisfies.
- **T3.** The weight-0 test installs its spies BEFORE `measure()` runs, too.
- **T4.** In `measure_build_terms.py`, a "patent better" count requires the patent's own metric
  to be finite and the baseline's term to be strictly below the patent's. Regenerate only the
  summary from the existing CSV. Do not re-run the 2 h measurement.

## Out of scope (do not change)

The AOI and sensitivity formulas, the spans, the measurement data, `trainer/`, the brief's
glass floor (`lo = min(glass_t_min, t)` is deliberate: a patent's own thin glass stays legal),
optiland itself.

## Done means

- The full gym suite is green under `.venv/bin/python`. Report the exact last lines and the exit code.
- `ruff check` and `ruff format --check` are clean on the touched files.
- One mutation per F1-F5, F7 and T1, each red on its intended test, each restored from a byte
  snapshot (`cmp` or sha256). Report a table.
- Nothing committed. Report the files changed.

## Round 3 (Codex round-2 audit, /tmp/claude-1000/s/431763371640/scratchpad/audit-build2/codex-out.md)

Round 2 is green (127 passed, 1 skipped). Three small fixes, then stop:

- **R1 (HIGH).** `_Timeout` subclasses `Exception` (`scoring.py:182`), so optiland's least-squares
  (`optiland/optimization/optimizer/scipy/least_squares.py:69-72`, `except Exception`) and
  `to_optiland._chief_rays_trace` (`except Exception: return False`) swallow the one-shot alarm and
  the polish runs past `opt_timeout_s`. Make `_Timeout` subclass `BaseException`. Check every
  `except` in gym/src that must still catch it names `_Timeout` explicitly. Test: an alarm firing
  inside a callee that does `except Exception` still ends `measure()` as `issue="timeout"` within
  the budget. Mutate it back to `Exception` to see the test go red. Do not edit optiland.
- **R2 (MED).** `env.py` puts `"ref_wfe_waves": ref.wfe_total` into `info`. That value is `inf` for a
  failed reference, and the trainer's json.dumps writes bare `Infinity`. Write `None` when the
  value is not finite. Apply the same rule to any other float the env puts in `info`, and to the
  breakdown filter at `scoring.py:~1159`: drop the key when the value is not finite, not only when it is nan.
- **R3 (LOW).** In `env._measure`, a disk-cache hit holding `issue == "timeout"` is ignored and
  re-measured, so it is never trusted.

Residuals, accepted and not fixed: a failed reference burns all fix_tries and makes edit rewards 0
(rare, since stabilised rows polish). F4's probe-based retry gate applies only with
edge_limits=True, which is off for run 4; it is revisited for run 5.
Done means: the full gym suite is green under `.venv/bin/python`, ruff is clean, there is one mutation
per R1-R3 (restored by byte snapshot), and nothing is committed. Deadline: 16:00.
