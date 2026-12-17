# Audit of f9e3a1a8

Reviewed the December 17 brief, amendment, patch, complete touched functions and tests. Paths are relative to `gym/`.

## 1. HIGH — Both quality gates discard completed polish timing and hide timeouts

`src/optivibe_gym/stabilise.py:2731–2732,2737–2738,2780`

    report.update(kept=False, reason=f"camera MTF gate: {why}")
    return report
    ...
    report.update(kept=False, reason=f"gate: {wfe:.2f} waves > {gate}")
    return report
    ...
    report.update(timing)

`src/optivibe_gym/stabilise.py:2845–2848,3139`

    rep.setdefault("polish_s", 0.0)
    rep.setdefault("cycles", 0)
    rep.setdefault("s_per_cycle", None)
    rep.setdefault("stop", None)
    ...
    time_ids = [r["id"] for r in reports if r.get("stop") == "time"]

A camera hits six hours after 300 cycles with a buildable pick, then fails MTF. Wall time survives but progress shows zero cycles and no stop. Both summaries omit the id, defeating A3. The same happens to a non-camera above the wave gate. The drop test at `tests/test_stabilise_tail.py:309` uses `Rounds(monkeypatch, FROZEN, sleep=0.01)`, which takes the separate no-pick return at line 2642.

Move the guarded timing update to report construction before either gate. Test a timed-out buildable candidate rejected by each gate through summary generation.

## 2. MED — The starting design can settle the loop before any polished candidate is buildable

`src/optivibe_gym/stabilise.py:1101–1108,1185–1186`

    if _pick_buildable(cands) is not None and _settled(
        cands[-2]["wfe"], cands[-1]["wfe"]
    ):
        settled = True
        stop = "settled"
        break
    # Stall rule: only while no round after the start is buildable.
    if not any(c["buildable"] for c in cands[1:]):

    good = [c for c in cands if c["buildable"]]
    return min(good, key=lambda c: c["wfe"]) if good else None

An in-memory replay with a buildable start at 1 wave, an unbuildable first round at 1 wave and a buildable second round at 0.2 returned `settled` after 10 cycles and picked the start. Round two never ran. This is an inherited settle condition interacting with the new gate. Under §1’s explicit `cands[1:]` definition the first round is only one miss. If “existing settle rule” includes start-only eligibility, this is an ambiguity in the brief. A second replay with worsening WFE and the same buildable start stalled after five unbuildable rounds, as prescribed for the polished slice.

Use one `any(c["buildable"] for c in cands[1:])` for both stopping branches. Keep the final minimum over all candidates so the start remains eligible. Add the three-candidate replay.

## 3. MED — The time limit can expire without a time flag

`src/optivibe_gym/stabilise.py:1105–1106,1116–1119`

    stop = "settled"
    break
    ...
                stop = "stalled"
                break
    if cycles < max_cycles and clock() - t_start >= backstop:
        stop = "time"

`tests/test_stabilise_tail.py:274–275`

    r, cands, info = loop(monkeypatch, FROZEN, max_s=0.0, bump=1.0, max_cycles=10)
    assert r.calls == 1 and info["stop"] == "cap"

At 21,600 seconds on the final block the clock is never read. A fifth frozen round or settling round crossing the deadline also bypasses the check. This affects attribution and A3 visibility without running an extra round. The test chooses cap precedence. §3 says to report time once elapsed time reaches the threshold, though “between rounds” leaves room for a narrower interpretation when no further round would run.

Check elapsed time after appending each completed candidate, before breaking for another cause. Preserve the independent settled boolean and the pick. Test exact equality and coincident stops.

## 4. MED — Worker errors and duplicates bypass the timing schema

`src/optivibe_gym/stabilise.py:2877–2879,3117–3120`

    "reason": f"error: {type(exc).__name__}: {exc}",
    "wall_s": time.monotonic() - t0,
    }
    ...
    "reason": f"duplicate of {dup[i]}",
    "duplicate_of": dup[i],
    "wall_s": 0,
    }

Both omit `polish_s`, `cycles`, `s_per_cycle` and `stop`. A reader summing `r["cycles"]` fails on the first duplicate or exception. If write-back raises after timed polish, the real stop is lost too. These rows meet the specific wall-time clauses but miss §4’s per-row fields. The exact duplicate assertion at `tests/test_stabilise_tail.py:719–725` ends with `"wall_s": 0,` and rejects added fields.

Apply shared defaults of 0.0, 0, None and None to all reports. Retain completed timing in a per-call record available to the exception handler. Assert the schema on both paths.

## 5. LOW — Duplicate rows disappear from progress

`src/optivibe_gym/stabilise.py:3079,3104–3105,3108`

    todo = [i for i in range(len(work)) if i not in dup]
    ...
    pool.imap_unordered(_work_indexed, enumerate(args), chunksize=1),
    len(args),
    ...
    done = _gather_in_order(((k, _work(a)) for k, a in enumerate(args)), len(args))

`tests/test_stabilise_tail.py:729`

    assert len([x for x in out.splitlines() if x.startswith("[")]) == 1

Two identical rows produce one line ending at [1/1]. This matches one line per dispatched lens but conflicts with test requirement 7’s “one per row”. Emit the duplicate DROP when dedup resolves it, count all inputs, and use original indices for the remaining completions. Expect two lines and one worker call.

## 6. LOW — Removing arbitrary substrings makes the hash depend on the id

`src/optivibe_gym/stabilise.py:2908–2909,2915,2918` and `src/optivibe_gym/patent_loader.py:488`

    names = [n for n in (rid, _patent_number(rid)) if n]
    if any(n in repr(design) for n in names):
    ...
        text = text.replace(n, "")
    ...
    design = replace(design, flags=[clear(f) for f in design.flags])

    flags.append("stop: PLACEHOLDER at first lens surface")

Reproduced with the test doublet’s stop marker cleared. Identical designs named `PLACEHOLDER-ex1` and `US123-ex1` hash differently because only the former loses part of the loader’s flag. This affects synthetic ids overlapping ordinary flag text. Standard patent ids in the fixtures are unaffected.

Clear identity fields on a row copy before loading, using a fixed valid placeholder if needed. Preserve loader-generated text. Add a collision fixture alongside the injected identity flag test.

## 7. MED — Both loops label optimizer failures as cap hits

`src/optivibe_gym/stabilise.py:1076,1088–1089` and `src/optivibe_gym/task_start.py:545,557–558` both use

    stop = "cap"
    ...
    except Exception:  # noqa: BLE001 - keep what the earlier rounds found
        break

If round two raises ValueError after ten unbuildable cycles, a 500-cycle task records “no buildable round (stop: cap)”. Stabilise likewise reports cap and can imply all 500 cycles were exhausted. The old candidate preservation is correct. The new diagnosis is false.

Preserve partial results and carry an explicit optimizer error into flags and attempt reasons. The closed vocabulary has no error value, so distinguish exceptions with a separate field and suppress the normal cap message. Test an exception after a successful round.

## 8. MED — Both tests miss a regression that re-enables stall after a good round

`tests/test_stabilise_tail.py:177–179,425`

    plan = [{"wfe": 1.0, "edge": BAD_EDGE}] * 2 + [
        {"wfe": 1.0 + 0.1 * i, "edge": OK_EDGE} for i in range(1, 60)
    ]
    ...
    plan = FROZEN * 1 + [{"wfe": 1.0, "edge": OK_EDGE}] * 90

Both plans stay buildable after first success. A stall guard checking only the newest candidate passes these tests. One good round followed by five unbuildable rounds with worsening WFE or falling totals would then stall before a later better pick. Add that sequence to both tests and assert the later round runs. Also isolate the strict shortfall threshold with a small improvement leaving the failed count unchanged. The current fewer-limit examples change both quantities.

## Checks and limits

- Both counters compare round one with the initial candidate, reset on progress and stop on miss five. The WFE and signed total comparisons, scaled limits, non-finite WFE shortfall and failed-count arms match the briefs. No counter off-by-one found. The pick remains the lowest-WFE buildable design seen. Task convergence retains absolute relative change and the polished-only gate. Stalled and unbuildable cap attempts use the same rejection and redraw path with distinct reason text. The archive lacks the trainer writer, so persistence to `failures.json` was checked only through the attempts passed to `TaskStartFailed`.
- The monotonic override, six-hour default, candidate retention and 900-second round guard are intact. Dedup skips failed loads, prefers alias targets with lexical tie-breaking, resets per call and excludes skipped rows from JSONL. The alias copy uses `shutil.copyfile`. Indexed gathering restores order before reinsertion. Ordinary row exceptions are caught inside the worker. The report remains a list. No ordering defect found by inspection. The serial and parallel tests compare two new paths, so a shared change to legacy output could pass both.
- The existing settle test at `tests/test_stabilise_settle_scale_dedup.py:167–169` now asserts `assert s.calls == 4 and info["settled"]` instead of six. The old frozen sequence must now stall at five. The shorter fixture is justified, though first success on round five would cover the boundary better. The status assertion gained fields. The task-start fixture gained measurements without relaxing convergence assertions.
- Attempted from `gym/` with bytecode disabled, offscreen Qt, Agg and CUDA hidden, using `PYTHONPATH=src nice /media/linuxmachine/SSDVolume1/optivibe-gym/.venv/bin/python -m pytest tests/test_stabilise_tail.py -q -p no:cacheprovider --basetemp=/tmp/claude-1000/s/431763371640/scratchpad/audit-f9e3a1a8/bt`. **Zero tests ran**. The read-only sandbox had no writable temporary directory and approval failed. Disabling capture exposed Numba cache and then Matplotlib cache failures. No mutation runs or full-suite results claimed. In-memory probes used the archived loop with fake scoring and the real loader with an equivalent repr hash. `sha256sum --quiet -c ../gym.sha256` from `gym/` reported no mismatches.

**Verdict — Request changes before relying on per-lens timing, timeout summaries or the polished-only stop gate.**
