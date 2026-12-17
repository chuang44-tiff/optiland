# Brief: stabilise tail — no-progress stop, time backstop, dedup, per-lens timing (owner 12-17)

Owner decisions (direct, 2026-12-17), from the timing evidence in the session
scratchpad (`timing/A-static.md`, `B-profile.md`, `C-history.md`,
`T-threads.md`, `replay/`):

- No short wall-clock cap. A replay on run7's per-round records estimated that a
  30-min per-lens cap would lose about 15 kept lenses outright; 120 min would
  still lose about 7.
- Stop a lens that is **unbuildable and no longer improving**.
- A large per-lens time **backstop** (6 h) that keeps the best result so far and flags the row.
- Keep the 500-cycle cap. Stabilise is run with `--max-cycles 500`; the default does not change.
- **Dedup** identical designs before stabilising.
- **Per-lens timing** in the report, and a **progress line** as each lens finishes.
- Run with about 20 jobs. That is a CLI setting; there is no code change for it.
- Optiland trace threads were measured with no speed-up. Out of scope.

Files in scope: `gym/src/optivibe_gym/stabilise.py`, `gym/src/optivibe_gym/task_start.py`,
and new tests under `gym/tests/`. Nothing else. Do not change optiland, the
trainer, scoring, or any public signature's meaning. New keyword arguments must
have defaults that keep today's behaviour wherever this brief does not change it.

## 1. No-progress stop (stabilise `_optimize_to_buildable`)

Today the loop only ends on settle, which requires a buildable candidate, on the
cycle cap, or on a hang. An unbuildable lens therefore always runs to the cap. In
run7, all 10 unbuildable rows ran the full 500 cycles.

Add a constant `STAB_STALL_ROUNDS = 5`.

While **no** candidate in `cands[1:]` is buildable, compare each new round with
the previous round. It counts as **progress** if any of these holds:

1. **WFE improved:** the new WFE is finite, and either the previous WFE was
   non-finite, or `(prev - new) / max(prev, STAB_REL_FLOOR) > STAB_SETTLE_TOL`.
2. **The shortfall shrank by more than 1e-4 mm.** The shortfall is a new helper,
   `_shortfall(cand, ...)`, which takes the same arguments as `_violation`.
   - It sums the same EFL, edge-glass, edge-air, centre-glass and centre-air
     terms as `_violation`.
   - It does **not** return `inf` just because the WFE is non-finite.
   - It returns `inf` only when an edge of a kind the lens has is non-finite, or
     when `efl_rel` is non-finite.

   Why this matters: in the replay, a lens with untraceable WFE but moving edges
   (US10754169-ex1, later kept) was stopped wrongly when that case read as
   "no progress".
3. **Fewer limits fail:** `len(failed_limits(new)) < len(failed_limits(prev))`.

After `STAB_STALL_ROUNDS` consecutive non-progress rounds, end the loop. A
progress round resets the count. Once any candidate is buildable, only the
existing settle rule applies; the stall count no longer matters. The pick does
not change: it is still the lowest-WFE buildable candidate.

The returned status dict gains `"stop": one of "settled" | "stalled" | "cap" | "hang" | "time"`,
plus `"stall_rounds": STAB_STALL_ROUNDS`. Keep all existing keys.

Replay evidence on run7, with exactly these semantics at N = 5:
- 5 dropped lenses stop early (JP5542010-ex1, US11703666-ex1, US4381888-ex3,
  US7209300-ex1, JP6665615-ex3);
- **0** kept lenses change their pick;
- at N = 2 or 3, the kept lens US10754169-ex1 is lost. That is why the value is 5.

## 2. Same stop for task-start polish (`task_start.py` polish loop)

The task-start loop has the same gate: `converged` needs a buildable round. Apply
the same stall rule while no polished round is buildable:

- add the constant `POLISH_STALL_ROUNDS = 5`;
- reuse the stabilise helper semantics, using that loop's WFE or total, whichever
  `_settled`-style comparison it already uses for progress (1);
- return `"stop"` with the same vocabulary, except "time", which is stabilise only.

Do not change the converge rule or the cap (POLISH_MAX_CYCLES stays 500).

## 3. Per-lens time backstop (stabilise only)

Add `STAB_LENS_MAX_S = 6 * 3600`. It is checked **between rounds** with
`time.monotonic()` measured from the start of `_optimize_to_buildable`. Once
elapsed time is at least the backstop, stop with `stop = "time"`. Keep the
candidates found so far; the pick and the keep decision are unchanged.

- No signals.
- The per-round 15-min hang guard stays as it is.
- Make the backstop overridable through a keyword argument, so tests can pass a
  tiny value or a fake clock.

## 4. Per-lens timing and progress line

- **In each row's report:**
  - `wall_s`: the whole `stabilise_row` time, including the stop scan, refocus and MTF gate;
  - `polish_s`: the time inside `_optimize_to_buildable`;
  - `cycles`;
  - `s_per_cycle`: `polish_s / cycles`, or None when cycles is 0;
  - `stop`.
- **Error rows** from `_work` still carry `wall_s`.
- **Progress line:** `stabilise_dir` prints one line per finished lens, as it
  finishes. Switch `pool.map` to `pool.imap_unordered(..., chunksize=1)`, then put
  the reports back in input order before writing.
  - Format: `[k/N] <id> KEEP|DROP <wall_s>s <cycles>cyc <stop> <reason>`, flushed.
  - Output files and `stabilise_report.json` must be byte-for-byte the same as
    `pool.map`'s apart from the new fields: same order, same content.

## 5. Dedup before stabilising (`stabilise_dir`)

Before dispatching work, build each row's printed design. Key it with
`task_start.reference_sha256(row_to_design(row).design)`.

**First check** whether that `repr` contains the row id or patent number. If it
does, key on a copy with those cleared, so that two rows differing only in id
match. Test this.

Rows that fail to build are not deduplicated; they go through as today.

For each group with the same key, **one canonical row** is stabilised:
- **With aliases:** if `--aliases FILE` is given (a JSON mapping from publication
  number to granted number, the existing `patent_aliases.json` format), prefer the
  row whose patent number is an alias **target**, the granted number.
  - The patent number is the id prefix before `-ex`.
- **Otherwise:** pick the lexicographically smallest id.

Every other row in the group is not stabilised. Its report is
`{"id", "kept": False, "reason": "duplicate of <canonical id>", "duplicate_of": <id>}`,
with `wall_s` = 0, and it is not written to the output files.

Print a summary line: `dedup: <n> duplicate rows skipped`.

**Scope:** dedup applies within one `stabilise_dir` call (its whole input dir),
not across calls.

## Tests (`gym/tests/test_stabilise_tail.py`; parametrize where it fits)

Use fakes: monkeypatch `scoring.optimize` and `_candidate` to replay scripted
per-round candidates, as the existing settle tests do. No real optimization.

1. **Stall:**
   - unbuildable and frozen: stops after exactly 5 rounds, `stop == "stalled"`;
   - with progress every 4th round: never stalls and runs to the cap;
   - once buildable, the stall rule never fires and settle governs.
2. **Shortfall while WFE is non-finite:** edges improving with `wfe = inf` counts
   as progress. This is the US10754169-ex1 shape.
3. **Fewer failed limits** counts as progress.
4. **Backstop:** with a fake clock past the limit, the loop stops after the
   current round with `stop == "time"`, keeps the candidates, and the pick is
   unchanged.
5. **Task-start:** the same stall behaviour on its loop, and its converge rule is
   unchanged (an existing test still passes untouched).
6. **Timing fields** are present and sane: `s_per_cycle * cycles ≈ polish_s`, and
   `wall_s >= polish_s`.
7. **Progress lines:**
   - one per row;
   - with `jobs > 1` and unordered completion, the outputs equal the
     `jobs == 1` outputs except the timing fields. Use tiny fake rows.
8. **Dedup:**
   - two rows identical except id produce one stabilised and one
     `duplicate of`;
   - a row differing in one radius is not a duplicate;
   - with `--aliases`, the granted id is canonical even when it sorts later;
   - a row that fails to build is not dropped by dedup;
   - scope: one duplicate inside one call is caught, and the same design in a
     separate call is not.

Every new guard needs a mutation that turns its test RED:
- stall count off;
- stall applied after buildable;
- shortfall masked by non-finite WFE;
- backstop off;
- dedup off;
- dedup keyed on id;
- alias preference off;
- progress order not restored.

## Done when

- `uv run ruff check gym/` and `ruff format --check gym/` are clean.
- The full gym test suite passes, with `nice`, ≤ 8 workers,
  `QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg` and `CUDA_VISIBLE_DEVICES=` empty.
- The report lists:
  - the commands run and their exact pass counts;
  - each mutation and its RED test.
- One commit per logical step is fine, on branch `optivibe-gym`. Stage only the
  files in scope. Never `git add -A`, and never stage `trainer/`.
