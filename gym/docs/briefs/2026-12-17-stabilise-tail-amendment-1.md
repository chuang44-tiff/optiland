# Amendment 1 to the stabilise-tail brief (2026-12-17-stabilise-tail-brief.md)

From llmtrainer's review. None of it is blocking, and all of it is in scope. It
refines items the owner already approved.

## A1. One public dedup key (refines brief §5)

Add a public helper to `stabilise.py`, with a type hint and a Google docstring:

```python
def design_key(row: dict[str, Any]) -> str | None:
    """sha256 dedup key of a row's printed design; None if the row does not build."""
```

- **Construction:** the key is `task_start.reference_sha256` of the printed
  design, with the row id and patent number cleared, as brief §5 describes.
- **Single source:** `stabilise_dir` uses this helper and nothing else. The
  trainer will import it.
- **Tests on `design_key` itself:**
  - two rows differing only in id or patent number give equal keys;
  - a one-radius change gives a different key;
  - a row that does not build gives None.

## A2. Stalled task starts take the cap path (refines brief §2)

A task start that ends with `stop == "stalled"` must take exactly the path a
cap-hit start takes today: the same failed slot or redraw, just sooner.

- Put the `stop` value into the failure reason that reaches `failures.json`, so a
  stalled failure can be told apart from a cap failure.
- **Test:** a scripted stalled start and a scripted cap-hit start land on the
  same path. Only the `stop` text in the reason differs.

## A3. List time-backstop rows (refines brief §3)

The stabilise report summary, both the printed summary and
`stabilise_report.json`'s summary, lists the ids whose `stop == "time"`.

- **Why:** the backstop is wall-clock, so those rows can differ between runs.
  The stall rule is round-based and deterministic.
- **Where:** if the report has no summary object today, add the list as a
  printed line plus a top-level key in a way that does not break existing
  readers. Check how `stabilise_report.json` is read in `gym/` and `trainer/`
  (grep for it) before changing its shape. If it is a bare list that readers
  iterate, do not wrap it; write `stabilise_summary.json` beside it instead.

## A4. Ship the alias file with the output (refines brief §5)

When `--aliases FILE` is given, `stabilise_dir` copies that file verbatim into
`<out_dir>/patent_aliases.json`.

**Test:** the output file is byte-equal to the input file.
