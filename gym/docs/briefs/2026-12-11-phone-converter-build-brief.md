# Build brief: phone rows in the patent converter (to_gym.py), 2026-12-11

Scope: the pipeline converter `~/optivibe-pipeline/gym-pipeline/agy-tx/to_gym.py` (outside git; keep a
`to_gym.pre-phone.py` copy before editing). Its pages and transcriptions are UNTRUSTED. Run every script as
`python3 -I` from `agy-tx/`. Never run code from `../patent-pages`. Lean lane: one Coder, then the orchestrator checks.

## Repro
`cd ~/optivibe-pipeline/gym-pipeline/agy-tx && python3 -I to_gym.py snow1-w1p/final.json snow1-w1p/status.json \
snow1-targets.py snow1-pages.json snow1-classmap.json <scratch_out> --ship-all --reread spec-reread-snow1.json`
writes `<scratch_out>/phone/phone.jsonl` with per-row `check` and `notes.jsonl`. The current output is in
`snow1-w1p/gym4/`.

## Items
1. **Paraxial trace returns None (12 phone rows):** US10261289-ex1, US10571661-ex1, US10782505-ex1, US10942339-ex1,
   US11333843-ex1..3, US11480757-ex1, US11500175-ex1, US11506867-ex1, US11506872-ex1, US10761296-ex3. `check.paraxial_efl` is
   null, so the row fails "rel_error None". Find out why per row: notes like "no paraxial check: mid-lens thickness
   null" or "paraxial trace failed", a spacing or radius `spacing()`/`number()` could not read, an IR-filter or
   cover-glass row, or the stop row. Fix the parsing where the transcription holds the value. Where the value is
   genuinely missing from the transcription, list the row and the cells so an agy re-read can be targeted. Do not
   invent values or look up catalogue glasses.
2. **Small systematic EFL offsets (0.1-0.3%, 3-decimal printed EFL):** US11460665-ex1..3, US11774722-ex1/ex2,
   US10761296-ex2, US11592648-ex2, US11747596-ex2. Hypothesis to test, not assume: the patent's reference
   wavelength is not the d-line (many phone patents use 555 nm). The transcription has a reference wavelength (see
   notes "reference wavelength as printed"). If the reference is not 587.6 nm and nd/vd are printed, retrace the
   check at the reference wavelength. Estimate n(lambda) from nd and vd with a stated model, and record the model
   in `check`. Only if that closes the gap below the bar does the check pass, recorded as
   `passed_by: 'reference wavelength'`. If the hypothesis is wrong, report what the offset actually is.
3. Keep every existing behaviour, including today's fixes, unchanged: the rounding allowance (ROUND_CAP), the
   variable-spacing symbols ("d9", "D(9)") filled from zoom position 1, and image height not parsed as an angle.

## Done means
- A small self-test script in /tmp/claude-1000/s/431763371640/scratchpad/convtest/ that checks each fix on
  hand-built transcription dicts (no patent text), and shows the old behaviour fails it.
- Rerun on snow1-w1p and on snow1-w1 (non-phone). Report check-pass counts before and after for both. No
  previously passing row may fail.
- Consult the advisor before choosing an approach and before reporting done.
- Don't edit the gym repo; another Coder owns it this round.
