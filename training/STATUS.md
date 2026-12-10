# Status (2026-12-10)

## Built

Gym (`gym/`):
- `5141ddd4` - patent loader, table parser, scorer.
- `affa1dff` - episode env, edit-list rounds, fix-mode breakage.
- `715a5781` - reward-leak fixes, EFL held during optimization.

Trainer (`trainer/`):
- `22c8c6c0` - token-exact multi-turn GRPO episodes, TRL rollout_func glue.
- `57152c17` - worker-process env pool; wired to `optivibe_gym.Env`.
- `93666d5a` - real-gym pool test: the reference table must score near the top.

## Tests

- Gym: 35 passing (34 plus 1 data-dependent skip in a fresh venv), on numpy 2.3.5 and 2.5.5.
- Trainer: `test_episode.py`, `test_pool.py` (includes a slow real-gym test asserting the reference table scores > 0.85), `test_grpo_cpu.py` (slow, tiny CPU model).
- Trainer: 7 tests passing, as reported by the training session after its pool and docstring fixes.

## Data

- Patent JSONL, one row per embodiment, one folder per lens class (17 classes incl. zoom).
- Pilot: 11 microscope rows (7 dry, 3 immersion, 1 tube lens). All load; printed EFL matches to <= 9e-4.
- Gaps: no stop stated, no semi-diameters, no wavelengths, conjugate unclear on some rows. 3 rows look wrong (15-47 waves).

## Not built

- Stabilise CLI.
- Sensitivity term (low weight).
- Track and clearance gates.
- Per-class wavelength defaults.
- Difficulty sampler (trainer side, proposed).
- vLLM generator and GPU smoke script (trainer side, in progress).
- Training entry script and production config (trainer side).

## Open questions

- Pilot rows: the 11 Claude-transcribed rows were removed. Gym rows may come only from local-model transcriptions (owner). The data test is skipped until a local-model pilot is set via PATENT_GYM_DATA.
- Gate tolerances.
- Sensitivity perturbation sizes.
- When to enable the rationale term.
- Design/fix mix.
- Number of GRPO steps and model/LoRA settings for the real run: not stated in the inputs.

## Blockers for the first meaningful smoke run

1. Stabilise pass: needs agy's stop file; CLI not written.
2. agy filling `phrases.json`: until then the model is never told the table format.
