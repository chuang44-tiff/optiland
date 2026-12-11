# Build brief: sample tasks by patent, not by row (2026-12-11)

Owner approved (2026-12-11). The gym session reports that up to 10 rows come from the same patent and are
near-duplicates, so `task_keys` in `trainer/scripts/smoke_grpo.py` (`rng.choice(rows)`) overweights a few patents.
Patent id = the part of the row id before `-exN` (e.g. `US8422143-ex1` -> `US8422143`). Row ids without `-ex`
are their own patent.

## Spec
1. `task_keys` draws a patent uniformly (`rng.choice` over the sorted unique patent ids), then a row uniformly
   within that patent. Same `rng` seeding, deterministic for a given seed and data dir. Key format unchanged.
2. Put the patent-id function where both the trainer and a later held-out split can use it (a small helper in
   smoke_grpo.py is fine). Do NOT add a held-out split now (owner: tonight skips it).
3. Print one line at startup: `tasks: N rows, P patents, families {...}` so the run log shows the pool.

## Tests (CPU, dev image)
- A unit test with a synthetic pool (one patent with 10 rows, four with 1 row each): over many draws the 10-row
  patent's share is about 1/5, not 10/14 (state the bound used).
- Determinism: same seed and data -> same keys.
- A dry run (`--dry --env gym`) on `/data` = `~/optivibe-training/data/patent_gym_agy_mtf` (10 rows, families incl.
  `singlet-doublet`, mounted read-only) completes 1 step, proving the loader handles the new families.
- Mutation: revert to `rng.choice(rows)`, show the share test red; restore by sha256 snapshot.

Test command base (dev image): docker run --rm --user $(id -u):$(id -g) -e HOME=/tmp -e QWEN_TOKENIZER=/models/Qwen3.8-27B
-v /media/linuxmachine/SSDVolume1/models:/models:ro -v /media/linuxmachine/SSDVolume1/optivibe-gym/trainer:/trainer:ro
optivibe-rl:dev python3 -m pytest /trainer/tests/... -p no:cacheprovider -q (see tests/test_step_checkpoint.py for how
the dry run is invoked; add a data mount for the gym dry run).

## Rules
CPU only; no GPU. Do not commit or push. Report diff, exact test output, mutation result.
Consult the advisor before choosing the approach and before reporting done.
