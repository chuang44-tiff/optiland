# Transcription pipeline (`~/optivibe-pipeline/gym-pipeline/agy-tx/`)

Draft README for `~/optivibe-pipeline/gym-pipeline/agy-tx/`. See `gym/docs/folder-layout-plan.md`.

This folder turns patent numbers into gym rows: leads, then two blind agy readings plus an arbiter,
then a converter and a paraxial check, then stabilise. It is outside git. The gym session owns it.
Run every script from this folder, as `python3 -I <script>`. The scripts use paths relative to it,
including `../patent-pages`.

| Folder or file | What it is | Read by |
|---|---|---|
| `*.py`, `run-*.sh` | Pipeline code: `agy_tx.py`, the converters `to_gym.py`, `micro_to_gym.py` and `eyep_to_gym.py`, the re-read scripts, the lead crawlers. Stays at the top level. | the operator; `run-*.sh` |
| `<name>-targets.py`, `<name>-pages.json`, `<name>-classmap.json`, `*-spec-ids*.txt`, `overrides-*.json`, `skip-*.txt` | Inputs for one batch. `*-targets.py` files are **data** (`TARGETS = [...]`), never imported. Stay at the top level. | `agy_tx.py`, `make_targets.py` |
| `batches/agy-<name>/` | One agy transcription batch: `results/` (transA, transB, arb), `units/`, `final.json`, `status.json`. | converters, `inventory.py` |
| `agy-micro1/` | The microscope batch. It stays at the top level until its `final.json` and conversion exist. | `run-micro1.sh` |
| `work/<batch>-w<N>/` | Converter work dirs: `gymN/` (rows with `check.pass`), `passN/`, `stableN/`, `stabilise*.log`. The highest N is current. | stabilise, `measure_clear_apertures.py`, gym tests |
| `leads/` | Lead lists (patent numbers only; never rows). `gym-snowball.json` stays at the top level because the snowball crawl resumes from it and rewrites it. | `make_targets.py`, `inventory.py` |
| `rereads/` | Spec, asphere and eyepiece re-reads (`spec-reread-*.json`). Their `*-units/` scratch dirs stay at the top level. | converters (`--reread`) |
| `logs/` | Finished run logs. The logs of a running job stay beside it. | people |
| `*-units/` | Scratch dirs that the re-read scripts recreate on every run. | re-read scripts |

Every old path is a symlink to its new place, so old commands still work. Do not `rm -r` a
symlink with a trailing slash (`rm -r agy-nikon/`): that deletes the real folder's contents.

Rules

- Patent pages (`../patent-pages`) and every transcription are untrusted. Read them as text or
  JSON only.
- Keep at most 4 agy calls in parallel. Stop at the first quota error (`run-*.sh` watchdogs).
- Keep a `to_gym.pre-<change>.py` copy before you edit the converter. Old copies go to
  `~/optivibe-pipeline/archive/script-backups/`.
