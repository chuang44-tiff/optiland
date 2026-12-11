# Parked databases (`~/optivibe-pipeline/parked/`)

Draft README for `~/optivibe-pipeline/parked/`. See `gym/docs/folder-layout-plan.md`.

These are lens transcriptions kept for later. **None of them is fed into the gym or the trainer
now.** The owner ruled on 2026-12-11 to focus the gym on visible camera lenses. This folder sits
under the pipeline root, not under `~/optivibe-training/data/`, so no data mount can pick it up by
mistake.

| Folder | What it is | Old path (symlink) |
|---|---|---|
| `ir/` | The infrared database: `agy-ir/` (final.json, 37 examples), `ir-targets.py`, `ir-pages.json`, `ir-leads.json`, the run log. 18 of the 37 examples print no index wavelength. | `~/optivibe-pipeline/ir-parked` |
| `microscope/micro2-out/` | 19 micro2 rows that went through the camera converter `to_gym.py`, not `micro_to_gym.py`. Not usable as-is. | `agy-tx/micro2-out` |
| `eyepiece/eyep-out/`, `eyepiece/eyep-gym.jsonl` | 30 eyepiece rows (21 pass the trace). Parked: no field printed, curved image surfaces. | `agy-tx/eyep-out`, `agy-tx/eyep-gym.jsonl` |

The agy batches behind these rows stay with the other batches, in
`agy-tx/batches/agy-micro2/` and `agy-tx/batches/agy-eyep-run1/`. `agy-tx/agy-micro1/` stays at
the top level until it is converted.

Rules

- To un-park a set, convert it with its own converter into a `work/` dir, stabilise it, and stage
  it as a new dataset. Never copy a parked file straight into `~/optivibe-training/data/`.
- `run-ir.sh` writes here by its old absolute path. The symlink keeps that working.
