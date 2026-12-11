# Archive (`~/optivibe-pipeline/archive/`)

Draft README for `~/optivibe-pipeline/archive/`. See `gym/docs/folder-layout-plan.md`.

These are superseded copies and backups. They are kept, not deleted, so any older result can be
traced. Nothing here is read by a running job. Every item has a symlink at its old path until the
symlinks are retired.

| Folder | What it is |
|---|---|
| `handover-patent_gym-2026-12-10/` | The 17-row `patent_gym/` from the pipeline handover (2026-12-10), with its held rows and hash lists. The trainer copy, `~/optivibe-training/data/patent_gym_agy`, differs only in `triplet/`. |
| `dataset-backups/camera_mtf-w1-backup/`, `camera_mtf-w1b-backup/` | Copies of the live dataset made during the wave-1 merges (2026-12-11, 09:22 and 09:26). The live set was rewritten at 09:31, and they differ from it. |
| `converter-out/gym-out-g1/`, `gym-out-g2/` | Converter outputs from 2026-12-10, superseded by `patent_gym_agy`. |
| `script-backups/` | `to_gym.pre-*.py` (a copy before each converter fix), `snowball.orig.py`, `snowball.pre-mv.py`. |
| `leads-backups/` | `gym-snowball.before-1258.json`, `gym-snowball.pre-ir.json`: snapshots of the snowball lead list. |
| `phrases/phrases-run1..4/` | The 2026-12-10 phrases job (prompts, outputs, facts). |

Rules

- Add, never edit. To restore an item, copy it out. Do not move it back over a live path.
- Deleting anything here is an owner decision.
