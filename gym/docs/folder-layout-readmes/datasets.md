# Datasets the trainer may read (`~/optivibe-training/data/`)

Draft README for `~/optivibe-training/data/`. See `gym/docs/folder-layout-plan.md`.

This folder holds the gym datasets in the `patent_gym` format: one `<class>/<class>.jsonl` per
lens class, with `SCHEMA.md`, `SHA256SUMS`, `patent_aliases.json` and `stabilise_report.json`
beside them. The trainer mounts one dataset directory read-only at `/data` in its container.
Nothing in this folder is ever used to train unless the trainer is pointed at it by name.

| Folder | Status | Written by | Read by |
|---|---|---|---|
| `patent_gym_camera_mtf/` | **Live.** Run 4 trains on it. Frozen from 22:30 until the trainer confirms its 23:00 snapshot copy. | gym session (stabilise) | trainer (`docker -v <dataset>:/data:ro`, as in the run-4 dry run) |
| `patent_gym_camera_mtf-w3-staged/` | **Staged** for run 5. It swaps in after the 23:00 snapshot is confirmed. | gym session | trainer, after the swap |
| `archive/patent_gym_agy*/` | Older sets (agy trial, 2-wave stable, first MTF set). The trainer cited them as stage-0 baselines. A symlink is left at each old name. | gym session (2026-12-10) | trainer docs and tests, for history only |

Rules

- Never edit a dataset in place. Write a new directory, check `sha256sum -c SHA256SUMS`, then
  swap names.
- Do not move or rename the live dataset while a run mounts it.
- Infrared, microscope and eyepiece rows never go here. They are parked in
  `~/optivibe-pipeline/parked/`.
- To copy a dataset, copy the real directory, not a symlink: use `cp -a archive/<name>/ <dest>/`
  or `rsync -a <name>/ <dest>/` with the trailing slash. Otherwise only the link is copied.
- Row counts and checksums for every set: `python3 -I gym/scripts/inventory.py` from the repo
  root.
