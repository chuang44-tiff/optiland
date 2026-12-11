# Drafts (`~/optivibe-pipeline/drafts/`)

Draft README for `~/optivibe-pipeline/drafts/`. See `gym/docs/folder-layout-plan.md`.

These are patches and notes that have **not** been applied. A draft is a proposal: it changes
nothing until someone applies it in the repo through the normal review. Backups of things that
were applied go to `~/optivibe-pipeline/archive/`, not here.

| File | What it is | Referenced by |
|---|---|---|
| `clear_apertures_draft.patch` | Round-1 draft gym patch for clear apertures and vignetting (run 5). | `gym/docs/briefs/2026-12-11-clear-apertures-build-brief.md` |

Rules

- This folder does not move (the clear-aperture brief cites it by path).
- Name drafts `<topic>_draft.<ext>`. When a draft is applied or dropped, move it to
  `~/optivibe-pipeline/archive/` and leave a symlink.
- A draft is not reviewed code. Never apply one without the owner's go.
