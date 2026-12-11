# Folder layout plan for the training stack (plan only)

Status: **proposal, 2026-12-11.** Nothing has been moved. This doc goes with
`gym/scripts/apply-folder-layout.sh`, which is a dry run by default. The README drafts for each
root are in `gym/docs/folder-layout-readmes/`. The starting point is `gym/docs/data-inventory.md`,
regenerated at 15:52. The counts there are unchanged, except that micro1 has since finished its
agy pass (15:53:57), with no `final.json` yet.

Shorthand: `agy-tx/` = `~/optivibe-pipeline/gym-pipeline/agy-tx/`, `ckpt/` =
`/media/<user>/Dataset1/optivibe-ckpt/`, `memory/` = the gym session's
`~/.claude/projects/<repo>/memory/`.

## 1. Proposed layout

Four roots, plus the repo and the trainer's own folders, which do not change. **Bold** = new
folder. Every moved path keeps a relative symlink at its old place.

```
~/optivibe-training/data/                 DATASETS the trainer may read (trainer mounts one dir at /data:ro)
├── patent_gym_camera_mtf/                LIVE, run 4. Not moved.
├── patent_gym_camera_mtf-w3-staged/      STAGED, run 5. Not moved (the swap is separate, below).
└── archive/                              (opt-in phase "datasets", after run 4 ends)
    ├── patent_gym_agy/                   older: agy trial set, 17 rows
    ├── patent_gym_agy_mtf/               older: first MTF set, 10 rows
    └── patent_gym_agy_stable/            older: 2-wave stable set, 5 rows (stage-0 baseline)

~/optivibe-pipeline/
├── gym-pipeline/
│   ├── patent-pages/                     untrusted cached pages. Never opened, never moved.
│   ├── kb-seed-transcribe-camera/        camera seed targets (HANDOVER.md cites ../kb-seed-...). Not moved.
│   ├── HANDOVER.md                       not moved
│   └── agy-tx/                           PIPELINE: code, batch inputs, and outputs (stays put: scripts use ../patent-pages)
│       ├── *.py, run-*.sh                code. Not moved.
│       ├── <name>-targets.py/-pages.json/-classmap.json, *-spec-ids*.txt, overrides-*, skip-*   inputs. Not moved.
│       ├── agy-micro1/ (+ its logs)      microscope batch: agy pass done 15:53, not yet converted. Not moved now.
│       ├── gym-snowball.json             crawl state, rewritten by snowball.py. Not moved.
│       ├── *-units/, __pycache__/        re-read scratch. Not moved.
│       ├── batches/                      agy-camera-run1, agy-eyep-run1, agy-gym-run1, agy-micro2,
│       │                                 agy-nikon, agy-recheck-US4241983, agy-snow1
│       ├── work/                         snow1-w1, snow1-w1p, snow1-w3, nikon-w1
│       ├── leads/                        nikon-leads.json, leads-nikon-cameragossip.md, gym-leads.json, gym-leads2.json
│       ├── rereads/                      spec-reread-*.json (6), asph-reread-*.json (2), eyep-reread2.json,
│       │                                 reread-targets-2026-12-11.md
│       └── logs/                         (opt-in phase "logs") 28 finished-run logs
├── parked/                               PARKED: never fed into the gym
│   ├── ir/                               was ~/optivibe-pipeline/ir-parked
│   ├── microscope/micro2-out/            was agy-tx/micro2-out
│   └── eyepiece/                         eyep-out/, eyep-gym.jsonl (were in agy-tx/)
├── drafts/                               DRAFTS: unapplied patches. Not moved.
└── archive/                              ARCHIVE: superseded copies and backups
    ├── handover-patent_gym-2026-12-10/   was ~/optivibe-pipeline/patent_gym
    ├── phrases/phrases-run1..4/          were ~/optivibe-pipeline/phrases-run1..4
    ├── dataset-backups/                  camera_mtf-w1-backup/, camera_mtf-w1b-backup/ (were in agy-tx/)
    ├── converter-out/                    gym-out-g1/, gym-out-g2/ (were in agy-tx/)
    ├── script-backups/                   to_gym.pre-*.py (5), snowball.orig.py, snowball.pre-mv.py
    └── leads-backups/                    gym-snowball.before-1258.json, gym-snowball.pre-ir.json
```

What each root is and who reads it:

| Root | What it is | Written by | Read by | README draft |
|---|---|---|---|---|
| `~/optivibe-training/data/` | Trainable datasets in `patent_gym` format | gym session | trainer (`docker -v <dataset>:/data:ro`), gym scripts, `inventory.py` | `folder-layout-readmes/datasets.md` |
| `agy-tx/` | The transcription pipeline and its outputs | gym session (agy, converters, stabilise) | gym session, gym scripts and tests, `inventory.py` | `folder-layout-readmes/pipeline.md` |
| `~/optivibe-pipeline/parked/` | IR, microscope and eyepiece sets kept for later | gym session | nobody now (`run-ir.sh` writes through the old path) | `folder-layout-readmes/parked.md` |
| `~/optivibe-pipeline/archive/` | Superseded copies and backups | this script only | people, for provenance | `folder-layout-readmes/archive.md` |
| `~/optivibe-pipeline/drafts/` | Unapplied patches | gym session | the coder of the matching brief | `folder-layout-readmes/drafts.md` |

In the repo, nothing moves. `gym/docs/` keeps its layout: `briefs/` (build briefs), `results/`
(measurements), `artifacts/` (HTML/PDF explainers) and `data-inventory.md`. `training/` holds the
stack-level plan, status and decisions. `trainer/` belongs to the llmtrainer session.

**Deviation from the suggested shape.** The suggestion put parked-IR and microscope under the
datasets root. This plan puts them under `~/optivibe-pipeline/parked/` instead. Anything under
`~/optivibe-training/data/` is one `-v` away from a training run, and the owner ruled that IR is
never fed into the gym now. The microscope rows that exist (`micro2-out`) came through the wrong
converter, so they are not a dataset yet. Owner to confirm (section 6).

**Counts.** The default phases (`parked`, `pipeline`, `archive`) move **47** paths. The opt-in
phases add 28 (`logs`) and 3 (`datasets`), for **78** in all. Each move is a same-filesystem `mv -T`
plus one relative symlink.

## 2. Consumer table

Method: one boundary-aware grep per moved path's name over:

- the repo's `gym/`, `trainer/`, `training/` and `scripts/` (this plan and the script excluded);
- every `*.py` and `*.sh` under `~/optivibe-pipeline/` (excluding `patent-pages/`, `results/` and
  `units/`, and the `*-targets.py` data files);
- `gym-pipeline/HANDOVER.md`;
- `memory/*.md`.

The inventory script's glob-based lookups were then added by hand. Kind: **code** reads the path
at run time; **doc** and **mem** are text only. "Protected" means the symlink keeps the reference
working.

### 2a. Phase `parked` (default)

| Old path → new path | References (file:line) | Kind | Protected |
|---|---|---|---|
| `~/optivibe-pipeline/ir-parked` → `parked/ir` | `agy-tx/run-ir.sh:4,5,10` (absolute `$HOME/...ir-parked/...`: log, targets, pages, out dir, watchdog `find .../agy-ir/units`); `gym/scripts/inventory.py:32` (`IR` constant; used at 656-704); `gym/docs/data-inventory.md:24,459`; `memory/gym-status.md:86` | code, doc, mem | yes. `find` starts at `agy-ir/units`, a real dir under the link. |
| `agy-tx/micro2-out` → `parked/microscope/micro2-out` | `gym/scripts/inventory.py:52,509,772,780,784`; `gym/docs/data-inventory.md:60,375,503` | code, doc | yes |
| `agy-tx/eyep-out` → `parked/eyepiece/eyep-out` | `gym-pipeline/HANDOVER.md:65`; `memory/gym-status.md:47` | doc, mem | yes |
| `agy-tx/eyep-gym.jsonl` → `parked/eyepiece/eyep-gym.jsonl` | none found (written by `eyep_to_gym.py` from its `argv[3]`) | - | yes |

### 2b. Phase `pipeline` (default)

| Old path → new path | References (file:line) | Kind | Protected |
|---|---|---|---|
| `agy-tx/agy-camera-run1` → `batches/` | `gym/scripts/inventory.py:422` (`AGY.iterdir()` for `agy-*`; `is_dir()` follows links); `gym/docs/data-inventory.md:288` | code, doc | yes |
| `agy-tx/agy-eyep-run1` → `batches/` | `inventory.py:422`; `data-inventory.md:289`; `HANDOVER.md:64` | code, doc | yes |
| `agy-tx/agy-gym-run1` → `batches/` | `inventory.py:422`; `data-inventory.md:290` | code, doc | yes |
| `agy-tx/agy-micro2` → `batches/` | `inventory.py:422,755,809`; `data-inventory.md:292` | code, doc | yes |
| `agy-tx/agy-nikon` → `batches/` | `agy-tx/run-nikon.sh:5` (out dir for `agy_tx.py`, `os.makedirs(exist_ok=True)`), `:10` (watchdog `find agy-nikon/units`); `inventory.py:422,821,822,832`; `data-inventory.md:293,511`; `memory/gym-status.md:85`. Comment-only: `run-ir.sh:2`, `run-micro1.sh:2`, `run-nikon.sh:2` | code, doc, mem | yes |
| `agy-tx/agy-recheck-US4241983` → `batches/` | `inventory.py:422`; `data-inventory.md:294` | code, doc | yes |
| `agy-tx/agy-snow1` → `batches/` | `agy-tx/run-snow1-arb.sh:5,10` (out dir, watchdog `find agy-snow1/units`), `:2` comment; `inventory.py:422`; `data-inventory.md:295`; `memory/gym-status.md:52,59,66,78` | code, doc, mem | yes |
| `agy-tx/snow1-w1` → `work/` | `inventory.py:48` (`WORK_DIRS`, used at 497-549); `data-inventory.md:22,301`; `gym/docs/briefs/2026-12-11-phone-converter-build-brief.md:34` | code, doc | yes |
| `agy-tx/snow1-w1p` → `work/` | `gym/scripts/measure_clear_apertures.py:50` (`POOL_PATHS`, globbed under `--pipeline`; tested: `Path.glob` works through the link); `inventory.py:49`; `data-inventory.md:321`; `briefs/2026-12-11-phone-converter-build-brief.md:8,11,34` (`cd agy-tx && to_gym.py snow1-w1p/...`); `briefs/2026-12-11-phone-gym-build-brief.md:8,9`; `briefs/2026-12-11-clear-apertures-build-brief.md:61` | code, doc | yes |
| `agy-tx/snow1-w3` → `work/` | `measure_clear_apertures.py:48`; `inventory.py:50,917,933,938`; `data-inventory.md:22,80,341,548,551`; `briefs/2026-12-11-clear-apertures-build-brief.md:8,60`; `memory/gym-status.md:79` | code, doc, mem | yes |
| `agy-tx/nikon-w1` → `work/` | `gym/tests/test_clear_apertures.py:23` (absolute `~/.../agy-tx/nikon-w1/pass2/...`); `measure_clear_apertures.py:49`; `inventory.py:51,917,934,935,937,938`; `data-inventory.md:22,79,80,358,549,551`; `briefs/2026-12-11-clear-apertures-build-brief.md:7,20,60`; `memory/gym-status.md:85` | code, doc, mem | yes |
| `agy-tx/nikon-leads.json` → `leads/` | `inventory.py:576,817`; `data-inventory.md:30,416`; `memory/gym-status.md:84`. Written by `nikon_leads.py` via `open('w')`, which follows links. | code, doc, mem | yes |
| `agy-tx/leads-nikon-cameragossip.md` → `leads/` | `inventory.py:600`; `data-inventory.md:30,426`; `memory/gym-status.md:80` | code, doc, mem | yes |
| `agy-tx/gym-leads.json`, `gym-leads2.json` → `leads/` | none found (written by `leads_search*.py` from an argument) | - | yes |
| `agy-tx/spec-reread-camera.json`, `-gym.json`, `-nikon.json` → `rereads/` | `inventory.py:620` (glob `spec-reread-*.json` matches the links); `data-inventory.md:445,447,448` | code, doc | yes |
| `agy-tx/spec-reread-eyep.json` → `rereads/` | `inventory.py:620`; `data-inventory.md:446`; `HANDOVER.md:69,71` | code, doc | yes |
| `agy-tx/spec-reread-snow1.json` → `rereads/` | `inventory.py:620`; `data-inventory.md:450`; `briefs/2026-12-11-phone-converter-build-brief.md:9` | code, doc | yes |
| `agy-tx/spec-reread-snow1-w3.json` → `rereads/` | `inventory.py:620`; `data-inventory.md:449`; `memory/gym-status.md:79` | code, doc, mem | yes |
| `agy-tx/asph-reread-camera.json`, `asph-reread-gym.json`, `eyep-reread2.json`, `reread-targets-2026-12-11.md` → `rereads/` | none found. The re-read scripts write `OUT` with `open('w')` and put scratch in `dirname(OUT)/*-units`. If someone passes a new `rereads/...` path, a fresh `rereads/*-units/` is created. That is harmless. | - | yes |

### 2c. Phase `archive` (default)

| Old path → new path | References (file:line) | Kind | Protected |
|---|---|---|---|
| `~/optivibe-pipeline/patent_gym` → `archive/handover-patent_gym-2026-12-10` | `HANDOVER.md:4`; `memory/gym-status.md:45`. Other hits are the generic word "patent_gym dir", not this folder: `gym/README.md:9`, `gym/tests/test_loader.py:160`, `gym/src/optivibe_gym/patent_loader.py:329`, `trainer/scripts/smoke_grpo.py:3,137`, `trainer/scripts/eval_stock.py:3`, `trainer/docs/audits/2026-12-11-split-gen/design.md:486`, the `to_gym*.py:1` docstrings. `HANDOVER.md:56` names a different folder (`packages/...`). | doc, mem | yes |
| `~/optivibe-pipeline/phrases-run1` → `archive/phrases/` | `memory/gym-status.md:60` | mem | yes |
| `~/optivibe-pipeline/phrases-run2..4` → `archive/phrases/` | none found | - | yes |
| `agy-tx/camera_mtf-w1-backup`, `camera_mtf-w1b-backup` → `archive/dataset-backups/` | none found | - | yes |
| `agy-tx/gym-out-g1`, `gym-out-g2` → `archive/converter-out/` | none found | - | yes |
| `agy-tx/to_gym.pre-*.py` (5) → `archive/script-backups/` | `inventory.py:639` (glob `to_gym.pre-*.py` matches the links); `data-inventory.md:457`; `memory/gym-status.md:74` (pattern), `:81` (pre-firstnum); `briefs/2026-12-11-phone-converter-build-brief.md:4` (pre-phone) | code, doc, mem | yes |
| `agy-tx/snowball.orig.py`, `snowball.pre-mv.py` → `archive/script-backups/` | none found | - | yes |
| `agy-tx/gym-snowball.before-1258.json`, `gym-snowball.pre-ir.json` → `archive/leads-backups/` | none found | - | yes |

### 2d. Phase `logs` (opt-in)

| Old paths → `agy-tx/logs/` | References | Protected |
|---|---|---|
| `agy-camera-run1.log`, `agy-camera-run1b.log`, `agy-eyep-run1.log`, `agy-gym-run1.log`, `agy-micro2.log`, `agy-nikon-20261211-1437.log`, `agy-snow1.log`, `agy-snow1-arb-20261211-1332.log`, `agy-snow1-arb-20261211-1335.log`, `gym-leads.log`, `gym-leads2.log`, `gym-out.log`, `gym-out3.log`, `gym-out4.log`, `gym-snowball.log`, `nikon-leads.log`, `seeds-ir.log`, `seeds-micro.log`, `snowball-ir.log`, `snowball-linux.log`, `snowball-micro.log`, `snowball-micro2.log`, `snowball-micro3.log`, `snowball-mv.log`, `spec-reread-nikon.log`, `spec-reread-snow1.log`, `spec-reread-snow1-w3.log`, `eyep-reread2.log` (28) | none found by name. `run-*.sh` always write a new timestamped log in the cwd, so new logs land at the top level again. | yes |

### 2e. Phase `datasets` (opt-in)

| Old path → new path | References (file:line) | Kind | Protected |
|---|---|---|---|
| `~/optivibe-training/data/patent_gym_agy` → `data/archive/` | `inventory.py:43` (`DATASETS`); `data-inventory.md:21,173`; `memory/gym-status.md:23` | code, doc, mem | yes |
| `~/optivibe-training/data/patent_gym_agy_mtf` → `data/archive/` | `inventory.py:44`; `data-inventory.md:21,219`; `trainer/tests/test_task_sampling.py:7` (mounted at `/data`; the path comes from env `AGY_MTF_DATA`, line 20); `trainer/docs/audits/2026-12-11-patent-sampling/brief.md:19`; `memory/gym-status.md:39` | code, doc, mem | yes |
| `~/optivibe-training/data/patent_gym_agy_stable` → `data/archive/` | `inventory.py:45`; `data-inventory.md:21,253`; `trainer/docs/audits/2026-12-11-unpadded-scoring/fix-brief.md:24` (a `docker -v $HOME/.../patent_gym_agy_stable:/data:ro` line); `trainer/docs/rl-step-size-and-scaling.md:30`; `trainer/docs/results/stage0-baseline-2026-12-10.md:47`; `memory/gym-status.md:39` | code, doc, mem | yes. Docker resolves a symlinked `-v` source on the host when the container is created. |

### 2f. Trainer references (mapped only; nothing of the trainer's moves)

- **Run-4 image and mounts: the dry run only, the launcher was not found.** The `rl4-dry`
  container is the run-4 dry run (`smoke_grpo.py --dry`, image `optivibe-rl:rl4-b9f5d68f`, up
  since 14:05), not run 4 itself. It bind-mounts:
  - `~/optivibe-training/data/patent_gym_camera_mtf` at `/data` (ro);
  - `ckpt/rl4-20261211-gymcache-70efd85446d4` at `/out/gym-cache` (rw), the gym polish cache;
  - `~/optivibe-training/runs/rl4-dry2-1405` at `/out`;
  - `~/optivibe-training/src-snapshots/<sha>/trainer/scripts` at `/scripts` (ro);
  - the models dir at `/models` (ro);
  - a session scratch dir at `/ckpt`.

  Neither the live dataset nor the gym-cache is in the move list. **Not verified:** the 23:00
  launcher (`rl4.sh`, named in `~/optivibe-training/bin/build-rl4-image.sh:3,35`) is not on disk
  yet, so run 4's real mounts are unknown. The trainer must confirm that run 4 mounts the dataset
  dir itself, as the dry run does, and not the whole `data/` dir. Even if it mounts `data/`, the
  relative links inside `data/` still resolve, and the default phases never touch `data/`. The wrapper
  `~/optivibe-training/bin/grpo-smoke.sh:24,26` mounts `$DATA` at `/data` and `$GYMCACHE` at
  `/out/gym-cache`. `eval-stock.sh:15` mounts `$DATA` at `/data`.
- **Images bake no data path.** `~/optivibe-training/bin/build-rl4-image.sh:9-24` copies only
  `optiland/`, `gym/` and `trainer/` from a `git archive` of one commit. Untracked files (this
  plan, the script) and every data folder stay out of the image.
- **The gym-cache path comes from the trainer's own docs and scripts:**
  `trainer/scripts/smoke_grpo.py:266` and `trainer/scripts/eval_stock.py:68`
  (`<out>/gym-cache`); `trainer/docs/audits/2026-12-11-step-checkpoint/brief.md:30` (`ckpt/<run
  name>/`).
- **Other trainer-owned folders under `~/optivibe-training/`** (`runs/`, `bin/`,
  `src-snapshots/`, `papers/`, `adapters/`, `ckpt/`, `logs/`, `base/`) are cited across
  `trainer/docs/` and are out of scope.
- **Dead default.** `trainer/tests/test_pool.py:14` defaults to
  `~/optivibe-training/data/patent-gym-pilot/patent_gym`, which does not exist. The trainer owns
  it; this plan only maps it.
- `training/DECISIONS.md:15` names `~/optivibe-pipeline/` as the gym-owned pipeline root. That
  stays true.

## 3. Consumers a symlink does NOT protect

Checked against what is on disk and running now:

1. **Copying a moved path as the top argument copies the link, not the data.** This applies to
   `cp -r`/`cp -a`, `rsync -a <path>` without a trailing slash, `tar`, and `docker cp`. Tested:
   `cp -r <link> <dest>/` produced a dangling link. It matters for any backup or snapshot of an
   archived dataset or a moved pipeline folder. The trainer's 23:00 snapshot copies the *live* set,
   which does not move. Copy the real path, or use a trailing slash (`rsync -a <link>/ <dest>/`).
2. **`find <moved path>` finds nothing** under the default `-P` when the start point is the link
   (tested: 0 results). The `run-*.sh` watchdogs start at `agy-X/units`, a real dir under the link,
   so they are safe. Ad-hoc `find agy-nikon ...` commands are not.
3. **Recursive walks from a parent do not enter links.** `Path.rglob` (Python 3.12), `os.walk` and
   `find` all skip them. Moved content still lives under the same root, so it is found once, at
   its new place. `inventory.py:792` (`PIPE.rglob("*.jsonl")`) behaves this way.
4. **Replace-on-write splits a moved file from its link.** `sed -i`, editors that save by rename,
   and `os.replace` turn the link into a separate regular file. The pipeline writers use
   `open(..., 'w')`, which follows links. Only finished outputs move, and `gym-snowball.json`,
   still rewritten by the crawl, stays.
5. **`..` from inside a moved dir resolves physically.** `cd snow1-w3 && python3 ../to_gym.py`
   would break. No brief, memory note or HANDOVER line does this. The only `..` uses are
   `../patent-pages` and `../kb-seed-transcribe-camera` from `agy-tx/`, which does not move.
6. **A container that mounts a *parent* of a link** sees the relative link resolve inside the
   container. The links within `agy-tx/` and within `data/` stay inside their root. The links from
   `agy-tx/` to `parked/` and `archive/` (`../../parked/...`) dangle if only `agy-tx/` is mounted.
   No container does this today.
7. **`rm -r <link>/` with a trailing slash deletes the real folder's contents.** When the links
   are retired, remove them with `rm <link>` (no slash, no `-r`).
8. **A reader that opens a path in the instant between `mv` and `ln`** gets "not found". The
   process guard (no agy_tx.py, stabilise or pytest running) is there for this.
9. **Cosmetic.** After the `datasets` phase, `inventory.py:277` lists `data/archive/` as an
   unknown dataset with 0 rows.

## 4. Not to move, and why

| Path | Why |
|---|---|
| `~/optivibe-training/data/patent_gym_camera_mtf` (live) | The run-4 dry run bind-mounts it now. Run 4 is expected to as well, but its launcher was not found (section 2f). Frozen from 22:30 until the trainer confirms its 23:00 snapshot copy. The script protects it, and it refuses `--apply` if anything under it changed in the last 30 minutes. Run the opt-in `datasets` phase only after run 4 ends (06:00) and the snapshot and swap are confirmed. |
| `~/optivibe-training/data/patent_gym_camera_mtf-w3-staged` | Swaps in for run 5. The swap is a rename that the trainer must confirm, not part of this layout. The script protects it. |
| `trainer/` and the trainer's folders under `~/optivibe-training/` (`runs/`, `bin/`, `src-snapshots/`, `ckpt/`, ...) | Owned by the llmtrainer session. Mapped only. |
| `ckpt/` (gym-cache `rl4-20261211-gymcache-...`) | Mounted read-write by the run-4 container. The script protects it. |
| The repo working tree (`gym/`, `optiland/`, ...) | A coder is editing it now (uncommitted changes in `gym/src`, `gym/tests`, `optiland/`). The script protects it. |
| `agy-tx/agy-micro1/`, `agy-micro1*.log`, `micro1-*` | The running job wrote here until 15:53:57. Its `final.json` and conversion are still to come. Move it to `batches/` in a follow-up. The script protects it. |
| `agy-tx/gym-snowball.json` | Snowball crawl state, rewritten in place (15:26 today). |
| `~/optivibe-pipeline/gym-pipeline/patent-pages/` | Untrusted. Every `run-*.sh` and `agy_tx.py` call reads it as `../patent-pages`. |
| `agy-tx/` code, `*-targets.py`, `*-pages.json`, `*-classmap.json`, spec-id lists, overrides, skip lists, `*-units/` | Every script resolves these relative to the cwd `agy-tx/`. |
| `gym-pipeline/kb-seed-transcribe-camera/`, `HANDOVER.md` | `HANDOVER.md:18-19` points at `../kb-seed-transcribe-camera/` from `agy-tx/`. |
| `~/optivibe-pipeline/drafts/` | Cited by path in `briefs/2026-12-11-clear-apertures-build-brief.md:91`, and the clear-aperture work is live. |

## 5. Stale or duplicate items worth archiving (proposal; nothing is deleted)

In the script's `archive` phase:

- `~/optivibe-pipeline/patent_gym/`: the handover copy of the 17-row set. Every class file
  matches `data/patent_gym_agy` except `triplet/triplet.jsonl` and `triplet/notes.jsonl`, which
  differ. It also has the held rows and per-batch hash lists. Owner: confirm which triplet row is
  the current one before you treat this copy as a pure duplicate.
- `agy-tx/camera_mtf-w1-backup/`, `camera_mtf-w1b-backup/`: copies of the live set made during the
  wave-1 merges (09:22 and 09:26). They differ from today's live set (09:31).
- `agy-tx/gym-out-g1/`, `gym-out-g2/`: converter outputs from 2026-12-10, superseded.
- `agy-tx/to_gym.pre-{fieldfix,firstnum,phone,round,varspace}.py`, `snowball.orig.py`,
  `snowball.pre-mv.py`: pre-fix backups.
- `agy-tx/gym-snowball.before-1258.json`, `gym-snowball.pre-ir.json`: lead-list snapshots.
- `~/optivibe-pipeline/phrases-run1..4/`: the finished 2026-12-10 phrases job.

Not in the script, because they sit inside a folder that also moves (a link left inside a moved
parent would dangle). Archive them later from their new place:

- `work/snow1-w1/gym2.old/`, `work/snow1-w1p/gym2.old/`: superseded copies with the same counts as
  `gym2` (81/54/27 and 58/32/26).
- Older generations in the work dirs. Only the highest N is current:
  - `snow1-w1` and `snow1-w1p`: `gym`, `gym2`, `gym3`, `stable`, `stable2`, `stable3`, and
    `stabilise{,2,3}.log`;
  - `snow1-w3` and `nikon-w1`: `gym`, `pass`, `stable`, `stabilise.log`.

  The staged set traces to `snow1-w3/stable2` and `nikon-w1/stable2`, so keep those two.

Kept as they are: `agy-tx/__pycache__/` (harmless) and the duplicate-looking `gym-out.log`,
`gym-out3.log` and `gym-out4.log` (same size, different content).

## 6. Owner decisions

1. **Parked placement.** Is it `~/optivibe-pipeline/parked/` (this plan) or a `parked-ir/` and
   `microscope/` under the datasets root, as first suggested? See section 1.
2. **The `datasets` phase.** Should it run, and when? Proposed: after run 4 ends (06:00), after the
   23:00 snapshot is confirmed and the wave-3 swap is done. Tell llmtrainer first: its docs cite
   `patent_gym_agy_stable` and `_mtf` as baselines, and the links keep those paths working.
3. **The `logs` phase.** Is it wanted? It moves 28 files, but `agy-tx/` only gets shorter once the
   links are retired.
4. **When to retire the links.** Proposed: after the cluster run. First update:
   - `gym/scripts/inventory.py` (its `AGY`, `IR` and `WORK_DIRS` constants and its globs);
   - `gym/scripts/measure_clear_apertures.py` (`POOL_PATHS`);
   - `gym/tests/test_clear_apertures.py:23`;
   - `run-ir.sh`, `run-nikon.sh` and `run-snow1-arb.sh`;
   - the memory notes.

   Then remove each link with `rm <link>`, never `rm -r <link>/`.
5. **`agy-micro1`.** Move it to `batches/` after its `final.json` and conversion exist. Same
   script, one more line.
6. **The run-5 swap** (staged → live) is not part of this plan. Who runs it, and which name does
   the old live set get? Proposed: `data/archive/patent_gym_camera_mtf-run4`.
7. **When to `--apply`.** The default phases do not touch `~/optivibe-training/` at all. They can
   run whenever no agy_tx.py, stabilise or pytest process is running. At 16:09 the guards were
   clear. Before `--apply`, also check `ps` by eye. A `python ... gmut.py` from a session
   scratchpad was running at 15:53, and the named guards do not cover it.
8. **Log location.** The apply log goes to `~/optivibe-pipeline/folder-layout-moves.log`
   (append-only; written only with `--apply`).

## 7. The script and its dry run

`gym/scripts/apply-folder-layout.sh` is not executable (no chmod was allowed), so run it as
`bash gym/scripts/apply-folder-layout.sh` from the repo root.

- **Default.** A dry run that only prints. It creates no folder, link or log.
- **`--apply`.** Acts on the selected phases. `--phase NAME` can be repeated: `parked`,
  `pipeline`, `archive` (the default set), `logs`, `datasets`.
- **Moves.** Same-filesystem `mv -T` only, never `cp` + `rm`. Each move leaves a relative
  `ln -s` at the old path, and the script checks the link resolves to the new path.
- **Idempotent.** Each item is classified first as `todo`, `done` (link already in place),
  `repair` (moved, link missing), `absent`, or `CONFLICT`. Any conflict stops `--apply` before
  anything moves.
- **Guards.** `--apply` refuses when:
  - anything under the live dataset changed in the last 30 minutes (`find -mmin -30`);
  - a python, pytest or uv process with `agy_tx.py`, `stabilise` or `pytest` in its arguments is
    running;
  - a running container bind-mounts a path that would move;
  - a move would cross filesystems;
  - a move would touch a protected path.
- **Log.** With `--apply`, every move and link is appended to the log.
- **Tested in a scratch copy only**, never `--apply` on the real tree. The copy was a stub tree
  of empty files mirroring the real names, with `HOME` pointed at it and stubbed `ps`/`docker`.
  It ran an earlier revision of the script. The edits since then touched only the process-guard
  filter, the `~/` printing, the date format and `ln -s` → `ln -sT`. `--apply` on all phases moved
  and linked 78 items. A re-run reported 78 `done` and changed nothing. Deleting one link gave
  `relink` and repaired it. A conflicting destination was refused. A file touched under the live
  set tripped the 30-minute guard. A dummy python process with `pytest` in its arguments tripped
  the process guard.
- **After `--apply`.** `python3 -I gym/scripts/inventory.py` should print the same counts as
  before. Only the `data/archive` entry (section 3, item 9) is new.

Dry run on the real tree, all five phases, 2026-12-11 16:09 (the default run prints the first 47
moves only):

```
== apply-folder-layout: DRY RUN (nothing is changed), phases: parked pipeline archive logs datasets
== 2026-12-11 16:09
  [parked  ] move   ~/optivibe-pipeline/ir-parked -> ~/optivibe-pipeline/parked/ir
  [parked  ] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/micro2-out -> ~/optivibe-pipeline/parked/microscope/micro2-out
  [parked  ] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/eyep-out -> ~/optivibe-pipeline/parked/eyepiece/eyep-out
  [parked  ] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/eyep-gym.jsonl -> ~/optivibe-pipeline/parked/eyepiece/eyep-gym.jsonl
  [pipeline] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/agy-camera-run1 -> ~/optivibe-pipeline/gym-pipeline/agy-tx/batches/agy-camera-run1
  [pipeline] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/agy-eyep-run1 -> ~/optivibe-pipeline/gym-pipeline/agy-tx/batches/agy-eyep-run1
  [pipeline] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/agy-gym-run1 -> ~/optivibe-pipeline/gym-pipeline/agy-tx/batches/agy-gym-run1
  [pipeline] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/agy-micro2 -> ~/optivibe-pipeline/gym-pipeline/agy-tx/batches/agy-micro2
  [pipeline] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/agy-nikon -> ~/optivibe-pipeline/gym-pipeline/agy-tx/batches/agy-nikon
  [pipeline] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/agy-recheck-US4241983 -> ~/optivibe-pipeline/gym-pipeline/agy-tx/batches/agy-recheck-US4241983
  [pipeline] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/agy-snow1 -> ~/optivibe-pipeline/gym-pipeline/agy-tx/batches/agy-snow1
  [pipeline] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/snow1-w1 -> ~/optivibe-pipeline/gym-pipeline/agy-tx/work/snow1-w1
  [pipeline] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/snow1-w1p -> ~/optivibe-pipeline/gym-pipeline/agy-tx/work/snow1-w1p
  [pipeline] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/snow1-w3 -> ~/optivibe-pipeline/gym-pipeline/agy-tx/work/snow1-w3
  [pipeline] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/nikon-w1 -> ~/optivibe-pipeline/gym-pipeline/agy-tx/work/nikon-w1
  [pipeline] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/nikon-leads.json -> ~/optivibe-pipeline/gym-pipeline/agy-tx/leads/nikon-leads.json
  [pipeline] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/leads-nikon-cameragossip.md -> ~/optivibe-pipeline/gym-pipeline/agy-tx/leads/leads-nikon-cameragossip.md
  [pipeline] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/gym-leads.json -> ~/optivibe-pipeline/gym-pipeline/agy-tx/leads/gym-leads.json
  [pipeline] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/gym-leads2.json -> ~/optivibe-pipeline/gym-pipeline/agy-tx/leads/gym-leads2.json
  [pipeline] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/spec-reread-camera.json -> ~/optivibe-pipeline/gym-pipeline/agy-tx/rereads/spec-reread-camera.json
  [pipeline] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/spec-reread-eyep.json -> ~/optivibe-pipeline/gym-pipeline/agy-tx/rereads/spec-reread-eyep.json
  [pipeline] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/spec-reread-gym.json -> ~/optivibe-pipeline/gym-pipeline/agy-tx/rereads/spec-reread-gym.json
  [pipeline] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/spec-reread-nikon.json -> ~/optivibe-pipeline/gym-pipeline/agy-tx/rereads/spec-reread-nikon.json
  [pipeline] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/spec-reread-snow1.json -> ~/optivibe-pipeline/gym-pipeline/agy-tx/rereads/spec-reread-snow1.json
  [pipeline] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/spec-reread-snow1-w3.json -> ~/optivibe-pipeline/gym-pipeline/agy-tx/rereads/spec-reread-snow1-w3.json
  [pipeline] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/asph-reread-camera.json -> ~/optivibe-pipeline/gym-pipeline/agy-tx/rereads/asph-reread-camera.json
  [pipeline] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/asph-reread-gym.json -> ~/optivibe-pipeline/gym-pipeline/agy-tx/rereads/asph-reread-gym.json
  [pipeline] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/eyep-reread2.json -> ~/optivibe-pipeline/gym-pipeline/agy-tx/rereads/eyep-reread2.json
  [pipeline] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/reread-targets-2026-12-11.md -> ~/optivibe-pipeline/gym-pipeline/agy-tx/rereads/reread-targets-2026-12-11.md
  [archive ] move   ~/optivibe-pipeline/patent_gym -> ~/optivibe-pipeline/archive/handover-patent_gym-2026-12-10
  [archive ] move   ~/optivibe-pipeline/phrases-run1 -> ~/optivibe-pipeline/archive/phrases/phrases-run1
  [archive ] move   ~/optivibe-pipeline/phrases-run2 -> ~/optivibe-pipeline/archive/phrases/phrases-run2
  [archive ] move   ~/optivibe-pipeline/phrases-run3 -> ~/optivibe-pipeline/archive/phrases/phrases-run3
  [archive ] move   ~/optivibe-pipeline/phrases-run4 -> ~/optivibe-pipeline/archive/phrases/phrases-run4
  [archive ] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/camera_mtf-w1-backup -> ~/optivibe-pipeline/archive/dataset-backups/camera_mtf-w1-backup
  [archive ] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/camera_mtf-w1b-backup -> ~/optivibe-pipeline/archive/dataset-backups/camera_mtf-w1b-backup
  [archive ] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/gym-out-g1 -> ~/optivibe-pipeline/archive/converter-out/gym-out-g1
  [archive ] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/gym-out-g2 -> ~/optivibe-pipeline/archive/converter-out/gym-out-g2
  [archive ] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/to_gym.pre-fieldfix.py -> ~/optivibe-pipeline/archive/script-backups/to_gym.pre-fieldfix.py
  [archive ] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/to_gym.pre-firstnum.py -> ~/optivibe-pipeline/archive/script-backups/to_gym.pre-firstnum.py
  [archive ] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/to_gym.pre-phone.py -> ~/optivibe-pipeline/archive/script-backups/to_gym.pre-phone.py
  [archive ] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/to_gym.pre-round.py -> ~/optivibe-pipeline/archive/script-backups/to_gym.pre-round.py
  [archive ] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/to_gym.pre-varspace.py -> ~/optivibe-pipeline/archive/script-backups/to_gym.pre-varspace.py
  [archive ] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/snowball.orig.py -> ~/optivibe-pipeline/archive/script-backups/snowball.orig.py
  [archive ] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/snowball.pre-mv.py -> ~/optivibe-pipeline/archive/script-backups/snowball.pre-mv.py
  [archive ] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/gym-snowball.before-1258.json -> ~/optivibe-pipeline/archive/leads-backups/gym-snowball.before-1258.json
  [archive ] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/gym-snowball.pre-ir.json -> ~/optivibe-pipeline/archive/leads-backups/gym-snowball.pre-ir.json
  [logs    ] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/agy-camera-run1.log -> ~/optivibe-pipeline/gym-pipeline/agy-tx/logs/agy-camera-run1.log
  [logs    ] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/agy-camera-run1b.log -> ~/optivibe-pipeline/gym-pipeline/agy-tx/logs/agy-camera-run1b.log
  [logs    ] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/agy-eyep-run1.log -> ~/optivibe-pipeline/gym-pipeline/agy-tx/logs/agy-eyep-run1.log
  [logs    ] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/agy-gym-run1.log -> ~/optivibe-pipeline/gym-pipeline/agy-tx/logs/agy-gym-run1.log
  [logs    ] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/agy-micro2.log -> ~/optivibe-pipeline/gym-pipeline/agy-tx/logs/agy-micro2.log
  [logs    ] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/agy-nikon-20261211-1437.log -> ~/optivibe-pipeline/gym-pipeline/agy-tx/logs/agy-nikon-20261211-1437.log
  [logs    ] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/agy-snow1.log -> ~/optivibe-pipeline/gym-pipeline/agy-tx/logs/agy-snow1.log
  [logs    ] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/agy-snow1-arb-20261211-1332.log -> ~/optivibe-pipeline/gym-pipeline/agy-tx/logs/agy-snow1-arb-20261211-1332.log
  [logs    ] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/agy-snow1-arb-20261211-1335.log -> ~/optivibe-pipeline/gym-pipeline/agy-tx/logs/agy-snow1-arb-20261211-1335.log
  [logs    ] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/gym-leads.log -> ~/optivibe-pipeline/gym-pipeline/agy-tx/logs/gym-leads.log
  [logs    ] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/gym-leads2.log -> ~/optivibe-pipeline/gym-pipeline/agy-tx/logs/gym-leads2.log
  [logs    ] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/gym-out.log -> ~/optivibe-pipeline/gym-pipeline/agy-tx/logs/gym-out.log
  [logs    ] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/gym-out3.log -> ~/optivibe-pipeline/gym-pipeline/agy-tx/logs/gym-out3.log
  [logs    ] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/gym-out4.log -> ~/optivibe-pipeline/gym-pipeline/agy-tx/logs/gym-out4.log
  [logs    ] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/gym-snowball.log -> ~/optivibe-pipeline/gym-pipeline/agy-tx/logs/gym-snowball.log
  [logs    ] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/nikon-leads.log -> ~/optivibe-pipeline/gym-pipeline/agy-tx/logs/nikon-leads.log
  [logs    ] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/seeds-ir.log -> ~/optivibe-pipeline/gym-pipeline/agy-tx/logs/seeds-ir.log
  [logs    ] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/seeds-micro.log -> ~/optivibe-pipeline/gym-pipeline/agy-tx/logs/seeds-micro.log
  [logs    ] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/snowball-ir.log -> ~/optivibe-pipeline/gym-pipeline/agy-tx/logs/snowball-ir.log
  [logs    ] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/snowball-linux.log -> ~/optivibe-pipeline/gym-pipeline/agy-tx/logs/snowball-linux.log
  [logs    ] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/snowball-micro.log -> ~/optivibe-pipeline/gym-pipeline/agy-tx/logs/snowball-micro.log
  [logs    ] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/snowball-micro2.log -> ~/optivibe-pipeline/gym-pipeline/agy-tx/logs/snowball-micro2.log
  [logs    ] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/snowball-micro3.log -> ~/optivibe-pipeline/gym-pipeline/agy-tx/logs/snowball-micro3.log
  [logs    ] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/snowball-mv.log -> ~/optivibe-pipeline/gym-pipeline/agy-tx/logs/snowball-mv.log
  [logs    ] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/spec-reread-nikon.log -> ~/optivibe-pipeline/gym-pipeline/agy-tx/logs/spec-reread-nikon.log
  [logs    ] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/spec-reread-snow1.log -> ~/optivibe-pipeline/gym-pipeline/agy-tx/logs/spec-reread-snow1.log
  [logs    ] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/spec-reread-snow1-w3.log -> ~/optivibe-pipeline/gym-pipeline/agy-tx/logs/spec-reread-snow1-w3.log
  [logs    ] move   ~/optivibe-pipeline/gym-pipeline/agy-tx/eyep-reread2.log -> ~/optivibe-pipeline/gym-pipeline/agy-tx/logs/eyep-reread2.log
  [datasets] move   ~/optivibe-training/data/patent_gym_agy -> ~/optivibe-training/data/archive/patent_gym_agy
  [datasets] move   ~/optivibe-training/data/patent_gym_agy_mtf -> ~/optivibe-training/data/archive/patent_gym_agy_mtf
  [datasets] move   ~/optivibe-training/data/patent_gym_agy_stable -> ~/optivibe-training/data/archive/patent_gym_agy_stable
== to move: 78, to relink: 0, already done: 0, absent: 0, conflicts: 0
== GUARDS: clear
== dry run: nothing changed. Re-run with --apply to act.
```
