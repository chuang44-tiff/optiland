# Lens data inventory

Every lens dataset and pipeline artifact the optivibe gym has, with counts computed
from the files. Everything below the `generated` marker comes from
`gym/scripts/inventory.py`. Regenerate it with:

```sh
python3 -I gym/scripts/inventory.py
```

Then replace everything below the marker with the new output. The script is read-only
and uses only the stdlib. It parses JSON and JSONL rows as untrusted data and never
executes them. It never opens patent pages. This snapshot was taken on 2026-12-11 at
15:49, while the micro1 agy job was still running, so the micro1 counts will have moved
on since.

## Where things live

| Location | Role |
|---|---|
| `~/optivibe-training/data/<dataset>/` | Gym datasets the trainer reads. They use one `<class>/<class>.jsonl` per lens class. `patent_gym_camera_mtf` is **live**: run 4 trains on it. `patent_gym_camera_mtf-w3-staged` is **staged** for run 5. It swaps in after the trainer confirms its 23:00 snapshot. `patent_gym_agy`, `patent_gym_agy_mtf` and `patent_gym_agy_stable` are older sets. |
| `~/optivibe-pipeline/gym-pipeline/agy-tx/` | The transcription pipeline. It holds the leads files, the `<name>-targets.py` target lists, the `agy-*` batch dirs (agy readings and the arbiter), the converters `to_gym.py` and `micro_to_gym.py` with their `to_gym.pre-*.py` backups, the spec re-reads and the per-batch work dirs (`snow1-w1`, `snow1-w3`, `nikon-w1`, ...). |
| `~/optivibe-pipeline/gym-pipeline/patent-pages/` | Cached patent page text, used as input to agy. It is untrusted and only counted here. The path `~/optivibe-pipeline/patent-pages/` does not exist. |
| `~/optivibe-pipeline/ir-parked/` | The infrared lens database. It is kept for future use and is **never fed into the gym**. |
| `~/optivibe-pipeline/drafts/` | Draft patches that have not been applied. |

## Lifecycle of a row

1. **Crawl leads.** A snowball search or a curated list gives patent numbers per lens
   class (`gym-snowball.json`, `nikon-leads.json`, `leads-nikon-cameragossip.md`).
   `table_score` is a heuristic count of table-like rows in the page text. Leads are
   only patent numbers and never become rows on their own.
2. **agy transcription.** `agy_tx.py` reads each target (`<name>-targets.py`) twice,
   blind (`transA`, `transB`). It diffs the two cell by cell, and an arbiter (`arb`)
   settles the cells that disagree. Output goes to `agy-<name>/final.json` (the examples
   found) and `status.json` (one verdict per target). A spec re-read
   (`spec-reread-*.json`) does two more blind readings to fill in the field and the
   f-number.
3. **Converter.** `to_gym.py` (camera classes) or `micro_to_gym.py` (microscopes, which
   sets `microscope-dry` / `microscope-immersion`) writes gym rows into a work dir:
   `gymN/`.
4. **Paraxial check.** The converter compares the paraxial EFL with the printed EFL and
   records `check.pass`. The rows that pass are copied to `passN/`, where a work dir has
   one.
5. **Stabilise.** Stabilise loads, traces and gates each row (including the camera MTF
   gate) and writes the kept rows to `stableN/`. The first line of `stabiliseN.log` is
   `kept N/M`.
6. **Dataset dir.** The stable rows are merged into a dataset dir under
   `~/optivibe-training/data/` with `SHA256SUMS` and, where present,
   `patent_aliases.json`. The aliases map family duplicates (such as an application
   number and its grant) to one patent.

## Known gaps, in short

The computed evidence is in section 8 below.

- **Microscope.** micro1 transcription is being resumed now. At snapshot time it had
  no `final.json` and no arbiter pass finished, so none of it is converted. micro2
  (19 examples found out of 30 targets) went only through the camera converter: its 19
  rows in `micro2-out/` have lens_class `microscope`, and all 19 have `check.pass`
  false. There is no micro_to_gym output: no JSONL under `~/optivibe-pipeline/` or
  `~/optivibe-training/data/` has `microscope-dry` / `-immersion` rows.
- **Pre-1976 Nikon.** 14 Nikon leads have a US number from before 1976. Their page
  text has few or no table rows (table_score 0 to 7). Eight were never targeted. Of the
  six that were targeted, four examples were "not found". The four transcribed examples
  that list problems describe OCR loss (values garbled or missing), not image
  placeholders. So the files show tables that are missing or garbled in the page text;
  they do not show that the tables are image-only. Two of the 14 do have staged rows:
  `US3728011-ex1` from the Nikon batch and `US3774991-ex1` from an earlier camera batch,
  even though US3774991 has table_score 0. table_score 0 therefore does not prove a
  patent has no usable table.
- **IR.** 18 of the 37 parked IR examples have `index_line` = `NOT STATED`. Nineteen
  more name an IR wavelength, written several ways. The IR set is not in the gym.
- **Thin classes in the staged set.** double-gauss and triplet have 1 row (1 patent)
  each, as in the live set. singlet-doublet and tessar have 2 rows each. telephoto (41),
  retrofocus (30) and macro (29) make up most of the 112 staged rows.
- **Staged set provenance.** The staged class files, `SHA256SUMS` and
  `stabilise_report.json` are all dated 15:05, the same time as
  `nikon-w1/stabilise2.log`. The staged dir itself is dated 14:33. The 112 staged ids are
  exactly the live ids, `snow1-w3/stable2` and `nikon-w1/stable2` combined, and 15 of
  them come only from the Nikon batch. So the staged set was rebuilt at 15:05 to add the
  Nikon rows after it was first staged.

<!-- generated by gym/scripts/inventory.py; do not edit below by hand -->

## Totals

| item | count |
|---|---:|
| rows live (run 4) | 42 |
| rows staged (run 5) | 112 |
| IR examples (parked) | 37 |
| microscope examples transcribed (agy final.json) | 19 |

## 1. Dataset directories (`~/optivibe-training/data/`)

### `patent_gym_camera_mtf`: LIVE: run 4 trains on it

| lens_class | rows | distinct patents (after aliases) |
|---|---:|---:|
| double-gauss | 1 | 1 |
| macro | 8 | 5 |
| phone | 1 | 1 |
| retrofocus | 15 | 7 |
| singlet-doublet | 1 | 1 |
| telephoto | 13 | 9 |
| tessar | 2 | 2 |
| triplet | 1 | 1 |
| **total** | **42** | **27** |

- Distinct patents (id with `-exN` stripped): 28
- After `patent_aliases.json` (1 aliases): 27
- `sha256sum -c SHA256SUMS`: verifies (exit 0, 9 OK, 0 not OK)
- Files not covered by SHA256SUMS: `SCHEMA.md`, `stabilise_report.json`

<details><summary>File mtimes</summary>

| file | bytes | mtime |
|---|---:|---|
| `SCHEMA.md` | 7059 | 2026-12-11 09:31 |
| `SHA256SUMS` | 834 | 2026-12-11 09:31 |
| `double-gauss/double-gauss.jsonl` | 3938 | 2026-12-11 09:31 |
| `macro/macro.jsonl` | 48176 | 2026-12-11 09:31 |
| `patent_aliases.json` | 31 | 2026-12-11 09:31 |
| `phone/phone.jsonl` | 5692 | 2026-12-11 09:31 |
| `retrofocus/retrofocus.jsonl` | 97373 | 2026-12-11 09:31 |
| `singlet-doublet/singlet-doublet.jsonl` | 3216 | 2026-12-11 09:31 |
| `stabilise_report.json` | 93208 | 2026-12-11 09:31 |
| `telephoto/telephoto.jsonl` | 58837 | 2026-12-11 09:31 |
| `tessar/tessar.jsonl` | 6350 | 2026-12-11 09:31 |
| `triplet/triplet.jsonl` | 3902 | 2026-12-11 09:31 |

</details>

### `patent_gym_camera_mtf-w3-staged`: STAGED for run 5 (swaps in after the trainer confirms its 23:00 snapshot)

| lens_class | rows | distinct patents (after aliases) |
|---|---:|---:|
| double-gauss | 1 | 1 |
| macro | 29 | 11 |
| phone | 6 | 5 |
| retrofocus | 30 | 15 |
| singlet-doublet | 2 | 2 |
| telephoto | 41 | 19 |
| tessar | 2 | 2 |
| triplet | 1 | 1 |
| **total** | **112** | **56** |

- Distinct patents (id with `-exN` stripped): 62
- After `patent_aliases.json` (6 aliases): 56
- `sha256sum -c SHA256SUMS`: verifies (exit 0, 9 OK, 0 not OK)
- Files not covered by SHA256SUMS: `SCHEMA.md`, `stabilise_report.json`

<details><summary>File mtimes</summary>

| file | bytes | mtime |
|---|---:|---|
| `SCHEMA.md` | 7059 | 2026-12-11 14:33 |
| `SHA256SUMS` | 834 | 2026-12-11 15:05 |
| `double-gauss/double-gauss.jsonl` | 3938 | 2026-12-11 15:05 |
| `macro/macro.jsonl` | 181733 | 2026-12-11 15:05 |
| `patent_aliases.json` | 184 | 2026-12-11 14:33 |
| `phone/phone.jsonl` | 36311 | 2026-12-11 15:05 |
| `retrofocus/retrofocus.jsonl` | 183093 | 2026-12-11 15:05 |
| `singlet-doublet/singlet-doublet.jsonl` | 6123 | 2026-12-11 15:05 |
| `stabilise_report.json` | 185574 | 2026-12-11 15:05 |
| `telephoto/telephoto.jsonl` | 202314 | 2026-12-11 15:05 |
| `tessar/tessar.jsonl` | 6323 | 2026-12-11 15:05 |
| `triplet/triplet.jsonl` | 3902 | 2026-12-11 15:05 |

</details>

### `patent_gym_agy`: older

| lens_class | rows | distinct patents (after aliases) |
|---|---:|---:|
| double-gauss | 1 | 1 |
| fisheye | 2 | 2 |
| macro | 1 | 1 |
| retrofocus | 2 | 2 |
| singlet-doublet | 2 | 2 |
| sonnar | 1 | 1 |
| telephoto | 5 | 5 |
| tessar | 2 | 2 |
| triplet | 1 | 1 |
| **total** | **17** | **17** |

- Distinct patents (id with `-exN` stripped): 17
- `patent_aliases.json`: absent
- `sha256sum -c SHA256SUMS`: verifies (exit 0, 19 OK, 0 not OK)

<details><summary>File mtimes</summary>

| file | bytes | mtime |
|---|---:|---|
| `SCHEMA.md` | 7059 | 2026-12-10 12:28 |
| `SHA256SUMS` | 1684 | 2026-12-10 12:28 |
| `double-gauss/double-gauss.jsonl` | 3469 | 2026-12-10 12:28 |
| `double-gauss/notes.jsonl` | 957 | 2026-12-10 12:28 |
| `fisheye/fisheye.jsonl` | 9714 | 2026-12-10 12:28 |
| `fisheye/notes.jsonl` | 1001 | 2026-12-10 12:28 |
| `macro/macro.jsonl` | 3540 | 2026-12-10 12:28 |
| `macro/notes.jsonl` | 844 | 2026-12-10 12:28 |
| `retrofocus/notes.jsonl` | 892 | 2026-12-10 12:28 |
| `retrofocus/retrofocus.jsonl` | 10397 | 2026-12-10 12:28 |
| `singlet-doublet/notes.jsonl` | 877 | 2026-12-10 12:28 |
| `singlet-doublet/singlet-doublet.jsonl` | 5268 | 2026-12-10 12:28 |
| `sonnar/notes.jsonl` | 419 | 2026-12-10 12:28 |
| `sonnar/sonnar.jsonl` | 3136 | 2026-12-10 12:28 |
| `telephoto/notes.jsonl` | 3994 | 2026-12-10 12:28 |
| `telephoto/telephoto.jsonl` | 17392 | 2026-12-10 12:28 |
| `tessar/notes.jsonl` | 1076 | 2026-12-10 12:28 |
| `tessar/tessar.jsonl` | 5455 | 2026-12-10 12:28 |
| `triplet/notes.jsonl` | 462 | 2026-12-10 12:28 |
| `triplet/triplet.jsonl` | 3232 | 2026-12-10 12:28 |

</details>

### `patent_gym_agy_mtf`: older

| lens_class | rows | distinct patents (after aliases) |
|---|---:|---:|
| double-gauss | 1 | 1 |
| macro | 1 | 1 |
| retrofocus | 1 | 1 |
| singlet-doublet | 1 | 1 |
| telephoto | 3 | 3 |
| tessar | 2 | 2 |
| triplet | 1 | 1 |
| **total** | **10** | **10** |

- Distinct patents (id with `-exN` stripped): 10
- `patent_aliases.json`: absent
- SHA256SUMS: absent

<details><summary>File mtimes</summary>

| file | bytes | mtime |
|---|---:|---|
| `double-gauss/double-gauss.jsonl` | 3938 | 2026-12-10 12:34 |
| `fisheye/fisheye.jsonl` | 0 | 2026-12-10 12:34 |
| `macro/macro.jsonl` | 4098 | 2026-12-10 12:34 |
| `retrofocus/retrofocus.jsonl` | 6558 | 2026-12-10 12:34 |
| `singlet-doublet/singlet-doublet.jsonl` | 3216 | 2026-12-10 12:34 |
| `sonnar/sonnar.jsonl` | 0 | 2026-12-10 12:34 |
| `stabilise_report.json` | 10792 | 2026-12-10 12:34 |
| `telephoto/telephoto.jsonl` | 10681 | 2026-12-10 12:34 |
| `tessar/tessar.jsonl` | 6350 | 2026-12-10 12:34 |
| `triplet/triplet.jsonl` | 3902 | 2026-12-10 12:34 |

</details>

### `patent_gym_agy_stable`: older

| lens_class | rows | distinct patents (after aliases) |
|---|---:|---:|
| retrofocus | 2 | 2 |
| telephoto | 1 | 1 |
| tessar | 1 | 1 |
| triplet | 1 | 1 |
| **total** | **5** | **5** |

- Distinct patents (id with `-exN` stripped): 5
- `patent_aliases.json`: absent
- SHA256SUMS: absent

<details><summary>File mtimes</summary>

| file | bytes | mtime |
|---|---:|---|
| `double-gauss/double-gauss.jsonl` | 0 | 2026-12-10 12:20 |
| `macro/macro.jsonl` | 0 | 2026-12-10 12:20 |
| `retrofocus/retrofocus.jsonl` | 11060 | 2026-12-10 12:20 |
| `sonnar/sonnar.jsonl` | 0 | 2026-12-10 12:20 |
| `stabilise_report.json` | 6543 | 2026-12-10 12:20 |
| `telephoto/telephoto.jsonl` | 3420 | 2026-12-10 12:20 |
| `tessar/tessar.jsonl` | 2868 | 2026-12-10 12:20 |
| `triplet/triplet.jsonl` | 3838 | 2026-12-10 12:20 |

</details>

## 2. agy transcription batches (`~/optivibe-pipeline/gym-pipeline/agy-tx/agy-*`)

Targets come from `<name>-targets.py` (parsed as JSON, never executed). Stages are counted from `results/` file-name prefixes. `final.json` holds the examples the readers found; `status.json` holds one verdict per target.

| batch | targets file | targets | transA | transB | arb | other results | final.json | final examples | status: not found | newest results mtime |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---|
| `agy-camera-run1` | no targets file | - | 44 | 44 | 31 | 0 | yes | 38 | 6 | 2026-12-10 12:45 |
| `agy-eyep-run1` | `eyep-targets.py` | 31 | 31 | 31 | 9 | 0 | yes | 31 | 0 | 2026-12-10 12:45 |
| `agy-gym-run1` | `gym-targets.py` | 12 | 12 | 12 | 4 | 0 | yes | 11 | 1 | 2026-12-10 12:45 |
| `agy-micro1` | `micro1-targets.py` | 218 | 218 | 218 | 57 | 0 | no | - | - | 2026-12-11 15:51 |
| `agy-micro2` | `micro2-targets.py` | 30 | 30 | 30 | 7 | 0 | yes | 19 | 11 | 2026-12-10 14:03 |
| `agy-nikon` | `nikon-targets.py` | 69 | 69 | 69 | 34 | 0 | yes | 65 | 4 | 2026-12-11 14:56 |
| `agy-recheck-US4241983` | no targets file | - | 1 | 1 | 0 | 0 | yes | 1 | 0 | 2026-12-10 12:45 |
| `agy-snow1` | `snow1-targets.py` | 313 | 313 | 313 | 158 | 0 | yes | 294 | 19 | 2026-12-11 13:47 |

## 3. Converter work dirs (`~/optivibe-pipeline/gym-pipeline/agy-tx/<work dir>`)

Each generation is listed with its mtime; the highest number is the latest (`.old` dirs are superseded copies). `gymN` = converter output (rows, with `check.pass` true/false; `_held.jsonl` counted separately), `passN` = rows that passed the paraxial check, `stableN` = rows kept by stabilise. `notes.jsonl` is never counted.

### `snow1-w1`

| dir | rows | check.pass true | check.pass false | held | mtime |
|---|---:|---:|---:|---:|---|
| `gym` | 81 | 51 | 30 | 1 | 2026-12-11 09:11 |
| `gym2` | 81 | 54 | 27 | 1 | 2026-12-11 09:23 |
| `gym2.old (superseded)` | 81 | 54 | 27 | 1 | 2026-12-11 09:26 |
| `gym3` | 81 | 54 | 27 | 1 | 2026-12-11 09:26 |
| `gym4` | 81 | 54 | 27 | 1 | 2026-12-11 09:29 |
| `stable` | 14 | 14 | 0 | 0 | 2026-12-11 09:12 |
| `stable2` | 33 | 33 | 0 | 0 | 2026-12-11 09:24 |
| `stable3` | 33 | 33 | 0 | 0 | 2026-12-11 09:28 |
| `stable4` | 31 | 31 | 0 | 0 | 2026-12-11 09:30 |

- `stabilise.log` (2026-12-11 09:12): first line `kept 14/81`
- `stabilise2.log` (2026-12-11 09:24): first line `kept 33/81`
- `stabilise3.log` (2026-12-11 09:28): first line `kept 33/81`
- `stabilise4.log` (2026-12-11 09:30): first line `kept 31/81`
- `final.json` copy: 82 examples

### `snow1-w1p`

| dir | rows | check.pass true | check.pass false | held | mtime |
|---|---:|---:|---:|---:|---|
| `gym` | 58 | 32 | 26 | 1 | 2026-12-11 09:14 |
| `gym2` | 58 | 32 | 26 | 1 | 2026-12-11 09:23 |
| `gym2.old (superseded)` | 58 | 32 | 26 | 1 | 2026-12-11 09:26 |
| `gym3` | 58 | 32 | 26 | 1 | 2026-12-11 09:26 |
| `gym4` | 58 | 32 | 26 | 1 | 2026-12-11 09:29 |
| `stable` | 2 | 2 | 0 | 0 | 2026-12-11 09:14 |
| `stable2` | 1 | 1 | 0 | 0 | 2026-12-11 09:25 |
| `stable3` | 1 | 1 | 0 | 0 | 2026-12-11 09:28 |
| `stable4` | 1 | 1 | 0 | 0 | 2026-12-11 09:31 |

- `stabilise.log` (2026-12-11 09:14): first line `kept 2/58`
- `stabilise2.log` (2026-12-11 09:25): first line `kept 1/58`
- `stabilise3.log` (2026-12-11 09:28): first line `kept 1/58`
- `stabilise4.log` (2026-12-11 09:31): first line `kept 1/58`
- `final.json` copy: 59 examples

### `snow1-w3`

| dir | rows | check.pass true | check.pass false | held | mtime |
|---|---:|---:|---:|---:|---|
| `gym` | 290 | 184 | 106 | 4 | 2026-12-11 13:48 |
| `gym2` | 290 | 184 | 106 | 4 | 2026-12-11 14:12 |
| `pass` | 184 | 184 | 0 | 0 | 2026-12-11 13:48 |
| `pass2` | 184 | 184 | 0 | 0 | 2026-12-11 14:12 |
| `stable` | 55 | 55 | 0 | 0 | 2026-12-11 14:00 |
| `stable2` | 87 | 87 | 0 | 0 | 2026-12-11 14:32 |

- `gym` check.pass true = 184; `pass` rows = 184: match
- `gym2` check.pass true = 184; `pass2` rows = 184: match
- `stabilise.log` (2026-12-11 14:00): first line `kept 55/184`
- `stabilise2.log` (2026-12-11 14:32): first line `kept 87/184`
- `final.json` copy: 294 examples

### `nikon-w1`

| dir | rows | check.pass true | check.pass false | held | mtime |
|---|---:|---:|---:|---:|---|
| `gym` | 65 | 34 | 31 | 0 | 2026-12-11 14:57 |
| `gym2` | 65 | 34 | 31 | 0 | 2026-12-11 15:02 |
| `pass` | 34 | 34 | 0 | 0 | 2026-12-11 14:57 |
| `pass2` | 34 | 34 | 0 | 0 | 2026-12-11 15:02 |
| `stable` | 17 | 17 | 0 | 0 | 2026-12-11 15:00 |
| `stable2` | 18 | 18 | 0 | 0 | 2026-12-11 15:05 |

- `gym` check.pass true = 34; `pass` rows = 34: match
- `gym2` check.pass true = 34; `pass2` rows = 34: match
- `stabilise.log` (2026-12-11 15:00): first line `kept 17/34`
- `stabilise2.log` (2026-12-11 15:05): first line `kept 18/34`
- `final.json` copy: 65 examples

### `micro2-out`

| dir | rows | check.pass true | check.pass false | held | mtime |
|---|---:|---:|---:|---:|---|
| `(this dir)` | 19 | 0 | 19 | 0 | 2026-12-10 14:03 |

- No `stabilise*.log`.

### `micro2-stable`

Absent.

## 4. Leads, spec re-reads, converters

### Leads

**`gym-snowball.json`** (2026-12-11 15:26)

| class | leads | table_score > 0 |
|---|---:|---:|
| automotive | 4 | 0 |
| double-gauss | 16 | 4 |
| eyepiece | 50 | 4 |
| fisheye | 45 | 29 |
| ftheta-scan | 50 | 11 |
| ir | 143 | 34 |
| machine-vision | 10 | 3 |
| macro | 47 | 30 |
| microscope | 155 | 82 |
| phone | 50 | 43 |
| projection | 50 | 38 |
| relay | 50 | 27 |
| retrofocus | 50 | 26 |
| singlet-doublet | 10 | 6 |
| telecentric | 7 | 5 |
| telephoto | 42 | 28 |
| tessar | 2 | 1 |
| triplet | 11 | 4 |
| zoom | 50 | 47 |
| **total** | **842** | **422** |

**`nikon-leads.json`** (2026-12-11 14:37)

| class | leads | table_score > 0 |
|---|---:|---:|
| double-gauss | 6 | 5 |
| macro | 7 | 6 |
| retrofocus | 18 | 12 |
| telephoto | 16 | 15 |
| **total** | **47** | **38** |

**`leads-nikon-cameragossip.md`** (2026-12-11 13:33)

Leads only (patent numbers from a third-party list); gym rows come only from agy transcriptions. Tokens per category line:

| category | patent tokens |
|---|---:|
| fisheye | 4 |
| wide | 33 |
| standard | 15 |
| telephoto | 41 |
| zoom | 71 |
| macro | 11 |
| pc-shift | 5 |
| **total** | **180** |

### Spec re-reads (`spec-reread-*.json`)

| file | ids | field agreed | fno agreed | mtime |
|---|---:|---:|---:|---|
| `spec-reread-camera.json` | 5 | 2 | 5 | 2026-12-10 12:45 |
| `spec-reread-eyep.json` | 31 | 14 | 5 | 2026-12-10 12:47 |
| `spec-reread-gym.json` | 3 | 2 | 2 | 2026-12-10 12:45 |
| `spec-reread-nikon.json` | 11 | 2 | 11 | 2026-12-11 15:02 |
| `spec-reread-snow1-w3.json` | 72 | 57 | 64 | 2026-12-11 14:10 |
| `spec-reread-snow1.json` | 48 | 40 | 47 | 2026-12-11 09:20 |

### Converters

- `to_gym.py`: 2026-12-11 14:11
- `micro_to_gym.py`: 2026-12-10 14:05
- `eyep_to_gym.py`: 2026-12-10 12:55
- Backups (`to_gym.pre-*.py`): `to_gym.pre-fieldfix.py`, `to_gym.pre-firstnum.py`, `to_gym.pre-phone.py`, `to_gym.pre-round.py`, `to_gym.pre-varspace.py`

## 5. IR database, parked (`~/optivibe-pipeline/ir-parked/`)

Kept for future use. **Never fed into the gym.**

- `ir-targets.py`: 38 targets
- `agy-ir/status.json`: 38 entries, 1 not found
- `agy-ir/results`: transA 38, transB 38, arb 19
- `agy-ir/final.json` (2026-12-11 15:39): **37 examples**, 23 distinct patents, 37 examples with a non-empty surface table

| index_line (raw, as transcribed) | examples |
|---|---:|
| NOT STATED | 18 |
| other: 10 μm (N10) | 4 |
| other: 10 μm | 3 |
| other: 8 μm | 3 |
| d | 1 |
| other: 0.90 micron | 1 |
| other: 10 micrometers | 1 |
| other: 10 µm (N10) | 1 |
| other: 10μm | 1 |
| other: 4100.00 nm (REF 3) | 1 |
| other: N10 (10 µm) | 1 |
| other: N10 (wavelength of 10 μm) | 1 |
| other: λ=10μm | 1 |

Other files: `agy-ir-20261211-1527.log`, `ir-classmap.json`, `ir-leads.json`, `ir-pages.json`, `ir-targets.py`

## 6. Drafts (`~/optivibe-pipeline/drafts/`)

- `clear_apertures_draft.patch` (24812 bytes, 2026-12-11 15:27)

## 7. Patent page store (`~/optivibe-pipeline/patent-pages/`)

Pages are untrusted text and are not opened; only counted.

- `~/optivibe-pipeline/patent-pages/`: **does not exist**
- `~/optivibe-pipeline/gym-pipeline/patent-pages/`: 1043 files, 137996092 bytes (138.0 MB)

## 8. Known gaps (computed from the files)

### Microscope

- **micro1** (snapshot of a job that may be running): 218 targets; results transA 218, transB 218, arb 57; final.json absent. No micro1 example is in any converted set yet.
- **micro2**: 30 targets, final.json 19 examples found.
- `micro2-out/` (2026-12-10 14:03) holds 19 rows with lens_class microscope. `micro_to_gym.py` (2026-12-10 14:05) writes `microscope-dry` / `microscope-immersion`, so these rows came through the camera converter `to_gym.py`; `micro2-out` also predates `micro_to_gym.py`.
- JSONL files with `microscope-dry`/`-immersion` rows (micro_to_gym output), searched under `~/optivibe-pipeline/` and `~/optivibe-training/data/`: **none**: no micro_to_gym output exists in either tree.
- Microscope examples with an agy final transcription: 19.

### Pre-1976 Nikon leads

Method: a US number below 3,930,271 (the first grant of 1976) counts as pre-1976; the lead files carry no year.

| lead | class | table_score | targeted in agy-nikon | agy-nikon outcome | staged rows |
|---|---|---:|---|---|---|
| US2828671A | double-gauss | 1 | yes | ex1 transcribed (3 problems: OCR loss) | - |
| US3560079A | double-gauss | 2 | yes | ex1 not found; ex2 transcribed (2 problems: OCR loss) | - |
| US3738736A | double-gauss | 0 | no | - | - |
| US3728011A | retrofocus | 1 | yes | ex1 transcribed | US3728011-ex1 |
| US3572901A | retrofocus | 0 | no | - | - |
| US3549241A | retrofocus | 0 | no | - | - |
| US3622227A | retrofocus | 0 | no | - | - |
| US3736049A | retrofocus | 0 | no | - | - |
| US3635546A | retrofocus | 0 | no | - | - |
| US2896506A | retrofocus | 2 | yes | ex1 transcribed (5 problems: OCR loss) | - |
| US3507558A | retrofocus | 2 | yes | ex1 not found | - |
| US3731989A | retrofocus | 0 | no | - | - |
| US3576360A | retrofocus | 7 | yes | ex1 not found; ex2 not found; ex3 transcribed (3 problems: OCR loss) | - |
| US3774991A | telephoto | 0 | no | - | US3774991-ex1 |

14 pre-1976 leads by this method.
Post-1976 leads with table_score 0 (not targeted): US5007720A.

### IR index line

- 18 of 37 IR examples have `index_line` = `NOT STATED`. The IR set is parked and is never fed into the gym.

### Class balance in the staged set

| lens_class | staged rows | staged patents | live rows |
|---|---:|---:|---:|
| double-gauss | 1 | 1 | 1 |
| triplet | 1 | 1 | 1 |
| singlet-doublet | 2 | 2 | 1 |
| tessar | 2 | 2 | 2 |
| phone | 6 | 5 | 1 |
| macro | 29 | 11 | 8 |
| retrofocus | 30 | 15 | 15 |
| telephoto | 41 | 19 | 13 |

- Staged ids also in `snow1-w3/stable2`: 87 of 87
- Staged ids also in `nikon-w1/stable2`: 18 of 18
- Staged ids also in the live set: 42 (live 42, staged 112)
- Staged ids found only in `nikon-w1/stable2`: 15; staged ids in none of live, snow1-w3/stable2, nikon-w1/stable2: 0

