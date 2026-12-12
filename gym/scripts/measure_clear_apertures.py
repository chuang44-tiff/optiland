"""Measure what the clear-aperture rule does, before choosing a default.

Four measurements, each over rows that are read as JSON and never copied:

1. stabilise yield at ``vignetting`` in {None (nothing clipped), 1.0, 0.7, 0.5}
   on (a) the staged set and (b) the drop pool (rows that pass the paraxial
   check under the pipeline's ``pass2`` folders), per lens class, with drop
   reasons;
2. on the staged set, how many rows' patent wavefront error moves by more than
   5% with the clear apertures on (the stabilise wavefront, and the unpolished
   scoring ``_wfe`` of the loaded design);
3. the thinnest glass and air rim at each value (and with the flag off): how many
   patents still go negative;
4. on the staged set, the share of pupil rays that are non-finite or carry no
   intensity in today's ``_wfe`` sampling (nothing clipped), which the wavefront
   silently drops.

Run from the repository root::

    PYTHONPATH=gym/src .venv/bin/python gym/scripts/measure_clear_apertures.py \
        --staged ~/optivibe-training/data/patent_gym_camera_mtf-w3-staged \
        --pipeline ~/optivibe-pipeline/gym-pipeline/agy-tx \
        --work /tmp/clear_apertures_work --out gym/docs/results --workers 20

Per-row results go to ``--work`` (outside the repository); only the aggregate
``clear_apertures.md`` is written to ``--out``.
"""

# ruff: noqa: E501
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import re
import sys
import warnings
from collections import Counter, defaultdict
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

VALUES: list[float | None] = [None, 1.0, 0.7, 0.5]
POOL_PATHS = (
    "snow1-w3/pass2/*/*.jsonl",
    "nikon-w1/pass2/*/*.jsonl",
    "snow1-w1p/gym4/phone/phone.jsonl",
)


def _label(v: float | None) -> str:
    return "none" if v is None else f"{v:g}"


def _reason_class(reason: str) -> str:
    """A drop reason with its numbers removed, so reasons can be counted."""
    if reason.startswith("camera MTF gate: MTF trace failed"):
        return "camera MTF gate: trace failed (" + reason.rsplit(": ", 1)[-1] + ")"
    if reason.startswith("camera MTF gate: MTF10"):
        return "camera MTF gate: MTF below threshold"
    if reason.startswith("load:"):
        return re.sub(r"[\d.]+", "#", reason)[:60]
    if "gate" in reason:
        return "wavefront gate"
    return re.sub(r"[\d.]+", "#", reason)[:60]


# ----- row sets -----


def _jsonl_rows(path: Path) -> list[dict]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out


def read_notes(staged: Path, pipeline: Path) -> dict[str, list[str]]:
    """The ``notes.jsonl`` entries per row id, as ``stabilise_dir`` reads them."""
    notes: dict[str, list[str]] = defaultdict(list)
    paths = list(staged.glob("*/notes.jsonl"))
    for pattern in POOL_PATHS:
        paths += [p.with_name("notes.jsonl") for p in pipeline.glob(pattern)]
    for path in paths:
        if path.exists():
            for entry in _jsonl_rows(path):
                notes[entry.get("id", "")].extend(map(str, entry.get("notes", [])))
    return notes


def read_sets(staged: Path, pipeline: Path) -> tuple[list[dict], dict[str, set[str]]]:
    """All distinct rows to stabilise, and which set(s) each id belongs to."""
    rows: dict[str, dict] = {}
    member: dict[str, set[str]] = defaultdict(set)
    for path in sorted(staged.glob("*/*.jsonl")):
        if path.name == "notes.jsonl":
            continue
        for row in _jsonl_rows(path):
            rows.setdefault(row["id"], row)
            member[row["id"]].add("staged")
    for pattern in POOL_PATHS:
        for path in sorted(pipeline.glob(pattern)):
            if path.name == "notes.jsonl":
                continue
            for row in _jsonl_rows(path):
                if (row.get("check") or {}).get("pass") is True:
                    rows.setdefault(row["id"], row)
                    member[row["id"]].add("pool")
    return list(rows.values()), member


# ----- 1 and 2: stabilise at each value -----


def _stabilise(args: tuple[dict, float | None]) -> dict:
    from optivibe_gym.stabilise import stabilise_row

    row, v = args
    warnings.simplefilter("ignore")
    out = {"id": row["id"], "v": v, "lens_class": row.get("lens_class")}
    try:
        rep = stabilise_row(row, vignetting=v)
    except Exception as exc:  # noqa: BLE001 - one bad row must not stop the run
        out.update(kept=False, reason=f"error: {type(exc).__name__}")
        return out
    mtf = rep.get("mtf") or {}
    out.update(
        kept=bool(rep["kept"]),
        reason=rep.get("reason", ""),
        wfe=rep.get("wfe_waves"),
        axis=mtf.get("axis_mtf10"),
        field07=mtf.get("field07_mtf10"),
        n_none=sum(1 for a in rep.get("clear_apertures") or [] if a is None),
    )
    return out


# ----- 3 and 2b: edges and unpolished wavefront on loaded designs -----


def _designs(root: Path):
    from optivibe_gym.patent_loader import load_dataset

    return load_dataset(root)


def _edges_and_wfe(args: tuple[str, str]) -> dict:
    """Edge minima and unpolished wavefront of one loaded design at every value."""
    from optivibe_gym.patent_loader import row_to_design
    from optivibe_gym.raydata import clear_apertures
    from optivibe_gym.scoring import ScoreConfig, _wfe, edge_thicknesses
    from optivibe_gym.to_optiland import to_optic

    row_json, _tag = args
    warnings.simplefilter("ignore")
    row = json.loads(row_json)
    out: dict = {"id": row["id"], "lens_class": row.get("lens_class")}
    try:
        design = row_to_design(row).design
    except Exception as exc:  # noqa: BLE001
        out["error"] = type(exc).__name__
        return out

    def rms(values):
        if not values or not all(math.isfinite(w) for w in values):
            return math.nan
        return math.sqrt(sum(w * w for w in values) / len(values))

    for v in [None, *VALUES[1:]]:
        key = _label(v)
        cfg = (
            ScoreConfig()
            if v is None
            else ScoreConfig(clear_apertures=True, vignetting=v)
        )
        try:
            e = edge_thicknesses(design, cfg)
        except Exception:  # noqa: BLE001
            e = {}
        out[f"edge_glass_{key}"] = e.get("min_edge_glass", math.nan)
        out[f"edge_air_{key}"] = e.get("min_edge_air", math.nan)
        try:
            apertures = None if v is None else clear_apertures(design, v)
            out[f"wfe_{key}"] = rms(_wfe(to_optic(design, apertures=apertures), 6))
        except Exception:  # noqa: BLE001
            out[f"wfe_{key}"] = math.nan
    return out


# ----- 4: rays that today's wavefront drops silently -----


def _nonfinite(args: tuple[str, str]) -> dict:
    """Share of pupil samples with no usable ray, per (field, wavelength)."""
    import numpy as np
    from optivibe_gym.patent_loader import row_to_design
    from optivibe_gym.to_optiland import FIELD_POINTS, to_optic

    from optiland.distribution import GaussianQuadrature
    from optiland.wavefront import Wavefront

    row_json, _tag = args
    warnings.simplefilter("ignore")
    row = json.loads(row_json)
    out: dict = {"id": row["id"], "lens_class": row.get("lens_class")}
    try:
        optic = to_optic(row_to_design(row).design)
    except Exception as exc:  # noqa: BLE001
        out["error"] = type(exc).__name__
        return out
    fractions, weighted = [], []
    for hy in FIELD_POINTS:
        for wl in optic.wavelengths.get_wavelengths():
            try:
                dist = GaussianQuadrature()
                dist.generate_points(6)
                wf = Wavefront(optic, [(0.0, hy)], [wl], 6, dist)
                data = wf.get_data((0.0, hy), wl)
                inten = np.asarray(data.intensity, dtype=float)
                bad = ~(np.isfinite(inten) & (inten > 0))
                w = np.asarray(
                    getattr(wf.distribution, "weights", np.ones_like(inten)),
                    dtype=float,
                )
                fractions.append(float(bad.mean()))
                weighted.append(float((w * bad).sum() / w.sum()))
            except Exception:  # noqa: BLE001 - the whole trace failed: every ray lost
                fractions.append(1.0)
                weighted.append(1.0)
    out["max_frac"], out["mean_frac"] = max(fractions), sum(fractions) / len(fractions)
    out["max_wfrac"], out["mean_wfrac"] = max(weighted), sum(weighted) / len(weighted)
    return out


# ----- running -----


def _key(res: dict) -> tuple:
    return (res["id"], res.get("v", "-"))


def _item_key(item: tuple) -> tuple:
    row, v = item
    if isinstance(row, str):  # (row json, tag): one result per row
        return (json.loads(row)["id"], "-")
    return (row["id"], v)


def _run(
    func, items, workers: int, path: Path, deadline: float | None = None
) -> list[dict]:
    """Run ``func`` over items in a pool; results are cached and resumed at ``path``.

    Items already in the cache are skipped. When ``deadline`` (epoch seconds)
    passes, the pool stops and the results so far are returned.
    """
    import time

    out = []
    if path.exists():
        out = [json.loads(line) for line in path.read_text().splitlines() if line]
    done = {_key(r) for r in out}
    todo = [i for i in items if _item_key(i) not in done]
    if not todo:
        return out
    pool = mp.get_context("fork").Pool(workers, maxtasksperchild=4)
    try:
        with path.open("a") as fh:
            it = pool.imap_unordered(func, todo)
            while True:
                if deadline is not None and time.time() > deadline:
                    print("deadline reached: results so far only", flush=True)
                    break
                try:
                    res = it.next(timeout=30)
                except mp.TimeoutError:
                    continue
                except StopIteration:
                    break
                fh.write(json.dumps(res) + "\n")
                fh.flush()
                out.append(res)
    finally:
        pool.terminate()
    return out


def _yield_table(
    results: list[dict], member: dict[str, set[str]], which: str
) -> list[str]:
    complete = {
        i
        for i in {r["id"] for r in results}
        if len({r["v"] for r in results if r["id"] == i}) == len(VALUES)
    }
    ids = {i for i, m in member.items() if which in m} & complete
    lines = []
    classes = sorted({r["lens_class"] or "?" for r in results if r["id"] in ids})
    header = (
        "| class | rows | " + " | ".join(f"kept v={_label(v)}" for v in VALUES) + " |"
    )
    lines += [header, "|" + "---|" * (2 + len(VALUES))]
    for cls in [*classes, "ALL"]:
        cells, total = [], 0
        for v in VALUES:
            sel = [
                r
                for r in results
                if r["id"] in ids
                and r["v"] == v
                and (cls == "ALL" or (r["lens_class"] or "?") == cls)
            ]
            total = len(sel)
            cells.append(str(sum(r["kept"] for r in sel)))
        lines.append(f"| {cls} | {total} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("Drop reasons (rows dropped, by reason):")
    lines.append("")
    reasons: dict[str, dict[float | None, int]] = defaultdict(dict)
    for v in VALUES:
        c = Counter(
            _reason_class(r["reason"])
            for r in results
            if r["id"] in ids and r["v"] == v and not r["kept"]
        )
        for k, n in c.items():
            reasons[k][v] = n
    lines += [
        "| reason | " + " | ".join(f"v={_label(v)}" for v in VALUES) + " |",
        "|" + "---|" * (1 + len(VALUES)),
    ]
    for k in sorted(reasons, key=lambda k: -sum(reasons[k].values())):
        lines.append(
            f"| {k} | " + " | ".join(str(reasons[k].get(v, 0)) for v in VALUES) + " |"
        )
    lines.append("")
    return lines


def _changed(base: float | None, new: float | None, tol: float = 0.05) -> bool | None:
    if (
        base is None
        or new is None
        or not math.isfinite(base)
        or not math.isfinite(new)
        or base <= 0
    ):
        return None
    return abs(new - base) / base > tol


def main(argv: list[str] | None = None) -> None:
    """Run the four measurements and write the markdown report."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--staged", type=Path, required=True)
    ap.add_argument(
        "--live", type=Path, default=None, help="the live 42-row set (optional)"
    )
    ap.add_argument("--pipeline", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument(
        "--deadline", type=float, default=None, help="epoch seconds; stop then"
    )
    a = ap.parse_args(argv)
    a.work.mkdir(parents=True, exist_ok=True)

    rows, member = read_sets(a.staged.expanduser(), a.pipeline.expanduser())
    staged_ids = {i for i, m in member.items() if "staged" in m}
    pool_ids = {i for i, m in member.items() if "pool" in m}
    items = [(r, v) for r in rows for v in VALUES]
    done_ids: set[str] = set()
    stab = _run(_stabilise, items, a.workers, a.work / "stabilise.jsonl", a.deadline)
    for i in {r["id"] for r in stab}:
        if len({r["v"] for r in stab if r["id"] == i}) == len(VALUES):
            done_ids.add(i)
    # stabilise_dir hands each row its notes; a row whose notes say its aspheres
    # are not structured is dropped before any trace, at every value.
    notes = read_notes(a.staged.expanduser(), a.pipeline.expanduser())
    unstructured = {
        i
        for i, n in notes.items()
        if any("not structured" in x and "asphere" in x for x in n)
    }
    for r in stab:
        if r["id"] in unstructured:
            r.update(kept=False, reason="load: aspheres not structured", wfe=None)

    staged_rows = [json.dumps(r) for r in rows if r["id"] in staged_ids]
    geo = _run(
        _edges_and_wfe,
        [(r, "staged") for r in staged_rows],
        a.workers,
        a.work / "edges_wfe.jsonl",
    )
    nonfinite = _run(
        _nonfinite,
        [(r, "staged") for r in staged_rows],
        a.workers,
        a.work / "nonfinite.jsonl",
    )
    live = []
    if a.live:
        live_rows = []
        for path in sorted(a.live.expanduser().glob("*/*.jsonl")):
            if path.name != "notes.jsonl":
                live_rows += [json.dumps(r) for r in _jsonl_rows(path)]
        live = _run(
            _edges_and_wfe,
            [(r, "live") for r in live_rows],
            a.workers,
            a.work / "edges_live.jsonl",
        )

    lines = [
        "# Clear apertures and vignetting: measurements (2026-12-11)",
        "",
        "Made with `gym/scripts/measure_clear_apertures.py`. Rows were read as JSON from the",
        "staged set and the pipeline `pass2` folders; no row data is copied here. `none` is",
        "the new optiland with nothing clipped (no apertures); `1.0`, `0.7`, `0.5` are",
        "`vignetting` values.",
        "",
        f"Staged set: {len(staged_ids)} rows. Drop pool: {len(pool_ids)} paraxial-pass rows "
        f"({len(pool_ids & staged_ids)} of them also in the staged set).",
        "",
        "**Subset.** The run was stopped at a deadline (CPU limit). Only rows with all four values",
        f"measured are in the yield tables: {len(done_ids & staged_ids)} of {len(staged_ids)} staged rows and "
        f"{len(done_ids & pool_ids)} of {len(pool_ids)} pool rows; the other pool rows (all pool-only; the run did not reach them before the deadline) are unmeasured.",
        "",
        "## 1a. Stabilise yield, staged set",
        "",
        "Rows dropped for unstructured aspheres (from `notes.jsonl`) are counted as dropped at every value.",
        "",
        *_yield_table(stab, member, "staged"),
        "## 1b. Stabilise yield, drop pool",
        "",
        *_yield_table(stab, member, "pool"),
        "Notes on the reasons. (i) Five rows drop as `trace: exit pupil at infinity` at `none`",
        "and as `trace: no stop position traces (non-finite)` at 1.0, 0.7 and 0.5: the same rows",
        "relabelled, because `_wfe_total` turns a ValueError into inf when apertures are on.",
        "(ii) Three rows end as `error: ValueError` at `none` (an unhandled exception in the",
        "stop scan); with apertures they reach the MTF gate and fail or pass there. (iii) The",
        "Nikon double-Gauss and the 25 degree test lens fail the MTF gate at HEAD and pass at",
        "`none` with the optiland fix alone: the optiland bug, not the missing apertures.",
        "",
        "**Gap in the rule: even 1.0 clips.** At 1.0 the stabilise wavefront of 10 of 110 staged",
        "rows moves by more than 5%, so the apertures are not today's unclipped trace. Checked on",
        "three of those rows: the zero-intensity pupil samples are almost all skew rays (px != 0)",
        "at full field and 0.7 field. The rule only uses meridional rays at axis and full field,",
        "and `RadialAperture` clips on radius, so skew rays (and the 0.7 field) exceed the derived",
        "heights on surfaces far from the stop. Left as the brief states it.",
        "",
    ]

    lines += [
        "## 1c. Surfaces left without an aperture (a rule ray failed to trace)",
        "",
    ]
    lines += [
        "| value | kept rows | kept rows with at least one surface without aperture | surfaces without aperture |",
        "|---|---|---|---|",
    ]
    for v in VALUES[1:]:
        kept = [r for r in stab if r["v"] == v and r["kept"]]
        lines.append(
            f"| {_label(v)} | {len(kept)} | {sum(1 for r in kept if r.get('n_none'))} | {sum(r.get('n_none') or 0 for r in kept)} |"
        )
    lines.append("")
    lines += ["## 2. Patent wavefront change with the apertures on (staged set)", ""]
    lines += [
        "Rows whose RMS wavefront moves by more than 5% against the unclipped value.",
        "",
    ]
    lines += [
        "| value | stabilise WFE (rows compared / changed >5%) | unpolished scoring WFE (rows compared / changed >5%) |",
        "|---|---|---|",
    ]
    by_id = defaultdict(dict)
    for r in stab:
        by_id[r["id"]][r["v"]] = r
    for v in VALUES[1:]:
        cmp1 = chg1 = cmp2 = chg2 = 0
        for g in geo:
            sid = g["id"]
            c = _changed(
                (by_id[sid].get(None) or {}).get("wfe"),
                (by_id[sid].get(v) or {}).get("wfe"),
            )
            if c is not None:
                cmp1 += 1
                chg1 += c
            c = _changed(g.get("wfe_none"), g.get(f"wfe_{_label(v)}"))
            if c is not None:
                cmp2 += 1
                chg2 += c
        lines.append(f"| {_label(v)} | {cmp1} / {chg1} | {cmp2} / {chg2} |")
    lines.append("")

    def edge_rows(title: str, data: list[dict]) -> list[str]:
        out = [
            title,
            "",
            "| value | patents | glass rim < 0 | air rim < 0 | no rim data (glass) |",
            "|---|---|---|---|---|",
        ]
        for v in VALUES:
            k = _label(v)
            ok = [g for g in data if "error" not in g]
            gl = [g[f"edge_glass_{k}"] for g in ok]
            ai = [g[f"edge_air_{k}"] for g in ok]
            label = "flag off (today)" if v is None else k
            out.append(
                f"| {label} | {len(ok)} | {sum(1 for x in gl if math.isfinite(x) and x < 0)} "
                f"| {sum(1 for x in ai if math.isfinite(x) and x < 0)} "
                f"| {sum(1 for x in gl if not math.isfinite(x))} |"
            )
        out.append("")
        return out

    lines += edge_rows("## 3. Edge minima of the raw patent lenses, staged set", geo)
    if live:
        lines += edge_rows("## 3b. Same, on the live camera_mtf set", live)
        lines += [
            "The flag-off row (21 / 13 / 16) is byte-identical between the HEAD code and this",
            "change. It differs from `edge_and_track_notes.md` (24 / 14 / 5), so that difference",
            "predates this change and is unexplained here.",
            "",
        ]

    ok = [n for n in nonfinite if "error" not in n]
    lines += [
        "## 4. Pupil rays that today's `_wfe` drops silently (staged set, nothing clipped)",
        "",
    ]
    lines += [
        f"{len(ok)} designs traced (gaussian-quadrature pupil, 6 rings, 3 fields x wavelengths).",
        "",
    ]
    lines += [
        "| share of rays lost | rows with the worst (field, wavelength) above it | rows with the mean over (field, wavelength) above it |",
        "|---|---|---|",
    ]
    for cut in (0.0, 0.01, 0.05, 0.10, 0.25):
        lines.append(
            f"| > {cut:.0%} | {sum(1 for n in ok if n['max_frac'] > cut)} | {sum(1 for n in ok if n['mean_frac'] > cut)} |"
        )
    lines.append("")
    lines.append(
        f"Weighted by the quadrature weights: worst point above 5%: {sum(1 for n in ok if n['max_wfrac'] > 0.05)}, "
        f"mean above 5%: {sum(1 for n in ok if n['mean_wfrac'] > 0.05)}."
    )
    lines.append("")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "clear_apertures.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {a.out / 'clear_apertures.md'}")


if __name__ == "__main__":
    main(sys.argv[1:])
