"""Stabilise patent lenses before they become reward targets.

Fixes the setup only and never re-optimizes the patent lens: the aperture stop
is placed, and the last air space (the image distance) is refocused. The
patent's radii, glass thicknesses and glasses are left as printed.

Stop: a stop marked in the patent's own table wins. Otherwise every lens
surface is tried as the stop and the one with the lowest RMS wavefront error is
kept. A stop position stated in the patent's text (``stop_as_printed``) is a
hint, checked against the scan: it is used when it is nearly as good as the
best surface, and the disagreement is flagged otherwise.

Rows whose stabilised RMS wavefront error is above the gate (2 waves by
default) are rejected. Every decision is written to ``stabilise_report.json``.

Usage::

    python -m optivibe_gym.stabilise <data_dir> <out_dir> [--jobs N] [--gate W]
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import re
import warnings
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from optivibe_gym.patent_loader import RowError, row_to_design

if TYPE_CHECKING:
    from optivibe_gym.design import Design

GATE_WAVES = 2.0
# The patent's stop is used when its error is within this of the scan's best.
HINT_TOLERANCE = 1.25
HINT_SLACK_WAVES = 0.1


def _wfe_total(design: Design, rings: int) -> float:
    """RMS over fields and wavelengths of the RMS wavefront error, in waves."""
    from optivibe_gym.scoring import _wfe
    from optivibe_gym.to_optiland import to_optic

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        values = _wfe(to_optic(design), rings)
    if not values or not all(math.isfinite(v) for v in values):
        return math.inf
    return math.sqrt(sum(v * v for v in values) / len(values))


def refocus(design: Design, rings: int = 6, iters: int = 15) -> Design:
    """Set the last air space to best focus.

    Starts from the paraxial focus, then minimizes the RMS wavefront error over
    that single thickness. Nothing else changes.

    Args:
        design: The design; not modified.
        rings: Rays (rings) per wavefront evaluation.
        iters: Least-squares evaluation cap.

    Returns:
        A copy with the last surface's thickness refocused. Infinity-output
        designs (with a tube lens) are returned unchanged.
    """
    if design.spec.image_at_infinity:
        return design
    from optiland.optimization import LeastSquares, OptimizationProblem
    from optivibe_gym.to_optiland import scalar, to_optic

    optic = to_optic(design)
    last = max(len(design.object_medium), 1) + len(design.surfaces) - 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        optic.updater.image_solve()
        paraxial = scalar(optic.surfaces.get_thickness(last))
        best = max(paraxial, 0.0)
        try:
            problem = OptimizationProblem()
            problem.add_variable(
                optic,
                "thickness",
                surface_number=last,
                min_val=0.0,
                max_val=max(2.0 * abs(paraxial), 1.0),
            )
            for hy in (0.0, 0.7, 1.0):
                for wl in optic.wavelengths.get_wavelengths():
                    problem.add_operand(
                        "rms_wavefront",
                        target=0.0,
                        weight=1.0,
                        input_data={
                            "optic": optic,
                            "Hx": 0.0,
                            "Hy": hy,
                            "wavelength": wl,
                            "num_rays": rings,
                        },
                    )
            LeastSquares(problem).optimize(maxiter=iters, method_choice="trf")
            best = scalar(optic.surfaces.get_thickness(last))
        except Exception:  # noqa: BLE001 - keep the paraxial focus
            pass
    surfaces = list(design.surfaces)
    surfaces[-1] = replace(surfaces[-1], thickness=best)
    return replace(design, surfaces=surfaces, flags=list(design.flags))


def with_stop(design: Design, index: int) -> Design:
    """A copy of the design with the stop on lens surface ``index``."""
    surfaces = [replace(s, is_stop=(k == index)) for k, s in enumerate(design.surfaces)]
    return replace(design, surfaces=surfaces, flags=list(design.flags))


def parse_stop_hint(text: str | None, labels: list[str]) -> list[int]:
    """Lens-surface indices a printed stop position could mean.

    The patent numbers surfaces with its own labels (1-based, matching
    ``label_in_patent``). A bare number may mean the surface or the gap after
    it, so both are returned. A stop inside a gap is represented by the
    surface that closes the gap.

    Args:
        text: The printed stop position, e.g. ``"7"``, ``"after 6"``,
            ``"between 5 and 6"``, ``"5.2 in front of surface 7"``.
        labels: ``label_in_patent`` of each lens surface, in order.

    Returns:
        Candidate indices, best guess first; empty when unreadable.
    """
    if not text:
        return []
    lookup = {str(lab).strip(): k for k, lab in enumerate(labels)}

    def at(label: str, offset: int = 0) -> list[int]:
        k = lookup.get(label.strip())
        if k is None:
            return []
        k += offset
        return [k] if 0 <= k < len(labels) else []

    t = text.strip().lower()
    if m := re.fullmatch(r"(?:surface\s*)?(\d+)", t):
        return at(m[1]) + at(m[1], 1)
    if m := re.search(r"after\s*(?:surface\s*)?(\d+)", t):
        return at(m[1], 1)
    if m := re.search(r"between\s*(?:surfaces?\s*)?(\d+)\s*and\s*(\d+)", t):
        return at(m[2])
    if m := re.search(r"(?:in front of|before)\s*(?:surface\s*)?(\d+)", t):
        return at(m[1])
    return []


def _stop_hint_text(row: dict[str, Any]) -> str | None:
    """The printed stop position, wherever the row keeps it."""
    hint = row.get("stop_as_printed")
    if hint is None:
        hint = (row.get("stop") or {}).get("stop_as_printed")
    if hint is None:
        hint = (row.get("stop") or {}).get("as_printed")
    return None if hint is None else str(hint)


def stabilise_row(
    row: dict[str, Any],
    rings: int = 6,
    gate: float = GATE_WAVES,
    notes: list[str] | None = None,
) -> dict[str, Any]:
    """Stabilise one row.

    Args:
        row: The parsed JSON row.
        rings: Rays (rings) per wavefront evaluation.
        gate: Highest RMS wavefront error kept, in waves.
        notes: The row's entries from the class's ``notes.jsonl``. A row whose
            notes say its aspheres are not structured is dropped: traced as
            spheres it is a different lens.

    Returns:
        A report with ``id``, ``kept``, ``reason``, the chosen stop and focus,
        the scan, flags, and (when kept) ``row``: the stabilised JSON row.
    """
    rid = row.get("id", "?")
    if any("not structured" in n and "asphere" in n for n in notes or []):
        return {"id": rid, "kept": False, "reason": "load: aspheres not structured"}
    try:
        loaded = row_to_design(row)
    except (RowError, KeyError, ValueError) as exc:
        return {"id": rid, "kept": False, "reason": f"load: {exc}"}
    base = loaded.design
    lens_rows = [
        k
        for k, s in enumerate(row["surfaces"])
        if s.get("role") not in ("object", "object_space")
    ]
    labels = [
        str(row["surfaces"][k].get("label_in_patent", n + 1))
        for n, k in enumerate(lens_rows)
    ]
    flags = [f for f in base.flags if not f.startswith("stop:")]
    table_stop = [k for k, s in enumerate(base.surfaces) if s.is_stop]
    table_stop = table_stop if "stop: PLACEHOLDER" not in " ".join(base.flags) else []
    # A table row labelled as the diaphragm is the patent's own stop.
    table_stop = table_stop or [
        k for k, lab in enumerate(labels) if re.search(r"diaphragm|stop", lab, re.I)
    ]

    scan: dict[int, float] = {}
    for k in range(len(base.surfaces)):
        try:
            d = refocus(with_stop(base, k), rings)
            scan[k] = _wfe_total(d, rings)
        except Exception:  # noqa: BLE001 - this stop position fails to trace
            scan[k] = math.inf
    best = min(scan, key=lambda k: scan[k])
    hint_text = _stop_hint_text(row)
    hints = parse_stop_hint(hint_text, labels)

    def close(k: int) -> bool:
        return scan[k] <= max(
            HINT_TOLERANCE * scan[best], scan[best] + HINT_SLACK_WAVES
        )

    if table_stop:
        stop, source = table_stop[0], "patent table"
        if not close(stop):
            flags.append(
                f"stop: table stop {labels[stop]} gives {scan[stop]:.2f} waves, "
                f"scan best {labels[best]} gives {scan[best]:.2f}"
            )
    elif hints and close(min(hints, key=lambda k: scan[k])):
        stop = min(hints, key=lambda k: scan[k])
        source = f"patent text ({hint_text!r})"
    else:
        stop, source = best, "scan"
        if hint_text:
            flags.append(
                f"stop: patent text {hint_text!r} not used "
                f"({'unreadable' if not hints else 'scan disagrees'})"
            )
    flags.append(f"stop: surface {labels[stop]} from {source}")

    final = refocus(with_stop(base, stop), rings)
    wfe = _wfe_total(final, rings)
    last_before = base.surfaces[-1].thickness
    last_after = final.surfaces[-1].thickness
    report: dict[str, Any] = {
        "id": rid,
        "lens_class": loaded.lens_class,
        "stop_label": labels[stop],
        "stop_source": source,
        "stop_hint": hint_text,
        "wfe_waves": round(wfe, 4) if math.isfinite(wfe) else None,
        "scan": {
            labels[k]: (round(v, 4) if math.isfinite(v) else None)
            for k, v in scan.items()
        },
        "last_thickness_before": last_before,
        "last_thickness_after": round(last_after, 6),
        "flags": flags,
    }
    if not math.isfinite(wfe) or wfe > gate:
        report.update(kept=False, reason=f"gate: {wfe:.2f} waves > {gate}")
        return report

    out = copy.deepcopy(row)
    for n, k in enumerate(lens_rows):
        out["surfaces"][k]["is_stop"] = n == stop
    if not base.spec.image_at_infinity:
        out["surfaces"][lens_rows[-1]]["thickness"] = round(last_after, 6)
    out["stabilised"] = {
        "stop_label": labels[stop],
        "stop_source": source,
        "wfe_waves": round(wfe, 4),
        "last_thickness_before": last_before,
        "flags": flags,
    }
    report.update(kept=True, reason="ok", row=out)
    return report


def _work(args: tuple[dict[str, Any], int, float, list[str]]) -> dict[str, Any]:
    return stabilise_row(*args)


def stabilise_dir(
    data_dir: str | Path,
    out_dir: str | Path,
    jobs: int = 1,
    gate: float = GATE_WAVES,
    rings: int = 6,
) -> list[dict[str, Any]]:
    """Stabilise every class file under ``data_dir`` into ``out_dir``.

    Args:
        data_dir: Dataset root (one folder per class, ``<class>.jsonl`` inside).
        out_dir: Where the kept rows go, in the same layout, with
            ``stabilise_report.json``.
        jobs: Worker processes.
        gate: Highest RMS wavefront error kept, in waves.
        rings: Rays (rings) per wavefront evaluation.

    Returns:
        The per-row reports, without the rows themselves.
    """
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    work: list[tuple[Path, dict[str, Any]]] = []
    notes: dict[str, list[str]] = {}
    for path in sorted(data_dir.glob("*/*.jsonl")):
        with open(path, encoding="utf-8") as fh:
            rows = [json.loads(line) for line in fh if line.strip()]
        if path.name == "notes.jsonl":
            for n in rows:
                notes.setdefault(n.get("id", ""), []).extend(
                    map(str, n.get("notes", []))
                )
        else:
            work += [(path, row) for row in rows]
    args = [(row, rings, gate, notes.get(row.get("id", ""), [])) for _, row in work]
    if jobs > 1:
        import multiprocessing as mp

        with mp.get_context("spawn").Pool(jobs) as pool:
            reports = pool.map(_work, args, chunksize=1)
    else:
        reports = [_work(a) for a in args]

    by_file: dict[Path, list[dict[str, Any]]] = {}
    for (path, _), rep in zip(work, reports, strict=True):
        by_file.setdefault(path.relative_to(data_dir), [])
        if rep.get("kept"):
            by_file[path.relative_to(data_dir)].append(rep.pop("row"))
    for rel, rows in by_file.items():
        target = out_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
    with open(out_dir / "stabilise_report.json", "w", encoding="utf-8") as fh:
        json.dump(reports, fh, indent=1)
    return reports


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("data_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--gate", type=float, default=GATE_WAVES)
    ap.add_argument("--rings", type=int, default=6)
    a = ap.parse_args(argv)
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    reports = stabilise_dir(a.data_dir, a.out_dir, a.jobs, a.gate, a.rings)
    kept = sum(r["kept"] for r in reports)
    print(f"kept {kept}/{len(reports)}")
    for r in reports:
        status = "KEEP" if r["kept"] else "DROP"
        why = "" if r["kept"] else r["reason"]
        print(
            f"{status} {r['id']}: {r.get('wfe_waves')} waves, "
            f"stop {r.get('stop_label')} ({r.get('stop_source')}) {why}"
        )


if __name__ == "__main__":
    main()
