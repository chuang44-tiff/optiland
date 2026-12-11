"""Measure how many dataset glasses fall off the glass map (read only).

For each dataset folder under ``~/optivibe-training/data/`` it loads every row
with the gym loader (a row that raises ``RowError`` is listed by id), restates
e-line glasses at the d-line, and counts glasses that are off the map at
several margins. Lens glasses, glasses whose Abbe number was not stated (the
loader assumed 56), and object-side media (cover glass, immersion) are counted
apart. Rows are untrusted JSON: they are parsed, never executed.

Run from the repo root::

    PYTHONPATH=gym/src .venv/bin/python gym/scripts/measure_glass_map.py
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from optivibe_gym.patent_loader import RowError, row_to_design
from optivibe_gym.to_optiland import as_d_line

REPO = Path(__file__).resolve().parents[2]
DATA = Path.home() / "optivibe-training" / "data"
MARGINS = [(0.0, 0.0), (0.01, 1.0), (0.02, 2.0), (0.03, 3.0)]


def _builder():
    spec = importlib.util.spec_from_file_location(
        "build_glass_map", REPO / "gym" / "scripts" / "build_glass_map.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _lookup(table: dict):
    import math

    def on(nd: float, vd: float) -> bool:
        k = math.floor(vd) - table["vd_min"]
        if not 0 <= k < len(table["bins"]):
            return False
        lo, hi = table["bins"][k]
        return lo <= nd <= hi

    return on


def main() -> None:
    """Print the measurement for every dataset folder."""
    mod = _builder()
    pts, _ = mod.catalogue_points()
    checks = {m: _lookup(mod.build_table(pts, *m)) for m in MARGINS}
    for ds in sorted(p for p in DATA.iterdir() if p.is_dir()):
        files = [f for f in sorted(ds.glob("*/*.jsonl")) if f.name != "notes.jsonl"]
        n_rows = n_lens = n_assumed = n_obj = 0
        off = {m: [] for m in MARGINS}
        off_assumed: list[str] = []
        off_obj: list[str] = []
        errors: list[str] = []
        for f in files:
            for line in f.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                raw = None
                try:
                    raw = json.loads(line)
                    row = row_to_design(raw)
                except (RowError, ValueError, KeyError, TypeError) as exc:
                    rid = raw.get("id") if isinstance(raw, dict) else "?"
                    errors.append(f"{rid}: {type(exc).__name__}: {exc}"[:150])
                    continue
                n_rows += 1
                d = as_d_line(row.design)
                for i, s in enumerate(d.surfaces, 1):
                    if s.glass is None:
                        continue
                    tag = f"{row.id} s{i} nd={s.glass.n:.4f} vd={s.glass.v:.2f}"
                    if s.glass.assumed:
                        n_assumed += 1
                        if not checks[MARGINS[2]](s.glass.n, s.glass.v):
                            off_assumed.append(tag)
                        continue
                    n_lens += 1
                    for m in MARGINS:
                        if not checks[m](s.glass.n, s.glass.v):
                            off[m].append(tag)
                for i, (g, _) in enumerate(d.object_medium):
                    if g is None:
                        continue
                    n_obj += 1
                    if not checks[MARGINS[2]](g.n, g.v):
                        off_obj.append(
                            f"{row.id} obj{i} nd={g.n:.4f} vd={g.v:.2f}"
                            f"{' (assumed)' if g.assumed else ''}"
                        )
        print(f"\n== {ds.name}: {n_rows} rows loaded, {len(errors)} unloadable")
        print(
            f"  lens glasses {n_lens}; assumed-Abbe {n_assumed}; object media {n_obj}"
        )
        for m in MARGINS:
            print(f"  off map at nd+-{m[0]}, vd+-{m[1]}: {len(off[m])}/{n_lens}")
        for t in off[MARGINS[2]]:
            print("    OFF(0.02/2):", t)
        for t in off_assumed:
            print("    OFF assumed-Abbe (0.02/2):", t)
        for t in off_obj:
            print("    OFF object medium (0.02/2):", t)
        for e in errors:
            print("    unloadable:", e)


if __name__ == "__main__":
    main()
