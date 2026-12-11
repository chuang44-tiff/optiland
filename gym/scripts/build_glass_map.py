"""Build the frozen glass-map table ``gym/src/optivibe_gym/text/glass_map.json``.

The gym lets the model write free nd/vd numbers for glass. This script turns
optiland's bundled catalogue data into the feasibility region those numbers must
fall inside, so the model cannot ask for a glass that does not exist (for
example nd 1.90 with vd 90). Catalogue data is used as a region only; no glass
name is ever assigned to anything.

Points: every glass from Schott, Ohara, Hoya, CDGM, Sumita and Hikari in
``optiland/database/catalog_nk.csv`` (group ``glass``), except Schott's
``infrared`` folder, plus five bulk optical crystals (CaF2, BaF2, LiF, fused
silica, sapphire ordinary ray) and eight lens-grade optical polymers (PMMA from
three sources, polystyrene, polycarbonate, NAS-21, Optorez 1330, Zeonex E48R).
nd is the index at 0.5875618 um and
vd = (nd - 1) / (nF - nC) with F = 0.4861327 and C = 0.6562725 um. Entries whose
wavelength range does not cover F..C, or whose nF - nC is not positive, are
skipped and listed.

Region: for each integer-width vd bin, the lowest and highest nd of the points
within ``VD_MARGIN`` of the bin, widened by ``ND_MARGIN`` in nd. A vd bin with no
point inside the span is filled by linear interpolation between its nearest
populated neighbours (gaps wider than the margin are printed). Outside the vd
span, exactly [min vd - ``VD_MARGIN``, max vd + ``VD_MARGIN``], nothing is on the
map.

Run from the repo root::

    PYTHONPATH=gym/src .venv/bin/python gym/scripts/build_glass_map.py [--check]

``--check`` exits 1 when the committed file differs from a fresh build.
"""

from __future__ import annotations

import csv
import json
import math
import sys
import warnings
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DB = REPO / "optiland" / "database"
OUT = REPO / "gym" / "src" / "optivibe_gym" / "text" / "glass_map.json"

MAKERS = ("schott", "ohara", "hoya", "cdgm", "sumita", "hikari")
CRYSTALS = {
    "CaF2": "main/CaF2/Malitson.yml",
    "BaF2": "main/BaF2/Malitson.yml",
    "LiF": "main/LiF/Li.yml",
    "fused silica": "main/SiO2/Malitson.yml",
    "sapphire (o)": "main/Al2O3/Malitson-o.yml",
}
# Lens-grade optical polymers present in the catalogue (visible dispersion data
# that covers F..C). Not present in the catalogue: OKP, APEL, Topas.
_PMMA = "organic/(C5H8O2)n - poly(methyl methacrylate)/"
PLASTICS = {
    "PMMA (Sultanova)": _PMMA + "Sultanova.yml",
    "PMMA (Beadie)": _PMMA + "Beadie.yml",
    "PMMA (Szczurowski)": _PMMA + "Szczurowski.yml",
    "polystyrene": "organic/(C8H8)n - polystyren/Sultanova.yml",
    "polycarbonate": "organic/(C16H14O3)n - polycarbonate/Sultanova.yml",
    "NAS-21": "other/commercial plastics/NAS-21/Sultanova.yml",
    "Optorez 1330": "other/commercial plastics/Optorez1330/Sultanova.yml",
    "Zeonex E48R": "other/commercial plastics/ZeonexE48R/Sultanova.yml",
}
LAMBDA_D, LAMBDA_F, LAMBDA_C = 0.5875618, 0.4861327, 0.6562725
ND_MARGIN = 0.02
VD_MARGIN = 2.0
VERSION = 2


def _index(path: str) -> tuple[float, float] | None:
    """(nd, vd) of one catalogue file, or None if it cannot give a clean pair."""
    import optiland.backend as be
    from optiland.materials import MaterialFile

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mat = MaterialFile(str(DB / "data-nk" / path))
        nd, nf, nc = (
            float(be.to_numpy(mat.n(w)).ravel()[0])
            for w in (LAMBDA_D, LAMBDA_F, LAMBDA_C)
        )
    if not (nf - nc > 1e-6 and math.isfinite(nd)):
        return None
    return nd, (nd - 1.0) / (nf - nc)


def catalogue_points() -> tuple[list[tuple[str, float, float]], list[str]]:
    """The (name, nd, vd) points and the entries skipped, from the catalogue."""
    pts: list[tuple[str, float, float]] = []
    skipped: list[str] = []
    with open(DB / "catalog_nk.csv", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    span = {
        r["filename"]: (float(r["min_wavelength"]), float(r["max_wavelength"]))
        for r in rows
    }
    entries = [
        r["filename"]
        for r in rows
        if r["group"] == "glass"
        and r["filename"].split("/")[1] in MAKERS
        and "/infrared/" not in r["filename"]
    ]
    entries += list(CRYSTALS.values()) + list(PLASTICS.values())
    for path in entries:
        lo, hi = span[path]
        got = _index(path) if lo <= LAMBDA_F and hi >= LAMBDA_C else None
        if got is None:
            skipped.append(path)
        else:
            pts.append((path, got[0], got[1]))
    return pts, skipped


def build_table(
    points: list[tuple[str, float, float]],
    nd_margin: float = ND_MARGIN,
    vd_margin: float = VD_MARGIN,
) -> dict:
    """The frozen bin table for a point set (pure function, rounded values).

    Args:
        points: ``(name, nd, vd)`` per catalogue entry.
        nd_margin: Widening of each bin's nd bounds.
        vd_margin: Reach of each bin in vd, and the widening of the vd span.

    Returns:
        The JSON-ready table.
    """
    vs = [p[2] for p in points]
    lo_bin = math.floor(min(vs) - vd_margin)
    hi_bin = math.ceil(max(vs) + vd_margin)
    bins: list[list[float] | None] = []
    for b in range(lo_bin, hi_bin):
        near = [p[1] for p in points if b - vd_margin <= p[2] <= b + 1 + vd_margin]
        bins.append([min(near) - nd_margin, max(near) + nd_margin] if near else None)
    for i, cell in enumerate(bins):
        if cell is None:
            a = next(j for j in range(i, -1, -1) if bins[j] is not None)
            z = next(j for j in range(i, len(bins)) if bins[j] is not None)
            w = (i - a) / (z - a)
            bins[i] = [
                bins[a][k] + w * (bins[z][k] - bins[a][k])  # type: ignore[index]
                for k in (0, 1)
            ]
    return {
        "version": VERSION,
        "nd_margin": nd_margin,
        "vd_margin": vd_margin,
        "vd_range": [round(min(vs) - vd_margin, 4), round(max(vs) + vd_margin, 4)],
        "vd_min": lo_bin,
        "bin_width": 1,
        "bins": [[round(c[0], 4), round(c[1], 4)] for c in bins],  # type: ignore[index]
    }


def gaps(points: list[tuple[str, float, float]]) -> list[tuple[float, float]]:
    """vd intervals with no point that are wider than the vd margin."""
    vs = sorted(p[2] for p in points)
    return [(a, b) for a, b in zip(vs, vs[1:], strict=False) if b - a > VD_MARGIN]


def main(argv: list[str]) -> int:
    """Build (or with ``--check`` verify) the frozen table."""
    pts, skipped = catalogue_points()
    table = build_table(pts)
    text = json.dumps(table, indent=1) + "\n"
    print(f"{len(pts)} points, {len(skipped)} skipped: {skipped}")
    print(f"vd span {min(p[2] for p in pts):.2f}..{max(p[2] for p in pts):.2f}")
    print(f"vd gaps wider than {VD_MARGIN}: {gaps(pts)}")
    if "--check" in argv:
        same = OUT.exists() and OUT.read_text() == text
        print("glass_map.json is", "current" if same else "STALE")
        return 0 if same else 1
    OUT.write_text(text)
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
