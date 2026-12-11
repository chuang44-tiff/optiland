"""Measure the AOI-load and sensitivity terms over a dataset, before weighting.

For every row of a dataset directory it reports, per lens, the CPU seconds each
term costs and its raw metric, for

  (a) the patent lens (the reference; both terms are 1.0 by definition),
  (b) each fix-mode breakage start the env would draw (seeds 0..2), unpolished,
  (c) the polished no-edit baseline of each start.

It then answers: does the patent rank better than the polished baseline on each
term (a term that cannot separate them is useless), how correlated the two
terms are (Spearman), and how AOI load relates to the track ratio and to the
agreement score (pushing AOI down may lengthen the track).

Run from the repository root::

    PYTHONPATH=gym/src python gym/scripts/measure_build_terms.py \
        --data ~/optivibe-training/data/patent_gym_camera_mtf \
        --out gym/docs/results --workers 12

Writes ``build_terms.csv`` and ``build_terms_summary.md`` into ``--out``.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

FIELDS = [
    "lens_id",
    "lens_class",
    "seed",
    "kind",
    "ok",
    "wfe_waves",
    "track_ratio",
    "agreement",
    "aoi_rms_deg",
    "aoi_max_deg",
    "aoi_term",
    "aoi_cpu_s",
    "sens_rss_waves",
    "sens_term",
    "sens_cpu_s",
    "error",
]


def _timed(func, *args):
    """``(result, cpu seconds)`` of one call."""
    start = time.process_time()
    result = func(*args)
    return result, time.process_time() - start


def _row_metrics(design, ref_design, scfg, base: dict) -> dict:
    """Both terms, their raw metrics and CPU cost for one design."""
    from optivibe_gym import scoring as sc
    from optivibe_gym.raydata import aoi_load

    out = dict(base)
    sc._METRIC_MEMO.clear()
    scale = sc._track(ref_design) / 100.0
    ref_aoi = aoi_load(ref_design)
    load, out["aoi_cpu_s"] = _timed(aoi_load, design)
    out["aoi_rms_deg"], out["aoi_max_deg"] = load["aoi_rms_deg"], load["aoi_max_deg"]
    out["aoi_term"] = sc._log_span_score(
        load["aoi_rms_deg"], ref_aoi["aoi_rms_deg"], scfg.aoi_span
    )
    sc._METRIC_MEMO.clear()
    ref_sens = sc.sensitivity_metrics(ref_design, scale, scfg.rings)
    sc._METRIC_MEMO.clear()
    sens, out["sens_cpu_s"] = _timed(sc.sensitivity_metrics, design, scale, scfg.rings)
    out["sens_rss_waves"] = sens["sens_rss_waves"]
    out["sens_term"] = sc._log_span_score(
        sens["sens_rss_waves"], ref_sens["sens_rss_waves"], scfg.sens_span
    )
    out["track_ratio"] = (
        sc._track(design) / sc._track(ref_design) if sc._track(ref_design) else math.nan
    )
    out["agreement"] = sc.agreement_score(design, ref_design)
    return out


def measure_row(args: tuple) -> list[dict]:
    """All records of one dataset row (runs in a worker process)."""
    row, seeds, cache = args
    from optivibe_gym.env import Env
    from optivibe_gym.scoring import limits_from, score
    from optivibe_gym.to_optiland import objective_efl

    head = {"lens_id": row.id, "lens_class": row.lens_class}
    records: list[dict] = []
    try:
        env = Env(tasks=[row], cache_dir=cache)
        efl = objective_efl(row.design)
        limits = limits_from(row.design, env.scfg)
        ref = env._measure(row.design, efl, limits)
        ref_total = score(ref, ref, efl, env.scfg)["total"]
        scfg = env.scfg
        records.append(
            _row_metrics(
                ref.design,
                ref.design,
                scfg,
                {
                    **head,
                    "seed": "",
                    "kind": "patent",
                    "ok": ref.ok,
                    "wfe_waves": ref.wfe_total,
                },
            )
        )
        for seed in seeds:
            broken, _, start, _ = env._fix_start(row, seed, efl, limits, ref, ref_total)
            records.append(
                _row_metrics(
                    broken,
                    ref.design,
                    scfg,
                    {
                        **head,
                        "seed": seed,
                        "kind": "start",
                        "ok": start.ok,
                        "wfe_waves": "",
                    },
                )
            )
            records.append(
                _row_metrics(
                    start.design,
                    ref.design,
                    scfg,
                    {
                        **head,
                        "seed": seed,
                        "kind": "baseline",
                        "ok": start.ok,
                        "wfe_waves": start.wfe_total,
                    },
                )
            )
    except Exception as exc:  # noqa: BLE001 - report the lens, keep going
        records.append({**head, "seed": "", "kind": "error", "error": repr(exc)})
    return records


def _finite(values):
    return [float(v) for v in values if v not in ("", None) and math.isfinite(float(v))]


def _mean(values) -> float:
    vals = _finite(values)
    return sum(vals) / len(vals) if vals else math.nan


def _spearman(xs, ys) -> tuple[float, int]:
    """Spearman correlation over the pairs where both are finite, and n."""
    from scipy.stats import spearmanr

    pairs = [
        (float(x), float(y))
        for x, y in zip(xs, ys, strict=True)
        if x not in ("", None)
        and y not in ("", None)
        and math.isfinite(float(x))
        and math.isfinite(float(y))
    ]
    if len(pairs) < 3:
        return math.nan, len(pairs)
    a, b = zip(*pairs, strict=True)
    return float(spearmanr(a, b).statistic), len(pairs)


def summarise(records: list[dict]) -> str:
    """The markdown summary of the measurement."""
    good = [r for r in records if r.get("kind") != "error"]
    errors = [r for r in records if r.get("kind") == "error"]
    by = {
        k: [r for r in good if r["kind"] == k] for k in ("patent", "start", "baseline")
    }
    lines = [
        "# Buildability terms: measurement",
        "",
        f"Lenses: {len(by['patent'])} patents, {len(by['start'])} breakage starts "
        f"(seeds drawn per lens), {len(by['baseline'])} polished baselines; "
        f"{len(errors)} lens(es) failed.",
        "",
        "## CPU seconds per lens and term",
        "",
        "| set | n | AOI mean s | AOI max s | sensitivity mean s | sensitivity max s |",
        "|---|---|---|---|---|---|",
    ]
    for kind, label in (
        ("patent", "patent"),
        ("start", "start (unpolished)"),
        ("baseline", "polished baseline"),
    ):
        rs = by[kind]
        a, s = (
            _finite([r["aoi_cpu_s"] for r in rs]),
            _finite([r["sens_cpu_s"] for r in rs]),
        )
        lines.append(
            f"| {label} | {len(rs)} | {_mean(a):.3f} | {max(a, default=math.nan):.3f} "
            f"| {_mean(s):.2f} | {max(s, default=math.nan):.2f} |"
        )
    lines += [
        "",
        "## Does the patent rank better than the baseline?",
        "",
        "The patent's term is 1.0 by definition. It ranks better on a term when the "
        "other lens's term is below 1 (strictly, with a 1e-6 tolerance). Raw: the "
        "patent's raw metric is lower than the other lens's.",
        "",
        "| term | compared with | n | patent better (term) | patent better (raw) | mean term | median term |",  # noqa: E501
        "|---|---|---|---|---|---|---|",
    ]
    patent_by_id = {r["lens_id"]: r for r in by["patent"]}
    for term, raw in (("aoi_term", "aoi_rms_deg"), ("sens_term", "sens_rss_waves")):
        for kind, label in (
            ("start", "unpolished start"),
            ("baseline", "polished baseline"),
        ):
            rs = [
                r
                for r in by[kind]
                if r["lens_id"] in patent_by_id and r["ok"] in (True, "True")
            ]
            terms = [float(r[term]) for r in rs]
            # A win needs the patent's own metric to be defined and the other
            # lens's term strictly below the patent's (a tie at 0 from two
            # failed traces is not a win).
            better = sum(
                1
                for r in rs
                if math.isfinite(float(patent_by_id[r["lens_id"]][raw]))
                and float(r[term]) < float(patent_by_id[r["lens_id"]][term]) - 1e-6
            )
            raw_better = sum(
                1
                for r in rs
                if math.isfinite(float(r[raw]))
                and float(patent_by_id[r["lens_id"]][raw]) < float(r[raw])
            )
            median = sorted(terms)[len(terms) // 2] if terms else math.nan
            n = max(len(rs), 1)
            lines.append(
                f"| {term.split('_')[0]} | {label} | {len(rs)} "
                f"| {better} ({100 * better / n:.0f}%) | {raw_better} ({100 * raw_better / n:.0f}%) "  # noqa: E501
                f"| {_mean(terms):.3f} | {median:.3f} |"
            )
    allr = by["start"] + by["baseline"]  # the patents are 42 identical (1, 1) points
    rho, n = _spearman([r["aoi_term"] for r in allr], [r["sens_term"] for r in allr])
    rho_b, n_b = _spearman(
        [r["aoi_term"] for r in by["baseline"]],
        [r["sens_term"] for r in by["baseline"]],
    )
    lines += ["", "## Saturation of the terms on the polished baselines", ""]
    lines += ["| term | n | at 0 | at the 1.2 cap | median |", "|---|---|---|---|---|"]
    for term in ("aoi_term", "sens_term"):
        vals = _finite([r[term] for r in by["baseline"]])
        if vals:
            at0 = sum(v <= 1e-9 for v in vals) / len(vals)
            cap = sum(v >= 1.2 - 1e-9 for v in vals) / len(vals)
            median = sorted(vals)[len(vals) // 2]
            lines.append(
                f"| {term.split('_')[0]} | {len(vals)} | {100 * at0:.0f}% | {100 * cap:.0f}% | {median:.3f} |"  # noqa: E501
            )
    lines += [
        "",
        "## Correlation of the two terms (Spearman)",
        "",
        f"- AOI term vs sensitivity term, starts and baselines (patents excluded): rho = {rho:.3f} (n = {n})",  # noqa: E501
        f"- same, polished baselines only: rho = {rho_b:.3f} (n = {n_b})",
        "",
        "## AOI load against track ratio and agreement",
        "",
        "Track ratio = polished track / patent track (the 1.10 cap and the agreement "
        "term are meant to stop low AOI being bought with a longer lens).",
        "",
        "| set | AOI rms vs track ratio (rho) | AOI rms vs agreement (rho) | n | mean AOI rms deg | mean track ratio | mean agreement |",  # noqa: E501
        "|---|---|---|---|---|---|---|",
    ]
    for kind in ("baseline", "start"):
        rs = by[kind]
        r1, n1 = _spearman(
            [r["aoi_rms_deg"] for r in rs], [r["track_ratio"] for r in rs]
        )
        r2, _ = _spearman([r["aoi_rms_deg"] for r in rs], [r["agreement"] for r in rs])
        lines.append(
            f"| {kind} | {r1:.3f} | {r2:.3f} | {n1} "
            f"| {_mean([r['aoi_rms_deg'] for r in rs]):.2f} "
            f"| {_mean([r['track_ratio'] for r in rs]):.3f} "
            f"| {_mean([r['agreement'] for r in rs]):.3f} |"
        )
    lines.append(
        f"\nPatent mean AOI rms: {_mean([r['aoi_rms_deg'] for r in by['patent']]):.2f} deg."  # noqa: E501
    )
    if errors:
        lines += ["", "## Failed lenses", ""] + [
            f"- {r['lens_id']}: {r['error']}" for r in errors
        ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    """Run the measurement and write the CSV and the markdown summary."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", default="~/optivibe-training/data/patent_gym_camera_mtf")
    ap.add_argument("--out", default="gym/docs/results")
    ap.add_argument("--seeds", type=int, default=3, help="breakage seeds 0..N-1")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="first N rows only (testing)")
    ap.add_argument(
        "--from-csv", default=None, help="only re-write the summary from this CSV"
    )
    ap.add_argument("--ids", default="", help="comma-separated row ids only")
    ap.add_argument("--cache", default=None, help="measurement cache dir")
    args = ap.parse_args(argv)

    if args.from_csv:
        with open(args.from_csv, newline="") as fh:
            summary = summarise(list(csv.DictReader(fh)))
        Path(args.out).mkdir(parents=True, exist_ok=True)
        (Path(args.out) / "build_terms_summary.md").write_text(
            summary, encoding="utf-8"
        )
        print(summary)
        return 0

    from optivibe_gym.patent_loader import load_dataset

    rows = load_dataset(Path(args.data).expanduser())
    if args.ids:
        wanted = set(args.ids.split(","))
        rows = [r for r in rows if r.id in wanted]
    if args.limit:
        rows = rows[: args.limit]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = Path(args.cache) if args.cache else out / "cache"
    jobs = [(row, range(args.seeds), cache) for row in rows]
    print(f"{len(rows)} rows, {args.workers} workers", file=sys.stderr, flush=True)
    records: list[dict] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, recs in enumerate(pool.map(measure_row, jobs), 1):
            records += recs
            print(
                f"{i}/{len(rows)} {recs[0].get('lens_id')}", file=sys.stderr, flush=True
            )
    with open(out / "build_terms.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    summary = summarise(records)
    (out / "build_terms_summary.md").write_text(summary, encoding="utf-8")
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
