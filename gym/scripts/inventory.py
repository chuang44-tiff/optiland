"""Print a Markdown inventory of every lens dataset and pipeline artifact.

Read-only. Walks the gym's dataset directories and the agy transcription
pipeline under the user's home directory and prints counts as Markdown, so
``gym/docs/data-inventory.md`` can be regenerated::

    python3 -I gym/scripts/inventory.py

Stdlib only; it imports nothing from the gym. Every JSON / JSONL file it reads
is untrusted data: it is parsed with ``json`` and never executed. The
``*-targets.py`` files hold ``TARGETS = [...]``; the prefix is stripped and the
rest parsed as JSON. Patent page text is never opened, only counted.

The only subprocess is ``sha256sum -c`` (read-only) inside a dataset dir.
Paths are printed with ``~/`` in place of the home directory.
"""

from __future__ import annotations

import collections
import datetime as _dt
import json
import re
import subprocess
from pathlib import Path
from typing import Any

HOME = Path.home()
DATA = HOME / "optivibe-training" / "data"
PIPE = HOME / "optivibe-pipeline"
AGY = PIPE / "gym-pipeline" / "agy-tx"
IR = PIPE / "ir-parked"
DRAFTS = PIPE / "drafts"
PAGES = PIPE / "patent-pages"
PAGES_ALT = PIPE / "gym-pipeline" / "patent-pages"

DATASETS: list[tuple[str, str]] = [
    ("patent_gym_camera_mtf", "LIVE: run 4 trains on it"),
    (
        "patent_gym_camera_mtf-w3-staged",
        "STAGED for run 5 (swaps in after the trainer confirms its 23:00 snapshot)",
    ),
    ("patent_gym_agy", "older"),
    ("patent_gym_agy_mtf", "older"),
    ("patent_gym_agy_stable", "older"),
]
WORK_DIRS = [
    "snow1-w1",
    "snow1-w1p",
    "snow1-w3",
    "nikon-w1",
    "micro2-out",
    "micro2-stable",
]
SKIP_JSONL = {"notes.jsonl", "_held.jsonl"}
EX_RE = re.compile(r"-ex\d+$")
CLASS_PREFIX_RE = re.compile(r"^[A-Z]{1,3}\d*-")
# First US utility patent granted in 1976 (6 Jan 1976). Used only as a proxy
# for "pre-1976": the lead files carry no grant year.
US_1976_FIRST = 3930271


# --------------------------------------------------------------------------- helpers


def tilde(p: Path | str) -> str:
    """Return ``p`` with the home directory replaced by ``~``.

    Args:
        p: A path.

    Returns:
        The path as a string, starting with ``~/`` when under the home dir.
    """
    s = str(p)
    h = str(HOME)
    return "~" + s[len(h) :] if s == h or s.startswith(h + "/") else s


def cell(v: Any, limit: int = 80) -> str:
    """Make an untrusted value safe for a Markdown table cell.

    Args:
        v: Any value read from a data file.
        limit: Maximum length kept.

    Returns:
        A single-line string with ``|`` and backticks escaped.
    """
    s = (
        str(v)
        .replace("\r", " ")
        .replace("\n", " ")
        .replace("|", "\\|")
        .replace("`", "'")
    )
    return s if len(s) <= limit else s[: limit - 3] + "..."


def mtime(p: Path) -> str:
    """Return the local modification time of ``p`` as ``YYYY-MM-DD HH:MM``.

    Args:
        p: A path that exists.

    Returns:
        The formatted mtime, or ``?`` if it cannot be read.
    """
    try:
        return _dt.datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
    except OSError:
        return "?"


def load_json(p: Path) -> tuple[Any, str | None]:
    """Parse a JSON file as data.

    Args:
        p: Path to the file.

    Returns:
        ``(value, None)`` on success, ``(None, error)`` otherwise.
    """
    try:
        return json.loads(p.read_text(encoding="utf-8")), None
    except (OSError, ValueError) as e:
        return None, f"{type(e).__name__}: {e}"


def read_jsonl(p: Path) -> tuple[list[dict[str, Any]], int]:
    """Parse a JSONL file line by line.

    Args:
        p: Path to the file.

    Returns:
        The parsed object rows and the number of malformed or non-object lines.
    """
    rows: list[dict[str, Any]] = []
    bad = 0
    try:
        text = p.read_text(encoding="utf-8")
    except OSError:
        return rows, -1
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            bad += 1
            continue
        if isinstance(obj, dict):
            rows.append(obj)
        else:
            bad += 1
    return rows, bad


def load_targets(p: Path) -> tuple[list[Any] | None, str | None]:
    """Load a ``*-targets.py`` file as JSON without executing it.

    Args:
        p: Path to the targets file.

    Returns:
        ``(targets, None)`` on success, ``(None, error)`` otherwise.
    """
    try:
        text = p.read_text(encoding="utf-8").lstrip()
    except OSError as e:
        return None, str(e)
    prefix = "TARGETS = "
    if not text.startswith(prefix):
        return None, "does not start with 'TARGETS = '"
    try:
        v = json.loads(text[len(prefix) :])
    except ValueError as e:
        return None, f"not JSON after the prefix: {e}"
    return (v, None) if isinstance(v, list) else (None, "TARGETS is not a list")


def patent_of(row_id: str) -> str:
    """Strip a trailing ``-exN`` from a row id.

    Args:
        row_id: A dataset row id such as ``US3994576-ex1``.

    Returns:
        The patent part of the id.
    """
    return EX_RE.sub("", row_id)


def pipe_patent(unit_id: str) -> str:
    """Strip the class prefix (``G1-``) and ``-exN`` from a pipeline unit id.

    Args:
        unit_id: A pipeline id such as ``G1-US10191257B2-ex1``.

    Returns:
        The patent number with kind code.
    """
    return patent_of(CLASS_PREFIX_RE.sub("", unit_id, count=1))


def class_rows(d: Path) -> dict[str, list[dict[str, Any]]]:
    """Collect gym rows from ``<d>/<class>/*.jsonl``, skipping notes and held files.

    Args:
        d: A gym-layout directory.

    Returns:
        Map of class sub-directory name to its parsed rows. Malformed lines are
        counted under the key ``"__bad__"`` as a one-element list holding
        ``{"n": count}``.
    """
    out: dict[str, list[dict[str, Any]]] = {}
    bad = 0
    for f in sorted(d.glob("*/*.jsonl")):
        if f.name in SKIP_JSONL:
            continue
        rows, b = read_jsonl(f)
        bad += max(b, 0)
        out.setdefault(f.parent.name, []).extend(rows)
    if bad:
        out["__bad__"] = [{"n": bad}]
    return out


def first_line(p: Path) -> str:
    """Return the first line of a text file.

    Args:
        p: Path to the file.

    Returns:
        The stripped first line, or ``(unreadable)``.
    """
    try:
        with p.open(encoding="utf-8", errors="replace") as fh:
            return fh.readline().strip()
    except OSError:
        return "(unreadable)"


def gen_key(name: str) -> tuple[str, int, str]:
    """Sort key for generation dirs such as ``gym``, ``gym2``, ``gym2.old``.

    Args:
        name: Directory or file stem.

    Returns:
        A key that orders ``x < x2 < x3`` and puts suffixes last.
    """
    m = re.match(r"^([a-z]+?)(\d*)(\..*)?$", name)
    if not m:
        return (name, 0, "")
    return (m.group(1), int(m.group(2) or 1), m.group(3) or "")


# --------------------------------------------------------------------------- sections


def section_datasets(out: list[str], facts: dict[str, Any]) -> None:
    """Inventory the dataset directories under ``~/optivibe-training/data``.

    Args:
        out: Output lines, appended to.
        facts: Shared results for the summary and the gaps section.
    """
    out.append("## 1. Dataset directories (`" + tilde(DATA) + "/`)\n")
    if not DATA.is_dir():
        out.append(f"**Missing:** `{tilde(DATA)}` does not exist or is unreadable.\n")
        return
    known = {n for n, _ in DATASETS}
    extra = sorted(p.name for p in DATA.iterdir() if p.is_dir() and p.name not in known)
    for name, role in DATASETS + [(n, "not in the known list") for n in extra]:
        d = DATA / name
        out.append(f"### `{name}`: {role}\n")
        if not d.is_dir():
            out.append("**Missing:** directory does not exist.\n")
            continue
        rows_by_dir = class_rows(d)
        bad = rows_by_dir.pop("__bad__", [{"n": 0}])[0]["n"]
        by_class: collections.Counter[str] = collections.Counter()
        pats_by_class: dict[str, set[str]] = collections.defaultdict(set)
        mismatched = 0
        ids: list[str] = []
        for sub, rows in rows_by_dir.items():
            for r in rows:
                lc = str(r.get("lens_class"))
                by_class[lc] += 1
                if lc != sub:
                    mismatched += 1
                rid = str(r.get("id"))
                ids.append(rid)
                pats_by_class[lc].add(patent_of(rid))
        aliases_raw, aerr = (
            load_json(d / "patent_aliases.json")
            if (d / "patent_aliases.json").exists()
            else (None, None)
        )
        aliases: dict[str, str] = {}
        if isinstance(aliases_raw, dict):
            aliases = {str(k): str(v) for k, v in aliases_raw.items()}
        pats = {patent_of(i) for i in ids}
        pats_alias = {aliases.get(p, p) for p in pats}
        total = sum(by_class.values())
        facts.setdefault("datasets", {})[name] = {
            "rows": total,
            "by_class": dict(by_class),
            "patents_by_class": {
                k: len({aliases.get(p, p) for p in v}) for k, v in pats_by_class.items()
            },
            "ids": set(ids),
        }
        out.append("| lens_class | rows | distinct patents (after aliases) |")
        out.append("|---|---:|---:|")
        for lc in sorted(by_class):
            n_alias = len({aliases.get(p, p) for p in pats_by_class[lc]})
            out.append(f"| {cell(lc)} | {by_class[lc]} | {n_alias} |")
        out.append(f"| **total** | **{total}** | **{len(pats_alias)}** |\n")
        out.append(f"- Distinct patents (id with `-exN` stripped): {len(pats)}")
        if (d / "patent_aliases.json").exists():
            if aerr or not isinstance(aliases_raw, dict):
                out.append(f"- `patent_aliases.json`: unreadable ({cell(aerr)})")
            else:
                out.append(
                    f"- After `patent_aliases.json` ({len(aliases)} aliases): "
                    f"{len(pats_alias)}"
                )
        else:
            out.append("- `patent_aliases.json`: absent")
        if len(ids) != len(set(ids)):
            out.append(f"- **Duplicate row ids:** {len(ids) - len(set(ids))}")
        if mismatched:
            out.append(
                f"- **Rows whose lens_class differs from their dir:** {mismatched}"
            )
        if bad:
            out.append(f"- **Malformed JSONL lines:** {bad}")
        sums = d / "SHA256SUMS"
        if sums.exists():
            try:
                res = subprocess.run(
                    ["sha256sum", "-c", "SHA256SUMS"],
                    cwd=d,
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=120,
                )
                lines = [ln for ln in res.stdout.splitlines() if ln.strip()]
                ok = sum(1 for ln in lines if ln.endswith(": OK"))
                fails = [ln for ln in lines if not ln.endswith(": OK")]
                verdict = (
                    "verifies" if res.returncode == 0 and not fails else "**FAILS**"
                )
                out.append(
                    f"- `sha256sum -c SHA256SUMS`: {verdict} "
                    f"(exit {res.returncode}, {ok} OK, {len(fails)} not OK)"
                )
                for ln in fails:
                    out.append(f"  - {cell(ln, 120)}")
                for ln in res.stderr.splitlines():
                    out.append(f"  - stderr: {cell(ln, 120)}")
                listed = set()
                for ln in sums.read_text(
                    encoding="utf-8", errors="replace"
                ).splitlines():
                    parts = ln.split(None, 1)
                    if len(parts) == 2:
                        listed.add(parts[1].lstrip("*").removeprefix("./"))
                every = {
                    str(f.relative_to(d))
                    for f in d.rglob("*")
                    if f.is_file() and f.name != "SHA256SUMS"
                }
                uncovered = sorted(every - listed)
                if uncovered:
                    out.append(
                        "- Files not covered by SHA256SUMS: "
                        + ", ".join(f"`{cell(u)}`" for u in uncovered)
                    )
            except (OSError, subprocess.SubprocessError) as e:
                out.append(f"- `sha256sum -c`: could not run ({cell(e)})")
        else:
            out.append("- SHA256SUMS: absent")
        out.append("\n<details><summary>File mtimes</summary>\n")
        out.append("| file | bytes | mtime |")
        out.append("|---|---:|---|")
        for f in sorted(p for p in d.rglob("*") if p.is_file()):
            out.append(
                f"| `{cell(f.relative_to(d))}` | {f.stat().st_size} | {mtime(f)} |"
            )
        out.append("\n</details>\n")


def section_batches(out: list[str], facts: dict[str, Any]) -> None:
    """Inventory the agy batch directories (``agy-*``) under the agy-tx dir.

    Args:
        out: Output lines, appended to.
        facts: Shared results for the summary and the gaps section.
    """
    out.append(f"## 2. agy transcription batches (`{tilde(AGY)}/agy-*`)\n")
    if not AGY.is_dir():
        out.append(f"**Missing:** `{tilde(AGY)}` does not exist or is unreadable.\n")
        return
    out.append(
        "Targets come from `<name>-targets.py` (parsed as JSON, never executed). "
        "Stages are counted from `results/` file-name prefixes. `final.json` holds "
        "the examples the readers found; `status.json` holds one verdict per target.\n"
    )
    out.append(
        "| batch | targets file | targets | transA | transB | arb | other results "
        "| final.json | final examples | status: not found | newest results mtime |"
    )
    out.append("|---|---|---:|---:|---:|---:|---:|---|---:|---:|---|")
    batches = sorted(
        p for p in AGY.iterdir() if p.is_dir() and p.name.startswith("agy-")
    )
    for b in batches:
        stem = b.name.removeprefix("agy-")
        stem = re.sub(r"-run\d+$", "", stem)
        tf = AGY / f"{stem}-targets.py"
        if tf.exists():
            targets, terr = load_targets(tf)
            tname = f"`{tf.name}`"
            tcount = (
                str(len(targets))
                if targets is not None
                else f"unparseable ({cell(terr)})"
            )
        else:
            targets, tname, tcount = None, "no targets file", "-"
        stages: collections.Counter[str] = collections.Counter()
        newest = None
        res = b / "results"
        if res.is_dir():
            for f in res.iterdir():
                pre = f.name.split("-", 1)[0]
                stages[pre if pre in ("transA", "transB", "arb") else "other"] += 1
                m = f.stat().st_mtime
                newest = m if newest is None or m > newest else newest
        fj = b / "final.json"
        fin, _ = load_json(fj) if fj.exists() else (None, None)
        st, _ = (
            load_json(b / "status.json")
            if (b / "status.json").exists()
            else (None, None)
        )
        nf = (
            sum(1 for v in st.values() if "not found" in str(v))
            if isinstance(st, dict)
            else "-"
        )
        newest_s = (
            _dt.datetime.fromtimestamp(newest).strftime("%Y-%m-%d %H:%M")
            if newest
            else "-"
        )
        out.append(
            f"| `{b.name}` | {tname} | {tcount} | {stages['transA']} "
            f"| {stages['transB']} "
            f"| {stages['arb']} | {stages['other']} | {'yes' if fj.exists() else 'no'} "
            f"| {len(fin) if isinstance(fin, dict) else '-'} | {nf} | {newest_s} |"
        )
        facts.setdefault("batches", {})[b.name] = {
            "targets": len(targets) if targets is not None else None,
            "stages": dict(stages),
            "final": fj.exists(),
            "final_n": len(fin) if isinstance(fin, dict) else None,
            "status": st if isinstance(st, dict) else None,
        }
    out.append("")


def section_workdirs(out: list[str], facts: dict[str, Any]) -> None:
    """Inventory converter / check / stabilise work dirs under the agy-tx dir.

    Args:
        out: Output lines, appended to.
        facts: Shared results for the summary and the gaps section.
    """
    out.append(f"## 3. Converter work dirs (`{tilde(AGY)}/<work dir>`)\n")
    out.append(
        "Each generation is listed with its mtime; the highest number is the latest "
        "(`.old` dirs are superseded copies). `gymN` = converter output (rows, with "
        "`check.pass` true/false; `_held.jsonl` counted separately), "
        "`passN` = rows that passed the paraxial check, "
        "`stableN` = rows kept by stabilise. "
        "`notes.jsonl` is never counted.\n"
    )
    for name in WORK_DIRS:
        d = AGY / name
        out.append(f"### `{name}`\n")
        if not d.is_dir():
            out.append("Absent.\n")
            continue
        subs = sorted(
            (p for p in d.iterdir() if p.is_dir()), key=lambda p: gen_key(p.name)
        )
        out.append("| dir | rows | check.pass true | check.pass false | held | mtime |")
        out.append("|---|---:|---:|---:|---:|---|")
        info: dict[str, dict[str, int]] = {}
        # A dir with gym*/pass*/stable* generations is listed per generation;
        # otherwise (micro2-out) the dir itself is a gym-layout dir.
        gens = [p for p in subs if gen_key(p.name)[0] in ("gym", "pass", "stable")]
        targets = gens if gens else [d]
        for s in targets:
            per = class_rows(s)
            per.pop("__bad__", None)
            rows = [r for v in per.values() for r in v]
            t = sum(
                1
                for r in rows
                if isinstance(r.get("check"), dict) and r["check"].get("pass") is True
            )
            f = sum(
                1
                for r in rows
                if isinstance(r.get("check"), dict) and r["check"].get("pass") is False
            )
            held, _ = (
                read_jsonl(s / "_held.jsonl")
                if (s / "_held.jsonl").exists()
                else ([], 0)
            )
            label = s.name if s != d else "(this dir)"
            if s.name.endswith(".old"):
                label += " (superseded)"
            out.append(
                f"| `{label}` | {len(rows)} | {t} | {f} | {len(held)} | {mtime(s)} |"
            )
            info[s.name] = {"rows": len(rows), "true": t, "false": f, "held": len(held)}
        out.append("")
        # Cross-check gymN pass count against passN rows.
        for g, v in sorted(info.items()):
            m = re.match(r"^gym(\d*)$", g)
            if m and f"pass{m.group(1)}" in info:
                p = info[f"pass{m.group(1)}"]["rows"]
                tag = "match" if p == v["true"] else "**MISMATCH**"
                out.append(
                    f"- `{g}` check.pass true = {v['true']}; "
                    f"`pass{m.group(1)}` rows = {p}: {tag}"
                )
        logs = sorted(d.glob("stabilise*.log"), key=lambda p: gen_key(p.stem))
        for lg in logs:
            out.append(
                f"- `{lg.name}` ({mtime(lg)}): first line `{cell(first_line(lg))}`"
            )
        if not logs:
            out.append("- No `stabilise*.log`.")
        fj = d / "final.json"
        if fj.exists():
            fin, _ = load_json(fj)
            out.append(
                f"- `final.json` copy: "
                f"{len(fin) if isinstance(fin, dict) else 'unreadable'} examples"
            )
        out.append("")
        facts.setdefault("work", {})[name] = info


def section_leads(out: list[str], facts: dict[str, Any]) -> None:
    """Inventory crawl leads, spec re-reads and converter backups.

    Args:
        out: Output lines, appended to.
        facts: Shared results for the summary and the gaps section.
    """
    out.append("## 4. Leads, spec re-reads, converters\n")
    out.append("### Leads\n")
    for fname in ("gym-snowball.json", "nikon-leads.json"):
        p = AGY / fname
        out.append(f"**`{fname}`** ({mtime(p) if p.exists() else 'absent'})\n")
        data, err = load_json(p) if p.exists() else (None, "absent")
        if not isinstance(data, dict):
            out.append(f"Unreadable: {cell(err)}\n")
            continue
        out.append("| class | leads | table_score > 0 |")
        out.append("|---|---:|---:|")
        tl = tp = 0
        for c in sorted(data):
            ls = data[c] if isinstance(data[c], list) else []
            pos = sum(
                1
                for x in ls
                if isinstance(x, dict)
                and isinstance(x.get("table_score"), (int, float))
                and x["table_score"] > 0
            )
            tl += len(ls)
            tp += pos
            out.append(f"| {cell(c)} | {len(ls)} | {pos} |")
        out.append(f"| **total** | **{tl}** | **{tp}** |\n")
        facts[fname] = data
    md = AGY / "leads-nikon-cameragossip.md"
    out.append(f"**`{md.name}`** ({mtime(md) if md.exists() else 'absent'})\n")
    if md.exists():
        out.append(
            "Leads only (patent numbers from a third-party list); "
            "gym rows come only from agy transcriptions. Tokens per category line:\n"
        )
        out.append("| category | patent tokens |")
        out.append("|---|---:|")
        tot = 0
        for ln in md.read_text(encoding="utf-8", errors="replace").splitlines():
            m = re.match(r"^([a-z][a-z-]*): (.+)$", ln.strip())
            if m:
                n = len(m.group(2).split())
                tot += n
                out.append(f"| {cell(m.group(1))} | {n} |")
        out.append(f"| **total** | **{tot}** |\n")
    out.append("### Spec re-reads (`spec-reread-*.json`)\n")
    out.append("| file | ids | field agreed | fno agreed | mtime |")
    out.append("|---|---:|---:|---:|---|")
    for p in sorted(AGY.glob("spec-reread-*.json")):
        d, err = load_json(p)
        if not isinstance(d, dict):
            out.append(f"| `{p.name}` | unreadable | | | {mtime(p)} |")
            continue
        fa = sum(
            1
            for v in d.values()
            if isinstance(v, dict) and v.get("field_agreed") is True
        )
        fn = sum(
            1 for v in d.values() if isinstance(v, dict) and v.get("fno_agreed") is True
        )
        out.append(f"| `{p.name}` | {len(d)} | {fa} | {fn} | {mtime(p)} |")
    out.append("")
    out.append("### Converters\n")
    for name in ("to_gym.py", "micro_to_gym.py", "eyep_to_gym.py"):
        p = AGY / name
        out.append(f"- `{name}`: {mtime(p) if p.exists() else 'absent'}")
    backups = sorted(p.name for p in AGY.glob("to_gym.pre-*.py"))
    out.append(
        "- Backups (`to_gym.pre-*.py`): "
        + (", ".join(f"`{b}`" for b in backups) or "none")
    )
    out.append("")


def section_ir(out: list[str], facts: dict[str, Any]) -> None:
    """Inventory the parked IR database.

    Args:
        out: Output lines, appended to.
        facts: Shared results for the summary and the gaps section.
    """
    out.append(f"## 5. IR database, parked (`{tilde(IR)}/`)\n")
    out.append("Kept for future use. **Never fed into the gym.**\n")
    if not IR.is_dir():
        out.append("**Missing.**\n")
        return
    tf = IR / "ir-targets.py"
    targets, terr = load_targets(tf) if tf.exists() else (None, "absent")
    fin, ferr = load_json(IR / "agy-ir" / "final.json")
    st, _ = load_json(IR / "agy-ir" / "status.json")
    stages: collections.Counter[str] = collections.Counter()
    if (IR / "agy-ir" / "results").is_dir():
        for f in (IR / "agy-ir" / "results").iterdir():
            stages[f.name.split("-", 1)[0]] += 1
    n_st = len(st) if isinstance(st, dict) else "unreadable"
    n_nf = (
        sum(1 for v in st.values() if "not found" in str(v))
        if isinstance(st, dict)
        else "-"
    )
    out.append(
        f"- `ir-targets.py`: "
        f"{len(targets) if targets is not None else cell(terr)} targets"
    )
    out.append(f"- `agy-ir/status.json`: {n_st} entries, {n_nf} not found")
    out.append(
        f"- `agy-ir/results`: transA {stages['transA']}, transB {stages['transB']}, "
        f"arb {stages['arb']}"
    )
    if not isinstance(fin, dict):
        out.append(f"- `agy-ir/final.json`: unreadable ({cell(ferr)})\n")
        return
    pats = {pipe_patent(k) for k in fin}
    with_table = sum(
        1
        for v in fin.values()
        if isinstance(v, dict) and isinstance(v.get("surfaces"), list) and v["surfaces"]
    )
    out.append(
        f"- `agy-ir/final.json` ({mtime(IR / 'agy-ir' / 'final.json')}): "
        f"**{len(fin)} examples**, {len(pats)} distinct patents, "
        f"{with_table} examples with a non-empty surface table"
    )
    il: collections.Counter[str] = collections.Counter(
        str(v.get("index_line")) for v in fin.values() if isinstance(v, dict)
    )
    out.append("\n| index_line (raw, as transcribed) | examples |")
    out.append("|---|---:|")
    for k, n in sorted(il.items(), key=lambda kv: (-kv[1], kv[0])):
        out.append(f"| {cell(k)} | {n} |")
    out.append("")
    other = sorted(p.name for p in IR.iterdir() if p.is_file())
    out.append("Other files: " + ", ".join(f"`{cell(o)}`" for o in other) + "\n")
    facts["ir"] = {
        "examples": len(fin),
        "patents": len(pats),
        "table": with_table,
        "not_stated": il.get("NOT STATED", 0),
        "targets": len(targets) if targets is not None else None,
    }


def section_files(out: list[str]) -> None:
    """List drafts and summarise the patent page store without opening pages.

    Args:
        out: Output lines, appended to.
    """
    out.append(f"## 6. Drafts (`{tilde(DRAFTS)}/`)\n")
    if DRAFTS.is_dir():
        for p in sorted(DRAFTS.iterdir()):
            sz = p.stat().st_size if p.is_file() else "dir"
            out.append(f"- `{cell(p.name)}` ({sz} bytes, {mtime(p)})")
        out.append("")
    else:
        out.append("**Missing.**\n")
    out.append(f"## 7. Patent page store (`{tilde(PAGES)}/`)\n")
    out.append("Pages are untrusted text and are not opened; only counted.\n")
    for p in (PAGES, PAGES_ALT):
        if p.is_dir():
            files = [f for f in p.rglob("*") if f.is_file()]
            size = sum(f.stat().st_size for f in files)
            out.append(
                f"- `{tilde(p)}/`: {len(files)} files, {size} bytes "
                f"({size / 1e6:.1f} MB)"
            )
        else:
            out.append(f"- `{tilde(p)}/`: **does not exist**")
    out.append("")


def section_gaps(out: list[str], facts: dict[str, Any]) -> None:
    """Write the Known gaps section from facts gathered above.

    Args:
        out: Output lines, appended to.
        facts: Shared results from the other sections.
    """
    out.append("## 8. Known gaps (computed from the files)\n")
    b = facts.get("batches", {})
    # Microscope.
    m1 = b.get("agy-micro1", {})
    m2 = b.get("agy-micro2", {})
    out.append("### Microscope\n")
    if m1:
        s = m1["stages"]
        out.append(
            f"- **micro1** (snapshot of a job that may be running): "
            f"{m1['targets']} targets; "
            f"results transA {s.get('transA', 0)}, transB {s.get('transB', 0)}, "
            f"arb {s.get('arb', 0)}; "
            f"final.json {'present' if m1['final'] else 'absent'}. "
            "No micro1 example is in any converted set yet."
        )
    if m2:
        out.append(
            f"- **micro2**: {m2['targets']} targets, final.json "
            f"{m2['final_n']} examples found."
        )
    mo = AGY / "micro2-out"
    mtg = AGY / "micro_to_gym.py"
    if mo.is_dir():
        per = class_rows(mo)
        per.pop("__bad__", None)
        rows = [r for v in per.values() for r in v]
        classes = sorted({str(r.get("lens_class")) for r in rows})
        out.append(
            f"- `micro2-out/` ({mtime(mo)}) holds {len(rows)} rows with lens_class "
            f"{', '.join(classes)}. `micro_to_gym.py` ({mtime(mtg)}) writes "
            "`microscope-dry` / `microscope-immersion`, so these rows came through "
            "the camera converter `to_gym.py`; "
            "`micro2-out` also predates `micro_to_gym.py`."
        )
    # micro_to_gym writes wherever its OUT_JSONL argument points, so search
    # every JSONL under both trees (substring test on the text; nothing runs).
    mtg_rows: list[Path] = []
    for root in (PIPE, DATA):
        if not root.is_dir():
            continue
        for p in sorted(root.rglob("*.jsonl")):
            try:
                text = p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if "microscope-dry" in text or "microscope-immersion" in text:
                mtg_rows.append(p)
    out.append(
        "- JSONL files with `microscope-dry`/`-immersion` rows (micro_to_gym "
        f"output), searched under `{tilde(PIPE)}/` and `{tilde(DATA)}/`: "
        + (
            ", ".join(f"`{tilde(p)}`" for p in mtg_rows)
            if mtg_rows
            else "**none**: no micro_to_gym output exists in either tree."
        )
    )
    micro_total = sum(
        (b.get(k, {}).get("final_n") or 0) for k in ("agy-micro1", "agy-micro2")
    )
    facts["micro_transcribed"] = micro_total
    out.append(
        f"- Microscope examples with an agy final transcription: {micro_total}.\n"
    )
    # Nikon pre-1976.
    out.append("### Pre-1976 Nikon leads\n")
    leads = facts.get("nikon-leads.json") or {}
    tf = AGY / "nikon-targets.py"
    tg, _ = load_targets(tf) if tf.exists() else (None, None)
    targeted = {str(t.get("patent")) for t in (tg or []) if isinstance(t, dict)}
    st = (b.get("agy-nikon") or {}).get("status") or {}
    fin, _ = load_json(AGY / "agy-nikon" / "final.json")
    fin = fin if isinstance(fin, dict) else {}
    out.append(
        f"Method: a US number below {US_1976_FIRST:,} (the first grant of 1976) "
        "counts as pre-1976; the lead files carry no year.\n"
    )
    stg_ids = (
        facts.get("datasets", {}).get("patent_gym_camera_mtf-w3-staged") or {}
    ).get("ids", set())
    out.append(
        "| lead | class | table_score | targeted in agy-nikon | agy-nikon outcome "
        "| staged rows |"
    )
    out.append("|---|---|---:|---|---|---|")
    pre = 0
    for c in sorted(leads):
        for x in leads[c] if isinstance(leads[c], list) else []:
            if not isinstance(x, dict):
                continue
            m = re.match(r"^US(\d+)", str(x.get("id", "")))
            if not m or int(m.group(1)) >= US_1976_FIRST:
                continue
            pre += 1
            pid = str(x.get("id"))
            outcome = "-"
            if pid in targeted:
                keys = sorted(k for k in st if pipe_patent(k) == pid)
                parts = []
                for k in keys:
                    ex = k.rsplit("-", 1)[-1]
                    if "not found" in str(st[k]):
                        parts.append(f"{ex} not found")
                    else:
                        probs = (fin.get(k) or {}).get("problems") or []
                        ptxt = " ".join(str(q) for q in probs)
                        kinds = []
                        if re.search(r"##STR|##EQU|image", ptxt, re.I):
                            kinds.append("image placeholder")
                        if re.search(r"OCR|garbl|missing|omit", ptxt, re.I):
                            kinds.append("OCR loss")
                        note = f"{len(probs)} problems" if probs else ""
                        if kinds:
                            note += ": " + ", ".join(kinds)
                        parts.append(
                            f"{ex} transcribed" + (f" ({note})" if note else "")
                        )
                outcome = "; ".join(parts) or "no status"
            in_stg = sorted(i for i in stg_ids if patent_of(i) == f"US{m.group(1)}")
            out.append(
                f"| {cell(pid)} | {cell(c)} | {x.get('table_score')} | "
                f"{'yes' if pid in targeted else 'no'} | {outcome} | "
                f"{', '.join(cell(i) for i in in_stg) or '-'} |"
            )
    out.append(f"\n{pre} pre-1976 leads by this method.")
    zero_post = sorted(
        str(x.get("id"))
        for c in leads
        for x in (leads[c] if isinstance(leads[c], list) else [])
        if isinstance(x, dict)
        and x.get("table_score") == 0
        and not (
            re.match(r"^US(\d+)", str(x.get("id", "")))
            and int(re.match(r"^US(\d+)", str(x.get("id")))[1]) < US_1976_FIRST
        )
    )
    if zero_post:
        out.append(
            f"Post-1976 leads with table_score 0 (not targeted): "
            f"{', '.join(zero_post)}."
        )
    out.append("")
    # IR.
    ir = facts.get("ir")
    out.append("### IR index line\n")
    if ir:
        out.append(
            f"- {ir['not_stated']} of {ir['examples']} IR examples have `index_line` "
            "= `NOT STATED`. The IR set is parked and is never fed into the gym.\n"
        )
    # Thin classes.
    out.append("### Class balance in the staged set\n")
    ds = facts.get("datasets", {})
    stg = ds.get("patent_gym_camera_mtf-w3-staged")
    live = ds.get("patent_gym_camera_mtf")
    if stg:
        out.append("| lens_class | staged rows | staged patents | live rows |")
        out.append("|---|---:|---:|---:|")
        for lc, n in sorted(stg["by_class"].items(), key=lambda kv: (kv[1], kv[0])):
            lr = live["by_class"].get(lc, 0) if live else "-"
            out.append(
                f"| {cell(lc)} | {n} | {stg['patents_by_class'].get(lc, 0)} | {lr} |"
            )
        out.append("")
        # Provenance cross-check of the staged ids.
        prov: dict[str, set[str]] = {}
        for wd, gen in (("snow1-w3", "stable2"), ("nikon-w1", "stable2")):
            p = AGY / wd / gen
            if p.is_dir():
                per = class_rows(p)
                per.pop("__bad__", None)
                wids = {str(r.get("id")) for v in per.values() for r in v}
                prov[wd] = wids
                out.append(
                    f"- Staged ids also in `{wd}/{gen}`: "
                    f"{len(stg['ids'] & wids)} of {len(wids)}"
                )
        if live:
            out.append(
                f"- Staged ids also in the live set: {len(stg['ids'] & live['ids'])} "
                f"(live {len(live['ids'])}, staged {len(stg['ids'])})"
            )
            union = set(live["ids"]) | prov.get("snow1-w3", set())
            only_nikon = (stg["ids"] - union) & prov.get("nikon-w1", set())
            uncovered = stg["ids"] - union - prov.get("nikon-w1", set())
            out.append(
                f"- Staged ids found only in `nikon-w1/stable2`: {len(only_nikon)}; "
                f"staged ids in none of live, snow1-w3/stable2, nikon-w1/stable2: "
                f"{len(uncovered)}"
            )
        out.append("")


def main() -> None:
    """Build the inventory and print it as Markdown on stdout."""
    out: list[str] = []
    facts: dict[str, Any] = {}
    out.append(
        "<!-- generated by gym/scripts/inventory.py; do not edit below by hand -->\n"
    )
    body: list[str] = []
    section_datasets(body, facts)
    section_batches(body, facts)
    section_workdirs(body, facts)
    section_leads(body, facts)
    section_ir(body, facts)
    section_files(body)
    section_gaps(body, facts)
    ds = facts.get("datasets", {})
    out.append("## Totals\n")
    out.append("| item | count |")
    out.append("|---|---:|")
    for name, label in (
        ("patent_gym_camera_mtf", "rows live (run 4)"),
        ("patent_gym_camera_mtf-w3-staged", "rows staged (run 5)"),
    ):
        out.append(f"| {label} | {ds.get(name, {}).get('rows', 'missing')} |")
    out.append(
        f"| IR examples (parked) | {facts.get('ir', {}).get('examples', 'missing')} |"
    )
    out.append(
        f"| microscope examples transcribed (agy final.json) "
        f"| {facts.get('micro_transcribed', 0)} |"
    )
    out.append("")
    print("\n".join(out + body).rstrip() + "\n")


if __name__ == "__main__":
    main()
