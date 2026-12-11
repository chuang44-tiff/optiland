"""Build a lens review book: one layout image and one JSON record per dataset row.

Each row is loaded with the gym's own loader, drawn with optiland's layout plot
(traced rays at the gym's field points), polished and measured exactly as
``Env.reset`` measures its reference lens, and checked for mechanical oddities.
The records go to ``OUT_DIR/lenses.json`` (a JSON array, one record per line) and
the images to ``OUT_DIR/img/<id>.png``. A lens that fails is recorded with its
error and the run goes on.

Usage::

    PYTHONPATH=gym/src python gym/scripts/review_book.py DATASET_DIR OUT_DIR \
        [--live LIVE_DATASET_DIR] [--jobs 4] [--no-polish] [--polish-timeout 300]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
import traceback
import warnings
from pathlib import Path
from typing import Any

EFL_TOL = 0.01
R_SD_RATIO = 0.5
GLASS_T_MIN_MM = 0.3
IMG_MAX_BYTES = 120_000

# The review page; it fetches lenses.json and img/ by relative path.
PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Lens review book</title>
<meta name="claude:search" content="A review book for the lenses in a lens-design
training set. Each card shows the lens layout with traced rays, its key specs, the
mechanically detected flags and the stabilise report. The owner marks each lens
Accept or Reject and can add a note before a training run.">
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root{color-scheme:light dark;--bg:#fff;--ink:#1b1d21;--mute:#5b6069;--line:#d5d8dd;
--card:#fff;--soft:#f3f4f6;--acc:#b5410c;--acc-ink:#fff}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){--bg:#15171a;
--ink:#e6e8eb;--mute:#a0a6ae;--line:#3a3e44;--card:#1d2024;--soft:#262a2f;
--acc:#ff9a5c;--acc-ink:#15171a}}
:root[data-theme=light]{--bg:#fff;--ink:#1b1d21;--mute:#5b6069;--line:#d5d8dd;
--card:#fff;--soft:#f3f4f6;--acc:#b5410c;--acc-ink:#fff}
:root[data-theme=dark]{--bg:#15171a;--ink:#e6e8eb;--mute:#a0a6ae;--line:#3a3e44;
--card:#1d2024;--soft:#262a2f;--acc:#ff9a5c;--acc-ink:#15171a}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.45 "Libre Franklin",
system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
header{position:sticky;top:0;z-index:5;background:var(--bg);
border-bottom:1px solid var(--line);padding:8px 12px}
h1{font-size:18px;margin:0 8px 0 0;display:inline-block}
.counts{display:inline-flex;flex-wrap:wrap;gap:4px 14px;color:var(--mute)}
.counts b{color:var(--ink)}
.bar{display:flex;flex-wrap:wrap;gap:6px 10px;align-items:center;margin-top:6px}
select,input,button{font:inherit;font-size:16px;color:var(--ink);background:var(--card);
border:1px solid var(--line);border-radius:4px;min-height:44px;padding:0 10px}
button{cursor:pointer}
button:focus-visible,input:focus-visible,select:focus-visible,.card:focus-visible{
outline:2px solid var(--acc);outline-offset:2px}
label.chk{display:inline-flex;align-items:center;gap:6px;min-height:44px}
label.chk input{min-height:0;width:20px;height:20px}
#q{width:12em}
#notice{color:var(--acc);font-size:14px}
#notice:empty{display:none}
#status{color:var(--mute);font-size:14px}
main{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,430px),1fr));
gap:12px;padding:12px}
.card{background:var(--card);border:1px solid var(--line);border-radius:6px;
padding:10px;cursor:pointer;min-width:0}
.card.sel{border-color:var(--ink);box-shadow:0 0 0 1px var(--ink)}
.card.v-accept{border-left:6px solid var(--ink)}
.card.v-reject{border-left:6px solid var(--acc)}
.card img{width:100%;height:auto;aspect-ratio:900/420;display:block;background:#fff;
border:1px solid var(--line)}
.card h2{font-size:15px;margin:8px 0 2px;word-break:break-all}
.meta{color:var(--mute);font-size:13px}
.flags{margin:6px 0 0;padding-left:18px;color:var(--acc);font-size:13px}
.err{color:var(--acc);font-size:13px;font-weight:600}
.acts{display:flex;flex-wrap:wrap;gap:6px;margin-top:8px}
.acts input{flex:1 1 140px;min-width:0}
.acts button[aria-pressed=true].acc{background:var(--ink);color:var(--bg);
border-color:var(--ink)}
.acts button[aria-pressed=true].rej{background:var(--acc);color:var(--acc-ink);
border-color:var(--acc)}
#detail{position:fixed;inset:0;z-index:10;background:var(--bg);overflow:auto;
padding:12px 16px 40px}
#detail[hidden]{display:none}
#detail h2{font-size:18px;margin:4px 0}
#detail h3{font-size:15px;margin:18px 0 6px;border-bottom:1px solid var(--line)}
.wrap{overflow-x:auto;border:1px solid var(--line)}
table{border-collapse:collapse;font-size:13px;font-variant-numeric:tabular-nums}
th,td{padding:4px 8px;border-bottom:1px solid var(--line);text-align:right;
white-space:nowrap}
th{background:var(--soft);position:sticky;top:0}
td.l,th.l{text-align:left}
dl{display:grid;grid-template-columns:max-content 1fr;gap:2px 14px;margin:0;
font-size:14px}
dt{color:var(--mute)}
dd{margin:0;overflow-wrap:anywhere}
pre{background:var(--soft);padding:8px;overflow-x:auto;font-size:12px}
a{color:var(--acc)}
.dimg{max-width:900px;width:100%;background:#fff;border:1px solid var(--line)}
@media (max-width:480px){header{position:static}h1{display:block}#q{width:100%}
main{padding:8px}}
</style>
</head>
<body>
<header>
<h1>Lens review book</h1>
<span class="counts" id="counts"></span>
<div class="bar">
<select id="fds" aria-label="Dataset" hidden><option value="">All datasets</option>
</select>
<select id="fclass" aria-label="Lens class"><option value="">All classes</option>
</select>
<select id="fscope" aria-label="Live or staged">
<option value="">Live and staged</option><option value="live">In live set</option>
<option value="staged">Staged only</option></select>
<label class="chk"><input type="checkbox" id="funrev">Unreviewed</label>
<label class="chk"><input type="checkbox" id="fflag">Flagged</label>
<label class="chk"><input type="checkbox" id="frej">Rejected</label>
<input id="q" type="search" placeholder="Search id" aria-label="Search id">
<button id="cprej" type="button">Copy rejected ids</button>
<button id="cpall" type="button">Copy all decisions (JSON)</button>
<button id="theme" type="button" aria-label="Switch theme">Theme</button>
<span id="status" role="status"></span>
</div>
<div id="notice"></div>
</header>
<main id="grid" aria-label="Lenses"></main>
<section id="detail" hidden aria-label="Lens detail"></section>
<script>
{
const $ = (s) => document.querySelector(s);
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const num = (v) => typeof v === "number"
  ? String(Number(v.toPrecision(6))) : (v == null || v === "" ? "-" : String(v));
const f = (v) => esc(num(v));
const safeId = (id) => String(id).replace(/[^A-Za-z0-9_-]/g, "_");
const httpsUrl = (u) => typeof u === "string" && u.startsWith("https://") ? u : "";
let lenses = [], byId = {}, sel = -1, db = null;
const state = {}, chains = {}, lastSent = {}, noteTimers = {};
const status = (t) => { $("#status").textContent = t; };

function specLine(L) {
  const s = L.spec || {};
  const fld = s.field ? `${num(s.field.max)} ${s.field.type || ""}` : "-";
  return `EFL ${num(s.efl_traced)} · F/${num(s.fno)} · field ${fld}` +
    ` · ${num(s.elements)} el · track ${num(s.track)}`;
}

const liveText = (L) => L.in_live === true ? "in live set"
  : L.in_live === false ? "staged only" : "no live set given";

function cardHtml(L, i) {
  const fl = (L.flags || []).map((x) => `<li>${esc(x)}</li>`).join("");
  const img = L.img ? `<img src="${esc(L.img)}" alt="Layout of ${esc(L.id)}"
    loading="lazy" width="900" height="420">` : "<p class=err>No image</p>";
  return `<article class="card" tabindex="0" data-i="${i}" id="c-${esc(safeId(L.id))}">
${img}<h2>${esc(L.id)}</h2>
<div class="meta">${esc(L.lens_class)} · ${esc(liveText(L))} ·
${esc(L.patent)}</div>
<div class="meta">${esc(specLine(L))}</div>
${L.error ? `<div class="err">Error: ${esc(L.error)}</div>` : ""}
${fl ? `<ul class="flags">${fl}</ul>` : ""}
<div class="acts"><button type="button" class="acc" data-v="accept"
aria-pressed="false">Accept</button><button type="button" class="rej" data-v="reject"
aria-pressed="false">Reject</button><input type="text" class="note"
placeholder="Note" aria-label="Note for ${esc(L.id)}"></div></article>`;
}

function kv(obj) {
  return "<dl>" + Object.entries(obj).map(([k, v]) => `<dt>${esc(k)}</dt><dd>${
    typeof v === "object" && v !== null ? esc(JSON.stringify(v)) : f(v)}</dd>`)
    .join("") + "</dl>";
}

function presTable(rows) {
  const cols = ["#", "label", "role", "radius", "thickness", "material", "nd", "vd",
    "semi-dia", "stop", "cem", "k", "aspheric"];
  const head = cols.map((c, j) => `<th class="${j === 2 || j === 5 || j === 12
    ? "l" : ""}">${esc(c)}</th>`).join("");
  const body = rows.map((s, j) => {
    const a = s.asphere || {};
    const co = Object.entries(a.coeffs || {}).map(([k, v]) => `${k}=${num(v)}`)
      .join(" ");
    const cells = [j + 1, s.label, s.role, s.radius, s.thickness, s.material, s.nd,
      s.vd, s.semi_diameter, s.stop ? "stop" : "", s.cemented ? "yes" : "",
      s.asphere ? a.k : "", co];
    return "<tr>" + cells.map((c, k) => `<td class="${k === 2 || k === 5 || k === 12
      ? "l" : ""}">${f(c)}</td>`).join("") + "</tr>";
  }).join("");
  return `<div class="wrap"><table><thead><tr>${head}</tr></thead><tbody>${body}
</tbody></table></div>`;
}

function wfeTable(m) {
  if (!m) return "<p>-</p>";
  if (!m.per_field) return kv(m);
  const fs = Object.keys(m.per_field);
  return `<div class="wrap"><table><thead><tr><th class="l">field</th>${fs.map((x) =>
    `<th>${esc(x)}</th>`).join("")}<th>total</th></tr></thead><tbody><tr>
<td class="l">RMS WFE (waves)</td>${fs.map((x) => `<td>${f(m.per_field[x])}</td>`)
    .join("")}<td>${f(m.total)}</td></tr></tbody></table></div>`;
}

function openDetail(i) {
  const L = lenses[i];
  if (!L) return;
  select(i, false);
  const st = L.stabilise || {};
  const mtf = st.mtf || {};
  const ms = L.measurements || {};
  const pol = ms.polished || {};
  const stabSum = { kept: st.kept, reason: st.reason, stop: st.stop_label,
    "stop source": st.stop_source, "stop hint": st.stop_hint,
    "WFE (waves)": st.wfe_waves, "last gap before": st.last_thickness_before,
    "last gap after": st.last_thickness_after, "MTF scale": mtf.scale,
    "focus shift": mtf.focus_shift, "MTF error": mtf.error };
  const scan = st.scan || {};
  const url = httpsUrl(L.patent_url);
  const polRest = Object.fromEntries(Object.entries(pol).filter(([k]) =>
    !["per_field", "per_field_wavelength", "total"].includes(k)));
  $("#detail").innerHTML = `<div class="bar"><button type="button" id="close">Close
</button><button type="button" id="prev">Previous</button><button type="button"
id="next">Next</button></div>
<h2>${esc(L.id)}</h2><div class="meta">${esc(L.lens_class)} · patent
${esc(L.patent)} (${esc(L.patent_as_written)}) · ${esc(L.example)} ·
${esc(liveText(L))}${url ? ` · <a href="${esc(url)}"
target="_blank" rel="noopener noreferrer">Patent page</a>` : ""}</div>
${L.error ? `<p class="err">Error: ${esc(L.error)}</p>` : ""}
${L.img ? `<img class="dimg" src="${esc(L.img)}" alt="Layout of ${esc(L.id)}">` : ""}
<h3>Flags</h3>${(L.flags || []).length ? `<ul class="flags">${L.flags.map((x) =>
    `<li>${esc(x)}</li>`).join("")}</ul>` : "<p>None</p>"}
<h3>Spec</h3>${kv(L.spec || {})}
<h3>Prescription</h3>${presTable(L.prescription || [])}
<h3>Stabilise changes</h3>${kv(stabSum)}
<p class="meta">Stabilise flags</p><ul>${(st.flags || []).map((x) =>
    `<li>${esc(x)}</li>`).join("")}</ul>
<p class="meta">Stop scan (RMS WFE in waves, stop at each surface)</p>
<div class="wrap"><table><thead><tr>${Object.keys(scan).map((k) =>
    `<th>${esc(k)}</th>`).join("")}</tr></thead><tbody><tr>${Object.values(scan)
    .map((v) => `<td>${f(v)}</td>`).join("")}</tr></tbody></table></div>
<h3>Measurements</h3>
<p class="meta">Polished reference (as the gym measures it)</p>${wfeTable(pol)}
${kv(polRest)}
<p class="meta">Staged lens, unpolished</p>${wfeTable(ms.stabilised)}
<p class="meta">MTF from stabilise</p>${kv(ms.mtf_from_stabilise || {})}
<p class="meta">EFL check</p>${kv(ms.efl_check || {})}
<h3>Other checks</h3>${kv(L.checks || {})}
<h3>Stabilise report entry (verbatim)</h3><pre>${esc(JSON.stringify(st, null, 1))}
</pre>`;
  $("#detail").hidden = false;
  $("#detail").scrollTop = 0;
  $("#close").addEventListener("click", closeDetail);
  $("#prev").addEventListener("click", () => step(-1, true));
  $("#next").addEventListener("click", () => step(1, true));
  $("#close").focus();
}

function closeDetail() {
  $("#detail").hidden = true;
  const c = cardEl(sel);
  if (c) c.focus();
}

const cardEl = (i) => document.querySelector(`.card[data-i="${i}"]`);
const visible = () => [...document.querySelectorAll(".card:not([hidden])")]
  .map((c) => +c.dataset.i);

function select(i, scroll) {
  const old = cardEl(sel);
  if (old) old.classList.remove("sel");
  sel = i;
  const c = cardEl(i);
  if (!c) return;
  c.classList.add("sel");
  if (scroll) { c.scrollIntoView({ block: "nearest" }); c.focus(); }
}

function step(d, detail) {
  const v = visible();
  if (!v.length) return;
  let k = v.indexOf(sel);
  k = k < 0 ? 0 : Math.min(v.length - 1, Math.max(0, k + d));
  if (detail) openDetail(v[k]); else select(v[k], true);
}

function paint(id) {
  const c = document.getElementById("c-" + safeId(id));
  if (!c) return;
  const s = state[id] || {};
  c.classList.toggle("v-accept", s.verdict === "accept");
  c.classList.toggle("v-reject", s.verdict === "reject");
  c.querySelectorAll(".acts button").forEach((b) => b.setAttribute("aria-pressed",
    String(b.dataset.v === s.verdict)));
  const n = c.querySelector(".note");
  if (n && document.activeElement !== n && !noteTimers[id]) n.value = s.note || "";
}

function counts() {
  const vs = lenses.map((L) => (state[L.id] || {}).verdict || "");
  const items = [["total", lenses.length], ["reviewed", vs.filter(Boolean).length],
    ["accepted", vs.filter((v) => v === "accept").length],
    ["rejected", vs.filter((v) => v === "reject").length],
    ["flagged", lenses.filter((L) => (L.flags || []).length).length]];
  $("#counts").innerHTML = items.map(([k, v]) => `<span>${esc(k)}
<b>${esc(v)}</b></span>`).join("");
}

function applyFilters() {
  const cl = $("#fclass").value, sc = $("#fscope").value, ds = $("#fds").value;
  const q = $("#q").value.trim().toLowerCase();
  lenses.forEach((L, i) => {
    const s = state[L.id] || {};
    const show = (!cl || L.lens_class === cl) && (!ds || L.dataset === ds) &&
      (!sc || (sc === "live" ? L.in_live === true : L.in_live !== true)) &&
      (!$("#funrev").checked || !s.verdict) &&
      (!$("#fflag").checked || (L.flags || []).length > 0) &&
      (!$("#frej").checked || s.verdict === "reject") &&
      (!q || L.id.toLowerCase().includes(q));
    cardEl(i).hidden = !show;
  });
}

function save(id) {
  const s = state[id] || {};
  const val = { id, verdict: s.verdict || "", note: s.note || "",
    at: new Date().toISOString() };
  const key = val.verdict + "\u0000" + val.note;
  if (lastSent[id] === key) return;
  lastSent[id] = key;
  if (!db) return;
  chains[id] = (chains[id] || Promise.resolve())
    .then(() => db.doc("reviews/" + safeId(id)).set(val))
    .catch((e) => status("Save failed for " + id + ": " + (e && e.message || e)));
}

function setVerdict(id, v) {
  const cur = state[id] || {};
  const verdict = cur.verdict === v ? "" : v;
  state[id] = { ...cur, id, verdict, at: new Date().toISOString() };
  paint(id); counts(); save(id); applyFilters();
}

function setNote(id, note) {
  state[id] = { ...(state[id] || {}), id, note };
  clearTimeout(noteTimers[id]);
  noteTimers[id] = setTimeout(() => { delete noteTimers[id]; save(id); }, 800);
}

async function copy(text, what) {
  try {
    await navigator.clipboard.writeText(text);
    status("Copied " + what + ".");
  } catch (e) {
    status("Copy failed: " + (e && e.message || e));
  }
}

function wire() {
  const g = $("#grid");
  g.addEventListener("click", (e) => {
    const c = e.target.closest(".card");
    if (!c) return;
    const L = lenses[+c.dataset.i];
    const b = e.target.closest("button[data-v]");
    if (b) { setVerdict(L.id, b.dataset.v); select(+c.dataset.i, false); return; }
    if (e.target.closest("input")) { select(+c.dataset.i, false); return; }
    openDetail(+c.dataset.i);
  });
  g.addEventListener("input", (e) => {
    const c = e.target.closest(".card");
    if (c && e.target.classList.contains("note")) {
      setNote(lenses[+c.dataset.i].id, e.target.value);
    }
  });
  g.addEventListener("focusin", (e) => {
    const c = e.target.closest(".card");
    if (c) select(+c.dataset.i, false);
  });
  ["#fds", "#fclass", "#fscope", "#funrev", "#fflag", "#frej", "#q"].forEach((s) =>
    $(s).addEventListener("input", applyFilters));
  $("#cprej").addEventListener("click", () => copy(lenses.filter((L) =>
    (state[L.id] || {}).verdict === "reject").map((L) => L.id).join("\n"),
  "rejected ids"));
  $("#cpall").addEventListener("click", () => copy(JSON.stringify(lenses
    .filter((L) => state[L.id] && (state[L.id].verdict || state[L.id].note))
    .map((L) => ({ id: L.id, verdict: state[L.id].verdict || "",
      note: state[L.id].note || "", at: state[L.id].at || "" })), null, 1),
  "all decisions"));
  $("#theme").addEventListener("click", () => {
    const r = document.documentElement;
    const dark = r.dataset.theme ? r.dataset.theme === "dark"
      : matchMedia("(prefers-color-scheme: dark)").matches;
    r.dataset.theme = dark ? "light" : "dark";
  });
  document.addEventListener("keydown", (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.target.closest("input, select, textarea")) return;
    const open = !$("#detail").hidden;
    if (e.key === "Escape" && open) { closeDetail(); return; }
    if (e.key === "j") step(1, open);
    else if (e.key === "k") step(-1, open);
    else if ((e.key === "a" || e.key === "r") && lenses[sel]) {
      setVerdict(lenses[sel].id, e.key === "a" ? "accept" : "reject");
      if (open) openDetail(sel);
    } else if (e.key === "Enter" && !open && e.target.classList.contains("card")) {
      openDetail(+e.target.dataset.i);
    } else return;
    e.preventDefault();
  });
}

function onSnap(snap) {
  snap.docs.forEach((d) => {
    const v = { ...d.data() };
    if (!v.id) return;
    const local = (state[v.id] || {}).note;
    state[v.id] = { ...(state[v.id] || {}), ...v };
    if (noteTimers[v.id]) state[v.id].note = local;
    lastSent[v.id] = (v.verdict || "") + "\u0000" + (v.note || "");
    paint(v.id);
  });
  counts(); applyFilters();
}

(async () => {
  wire();
  try {
    const r = await fetch("lenses.json");
    if (!r.ok) throw new Error("HTTP " + r.status);
    lenses = await r.json();
  } catch (e) {
    $("#notice").textContent = "Could not load lenses.json: " + (e.message || e);
    return;
  }
  lenses.forEach((L) => { byId[L.id] = L; });
  const classes = [...new Set(lenses.map((L) => L.lens_class))].sort();
  $("#fclass").innerHTML += classes.map((c) => `<option value="${esc(c)}">${esc(c)}
</option>`).join("");
  const sets = [...new Set(lenses.map((L) => L.dataset || ""))].sort();
  $("#fds").innerHTML += sets.map((c) => `<option value="${esc(c)}">${esc(c)}
</option>`).join("");
  $("#fds").hidden = sets.length < 2;
  $("#grid").innerHTML = lenses.map(cardHtml).join("");
  counts();
  status("Loading saved decisions...");
  let timer = setTimeout(() => {
    timer = null;
    status("Saved decisions did not load within 10 s.");
  }, 10000);
  const stop = () => { if (timer) { clearTimeout(timer); timer = null; } };
  try {
    db = typeof claude !== "undefined" && claude && claude.use
      ? await claude.use("db") : null;
  } catch (e) {
    db = null;
  }
  if (!db) {
    stop();
    status("");
    $("#notice").textContent = "Decisions are not saved: no database (signed out " +
      "or opened locally). They are kept in this tab only; use Copy to export.";
    return;
  }
  try {
    db.collection("reviews").onSnapshot((snap) => {
      stop();
      if (!$("#status").textContent.startsWith("Copied")) status("");
      onSnap(snap);
    });
  } catch (e) {
    stop();
    status("Database error: " + (e && e.message || e));
  }
})();
}
</script>
</body>
</html>
"""


def clean(value: Any) -> Any:
    """A JSON-safe copy: NaN and infinities become None, numpy scalars floats.

    Args:
        value: Any nested structure of dicts, lists and numbers.

    Returns:
        The same structure, safe for ``json.dumps(..., allow_nan=False)``.
    """
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [clean(v) for v in value]
    if isinstance(value, bool) or value is None or isinstance(value, str | int):
        return value
    try:
        x = float(value)
    except (TypeError, ValueError):
        return str(value)
    return x if math.isfinite(x) else None


def rnd(x: float | None, digits: int = 6) -> float | None:
    """Round to significant digits; None for missing or non-finite values."""
    if x is None or not math.isfinite(x):
        return None
    return float(f"{x:.{digits}g}")


def safe_name(rid: str) -> str:
    """A filename-safe form of a row id."""
    return re.sub(r"[^A-Za-z0-9_-]", "_", rid)


def split_id(rid: str) -> tuple[str, str]:
    """``("US123", "ex2")`` from ``"US123-ex2"``; the example is "" if absent."""
    m = re.match(r"^(.*?)-(ex\w*)$", rid)
    return (m.group(1), m.group(2)) if m else (rid, "")


def read_rows(root: Path) -> list[tuple[str, dict[str, Any] | None, str | None]]:
    """Every row of every class file, as ``(where, row or None, parse error)``."""
    out = []
    for path in sorted(root.glob("*/*.jsonl")):
        if path.name == "notes.jsonl":
            continue
        with open(path, encoding="utf-8") as fh:
            for n, line in enumerate(fh, 1):
                if not line.strip():
                    continue
                where = f"{path.parent.name}/{path.name}:{n}"
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ValueError("row is not a JSON object")
                    out.append((where, row, None))
                except ValueError as exc:
                    out.append((where, None, f"JSON parse: {exc}"))
    return out


def load_json(path: Path, default: Any) -> Any:
    """A JSON file's content, or ``default`` when it is missing."""
    if not path.exists():
        return default
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def live_ids(root: Path | None) -> set[str] | None:
    """Ids in the live dataset, or None when no live dataset is given."""
    if root is None:
        return None
    ids = set()
    for _, row, _ in read_rows(root):
        if row and "id" in row:
            ids.add(str(row["id"]))
    return ids


def prescription(row: dict[str, Any]) -> list[dict[str, Any]]:
    """The row's surface table, as the row gives it."""
    out = []
    for s in row.get("surfaces") or []:
        mat = s.get("material") or {}
        asph = s.get("asphere") or None
        entry = {
            "label": s.get("label_in_patent"),
            "role": s.get("role"),
            "radius": s.get("radius"),
            "thickness": s.get("thickness"),
            "material": mat.get("name"),
            "nd": mat.get("nd"),
            "vd": mat.get("vd"),
            "semi_diameter": s.get("semi_diameter"),
            "stop": bool(s.get("is_stop")),
            "cemented": bool(s.get("cemented_to_next")),
        }
        if asph:
            entry["asphere"] = {
                "type": asph.get("type"),
                "k": asph.get("k"),
                "coeffs": asph.get("coeffs") or {},
            }
        out.append(entry)
    return out


def _wfe_by_field(values: list[float], n_wl: int, fields: tuple) -> dict[str, Any]:
    """Field-major per-(field, wavelength) RMS WFE grouped into per-field RMS."""
    per_field = {}
    for i, hy in enumerate(fields):
        chunk = values[i * n_wl : (i + 1) * n_wl]
        per_field[str(hy)] = (
            rnd(math.sqrt(sum(v * v for v in chunk) / len(chunk)), 5) if chunk else None
        )
    total = math.sqrt(sum(v * v for v in values) / len(values)) if values else None
    return {
        "per_field": per_field,
        "per_field_wavelength": [rnd(v, 5) for v in values],
        "total": rnd(total, 5) if total is not None else None,
    }


def ray_failures(optic: Any, design: Any) -> str | None:
    """Why the drawn rays fail, or None when every drawn ray reaches the image.

    Traces the chief ray and both meridional rim rays at each of the gym's
    field points, the same rays the layout plot draws at its pupil edge.
    """
    from optivibe_gym.raydata import _ray
    from optivibe_gym.to_optiland import FIELD_POINTS

    bad = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for hy in FIELD_POINTS:
            for py in (-1.0, 0.0, 1.0):
                try:
                    y = _ray(optic, hy, py)[0]
                    ok = all(math.isfinite(v) for v in y)
                    why = "" if ok else "non-finite"
                except Exception as exc:  # noqa: BLE001 - reported on the image
                    ok, why = False, type(exc).__name__
                if not ok:
                    bad.append(f"field {hy:g} pupil {py:+g} {why}")
    if not bad:
        return None
    return (
        f"{len(bad)} of 9 rays: " + "; ".join(bad[:3]) + ("..." if len(bad) > 3 else "")
    )


def draw(design: Any, path: Path, title: str, unit: str) -> dict[str, Any]:
    """Save the layout plot with traced rays; returns the image facts.

    Rays are drawn for each of the gym's field points in its own colour. When
    rays fail, the image says so in red text and ``rays_failed`` is set.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from optivibe_gym.to_optiland import FIELD_POINTS, scalar, to_optic

    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=100)
    try:
        failed = None
        try:
            optic = to_optic(design)
            failed = ray_failures(optic, design)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                optic.draw(ax=ax, show=False, num_rays=5, title=title)
            ylim = _y_extent(optic, design)
            if design.spec.image_at_infinity:
                # Show the objective, not the long ideal tube-lens path.
                z = [scalar(v) for v in optic.surfaces.positions]
                n = max(len(design.object_medium), 1) + len(design.surfaces)
                span = z[n] - z[0]
                ax.set_xlim(z[0] - 0.03 * span, z[n] + 0.03 * span)
                ax.text(
                    0.99,
                    0.02,
                    f"ideal tube lens f={design.spec.tube_lens_efl:g} at right "
                    "edge; image beyond, not shown",
                    transform=ax.transAxes,
                    ha="right",
                    fontsize=8,
                    color="#444",
                )
            else:
                # Object space to image; runaway rays must not widen the view.
                z = [scalar(v) for v in optic.surfaces.positions]
                first = max(len(design.object_medium), 1)
                lo, hi = z[first] if math.isinf(z[0]) else z[0], z[-1]
                span = hi - lo
                if math.isfinite(span) and span > 0:
                    ax.set_xlim(lo - 0.15 * span, hi + 0.05 * span)
            if ylim:
                ax.set_aspect("equal", adjustable="box")
                ax.set_ylim(-ylim, ylim)
        except Exception as exc:  # noqa: BLE001 - shown on the image instead
            failed = f"drawing failed: {type(exc).__name__}: {exc}"[:160]
            ax.cla()
            ax.set_title(title)
        names = {0.0: "on-axis", 1.0: "full field"}
        ax.legend(
            handles=[
                Line2D([], [], color=f"C{i}", label=names.get(h, f"{h:g} field"))
                for i, h in enumerate(FIELD_POINTS)
            ],
            loc="upper right",
            fontsize=8,
            framealpha=0.9,
        )
        if failed:
            short = failed if len(failed) <= 110 else failed[:107] + "..."
            fig.text(
                0.01,
                0.985,
                f"rays failed: {short}",
                color="#c00000",
                fontsize=9,
                va="top",
                bbox={"facecolor": "white", "edgecolor": "#c00000", "pad": 3},
            )
        ax.set_xlabel(f"z ({unit})")
        ax.set_ylabel(f"y ({unit})")
        fig.patch.set_facecolor("white")
        for dpi in (100, 80, 64):
            fig.savefig(path, dpi=dpi, facecolor="white")
            if path.stat().st_size <= IMG_MAX_BYTES:
                break
        return {"dpi": dpi, "bytes": path.stat().st_size, "rays_failed": failed}
    finally:
        plt.close(fig)


def _y_extent(optic: Any, design: Any) -> float | None:
    """Half-height to show: the beam on the lens, ignoring runaway rim rays."""
    from optivibe_gym.raydata import _ray, rim_heights

    first = max(len(design.object_medium), 1)
    # Lens surfaces and the image; for afocal output only the lens surfaces.
    end = first + len(design.surfaces) if design.spec.image_at_infinity else None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            heights = [
                abs(v)
                for hy, py in ((0.0, 1.0), (1.0, 0.0))
                for v in _ray(optic, hy, py)[0][first:end]
            ]
            rims = rim_heights(optic)[first:end]
        except Exception:  # noqa: BLE001 - leave optiland's own limits
            return None
    base = max([h for h in heights if math.isfinite(h)], default=0.0)
    if base <= 0:
        return None
    capped = [h for h in rims if math.isfinite(h) and h <= 2.5 * base]
    return 1.15 * max([base, *capped])


def unit_of(row: dict[str, Any]) -> str:
    """Length unit label for axes and flags."""
    units = str(row.get("units") or "").strip()
    if units.lower() == "mm":
        return "mm"
    if (row.get("scaled") or {}).get("factor"):
        return "mm, scaled"
    return "lens units, f-normalised" if "normal" in units.lower() else "lens units"


def mm_factor(row: dict[str, Any], report: dict[str, Any] | None) -> float | None:
    """Factor from lens units to mm for thickness checks, or None if unknown.

    Rows stated in mm (or scaled to the headline EFL) are already in mm. Other
    rows use stabilise's MTF-gate scale (the lens scaled to its sensor).
    """
    if str(row.get("units") or "").strip().lower() == "mm" or row.get("scaled"):
        return 1.0
    scale = ((report or {}).get("mtf") or {}).get("scale")
    return float(scale) if scale else None


def checks(
    row: dict[str, Any], design: Any, report: dict[str, Any] | None, efl: float
) -> tuple[list[str], dict[str, Any]]:
    """Mechanical checks of one stabilised lens; returns flags and facts."""
    from optivibe_gym.patent_loader import num
    from optivibe_gym.raydata import rim_heights
    from optivibe_gym.scoring import edge_thicknesses
    from optivibe_gym.to_optiland import to_optic

    flags: list[str] = []
    facts: dict[str, Any] = {}
    printed = row.get("printed") or {}
    spec = row.get("spec") or {}
    p_efl = num(printed.get("efl"))
    src = "printed"
    if p_efl is None:
        p_efl, src = num(spec.get("efl")), "spec"
    if p_efl:
        dev = abs(efl) / abs(p_efl) - 1.0
        facts["efl_check"] = {
            "traced": rnd(efl),
            "patent": p_efl,
            "source": src,
            "rel_dev": rnd(dev, 4),
        }
        if abs(dev) > EFL_TOL:
            flags.append(
                f"EFL mismatch: traced {abs(efl):.5g} vs {src} {p_efl:.5g} "
                f"({100 * dev:+.2f}%)"
            )
    else:
        facts["efl_check"] = {"traced": rnd(efl), "patent": None}

    unit = unit_of(row)
    lens_rows = [
        s
        for s in row.get("surfaces") or []
        if s.get("role") not in ("object", "object_space")
    ]
    labels = [str(s.get("label_in_patent", k + 1)) for k, s in enumerate(lens_rows)]
    first = max(len(design.object_medium), 1)

    rims: list[float] = []
    try:
        optic = to_optic(design)
        all_rims = rim_heights(optic)
        rims = all_rims[first : first + len(design.surfaces)]
        bad = [labels[k] for k, h in enumerate(rims) if not math.isfinite(h)]
        if bad:
            flags.append(
                f"rays failed: full-field rim ray non-finite at surface {bad[0]}"
            )
    except Exception as exc:  # noqa: BLE001 - the trace failing is itself a fact
        flags.append(f"rays failed: rim-ray trace error {type(exc).__name__}")
    facts["rim_heights"] = [rnd(h, 5) for h in rims]

    worst_ratio, worst = math.inf, None
    for k, s in enumerate(design.surfaces):
        sd_printed = s.semi_diameter
        sd = sd_printed if sd_printed else (rims[k] if k < len(rims) else None)
        r = s.radius
        if sd and math.isfinite(sd) and math.isfinite(r) and abs(r) / sd < worst_ratio:
            worst_ratio = abs(r) / sd
            worst = (labels[k], r, sd, "printed SD" if sd_printed else "traced rim")
        if (
            sd_printed
            and k < len(rims)
            and math.isfinite(rims[k])
            and rims[k] > 1.001 * sd_printed
        ):
            flags.append(
                f"vignetting: rays reach {rims[k]:.4g} at surface {labels[k]}, "
                f"printed SD {sd_printed:.4g}"
            )
    if worst and worst_ratio < R_SD_RATIO:
        lab, r, sd, how = worst
        flags.append(
            f"steep surface: |R| {abs(r):.4g} < 0.5 x {how} {sd:.4g} at surface {lab}"
        )

    for k, s in enumerate(design.surfaces):
        if s.thickness < 0:
            flags.append(
                f"negative thickness: {s.thickness:.4g} after surface {labels[k]}"
            )
    factor = mm_factor(row, report)
    if factor:
        thin = [
            (labels[k], s.thickness * factor)
            for k, s in enumerate(design.surfaces)
            if s.glass is not None and 0 <= s.thickness * factor < GLASS_T_MIN_MM
        ]
        if thin:
            lab, t = min(thin, key=lambda x: x[1])
            how = "" if factor == 1.0 else f" at sensor scale x{factor:.4g}"
            flags.append(
                f"thin glass: {t:.3g} mm after surface {lab}{how}"
                + (f" ({len(thin)} surfaces)" if len(thin) > 1 else "")
            )
    try:
        edges = edge_thicknesses(design)
        facts["edges"] = {k: rnd(v, 5) for k, v in edges.items()}
        eg = edges.get("min_edge_glass", math.nan)
        if math.isfinite(eg) and eg < 0:
            flags.append(
                f"negative edge: glass edge {eg:.4g} {unit} at the unvignetted "
                "full-field traced rim (no clear apertures applied)"
            )
    except Exception as exc:  # noqa: BLE001
        facts["edges"] = {"error": type(exc).__name__}
    return flags, facts


def review_one(job: dict[str, Any]) -> dict[str, Any]:
    """Build the record (and image) for one row; never raises."""
    from optivibe_gym.scoring import _Timeout, time_limit

    rec: dict[str, Any] = job["base"]
    row = job["row"]
    report = job["report"]
    errors: list[str] = []
    t0 = time.time()
    try:
        with time_limit(job["quick_timeout"]):
            _quick(rec, row, report, Path(job["img_path"]), errors)
    except _Timeout:
        errors.append(f"timeout after {job['quick_timeout']} s in load/draw/checks")
    except Exception as exc:  # noqa: BLE001 - fail soft, record and go on
        errors.append(f"{type(exc).__name__}: {exc}")
        rec["traceback"] = traceback.format_exc(limit=4)
    if job.get("polished") and "_design" in rec:
        rec["measurements"]["polished"] = {**job["polished"], "reused": True}
    elif job["polish"] and "_design" in rec:
        try:
            rec["measurements"]["polished"] = _polish(
                rec["_design"], job["polish_timeout"]
            )
        except BaseException as exc:  # noqa: BLE001
            errors.append(f"polish: {type(exc).__name__}: {exc}")
    rec.pop("_design", None)
    rec["seconds"] = round(time.time() - t0, 1)
    if errors:
        rec["error"] = "; ".join(errors)
    return clean(rec)


def _quick(
    rec: dict[str, Any],
    row: dict[str, Any],
    report: dict[str, Any] | None,
    img: Path,
    errors: list[str],
) -> None:
    """Load, draw, measure unpolished and check one row (fills ``rec``)."""
    from optivibe_gym.patent_loader import num, row_to_design
    from optivibe_gym.scoring import _track, _wfe
    from optivibe_gym.stabilise import image_height
    from optivibe_gym.to_optiland import FIELD_POINTS, objective_efl, to_optic

    loaded = row_to_design(row)
    design = loaded.design
    sp = design.spec
    efl = objective_efl(design)
    spec_row = row.get("spec") or {}
    printed = row.get("printed") or {}
    try:
        img_h = image_height(design)
    except Exception:  # noqa: BLE001
        img_h = None
    fno = None
    if sp.aperture_type == "image_FNO":
        fno = sp.aperture_value
    elif sp.aperture_type == "EPD" and sp.aperture_value:
        fno = abs(efl) / sp.aperture_value
    mtf = (report or {}).get("mtf") or {}
    last = design.surfaces[-1].thickness
    rec["spec"] = {
        "units": row.get("units"),
        "scaled": row.get("scaled"),
        "efl_traced": rnd(efl),
        "efl_printed": num(printed.get("efl")),
        "efl_spec": num(spec_row.get("efl")),
        "aperture": {"type": sp.aperture_type, "value": sp.aperture_value},
        "fno": rnd(fno, 4),
        "fno_printed": num(printed.get("fno")),
        "field": {"type": sp.field_type, "max": rnd(sp.field_max)},
        "field_points": list(FIELD_POINTS),
        "wavelengths_um": list(sp.wavelengths_um),
        "primary_um": sp.primary_um,
        "image_height": rnd(img_h, 5) if img_h else None,
        "sensor_half_diagonal_mm": mtf.get("sensor_half_diagonal_mm"),
        "object_distance": "inf"
        if math.isinf(sp.object_distance)
        else sp.object_distance,
        "image_at_infinity": sp.image_at_infinity,
        "track": rnd(_track(design)),
        "track_printed": num(printed.get("track")),
        "bfd": rnd(last),
        "bfd_printed": num(printed.get("bfd")),
        "elements": len(design.elements()),
        "surfaces": len(design.surfaces),
        "stop_surface": (design.stop_index + 1)
        if design.stop_index is not None
        else None,
        "loader_flags": list(design.flags),
    }
    rec["_design"] = design
    unit = unit_of(row)
    try:
        rec["image"] = draw(design, img, f"{rec['id']}  ({rec['lens_class']})", unit)
        if rec["image"].get("rays_failed"):
            rec["flags"].append(
                f"rays failed in drawing: {rec['image']['rays_failed']}"
            )
    except Exception as exc:  # noqa: BLE001
        errors.append(f"draw: {type(exc).__name__}: {exc}")
        rec["img"] = None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            values = _wfe(to_optic(design), 6)
        rec["measurements"]["stabilised"] = {
            "what": "the staged lens as loaded, no polish",
            **_wfe_by_field(values, len(sp.wavelengths_um), FIELD_POINTS),
        }
    except Exception as exc:  # noqa: BLE001
        rec["measurements"]["stabilised"] = {"error": type(exc).__name__}
    if mtf:
        rec["measurements"]["mtf_from_stabilise"] = mtf
    flags, facts = checks(row, design, report, efl)
    rec["flags"].extend(flags)
    rec["measurements"]["efl_check"] = facts.pop("efl_check")
    rec["checks"] = facts


def _polish(design: Any, timeout: float) -> dict[str, Any]:
    """Polish and measure as ``Env.reset`` does for its reference lens."""
    from optivibe_gym.scoring import ScoreConfig, limits_from, measure
    from optivibe_gym.to_optiland import FIELD_POINTS, objective_efl

    cfg = ScoreConfig(opt_timeout_s=timeout)
    efl = objective_efl(design)
    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = measure(design, efl, cfg, limits_from(design, ScoreConfig()))
    out: dict[str, Any] = {
        "what": "Env.reset reference: measure(design, objective_efl, ScoreConfig, "
        f"limits_from), timeout {timeout:g} s",
        "ok": m.ok,
        "issue": m.issue,
        "error": m.error,
        "seconds": round(time.time() - t0, 1),
    }
    if m.ok:
        out.update(
            _wfe_by_field(m.wfe_waves, len(design.spec.wavelengths_um), FIELD_POINTS)
        )
        out.update(
            efl=rnd(m.efl),
            efl_rel_dev=rnd(m.efl / efl - 1.0, 4) if efl else None,
            achromat=rnd(m.achromat, 4),
            petzval=rnd(m.petzval, 4),
            seidel_peak=rnd(m.seidel_peak, 4),
            min_edge_glass=rnd(m.min_edge_glass, 4),
            min_edge_air=rnd(m.min_edge_air, 4),
            min_center_glass=rnd(m.min_center_glass, 4),
            min_center_air=rnd(m.min_center_air, 4),
        )
    return out


def _init_worker() -> None:
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = "1"
    os.environ.setdefault("MPLBACKEND", "Agg")
    warnings.simplefilter("ignore")


def duplicate_flags(records: list[dict[str, Any]], rows: dict[str, dict]) -> None:
    """Flag rows of one patent whose prescriptions match after EFL normalising."""
    from optivibe_gym.patent_loader import num

    groups: dict[tuple, list[str]] = {}
    for rec in records:
        row = rows.get(rec["id"])
        efl = ((rec.get("spec") or {}).get("efl_traced")) or None
        if not row or not efl:
            continue
        key = [rec["patent"]]
        for s in row.get("surfaces") or []:
            if s.get("role") in ("object", "object_space"):
                continue
            mat = s.get("material") or {}
            r, t = num(s.get("radius")), num(s.get("thickness"))
            key.append(
                (
                    None if r is None or not math.isfinite(r) else rnd(r / efl, 4),
                    None if t is None else rnd(t / efl, 4),
                    num(mat.get("nd")),
                )
            )
        # The refocused last gap differs between copies; leave it out.
        key[-1] = key[-1][:1] + key[-1][2:]
        groups.setdefault(tuple(key), []).append(rec["id"])
    by_id = {r["id"]: r for r in records}
    for ids in groups.values():
        if len(ids) > 1:
            for rid in ids:
                others = ", ".join(i for i in ids if i != rid)
                by_id[rid]["flags"].append(
                    f"duplicate prescription: same radii/thicknesses/nd as {others}"
                )


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dataset_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--live", type=Path, default=None, help="live dataset, for in_live")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--no-polish", action="store_true")
    ap.add_argument("--polish-timeout", type=float, default=300.0)
    ap.add_argument("--quick-timeout", type=float, default=180.0)
    ap.add_argument(
        "--reuse-polish",
        type=Path,
        default=None,
        help="an earlier lenses.json whose polished measurements are reused",
    )
    ap.add_argument(
        "--append",
        action="store_true",
        help="keep other datasets' records already in OUT_DIR/lenses.json",
    )
    ap.add_argument("--only", default=None, help="regex on ids, for testing")
    a = ap.parse_args(argv)

    root, out = a.dataset_dir, a.out_dir
    (out / "img").mkdir(parents=True, exist_ok=True)
    aliases = load_json(root / "patent_aliases.json", {})
    report_list = load_json(root / "stabilise_report.json", [])
    reports: dict[str, dict] = {}
    for r in report_list if isinstance(report_list, list) else []:
        rid = str(r.get("id"))
        if rid not in reports or r.get("kept"):
            reports[rid] = r
    live = live_ids(a.live)
    reuse: dict[str, dict] = {}
    if a.reuse_polish:
        for r in load_json(a.reuse_polish, []):
            pol = (r.get("measurements") or {}).get("polished")
            if pol:
                reuse[r["id"]] = pol

    jobs, records, rows = [], [], {}
    for n, (where, row, err) in enumerate(read_rows(root)):
        rid = str((row or {}).get("id") or f"row-{n}")
        if a.only and not re.search(a.only, rid):
            continue
        written, example = split_id(rid)
        patent = aliases.get(written, written)
        name = safe_name(rid)
        base = {
            "id": rid,
            "dataset": root.name,
            "patent": patent,
            "patent_as_written": written,
            "example": example,
            "lens_class": (row or {}).get("lens_class") or where.split("/")[0],
            "source_line": where,
            "img": f"img/{name}.png",
            "patent_url": f"https://patents.google.com/patent/{written}",
            "in_live": None if live is None else rid in live,
            "prescription": prescription(row) if row else [],
            "stabilise": reports.get(rid),
            "measurements": {},
            "flags": [],
        }
        if row is None:
            base.update(error=err, img=None)
            records.append(clean(base))
            continue
        rows[rid] = row
        jobs.append(
            {
                "base": base,
                "row": row,
                "report": reports.get(rid),
                "img_path": str(out / "img" / f"{name}.png"),
                "polish": not a.no_polish,
                "polished": reuse.get(rid),
                "polish_timeout": a.polish_timeout,
                "quick_timeout": a.quick_timeout,
            }
        )

    done = 0
    if a.jobs > 1:
        import multiprocessing as mp

        with mp.get_context("spawn").Pool(a.jobs, initializer=_init_worker) as pool:
            for rec in pool.imap_unordered(review_one, jobs, chunksize=1):
                records.append(rec)
                done += 1
                print(
                    f"[{done}/{len(jobs)}] {rec['id']} {rec.get('error', 'ok')}",
                    flush=True,
                )
    else:
        _init_worker()
        for job in jobs:
            rec = review_one(job)
            records.append(rec)
            done += 1
            print(
                f"[{done}/{len(jobs)}] {rec['id']} {rec.get('error', 'ok')}", flush=True
            )

    for rec in records:
        if rec.get("img") and not (out / rec["img"]).exists():
            rec["img"] = None
    duplicate_flags(records, rows)
    order = {j["base"]["id"]: k for k, j in enumerate(jobs)}
    records.sort(key=lambda r: (r["lens_class"], order.get(r["id"], 1e9)))
    if a.append and (out / "lenses.json").exists():
        mine = {r["id"] for r in records}
        kept = [
            r
            for r in load_json(out / "lenses.json", [])
            if r.get("dataset") != root.name and r["id"] not in mine
        ]
        records = kept + records
    text = "[\n" + ",\n".join(json.dumps(clean(r), allow_nan=False) for r in records)
    (out / "lenses.json").write_text(text + "\n]\n", encoding="utf-8")
    (out / "index.html").write_text(PAGE, encoding="utf-8")
    errs = [r for r in records if r.get("error")]
    print(f"wrote {len(records)} records, {len(errs)} with errors, to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
