# External audit report

**Verdict: changes required before using optimize mode for dataset production.**

I reviewed the uncommitted diff, all three specified untracked files, both build briefs including the conic amendments, and the relevant existing loader, geometry and optimization code.

| Severity | Findings |
|---|---:|
| CRIT | 0 |
| HIGH | 3 |
| MED | 4 |
| LOW | 1 |

## Findings

### 1. HIGH — Write-back can remove the microscope tube lens

**`gym/src/optivibe_gym/stabilise.py:698`**

```python
        srf["thickness"] = s.thickness
```

**`gym/src/optivibe_gym/stabilise.py:992–994`**

```python
        _write_back(out, lens_rows, final)
        if not base.spec.image_at_infinity:
            out["surfaces"][lens_rows[-1]]["thickness"] = round(last_after, 6)
```

The existing loader determines infinity output from the original thickness.

**`gym/src/optivibe_gym/patent_loader.py:235`**

```python
    infinity_out = (last_t is None or last_t < 0) and "tube_lens_efl" in defaults
```

**`gym/src/optivibe_gym/patent_loader.py:251`**

```python
        surfaces[-1].thickness = 10.0
```

**Failure scenario:** A `microscope-dry` row has a null final thickness and no explicit `last_thickness_is: image_at_infinity`. The loader constructs an infinity-output objective with a tube lens and a 10 mm working thickness. Optimize writes that positive thickness into the JSON row. Reloading the row now sets `infinity_out=False`, removing the tube lens and potentially changing the field interpretation.

The conditional at line 993 comes too late. `_write_back` has already overwritten the sentinel.

This violates the chosen-design round-trip requirement and can produce a fundamentally different optical system.

### 2. HIGH — Camera write-back changes the selected candidate after keep-best

**`gym/src/optivibe_gym/stabilise.py:917`**

```python
        final, wfe = picked["design"], picked["wfe"]
```

**`gym/src/optivibe_gym/stabilise.py:970–971`**

```python
        last_after += mtf["focus_shift"]
        report["last_thickness_after"] = round(last_after, 6)
```

**`gym/src/optivibe_gym/stabilise.py:992–994`**

```python
        _write_back(out, lens_rows, final)
        if not base.spec.image_at_infinity:
            out["surfaces"][lens_rows[-1]]["thickness"] = round(last_after, 6)
```

**Failure scenario:** Keep-best selects a camera lens with a 5.000 mm image distance and 0.20-wave WFE. The MTF gate finds its optimum at a +0.040 mm focus shift. The saved lens has a 5.040 mm image distance, while `wfe_after`, `chosen_round` and `max_thickness_change` describe the original candidate.

The shifted lens has never undergone the candidate WFE comparison. Its WFE can be worse than the selected candidate's.

The existing round-trip test misses this path.

**`gym/tests/test_stabilise_optimize.py:358–366`**

```python
    rep = run(singlet(aspheric=True))
    out = row_to_design(rep["row"]).design
    k = 1.0 + 0.1
    assert out.surfaces[0].radius == pytest.approx(base.surfaces[0].radius * 1.01)
    assert out.surfaces[1].radius == pytest.approx(base.surfaces[1].radius * 1.01)
    assert out.surfaces[0].thickness == pytest.approx(11.0)
    for p, v in base.surfaces[0].asph.items():
        assert out.surfaces[0].asph[p] == pytest.approx(v * k)
    assert out.surfaces[0].conic == base.surfaces[0].conic  # stub leaves k alone
```

The fixture defaults to `eyepiece`, bypassing the camera gate, and the assertions omit the final thickness.

### 3. HIGH — Buildability accepts positive-infinite edges and can skip unknown centres

**`gym/src/optivibe_gym/stabilise.py:596–605`**

```python
    for kind in ("glass", "air"):
        if math.isnan(edges[f"min_center_{kind}"]):
            continue  # no gap of this kind
        edge = edges[f"min_edge_{kind}"]
        if math.isnan(edge):
            return math.inf
        total += max(0.0, -EDGE_TOLERANCE_MM - edge)
    centre = edges["min_center_glass"]
    if not math.isnan(centre):
        total += max(0.0, t_min - centre)
```

**`gym/src/optivibe_gym/scoring.py:536–538`**

```python
            out[f"min_edge_{kind}"] = (
                math.nan if any(math.isnan(v) for v in values) else min(values)
            )
```

**Failure scenario:** A candidate has finite WFE, zero EFL error, a 3 mm glass centre and `min_edge_glass=+inf`, for example following an overflowing high-order sag at a printed clear rim outside the traced beam.

The edge passes `math.isnan`, and its contribution becomes `max(0, -0.001 - inf)`, which is zero. The candidate qualifies as buildable and can displace a valid earlier candidate.

There is a second ambiguity. A NaN centre is interpreted as proof that the gap kind is absent. If an existing gap has a NaN centre, its corresponding edge check is skipped entirely.

The positive-infinity acceptance follows directly from the arithmetic. I have not reproduced a naturally occurring overflow row.

### 4. MED — `as_printed` captures transformed data instead of the input prescription

**`gym/src/optivibe_gym/stabilise.py:772–775`**

```python
    row = mark_object_row(row)
    row, merged = merge_contact_pairs(row)
    try:
        row, scaled = to_headline(row)
```

**`gym/src/optivibe_gym/stabilise.py:980–988`**

```python
        out["as_printed"] = [
            {
                "label": labels[n],
                "radius": copy.deepcopy(row["surfaces"][k].get("radius")),
                "thickness": copy.deepcopy(row["surfaces"][k].get("thickness")),
                "asph": copy.deepcopy(
                    (row["surfaces"][k].get("asphere") or {}).get("coeffs")
                ),
                "k": copy.deepcopy((row["surfaces"][k].get("asphere") or {}).get("k")),
```

**Failure scenario:** A normalized patent row has radius `"40.0"`, thickness `"3.0"` and A4 `"1e-5"`. Headline scaling applies a factor of two. The stored `as_printed` values become `80.0`, `6.0` and `1.25e-6`.

The original prescription is lost from the audit record. Contact merging also removes an input surface before this snapshot is taken.

The existing test uses an unscaled, unmerged singlet, so it cannot detect either case.

### 5. MED — Non-zero conic surfaces incorrectly free existing A3 and A5 terms

**`gym/src/optivibe_gym/scoring.py:648–650`**

```python
            for power in s.asph:
                if power == 4 and s.conic != 0:
                    continue
```

The loader explicitly supports odd aspheres.

**`gym/src/optivibe_gym/patent_loader.py:105–106`**

```python
    Type ``even`` allows only even powers; type ``odd`` (an odd-asphere table,
    terms ``A_n r^n`` for every n from 3) allows odd powers too.
```

**Failure scenario:** An odd asphere has printed `k=-0.5` and existing A3, A4, A5 and A6 terms. The optimizer installs variables for k, A3, A5 and A6.

The amended brief specifies k together with existing A6 and higher terms. The implementation excludes only A4.

The current conic tests exercise an even A4/A6 prescription exclusively.

### 6. MED — A conic reaching zero breaks the printed-conic rule and write-back

**`gym/src/optivibe_gym/scoring.py:639`**

```python
            if s.conic != 0 and math.isfinite(s.radius):
```

**`gym/src/optivibe_gym/scoring.py:649–650`**

```python
                if power == 4 and s.conic != 0:
                    continue
```

**`gym/src/optivibe_gym/stabilise.py:665`**

```python
            cur = scoring.optimize(cur, target, cfg, limits)
```

**`gym/src/optivibe_gym/stabilise.py:699–701`**

```python
        block = srf.get("asphere") or {}
        if block and s.conic != 0:
            block["k"] = s.conic
```

**Failure scenario:** A surface starts with printed `k=-0.5`. An optimization round returns exactly `k=0.0`.

Two failures follow.

- If that round wins, `_write_back` leaves the original `-0.5` in the output row.
- If another round runs, `_build_problem` treats the surface as a printed-zero conic, freezes k and frees A4.

The amendment bases variable eligibility on the printed conic. The implementation reclassifies it using each round's current value.

The exact-zero case is conditional, but the resulting behavior is deterministic.

### 7. MED — The convergence guard deliberately differs from the build brief

**`gym/src/optivibe_gym/stabilise.py:672–678`**

```python
        if (
            _pick_buildable(cands) is not None
            and math.isfinite(prev)
            and prev > 0
            and (prev - new) < OPT_MIN_IMPROVEMENT * prev
        ):
            break
```

The test explicitly pins this additional condition.

**`gym/tests/test_stabilise_optimize.py:329–334`**

```python
def test_rounds_continue_while_nothing_is_buildable(monkeypatch):
    """A round worse than an unbuildable start is not convergence."""
    stubbed(monkeypatch, [(1.0, -1.0), (3.0, -0.5), (2.0, 0.5), (2.0, 0.5)])
    rep = run(singlet())
    assert rep["kept"], rep
    assert rep["optimize"]["chosen_round"] == 2
```

**Failure scenario:** An unbuildable starting lens has 1.0-wave WFE. Round one worsens it to 3.0 waves and remains unbuildable. The stated convergence rule stops after round one. The implementation continues and can retain round two.

This may improve dataset yield, but it changes the specified stopping rule, runtime and retained population. The test enforces the deviation.

### 8. LOW — Reported variable kinds can include variables never installed

**`gym/src/optivibe_gym/stabilise.py:923–925`**

```python
            "varied": ["radius", "thickness"]
            + (["asphere"] if any(sf.asph for sf in base.surfaces) else [])
            + (["conic"] if any(sf.conic != 0 for sf in base.surfaces) else []),
```

**Failure scenario:** A lens has one aspheric surface with non-zero k and A4 as its only polynomial coefficient. `_build_problem` correctly holds A4, so no `asphere_coeff` variable exists. The report nevertheless includes `"asphere"` and records `max_rel_asph_change`.

Similarly, `max_rounds=0` can produce a kept starting candidate with variable kinds listed despite no optimization problem being run.

The metadata describes input surface properties instead of the actual optimization variables used.

## Areas checked — no finding

| Area | Assessment |
|---|---|
| Default `measure_key` | No finding. Both new fields are omitted when false. Existing fields retain their ordering. The default and smoke tests use literal expected strings. |
| Default stabilise behavior | No finding by static comparison. The additional behavior is conditional on optimize mode. Byte identity was not runtime-verified. |
| Own-rim edge formula | No finding. Each geometry receives its own semi-aperture, with the required sag signs. |
| Default edge calculation | No finding. Flag-off measurement and optimization retain the existing Optiland operand. |
| Backend independence of new operand | No finding. `_edge_own_rim` uses `optiland.backend as be`, `be.array` and `be.ravel`. |
| Own-rim operand installation | No finding. Surface numbers, minimum value and weight are preserved. |
| Finite candidate ranking | No finding in `_pick_buildable` itself. It selects minimum WFE among candidates marked buildable, including round zero. |
| NaN at a genuine rim | No finding when the corresponding centre is finite. NaN propagates through edge aggregation and fails buildability. |
| Aspheric coefficient indexing | No finding. Odd and even indices match `to_optiland.py`. |
| Rim-sag scaler | No finding for ordinary finite rims. `LinearScaler.scale` multiplies by the supplied factor, consistent with the implemented scaling. |
| Printed-zero conic | No finding for surfaces starting at zero. |
| Floating stop precedence | No finding for the supported numeric hint and stale scan-stop cases. |
| Independent sphere-sag oracle | No finding. The test calculates spherical sag independently of Optiland. |
| Keep-best mocks | No finding in the ranking tests themselves. They exercise the real selection logic and `_violation`. They do bypass `_candidate`, so they provide no direct coverage of EFL measurement or WFE exception handling. |

## Verification status

I attempted the authorized headless, CPU-only pytest command under `nice -n 19`, with bytecode generation disabled.

**Exit code 1, before test collection.**

```text
FileNotFoundError: [Errno 2] No usable temporary directory found
```

The read-only sandbox prevented pytest from creating its temporary capture files. The subsequent approval request for temporary storage failed. No test pass or failure results are claimed.

I did not modify repository files, run state-changing Git commands, execute mutations or generate comparison datasets.

**Recommendation:** Resolve findings 1–3 before producing optimized datasets. The principal risk is that a row reported as the best buildable candidate can reload as a different optical system or contain an invalid edge measurement.
