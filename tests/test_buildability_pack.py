"""Tests for the private focus-only pack reader (F1).

Small synthetic JSON-like packs; no traces. Every numeric leg runs on both
backends via ``set_test_backend`` and compares with ``assert_allclose``.
"""

from __future__ import annotations

import copy

import pytest

import optiland.backend as be
from optiland.tolerancing._buildability_pack import (
    BuildabilityPack,
    load_pack,
)
from optiland.tolerancing._term import AnalyticTolerancingError
from tests.utils import assert_allclose

F, W, T = 2, 2, 4
SHAPE = (F, W, T)


def _cube(value: float) -> list:
    return [[[value for _ in range(T)] for _ in range(W)] for _ in range(F)]


def _valid_doc() -> dict:
    return {
        "schema": "wfd_pack v1",
        "zernike": {"terms": T},
        "fields": [
            {"hx": 0.0, "hy": 0.0, "weight": 1.0},
            {"hx": 1.0, "hy": 0.5, "weight": 3.0},
        ],
        "waves": [
            {"um": 0.55, "weight": 1.0},
            {"um": 0.65, "weight": 3.0},
        ],
        "z0": _cube(0.1),
        "native": {"nominal_criterion": 0.05},
        "lens": {"sha256": "abc123", "topology_digest": "topo"},
        "bfl0": 42.0,
        "rows": [
            {
                "key": "row-a",
                "lo": -1.0,
                "hi": 1.0,
                "mode": "edit",
                "width": "two_sided",
                "z_lo": _cube(-0.2),
                "z_hi": _cube(0.2),
                "bfl_lo": 41.0,
                "bfl_hi": 43.0,
            },
            {
                "key": "row-b",
                "lo": 0.0,
                "hi": 2.0,
                "mode": "edit",
                "width": "one_sided",
                "z_hi": _cube(0.4),
            },
            {
                "key": "row-c",
                "lo": 0.5,
                "hi": 0.5,
                "mode": "edit",
                "width": "fixed",
                "z_lo": _cube(0.3),
            },
            {
                "key": "row-d",
                "lo": 0.0,
                "hi": 0.0,
                "mode": "edit",
                "width": "zero",
            },
        ],
        "columns": {
            "focus": {
                "h": 0.5,
                "z_lo": _cube(-0.05),
                "z_hi": _cube(0.05),
            }
        },
        "limits": {"focus": [-2.0, 2.0]},
    }


def _mutate(doc: dict, path: tuple, value) -> dict:
    """Return a copy of ``doc`` with ``path`` set to ``value``."""
    out = copy.deepcopy(doc)
    target = out
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    return out


def _expect_refusal(doc: dict, code: str = "gauge-input", match: str | None = None):
    with pytest.raises(AnalyticTolerancingError) as excinfo:
        load_pack(doc)
    assert excinfo.value.code == code
    assert str(excinfo.value).startswith(f"{code}: ")
    if match is not None:
        assert match in str(excinfo.value)
    return excinfo.value


def test_valid_symmetric_two_sided_pack_normalizes_weights(set_test_backend):
    """Valid pack: weights normalize to sum 1; backend arrays have shape [F,W,T].

    Mutation that makes it red: skipping weight normalization, or returning
    NumPy arrays instead of backend arrays.
    """
    pack = load_pack(_valid_doc())
    assert isinstance(pack, BuildabilityPack)
    assert pack.F == F and pack.W == W and pack.T == T and pack.K == 4
    assert_allclose(be.sum(pack.field_weights), 1.0)
    assert_allclose(be.sum(pack.wave_weights), 1.0)
    assert_allclose(pack.field_weights, be.asarray([0.25, 0.75]))
    assert_allclose(pack.wave_weights, be.asarray([0.25, 0.75]))
    assert_allclose(pack.z0, be.asarray(_cube(0.1)))
    assert be.shape(pack.z0) == SHAPE
    assert be.shape(pack.row_z_lo) == (4, F, W, T)
    assert pack.keys == ("row-a", "row-b", "row-c", "row-d")
    assert pack.row_widths == ("two_sided", "one_sided", "fixed", "zero")
    assert pack.focus_limits == (-2.0, 2.0)
    assert pack.focus_h == 0.5
    assert pack.lens_sha256 == "abc123"
    assert pack.bfl0 == 42.0


def test_valid_one_sided_fixed_zero_rows(set_test_backend):
    """One-sided, fixed, and zero rows validate; fixed copies z_lo to z_hi.

    Mutation that makes it red: requiring z_hi on a one-sided or fixed row, or
    not copying z_lo into z_hi for a fixed row.
    """
    pack = load_pack(_valid_doc())
    assert pack.row_widths[1] == "one_sided"
    assert pack.row_widths[2] == "fixed"
    assert pack.row_widths[3] == "zero"
    # fixed row: z_hi copies z_lo
    assert_allclose(pack.row_z_hi[2], pack.row_z_lo[2])
    # one-sided row with lo == 0 only needs z_hi
    assert_allclose(pack.row_z_hi[1], be.asarray(_cube(0.4)))
    # zero row needs no captures; entries stay NaN (unused by later slices)
    assert be.shape(pack.row_z_lo[3]) == SHAPE


def test_duplicate_key_refusal(set_test_backend):
    """Duplicate row keys are refused.

    Mutation that makes it red: dropping the ``seen`` set check.
    """
    doc = _valid_doc()
    doc["rows"][1]["key"] = "row-a"
    _expect_refusal(doc, match="appears twice")


def test_malformed_schema_refusal(set_test_backend):
    """A wrong or missing schema string is refused.

    Mutation that makes it red: accepting any schema string.
    """
    _expect_refusal(_mutate(_valid_doc(), ("schema",), "wfd_pack v2"), match="schema")
    doc = _valid_doc()
    del doc["schema"]
    _expect_refusal(doc, match="schema")


def test_malformed_zernike_terms_refusal(set_test_backend):
    """zernike.terms below 4 or non-integer is refused.

    Mutation that makes it red: accepting terms < 4.
    """
    _expect_refusal(_mutate(_valid_doc(), ("zernike", "terms"), 3), match="terms")
    _expect_refusal(_mutate(_valid_doc(), ("zernike", "terms"), True), match="terms")


def test_malformed_shape_refusal(set_test_backend):
    """z0 with the wrong shape is refused.

    Mutation that makes it red: not checking array shape.
    """
    bad = _cube(0.1)
    bad[0] = bad[0][:1]  # drop one wavelength
    _expect_refusal(_mutate(_valid_doc(), ("z0",), bad), match="shape")


def test_non_finite_values_refusal(set_test_backend):
    """NaN or infinite entries in z0 or row captures are refused.

    Mutation that makes it red: skipping the finiteness check.
    """
    bad = _cube(0.1)
    bad[0][0][0] = float("nan")
    _expect_refusal(_mutate(_valid_doc(), ("z0",), bad), match="non-finite")
    doc = _valid_doc()
    doc["rows"][0]["z_hi"][1][1][1] = float("inf")
    _expect_refusal(doc, match="non-finite")


def test_non_numeric_array_refusal(set_test_backend):
    """A non-numeric z0 is refused.

    Mutation that makes it red: coercing strings silently.
    """
    _expect_refusal(
        _mutate(_valid_doc(), ("z0",), "not-a-number"), match="not a numeric array"
    )


def test_malformed_width_refusal(set_test_backend):
    """Bounds that do not bracket 0 or are unordered are refused.

    Mutation that makes it red: accepting lo > hi or lo, hi both positive.
    """
    doc = _valid_doc()
    doc["rows"][0]["lo"] = 1.0
    doc["rows"][0]["hi"] = 2.0
    doc["rows"][0]["width"] = "two_sided"
    _expect_refusal(doc, match="malformed width")
    doc = _valid_doc()
    doc["rows"][0]["lo"] = 2.0
    doc["rows"][0]["hi"] = 1.0
    _expect_refusal(doc, match="malformed width")


def test_width_mismatch_refusal(set_test_backend):
    """A declared width that disagrees with (lo, hi) is refused.

    Mutation that makes it red: trusting the declared width string.
    """
    doc = _valid_doc()
    doc["rows"][0]["width"] = "fixed"
    _expect_refusal(doc, match="disagree")


def test_missing_required_capture_refusal(set_test_backend):
    """A two-sided row missing z_lo or z_hi is refused.

    Mutation that makes it red: defaulting a missing capture to zeros.
    """
    doc = _valid_doc()
    del doc["rows"][0]["z_lo"]
    _expect_refusal(doc, match="not a numeric array")
    doc = _valid_doc()
    del doc["rows"][0]["z_hi"]
    _expect_refusal(doc, match="not a numeric array")


def test_missing_focus_column_refusal(set_test_backend):
    """A pack with no focus column is refused.

    Mutation that makes it red: defaulting to an empty focus column.
    """
    _expect_refusal(
        _mutate(_valid_doc(), ("columns",), {}), match="no compensator column"
    )


def test_invalid_focus_step_refusal(set_test_backend):
    """A missing, non-positive, or non-finite focus h is refused.

    Mutation that makes it red: accepting h <= 0.
    """
    _expect_refusal(
        _mutate(_valid_doc(), ("columns", "focus", "h"), 0.0), match="not positive"
    )
    _expect_refusal(
        _mutate(_valid_doc(), ("columns", "focus", "h"), float("nan")),
        match="not positive",
    )
    doc = _valid_doc()
    del doc["columns"]["focus"]["h"]
    _expect_refusal(doc, match="not positive")


def test_invalid_focus_limits_refusal(set_test_backend):
    """limits.focus must be a finite ordered [lo, hi] pair.

    Mutation that makes it red: accepting reversed or non-finite limits.
    """
    _expect_refusal(
        _mutate(_valid_doc(), ("limits", "focus"), [2.0, -2.0]), match="limits.focus"
    )
    _expect_refusal(
        _mutate(_valid_doc(), ("limits", "focus"), [float("nan"), 2.0]),
        match="limits.focus",
    )
    _expect_refusal(
        _mutate(_valid_doc(), ("limits", "focus"), [1.0]), match="limits.focus"
    )


def test_unsupported_push_tilt_column_refusal(set_test_backend):
    """Push/tilt compensator columns are refused with compensation-unvalidated.

    Mutation that makes it red: silently dropping push/tilt columns.
    """
    for name in ("push_x", "push_y", "tilt_x", "tilt_y"):
        doc = _valid_doc()
        doc["columns"][name] = {"r": 1.0, "z_lo": _cube(0.0), "z_hi": _cube(0.1)}
        _expect_refusal(doc, code="compensation-unvalidated", match=name)


def test_unknown_column_refusal(set_test_backend):
    """An unknown compensator column is refused with gauge-input.

    Mutation that makes it red: ignoring unknown column names.
    """
    doc = _valid_doc()
    doc["columns"]["mystery"] = {"h": 1.0, "z_lo": _cube(0.0), "z_hi": _cube(0.1)}
    _expect_refusal(doc, match="unknown compensator column")


def test_fold_row_refusal(set_test_backend):
    """Fold rows (mode='fold') are refused by the focus-only reader.

    Mutation that makes it red: accepting fold rows.
    """
    doc = _valid_doc()
    doc["rows"][0]["mode"] = "fold"
    _expect_refusal(doc, match="fold rows")


def test_deterministic_pack_hash(set_test_backend):
    """The pack SHA-256 is deterministic and changes with content.

    Mutation that makes it red: hashing without sorted keys, or including
    backend-specific representations.
    """
    doc = _valid_doc()
    pack1 = load_pack(doc)
    pack2 = load_pack(copy.deepcopy(doc))
    assert pack1.sha256 == pack2.sha256
    assert len(pack1.sha256) == 64
    changed = _mutate(doc, ("bfl0",), 43.0)
    pack3 = load_pack(changed)
    assert pack3.sha256 != pack1.sha256


def test_pack_hash_independent_of_key_order(set_test_backend):
    """Reordering dict keys does not change the pack hash.

    Mutation that makes it red: hashing without ``sort_keys=True``.
    """
    doc = _valid_doc()
    reordered = {k: doc[k] for k in reversed(list(doc))}
    assert load_pack(doc).sha256 == load_pack(reordered).sha256


def test_expected_lens_sha_mismatch_refusal(set_test_backend):
    """expect_lens_sha mismatch is refused.

    Mutation that makes it red: ignoring expect_lens_sha.
    """
    with pytest.raises(AnalyticTolerancingError) as excinfo:
        load_pack(_valid_doc(), expect_lens_sha="different")
    assert excinfo.value.code == "gauge-input"
    assert "lens digest" in str(excinfo.value)
    # matching sha passes
    pack = load_pack(_valid_doc(), expect_lens_sha="abc123")
    assert pack.lens_sha256 == "abc123"


def test_non_uniform_weights_normalization_only(set_test_backend):
    """Non-uniform field/wavelength weights normalize to sum 1 (no optimizer).

    Mutation that makes it red: normalizing by the count instead of the sum,
    or not normalizing at all.
    """
    doc = _valid_doc()
    doc["fields"] = [
        {"hx": 0.0, "hy": 0.0, "weight": 2.0},
        {"hx": 1.0, "hy": 0.5, "weight": 6.0},
        {"hx": -1.0, "hy": 0.0, "weight": 2.0},
    ]
    doc["waves"] = [
        {"um": 0.55, "weight": 1.0},
        {"um": 0.65, "weight": 7.0},
    ]
    # adjust z0 and captures to the new field count (3)
    doc["z0"] = _cube(0.1) + [_cube(0.1)[0]]
    for row in doc["rows"]:
        for side in ("z_lo", "z_hi"):
            if side in row:
                row[side] = row[side] + [row[side][0]]
    doc["columns"]["focus"]["z_lo"] = doc["columns"]["focus"]["z_lo"] + [
        doc["columns"]["focus"]["z_lo"][0]
    ]
    doc["columns"]["focus"]["z_hi"] = doc["columns"]["focus"]["z_hi"] + [
        doc["columns"]["focus"]["z_hi"][0]
    ]
    pack = load_pack(doc)
    assert pack.F == 3
    assert_allclose(be.sum(pack.field_weights), 1.0)
    assert_allclose(be.sum(pack.wave_weights), 1.0)
    assert_allclose(pack.field_weights, be.asarray([0.2, 0.6, 0.2]))
    assert_allclose(pack.wave_weights, be.asarray([0.125, 0.875]))


def test_negative_weight_refusal(set_test_backend):
    """Negative field or wave weights are refused.

    Mutation that makes it red: accepting negative weights.
    """
    doc = _valid_doc()
    doc["fields"][0]["weight"] = -1.0
    _expect_refusal(doc, match="field weights")
    doc = _valid_doc()
    doc["waves"][0]["weight"] = -1.0
    _expect_refusal(doc, match="wave weights")


def test_zero_sum_weight_refusal(set_test_backend):
    """All-zero field or wave weights are refused.

    Mutation that makes it red: dividing by a zero sum.
    """
    doc = _valid_doc()
    for f in doc["fields"]:
        f["weight"] = 0.0
    _expect_refusal(doc, match="field weights")
    doc = _valid_doc()
    for w in doc["waves"]:
        w["weight"] = 0.0
    _expect_refusal(doc, match="wave weights")


def test_missing_nominal_criterion_refusal(set_test_backend):
    """A missing or negative native.nominal_criterion is refused.

    Mutation that makes it red: defaulting nominal to 0.
    """
    doc = _valid_doc()
    del doc["native"]["nominal_criterion"]
    _expect_refusal(doc, match="nominal_criterion")
    _expect_refusal(
        _mutate(_valid_doc(), ("native", "nominal_criterion"), -0.1),
        match="nominal_criterion",
    )


def test_invalid_dimensions_refusal(set_test_backend):
    """Empty fields or waves lists are refused.

    Mutation that makes it red: accepting empty lists.
    """
    _expect_refusal(_mutate(_valid_doc(), ("fields",), []), match="non-empty lists")
    _expect_refusal(_mutate(_valid_doc(), ("waves",), []), match="non-empty lists")


def test_rows_not_list_refusal(set_test_backend):
    """rows that is not a list is refused.

    Mutation that makes it red: iterating a non-list rows value.
    """
    _expect_refusal(
        _mutate(_valid_doc(), ("rows",), "nope"), match="rows is not a list"
    )


def test_row_missing_string_key_refusal(set_test_backend):
    """A row without a string key is refused.

    Mutation that makes it red: coercing non-string keys.
    """
    doc = _valid_doc()
    doc["rows"][0]["key"] = 42
    _expect_refusal(doc, match="no string key")


def test_ragged_later_capture_elements_refuse_on_both_backends(set_test_backend):
    """Ragged later siblings in z0, row captures, and focus captures refuse.

    Mutation that makes it red: checking only ``value[0]`` lets a later ragged
    sibling reach ``be.asarray`` and leak a raw backend ``ValueError``.
    """
    paths = (
        ("z0",),
        ("rows", 0, "z_lo"),
        ("rows", 0, "z_hi"),
        ("columns", "focus", "z_lo"),
        ("columns", "focus", "z_hi"),
    )
    for path in paths:
        doc = _valid_doc()
        target = doc
        for key in path[:-1]:
            target = target[key]
        capture = target[path[-1]]
        capture[1][0] = capture[1][0][:-1]
        target[path[-1]] = capture
        _expect_refusal(doc, match="ragged shape")


def test_ragged_later_backend_array_capture_refuses(set_test_backend):
    """A later backend-array sibling with a different shape refuses.

    Mutation that makes it red: checking only the first sibling lets this
    later backend array reach conversion and leak a raw backend error.
    """
    paths = (
        ("z0",),
        ("rows", 0, "z_lo"),
        ("rows", 0, "z_hi"),
        ("columns", "focus", "z_lo"),
        ("columns", "focus", "z_hi"),
    )
    for path in paths:
        doc = _valid_doc()
        target = doc
        for key in path[:-1]:
            target = target[key]
        capture = target[path[-1]]
        capture[1][0] = be.asarray(capture[1][0][:-1])
        target[path[-1]] = capture
        _expect_refusal(doc, match="ragged shape")


def test_canonical_digest_ignores_raw_metadata_and_uses_validated_capture(
    set_test_backend,
):
    """Raw metadata is excluded, while a semantic capture changes the digest.

    Mutation that makes it red: hashing the raw document or stringifying extra
    objects means metadata changes move the digest; omitting captures means a
    semantic capture mutation does not.
    """
    doc = _valid_doc()
    baseline = load_pack(doc).sha256
    with_metadata = copy.deepcopy(doc)
    with_metadata["acquisition"] = {"operator": "reviewer", "note": object()}
    with_metadata["rows"][0]["note"] = "ignored row metadata"
    with_metadata["columns"]["focus"]["note"] = {"ignored": True}
    assert load_pack(with_metadata).sha256 == baseline

    changed = _valid_doc()
    changed["rows"][0]["z_lo"][0][0][0] = -0.25
    assert load_pack(changed).sha256 != baseline


def test_canonical_digest_is_independent_of_backend_array_representation(
    set_test_backend,
):
    """Equivalent list and backend-array docs have the same digest on both backends.

    Mutation that makes it red: hashing backend ``tolist`` output widens torch
    float32 values and produces a different digest from equivalent lists.
    """
    doc = _valid_doc()
    array_doc = copy.deepcopy(doc)
    array_doc["z0"] = be.asarray(array_doc["z0"])
    array_doc["rows"][0]["z_lo"] = be.asarray(array_doc["rows"][0]["z_lo"])
    array_doc["columns"]["focus"]["z_hi"] = be.asarray(
        array_doc["columns"]["focus"]["z_hi"]
    )
    assert load_pack(array_doc).sha256 == load_pack(doc).sha256


def test_canonical_digest_matches_lists_with_float32_arrays(set_test_backend):
    """Float32 backend arrays hash like equivalent decimal lists on both backends.

    Mutation that makes it red: hashing raw ``tolist`` output widens float32
    values and makes the array document digest differ from the list document.
    """
    previous = be.get_precision()
    try:
        be.set_precision("float32")
        doc = _valid_doc()
        array_doc = copy.deepcopy(doc)
        array_doc["z0"] = be.asarray(array_doc["z0"])
        for row in array_doc["rows"]:
            for side in ("z_lo", "z_hi"):
                if side in row:
                    row[side] = be.asarray(row[side])
        for side in ("z_lo", "z_hi"):
            array_doc["columns"]["focus"][side] = be.asarray(
                array_doc["columns"]["focus"][side]
            )
        assert load_pack(array_doc).sha256 == load_pack(doc).sha256
    finally:
        be.set_precision(f"float{previous}")


def test_canonical_digest_uses_validated_float32_values(set_test_backend):
    """List and array inputs hash identically after validated float32 normalization.

    Mutation that makes it red: hashing raw list values or raw array values
    gives different digests when both inputs normalize to the same float32 array.
    """
    previous = be.get_precision()
    try:
        be.set_precision("float32")
        doc = _valid_doc()
        doc["z0"][0][0][0] = 1 / 3
        array_doc = copy.deepcopy(doc)
        array_doc["z0"] = be.asarray(array_doc["z0"])
        list_pack = load_pack(doc)
        array_pack = load_pack(array_doc)
        assert be.array_equal(list_pack.z0, array_pack.z0)
        assert list_pack.sha256 == array_pack.sha256
    finally:
        be.set_precision(f"float{previous}")


def test_canonical_digest_matches_exact_float32_value_list(set_test_backend):
    """Exact float32-widened Python floats match float32 arrays in the digest.

    Mutation that makes it red: backend-dependent scalar string formatting maps
    the same numeric float32 value to different canonical values on NumPy/Torch.
    """
    previous = be.get_precision()
    try:
        be.set_precision("float32")
        array = be.asarray(_valid_doc()["z0"], dtype=be.float32)
        list_doc = _valid_doc()
        list_doc["z0"] = be.to_numpy(array).tolist()
        array_doc = _valid_doc()
        array_doc["z0"] = array
        list_pack = load_pack(list_doc)
        array_pack = load_pack(array_doc)
        assert be.array_equal(list_pack.z0, array_pack.z0)
        assert list_pack.sha256 == array_pack.sha256
    finally:
        be.set_precision(f"float{previous}")


def test_canonical_digest_normalizes_container_and_signed_zero(set_test_backend):
    """Equivalent tuple/list containers and signed zero have one digest.

    Mutation that makes it red: hashing container types or signed-zero text
    makes equivalent validated numeric content produce different digests.
    """
    doc = _valid_doc()
    doc["z0"][0][0][0] = -0.0
    doc["fields"][0]["hx"] = -0.0
    tuple_doc = copy.deepcopy(doc)
    tuple_doc["z0"] = tuple(
        tuple(tuple(row) for row in field) for field in tuple_doc["z0"]
    )
    zero_doc = copy.deepcopy(doc)
    zero_doc["z0"][0][0][0] = 0.0
    zero_doc["fields"][0]["hx"] = 0.0
    assert load_pack(tuple_doc).sha256 == load_pack(zero_doc).sha256


def test_canonical_digest_ignores_unused_capture_sides(set_test_backend):
    """Unused row sides are deterministic nulls, not semantic NaN captures.

    Mutation that makes it red: hashing NaN-filled unused sides or raw extra
    capture values makes irrelevant side representations alter the digest.
    """
    doc = _valid_doc()
    baseline = load_pack(doc).sha256
    changed = copy.deepcopy(doc)
    changed["rows"][1]["z_lo"] = _cube(9.9)
    changed["rows"][3]["z_lo"] = _cube(8.8)
    assert load_pack(changed).sha256 == baseline


def test_pack_result_is_immutable_dataclass(set_test_backend):
    """The validated result is a frozen dataclass; metadata is fixed.

    Mutation that makes it red: using a mutable class with settable fields.
    """
    pack = load_pack(_valid_doc())
    with pytest.raises(AttributeError):
        pack.F = 99  # type: ignore[misc]
