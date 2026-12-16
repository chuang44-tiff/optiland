"""Run-6 perturb: a forced first structural kind, NotApplicable, applicable kinds.

``data/perturb_pin.json`` was captured from the perturb.py at HEAD d6037c80
(sha256 7bd6501deb6ea7677f5354c9745d39e3e73bd4a0c512d9e3ddc23600bd77bb6c)
BEFORE this change, over 3 fixture rows x 5 seeds, as ``repr(design)`` and the log.

Regenerated 2026-12-16 (brief 2026-12-16-stabilise-settle-scale-dedup, change 5):
``insert_element`` left ``STRUCTURAL``, so the unforced structural draw shuffles
4 kinds, not 5, and 10 of the 15 pins moved. The 5 unchanged keys are still
byte-identical to HEAD d6037c80.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest
from lens_fixtures import ROWS, design_of

from optivibe_gym.perturb import (
    KINDS,
    STRUCTURAL,
    NotApplicable,
    applicable_structural_kinds,
    perturb,
    rng_for,
)

PIN = json.loads((Path(__file__).parent / "data" / "perturb_pin.json").read_text())

# Hand-derived from perturb.py's rules, not by running them:
# - doublet (S1 crown+stop, S2 flint, S3 air): no uncemented glass (remove_element
#   needs a singlet), a stop 2 surfaces away exists (move_stop), one cemented
#   interface that ends in air (split_cemented, merge_doublet), no inner air gap
#   (insert_element).
# - triplet: three singlets, no cemented pair, air gaps.
# - gauss: singlets, two cemented pairs (the first ends in an air gap), air gaps.
HAND = {
    "doublet": ["move_stop", "split_cemented", "merge_doublet"],
    "triplet": ["remove_element", "move_stop"],  # insert_element left STRUCTURAL
    "gauss": list(STRUCTURAL),
}


@pytest.mark.parametrize("key", sorted(PIN))
def test_first_kind_none_is_byte_identical_to_head(key):
    """Same design and log as HEAD for the same seed, with and without the kwarg."""
    name, seed = key.split(":")
    for kwargs in ({}, {"first_kind": None}):
        broken, log = perturb(
            design_of(name), rng_for(f"TEST-{name}", int(seed)), **kwargs
        )
        assert repr(broken) == PIN[key]["design"]
        assert log == PIN[key]["log"]


@pytest.mark.parametrize("name", sorted(HAND))
def test_applicable_kinds_match_the_hand_check(name):
    """The list follows STRUCTURAL order and the hand-derived fixtures."""
    assert applicable_structural_kinds(design_of(name)) == HAND[name]


def test_applicable_kinds_touch_neither_design_nor_rng():
    """A caller's design is unchanged and no rng is needed or advanced."""
    d = design_of("gauss")
    before = repr(d)
    state = random.getstate()
    applicable_structural_kinds(d)
    assert repr(d) == before
    assert random.getstate() == state


@pytest.mark.parametrize("kind", STRUCTURAL)
def test_forced_kind_is_the_first_log_record(kind):
    """The forced kind leads the log, a different second kind follows, the
    reference is untouched, and the same seed repeats exactly."""
    ref = design_of("gauss")
    before = repr(ref)
    a, log_a = perturb(ref, rng_for("TEST-gauss", 3), first_kind=kind)
    b, log_b = perturb(ref, rng_for("TEST-gauss", 3), first_kind=kind)
    assert log_a[0]["kind"] == kind
    assert len(log_a) == 2 and log_a[1]["kind"] != kind
    assert log_a[1]["kind"] in KINDS
    assert (repr(a), log_a) == (repr(b), log_b)
    assert repr(ref) == before


def test_forced_kind_wins_over_the_seeds_own_draw():
    """Across seeds the unforced first kind varies; the forced one never does."""
    ref = design_of("gauss")
    unforced = {perturb(ref, rng_for("TEST-gauss", s))[1][0]["kind"] for s in range(8)}
    assert len(unforced) > 1
    for s in range(8):
        assert (
            perturb(ref, rng_for("TEST-gauss", s), first_kind="move_stop")[1][0]["kind"]
            == "move_stop"
        )


def test_a_kind_that_does_not_apply_raises_not_applicable():
    """No cemented pair in the triplet: NotApplicable (a ValueError) naming it."""
    with pytest.raises(NotApplicable) as err:
        perturb(design_of("triplet"), rng_for("TEST-triplet", 0), 2, "split_cemented")
    assert err.value.kind == "split_cemented"
    assert isinstance(err.value, ValueError)
    with pytest.raises(NotApplicable):
        perturb(
            design_of("doublet"),
            rng_for("TEST-doublet", 0),
            first_kind="remove_element",
        )


def test_a_non_structural_kind_is_refused():
    """Only STRUCTURAL kinds can be forced."""
    with pytest.raises(ValueError, match="scale_radii"):
        perturb(design_of("gauss"), rng_for("TEST-gauss", 0), first_kind="scale_radii")


def test_rows_fixture_is_what_the_pin_was_captured_on():
    """The pin covers 3 rows x 5 seeds."""
    assert set(ROWS) == {"doublet", "triplet", "gauss"}
    assert len(PIN) == 15
