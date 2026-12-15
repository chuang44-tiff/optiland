# Build brief: upstream PR 1 for optiland issue #1339 (`get_working_FNO` only)

Date: 2026-12-15. Maintainer (HarrisonKramer) on optiland/optiland#1339, 2026-12-15:
"Your approach for `get_working_FNO` (mask non-finite marginal rays before the
`arccos`/`sin`, raise only if the chief ray or every marginal ray fails) is what I would
want. Could the first PR cover only that, with `FFTMTF._get_mtf_frequency_steps` as a
separate follow-up? ... Please test on both backends."

Owner: build the PR branch; the PR is opened only after the owner has seen the complete diff
and said yes (AGENTS.md). PR 2 (frequency steps) waits until PR 1 is reviewed (one open PR
at a time).

## Where

- A NEW git worktree, never the optivibe-gym checkout (another coder is working there):
  `git -C /media/linuxmachine/SSDVolume1/optivibe-gym worktree add
  /media/linuxmachine/SSDVolume1/optiland-pr1339 -b fix/working-fno-nonfinite-edge-rays
  upstream/master` (fetch upstream master first; record its sha).
- Test env: a venv inside the worktree with the dev group and a CPU-only torch wheel
  (e.g. `uv venv` then `uv pip install -e . --group dev` plus torch from the PyTorch CPU
  index). No GPU wheel; do not touch the optivibe-gym `.venv`.

## Change (source: our fork commit 9a01e3da, `optiland/utils.py` hunk only)

- `get_working_FNO`: select marginal rays that are finite (position and direction) and
  unclipped (intensity > 0) BEFORE `arccos`/`sin`; if none is unclipped, use the finite
  clipped ones; raise `ValueError` (same message as today) if the chief ray is non-finite or
  no marginal ray is finite. Docstring updated (steps, Raises, the clipped-fallback Note).
- A private helper (`_ray_validity` in 9a01e3da) is fine; no public API change.
- `optiland/mtf/fft.py` is NOT touched. Nothing else in `optiland/` changes.
- Backend-agnostic (`import optiland.backend as be`); NaN must not reach the autograd graph.

## Tests (new file, e.g. `tests/test_working_fno_nonfinite_edge_rays.py`)

Take from 9a01e3da's `tests/test_fft_mtf_clipped_edge_rays.py` only the F/# tests, every one
parametrized with the `set_test_backend` fixture (both backends), `assert_allclose` from
`tests/utils.py`:
- the issue's reproduction (singlet R2 = -9, 15 deg field, the -Y edge ray fails): finite
  F/#, value pinned from an independent computation (mean NA^2 over the three traced
  marginal rays computed in the test from the traced direction cosines), and R2 = -10 gives
  the old value unchanged (0.986 per the issue);
- NaN edge rays (position-only and direction-only) are left out;
- clipped edge rays are left out; all clipped -> F/# from the finite clipped rays;
- the clipped fallback ignores NaN rays;
- chief ray non-finite (including NaN position with finite direction) raises; no finite
  marginal ray raises;
- gradient of the F/# w.r.t. a radius is finite with a NaN edge ray (torch backend only).
- A clean lens gives the same F/# as upstream master (pin the master value).
Each test mutation-proven against the source change (revert one guard, see red, restore from
a sha256 byte snapshot).

## Definition of done (AGENTS.md)

- `ruff check .` and `ruff format --check .` clean on the touched files (report repo-wide
  result as-is if pre-existing failures exist; never reformat unrelated files).
- `pytest -v tests/test_working_fno_nonfinite_edge_rays.py tests/test_utils.py` and the MTF
  tests that use `get_working_FNO` (grep callers), on BOTH backends. Report exact output.
  Do not run the full suite.
- Commit on the branch (message without attribution beyond the Co-Authored-By/Claude-Session
  lines). Do NOT push, do NOT open a PR.
- Deliver: `git diff upstream/master...HEAD` (complete), test output both backends, the
  mutation list, and a draft PR description filled from `.github/PULL_REQUEST_TEMPLATE.md`
  (honest AI-assistance disclosure; link #1339; state what was run).

## Amendment 1 (owner, 2026-12-15): build both branches now

Owner: "yeah we open a fork form current for these 2 PRS". Both PR branches are cut from the
current upstream master, in the same worktree:
- PR 1: `fix/working-fno-nonfinite-edge-rays` (above).
- PR 2: `fix/fft-mtf-frequency-steps-clipped-edge-rays`, the `optiland/mtf/fft.py` hunk of
  9a01e3da (symmetric retrace at reduced pupil fractions 0.95/0.9/0.8/0.7/0.5, divide by the
  fraction, raise if none works, never borrow the other axis) plus its MTF tests, both
  backends. If it reuses PR 1's helper, branch it from PR 1's branch and say so (stacked);
  otherwise from upstream master. Same definition of done; its own draft PR description,
  linking #1339 and PR 1.
- Neither is pushed or opened. PR 2 opens only after PR 1 is reviewed.
