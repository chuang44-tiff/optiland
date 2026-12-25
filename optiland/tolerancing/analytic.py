"""Closed-form quadratic-surrogate analytic tolerancing (I2 / M0).

AnalyticTolerancing fits dC(u) = A2*u**2 + B1*u + C0 per term from a 3-point
stencil, propagates the shipped closed-form sampler moments in offset space
(REQ-021) and simulates the model in closed form with per-term clone samplers
— zero ray traces outside the 2K+2 sweep. M0 hazard (REQ-046): aperture
vignetting yields no NaN signal, so in-window response kinks are invisible;
decenter/tilt-heavy panels are the at-risk class. Angles stay radians.
"""

from __future__ import annotations

import hashlib
import math
import re
import warnings

import numpy as np
import pandas as pd

from optiland.distribution import BaseDistribution
from optiland.solves import CurvatureSolve, QuickFocusSolve, ThicknessSolve
from optiland.tolerancing._term import (
    AnalysisTerm,
    AnalyticTolerancingError,
    build_terms,
)
from optiland.tolerancing.core import Tolerancing
from optiland.tolerancing.monte_carlo import MonteCarlo
from optiland.utils import get_attr_by_path

# REQ-049 rev4 pinned constants (the ONLY hardcoded guardrail numbers).
_POINTS_FLOOR = 1e-10
_RESIDUAL_FLOOR = 1e-6
_C0_FLOOR = 1e-9
_SYMMETRY_FLOOR = 1e-12
_ECHO_TOL = 1e-12
_BEYOND_WARN = 0.01
_LADDER_KEYS = ("50.0", "84.1", "97.7", "99.9")
_TERM_ATTRS = {
    "conic": ("conic", "k"),
    "decenter": ("decenter", "x", "y"),
    "radius": ("radius", "reciprocal_radius"),
    "thickness": ("thickness", "z"),
    "tilt": ("tilt", "rx", "ry"),
}
_TAILS = set().union(*_TERM_ATTRS.values())


def yield_clt(m, s, limit):
    """CLT yield P(C <= limit); degenerate s == 0 gives 1.0 if m <= limit else 0.0."""
    if s == 0.0:
        return 1.0 if m <= limit else 0.0
    return 0.5 * (1.0 + math.erf((limit - m) / (s * math.sqrt(2.0))))


def _values_hash(columns):
    # REQ-060/REQ-058 attribution device (private name): sha256 over the
    # repr(float) text of the term columns in registration order.
    text = "".join(repr(float(v)) for values in columns.values() for v in values)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _offset_moments(a2, b1, c0, mu):
    # REQ-021 offset-space combine, fed ONLY by moments(center=x0); the v1
    # absolute-x re-expansion is the forbidden catastrophic-cancellation path.
    mu1, mu2, mu3, mu4 = mu
    m = a2 * mu2 + b1 * mu1 + c0
    v = (
        a2 * a2 * (mu4 - mu2 * mu2)
        + b1 * b1 * (mu2 - mu1 * mu1)
        + 2.0 * a2 * b1 * (mu3 - mu1 * mu2)
    )
    return m, v


def _guardrails(low, high, d_minus, d_plus):
    """REQ-020 guardrail gates for one stencil fit (order of record REQ-019)."""
    xs = (low, 0.0, high)
    ds = (d_minus, 0.0, d_plus)
    finite_ok = all(math.isfinite(value) for value in (*xs, *ds))
    spacing = min(abs(low), abs(high), abs(high - low))
    distinct = spacing > _POINTS_FLOOR * max(1.0, abs(low), abs(high))
    flags = {"finite_ok": finite_ok, "points_distinct": distinct, "residual_ok": False}
    if not finite_ok or not distinct:
        flags["c0_ok"] = False
        return False, flags, None
    q21 = (ds[1] - ds[0]) / (xs[1] - xs[0])
    q31 = (ds[2] - ds[0]) / (xs[2] - xs[0])
    a2 = (q31 - q21) / (xs[2] - xs[1])
    b1 = q31 - a2 * (xs[0] + xs[2])
    c0 = ds[0] - a2 * xs[0] * xs[0] - b1 * xs[0]
    scale = max(1.0, abs(d_minus), abs(d_plus))
    worst = 0.0
    for xk, dk in zip(xs, ds, strict=True):
        worst = max(worst, abs(a2 * xk * xk + b1 * xk + c0 - dk))
    flags["residual_ok"] = worst <= _RESIDUAL_FLOOR * scale
    flags["c0_ok"] = abs(c0) <= _C0_FLOOR * scale
    ok = flags["residual_ok"] and flags["c0_ok"]
    return ok, flags, (a2, b1, c0)


class AnalyticTolerancing(Tolerancing):
    """Analytic tolerancing via per-term quadratic surrogates (closed form, M0).

    On a successful run() costs exactly 2K+2 evaluator calls; simulate()
    traces nothing, and exits from inside the sweep's try: restore the
    run()-time snapshot and re-sync Perturbation.value (REQ-036). Pre-sweep
    refusals fire before any write, so no restore is owed there. M0 hazard
    (REQ-046): vignetting is
    invisible — vignetted rays keep finite coordinates at zero intensity —
    so in-window kinks never reach the stencil; decenter/tilt-heavy panels
    are the at-risk class. cross must stay empty (cross-unsupported).
    """

    def __init__(
        self, optic, method="generic", tol=1e-5, *, cross=(), stencil_sigmas=3.0
    ):
        super().__init__(optic, method, tol)
        for group in cross:
            for key in tuple(group)[:2]:
                if not isinstance(key, str):
                    raise TypeError(f"positional term keys are not accepted: {key!r}")
        if cross:
            self._refuse("cross-unsupported", "no cross terms are published in M0")
        self.stencil_sigmas = stencil_sigmas
        self._result = None
        self._terms: list[AnalysisTerm] = []
        self._unfit = []
        self._frame = pd.DataFrame()

    def run(self):
        """Fit the quadratic surrogates with exactly 2K+2 evaluator calls.

        The 2K+2 count holds on a successful run. Exits from inside the
        sweep's try: restore the run()-time snapshot and re-sync
        Perturbation.value (REQ-036); pre-sweep refusals fire before any
        write, so no restore is owed there. Stencil writes go through
        ``Variable.update``, which dispatches to the variable's
        ``update_value``.
        """
        terms = build_terms(self.perturbations, stencil_sigmas=self.stencil_sigmas)
        ids = [term.id for term in terms]
        if not terms:
            self._refuse("no-terms", "no perturbations are registered")
        dupes = [term_id for term_id in ids if ids.count(term_id) > 1]
        if dupes:
            self._refuse("duplicate-term", f"{dupes[0]!r} registered twice", dupes[0])
        if len(self.operands) != 1:
            self._refuse(
                "criterion-count", f"exactly one criterion, got {len(self.operands)}"
            )
        self._check_criterion(self.operands[0])
        if self.compensator.has_variables:
            self._refuse("driven-compensator", "compensators make the panel driven")
        snapshot = [term.x0 for term in terms]
        windows = []
        for index, term in enumerate(terms):
            if self._driven(term.driven_probe):
                self._refuse("driven", "driven by a solve or pickup", ids[index])
            if not math.isfinite(snapshot[index]):
                self._refuse(
                    "nonfinite", "non-finite value; use reciprocal_radius", ids[index]
                )
            windows.append((term.window, term.moments))
        rows, unfit = [], []
        try:
            c_nom = self._read("nominal", ids[0])
            repeat = self._read("nominal echo re-read", ids[0])
            if abs(repeat - c_nom) > _ECHO_TOL:
                self._refuse("echo", f"echo mismatch {c_nom!r} vs {repeat!r}", ids[0])
            for index, term in enumerate(terms):
                low, high = windows[index][0]
                minus = self._stencil(term, low, ids[index])
                plus = self._stencil(term, high, ids[index])
                ok, flags, coeffs = _guardrails(low, high, minus - c_nom, plus - c_nom)
                if not ok:
                    unfit.append(ids[index])
                    continue
                a2, b1, c0 = coeffs
                m, v = _offset_moments(a2, b1, c0, windows[index][1])
                symmetric = abs(low + high) <= _SYMMETRY_FLOOR * max(1.0, abs(high))
                flags["symmetric"] = symmetric
                rows.append(
                    {
                        "term_id": ids[index],
                        "x0": snapshot[index],
                        "window": (low, high),
                        "evals": {"nominal": c_nom, "minus": minus, "plus": plus},
                        "A2": a2,
                        "B1": b1,
                        "C0": c0,
                        "a": a2 * high * high if symmetric else None,
                        "b": b1 * high if symmetric else None,
                        "m": m,
                        "v": v,
                        "share": None,
                        "flags": flags,
                        "valid": True,
                    }
                )
        finally:
            for term in terms:
                term.restore()
        if unfit:
            joined = ", ".join(unfit)
            self._unfit = unfit
            self._refuse("unfit", f"guardrails rejected the panel: {joined}", joined)
        total_m = 0.0
        total_v = 0.0
        for row in rows:
            total_m += row["m"]
            total_v += row["v"]
        for row in rows:
            row["share"] = None if total_v == 0.0 else row["v"] / total_v
        crit_name = f"0: {self.operands[0]}"
        report = {"C_nom": c_nom, "M": total_m, "S": math.sqrt(total_v), "V": total_v}
        summary = {crit_name: report}
        self._terms = terms
        self._result = {"crit_name": crit_name, "rows": rows, "summary": summary}
        self._unfit = []
        return rows

    def coefficients(self):
        """Return the published per-term rows in registration order (REQ-059)."""
        self._require_results()
        return self._result["rows"]

    def summary(self):
        """Return {criterion column: {C_nom, M, S, V}} (REQ-060)."""
        self._require_results()
        return self._result["summary"]

    def ladder(self):
        """Return the percentile ladder rows M + kS with gating metadata."""
        self._require_results()
        report = self._result["summary"][self._result["crit_name"]]
        steps = (report["M"] + k * report["S"] for k in (0.0, 1.0, 2.0, 3.0))
        rows = dict(zip(_LADDER_KEYS, steps, strict=True))
        return {
            "rows": rows,
            "metadata": {"gated": ["50.0", "84.1", "97.7"], "exploratory": ["99.9"]},
        }

    def yield_at(self, c_max):
        """Return the float CLT yield at limit L = c_max - C_nom (REQ-024)."""
        self._require_results()
        report = self._result["summary"][self._result["crit_name"]]
        return float(yield_clt(report["M"], report["S"], c_max - report["C_nom"]))

    def simulate(self, n=1000, seed=None, limit=None):
        """Draw n samples per term in closed form; publish the frame (zero traces).

        Per-term clone samplers seeded S + i (REQ-051 rev3) are drawn
        vectorized; term columns hold absolute drawn values and the criterion
        column holds C_nom plus the summed closed-form quadratic response.
        Beyond-stencil draws are reported, never truncated.
        """
        self._require_results()
        result = self._result
        terms, draws, term_seeds = self._terms, [], []
        for index, term in enumerate(terms):
            term_id = result["rows"][index]["term_id"]
            term_seed = None if seed is None else seed + index
            term_seeds.append((term_id, term_seed))
            draws.append(term.draw(n, term_seed))
        columns = {result["rows"][i]["term_id"]: draws[i] for i in range(len(terms))}
        digest = _values_hash(columns)
        report = result["summary"][result["crit_name"]]
        delta = np.zeros(n, dtype=float)
        outside = np.zeros(n, dtype=bool)
        for index, term in enumerate(terms):
            row = result["rows"][index]
            # offsets center on the run()-time G1 snapshot x0, not the live value
            u = term.offsets(draws[index])
            delta += row["A2"] * u * u + row["B1"] * u + row["C0"]
            low, high = row["window"]
            outside |= (u < low) | (u > high)
        columns[result["crit_name"]] = report["C_nom"] + delta
        frame = pd.DataFrame(columns)
        frame.attrs.update(seed=seed, term_seeds=term_seeds, n=n, values_hash=digest)
        frac = float(np.count_nonzero(outside)) / float(n)
        frame.attrs["beyond_stencil_frac"] = frac
        if frac > _BEYOND_WARN:
            warnings.warn(f"{frac:.2%} draws beyond the fitted stencil", stacklevel=2)
            frame.attrs["beyond_stencil_warning"] = "beyond-stencil draws detected"
        frame.attrs["vignette_kinks_undetectable"] = True
        frame.attrs["vignette_warning"] = "no NaN signal on vignetting; decenter/tilt"
        if limit is not None:
            met = float(np.count_nonzero(frame[result["crit_name"]] <= limit))
            y_hat = met / float(n)
            frame.attrs["yield"] = y_hat
            frame.attrs["yield_se"] = math.sqrt(y_hat * (1.0 - y_hat) / float(n))
        self._frame = frame
        return frame

    def get_results(self):
        """Return the published simulate() frame (empty before first simulate)."""
        return self._frame

    def view_histogram(self, kde=True):
        """Render the published frame through the MonteCarlo histogram view."""
        return self._borrowed_mc().view_histogram(kde=kde)

    def view_cdf(self):
        """Render the published frame through the MonteCarlo CDF view."""
        return self._borrowed_mc().view_cdf()

    def _borrowed_mc(self):
        self._require_results()
        if self._frame.empty:
            self._refuse("unfit", "simulate() has not published a frame yet")
        mc = MonteCarlo(self)
        mc.adopt_results(self._frame)
        return mc

    def _refuse(self, code, message, term_id=None):
        raise AnalyticTolerancingError(f"{code}: {message}", code, term_id)

    def _require_results(self):
        if self._unfit:
            joined = ", ".join(self._unfit)
            self._refuse("unfit", f"guardrail-invalid terms: {joined}", joined)
        if self._result is None:
            self._refuse("unfit", "no results published yet; call run() first")

    def _check_criterion(self, operand):
        data = operand.input_data or {}
        if operand.operand_type != "rms_spot_size":
            self._refuse("criterion-setup", "criterion operand must be rms_spot_size")
        if not isinstance(data.get("distribution"), BaseDistribution):
            self._refuse(
                "criterion-setup", "distribution must be a BaseDistribution object"
            )
        if data.get("nan_policy", "propagate") != "propagate":
            self._refuse("criterion-setup", "nan_policy must be 'propagate'")
        if data.get("wavelength") == "all":
            self._refuse("criterion-setup", "wavelength must be numeric, not 'all'")

    def _driven(self, probe):
        if probe is None:
            return False
        term_type, surface = probe
        solves = self.optic.solves.solves
        picks = self.optic.pickups.pickups
        if term_type == "radius" and any(
            isinstance(s, CurvatureSolve) and s.surface_idx == surface for s in solves
        ):
            return True
        if term_type == "thickness" and any(
            isinstance(s, ThicknessSolve | QuickFocusSolve) for s in solves
        ):
            return True
        return any(self._pickup_drives(p, term_type, surface) for p in picks)

    def _pickup_drives(self, pickup, term_type, surface):
        if pickup.target_surface_idx != surface:
            return False
        names = _TERM_ATTRS.get(term_type, (term_type,))
        attr = str(pickup.attr_type)
        if "." not in attr:
            return attr in names or attr.split("_", 1)[0] in names
        probe = re.sub(r"\[[^\]]*\]", f"[{pickup.target_surface_idx}]", attr)
        try:
            get_attr_by_path(self.optic, probe)
        except Exception:
            return True
        tail = probe.rsplit(".", 1)[-1].split("[", 1)[0].lower()
        return tail in names or tail not in _TAILS

    def _read(self, site, term_id):
        value = float(self.evaluate()[0])
        if not math.isfinite(value):
            self._refuse("nonfinite", f"criterion not finite at {site}", term_id)
        return value

    def _stencil(self, term, offset, term_id):
        term.write_offset(offset)
        try:
            return self._read(f"stencil {offset!r} of {term_id}", term_id)
        finally:
            term.restore()
