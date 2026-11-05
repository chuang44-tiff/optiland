"""Closed-form quadratic-surrogate analytic tolerancing (M0).

AnalyticTolerancing fits dC(u) = A2*u**2 + B1*u + C0 per term from a 3-point
stencil, propagates the shipped closed-form sampler moments in offset space
and simulates the model in closed form with per-term clone samplers — zero
ray traces outside the 2K+2 sweep. M0 hazard: aperture vignetting yields no
NaN signal, so in-window response kinks are invisible; decenter/tilt-heavy
panels are the at-risk class. Angles stay radians.

Worked example W1 (hand-checkable): a symmetric stencil h = 0.1 with
measured deltas d- = 0.004 and d+ = 0.006 gives A2 = (d+ + d-)/(2*h**2)
= 1/2, B1 = (d+ - d-)/(2*h) = 1/100 and C0 = 0. For a term uniform on
(x0 - 0.1, x0 + 0.1) the central moments are nu2 = 1/300 and nu4 =
1/50000; with mu1 = mu3 = 0 by symmetry the offset-space combine gives
m = A2*nu2 + B1*mu1 + C0 = 1/600 and v = A2**2*(nu4 - nu2**2) +
B1**2*nu2 = 23/9000000. The test suite pins these floats.
"""
# NOTICE: implementation of published tolerance mathematics (second-moment /
# root-sum-square propagation with response-surface fitting). Written natively
# for this repository; see PROVENANCE.md for the lineage and the validation
# posture (paired against this repository's own MonteCarlo, repo samples only).

from __future__ import annotations

import hashlib
import math
import warnings

import numpy as np
import pandas as pd

import optiland.backend as be
from optiland.distribution import BaseDistribution
from optiland.tolerancing.core import Tolerancing
from optiland.tolerancing.monte_carlo import MonteCarlo
from optiland.tolerancing.perturbation import (
    DistributionSampler,
    RangeSampler,
    ScalarSampler,
)

# REQ-049 rev4 pinned constants (the ONLY hardcoded guardrail numbers).
_POINTS_FLOOR = 1e-10
_RESIDUAL_FLOOR = 1e-6
_C0_FLOOR = 1e-9
_SYMMETRY_FLOOR = 1e-12
_ECHO_TOL = 1e-12
_BEYOND_WARN = 0.01
_LADDER_KEYS = ("50.0", "84.1", "97.7", "99.9")


class AnalyticTolerancingError(ValueError):
    """Refusal raised by every invalid analytic-tolerancing request.

    Attributes:
        code: Machine-checkable refusal code, e.g. "cross-unsupported",
            "no-terms", "duplicate-term", "criterion-count", "criterion-setup",
            "distribution", "zero-window", "nonfinite", "echo", "unfit".
        term_id: The offending term's str(variable), or None when the
            refusal is panel-wide.
    """

    def __init__(self, message, code, term_id=None):
        super().__init__(message)
        self.code = code
        self.term_id = term_id


def yield_clt(m, s, limit):
    """CLT yield P(C <= limit) from panel mean and standard deviation.

    Args:
        m: Combined panel mean of the criterion delta (sum over terms).
        s: Combined panel standard deviation (sqrt of the variance sum).
        limit: Allowed criterion delta L, in criterion units.

    Returns:
        Phi((limit - m) / s); degenerate branch exact: s == 0 gives
        1.0 if m <= limit else 0.0 (m == limit counts as meeting).
    """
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

    run() costs exactly 2K+2 evaluator calls; simulate() traces nothing, and
    every exit path restores the run()-time snapshot and re-syncs
    Perturbation.value. M0 hazard: vignetting is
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
        self._unfit = []
        self._frame = pd.DataFrame()

    def run(self):
        """Fit the quadratic surrogates with exactly 2K+2 evaluator calls.

        Every exit path restores the run()-time snapshot and re-syncs
        Perturbation.value; writes never go through the updater.
        """
        terms = self.perturbations
        ids = [str(p.variable) for p in terms]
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
        snapshot = [float(p.variable.variable.get_value()) for p in terms]
        windows = []
        for index, perturbation in enumerate(terms):
            if not math.isfinite(snapshot[index]):
                self._refuse(
                    "nonfinite", "non-finite value; use reciprocal_radius", ids[index]
                )
            windows.append(self._window(perturbation, snapshot[index], ids[index]))
        rows, unfit = [], []
        try:
            c_nom = self._read("nominal", ids[0])
            repeat = self._read("nominal echo re-read", ids[0])
            if abs(repeat - c_nom) > _ECHO_TOL:
                self._refuse("echo", f"echo mismatch {c_nom!r} vs {repeat!r}", ids[0])
            for index, perturbation in enumerate(terms):
                low, high = windows[index][0]
                minus = self._stencil(perturbation, snapshot[index], low, ids[index])
                plus = self._stencil(perturbation, snapshot[index], high, ids[index])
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
            for index, perturbation in enumerate(terms):
                self._write(perturbation, snapshot[index])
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
        self._result = {"crit_name": crit_name, "rows": rows, "summary": summary}
        self._unfit = []
        return rows

    def coefficients(self):
        """Return the published per-term rows in registration order.

        Returns:
            List of dicts with keys term_id, x0 (the run()-time snapshot),
            window, evals (nominal/minus/plus responses), A2, B1, C0, m, v,
            flags (the guardrail flags) and share (variance share; None when
            the panel variance is zero).
        """
        self._require_results()
        return self._result["rows"]

    def summary(self):
        """Return the closed-form panel summary.

        Returns:
            {criterion column name: {"C_nom", "M", "S", "V"}} with the nominal
            criterion value C_nom, combined mean delta M, combined variance V
            (explicit-loop sum) and S = sqrt(V).
        """
        self._require_results()
        return self._result["summary"]

    def ladder(self):
        """Return the percentile ladder M + kS for k = 0, 1, 2, 3.

        Returns:
            {"rows": {"50.0", "84.1", "97.7", "99.9"}, "metadata": {"gated",
            "exploratory"}}; the 99.9 row is exploratory (quantile
            convention), the other three are acceptance-gated.
        """
        self._require_results()
        report = self._result["summary"][self._result["crit_name"]]
        steps = (report["M"] + k * report["S"] for k in (0.0, 1.0, 2.0, 3.0))
        rows = dict(zip(_LADDER_KEYS, steps, strict=True))
        return {
            "rows": rows,
            "metadata": {"gated": ["50.0", "84.1", "97.7"], "exploratory": ["99.9"]},
        }

    def yield_at(self, c_max):
        """Return the CLT yield at absolute limit c_max.

        Args:
            c_max: Absolute criterion limit; the yield is P(C <= c_max) under
                the normal model N(C_nom + M, S^2), i.e. limit L = c_max - C_nom.

        Returns:
            Float yield in [0, 1] with the exact degenerate branches of
            yield_clt.
        """
        self._require_results()
        report = self._result["summary"][self._result["crit_name"]]
        return float(yield_clt(report["M"], report["S"], c_max - report["C_nom"]))

    def simulate(self, n=1000, seed=None, limit=None):
        """Draw n samples per term in closed form; publish the frame (zero traces).

        Per-term clone samplers seeded S + i are drawn
        vectorized; term columns hold absolute drawn values and the criterion
        column holds C_nom plus the summed closed-form quadratic response.
        Beyond-stencil draws are reported, never truncated.

        Args:
            n: Number of trials (default 1000).
            seed: Base seed; term i draws from S + i. None uses fresh entropy
                but the per-term seeds are still recorded in
                frame.attrs["term_seeds"].
            limit: Optional absolute criterion limit; publishes empirical
                frame.attrs["yield"] and ["yield_se"].

        Returns:
            pandas.DataFrame with one column per term (absolute drawn values)
            plus the criterion column, keyed as MonteCarlo.get_results() keys
            it; attrs carry seed, term_seeds, n, values_hash,
            beyond_stencil_frac and the vignette disclosure flag.
        """
        self._require_results()
        result = self._result
        terms, draws, term_seeds = self.perturbations, [], []
        for index, perturbation in enumerate(terms):
            term_id = result["rows"][index]["term_id"]
            term_seed = None if seed is None else seed + index
            term_seeds.append((term_id, term_seed))
            draws.append(self._draw(perturbation.sampler, n, term_seed, term_id))
        columns = {result["rows"][i]["term_id"]: draws[i] for i in range(len(terms))}
        digest = _values_hash(columns)
        report = result["summary"][result["crit_name"]]
        delta = np.zeros(n, dtype=float)
        outside = np.zeros(n, dtype=bool)
        for index in range(len(terms)):
            row = result["rows"][index]
            # offsets center on the run()-time G1 snapshot x0, not the live value
            u = draws[index] - row["x0"]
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
        """Return the most recent simulate() frame (empty frame before the first call).

        Returns:
            pandas.DataFrame with the same column convention as
            MonteCarlo.get_results(), so MonteCarlo.adopt_results accepts it.
        """
        return self._frame

    def view_histogram(self, kde=True):
        """Render the published frame through the MonteCarlo histogram view.

        Args:
            kde: Overlay a kernel density estimate (passed through to the
                MonteCarlo view; frame adopted via MonteCarlo.adopt_results).
        """
        return self._borrowed_mc().view_histogram(kde=kde)

    def view_cdf(self):
        """Render the published frame through the MonteCarlo CDF view.

        The frame is adopted through MonteCarlo.adopt_results, so plots use the
        identical rendering path as a real Monte-Carlo run.
        """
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

    def _window(self, perturbation, x0, term_id):
        # ((lo, hi), moments(center=x0)) from the REQ-017 window table; every
        # zero-width window refuses BEFORE any moments() call (the uniform
        # closed form divides by the width).
        sampler = perturbation.sampler
        if isinstance(sampler, ScalarSampler):
            self._refuse("zero-window", "scalar sampler has no sweep width", term_id)
        if isinstance(sampler, RangeSampler):
            if int(sampler.steps) < 2:
                self._refuse(
                    "zero-window", f"{sampler.steps}-point grid is zero-window", term_id
                )
            start, end = float(sampler.start), float(sampler.end)
            if not (math.isfinite(start) and math.isfinite(end)):
                self._refuse("nonfinite", "non-finite grid endpoints", term_id)
            if start == end:
                self._refuse("zero-window", "degenerate grid endpoints", term_id)
            return (start - x0, end - x0), self._moments(sampler, x0, term_id)
        if isinstance(sampler, DistributionSampler):
            kind = sampler.distribution
            params = sampler.params
            if kind == "uniform" and "low" in params and "high" in params:
                low, high = float(params["low"]), float(params["high"])
                if not (math.isfinite(low) and math.isfinite(high)):
                    self._refuse("nonfinite", "non-finite window parameter", term_id)
                if high == low:
                    self._refuse("zero-window", "uniform high == low", term_id)
                return (low - x0, high - x0), self._moments(sampler, x0, term_id)
            if kind == "normal" and "loc" in params and "scale" in params:
                loc, scale = float(params["loc"]), float(params["scale"])
                if not (math.isfinite(loc) and math.isfinite(scale)):
                    self._refuse("nonfinite", "non-finite window parameter", term_id)
                half = self.stencil_sigmas * abs(scale)
                if half == 0.0:
                    self._refuse("zero-window", "normal half-width is zero", term_id)
                mid = loc - x0
                return (mid - half, mid + half), self._moments(sampler, x0, term_id)
        # Unknown family: only moments() can classify it; one whose moments
        # succeed still has no window table entry here.
        self._moments(sampler, x0, term_id)
        self._refuse(
            "distribution", f"unsupported family {type(sampler).__name__}", term_id
        )

    def _moments(self, sampler, x0, term_id):
        try:
            return sampler.moments(center=x0)
        except Exception:
            self._refuse("distribution", "moments() refused for this sampler", term_id)

    def _read(self, site, term_id):
        value = float(self.evaluate()[0])
        if not math.isfinite(value):
            self._refuse("nonfinite", f"criterion not finite at {site}", term_id)
        return value

    def _stencil(self, perturbation, nominal, offset, term_id):
        self._write(perturbation, nominal + offset)
        try:
            return self._read(f"stencil {offset!r} of {term_id}", term_id)
        finally:
            self._write(perturbation, nominal)

    def _write(self, perturbation, value):
        perturbation.variable.update(value)
        perturbation.value = value

    def _draw(self, sampler, n, term_seed, term_id):
        if isinstance(sampler, RangeSampler):
            clone = RangeSampler(sampler.start, sampler.end, sampler.steps)
            grid = np.asarray(clone.values, dtype=float)
            return np.tile(grid, -(-n // len(grid)))[:n]
        if isinstance(sampler, DistributionSampler):
            gen = sampler.generator if term_seed is None else be.default_rng(term_seed)
            params = sampler.params
            # backend-faithful draws, landed on numpy so simulate() arithmetic
            # and the values-hash are backend-independent (identity on numpy)
            if sampler.distribution == "uniform":
                low, high = float(params["low"]), float(params["high"])
                return be.to_numpy(be.random_uniform(low, high, n, gen)).astype(float)
            if sampler.distribution == "normal":
                loc, scale = float(params["loc"]), float(params["scale"])
                return be.to_numpy(be.random_normal(loc, scale, n, gen)).astype(float)
        self._refuse("distribution", f"{term_id}: cannot draw", term_id)
