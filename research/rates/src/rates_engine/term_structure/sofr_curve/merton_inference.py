from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.optimize import least_squares

from .config import MertonSettings
from .diagnostics import condition_diagnostics


def _softplus(x):
    return np.logaddexp(0.0, x)


def _sigmoid(x):
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    e = np.exp(x[~pos])
    out[~pos] = e / (1.0 + e)
    return out


def _inverse_softplus(y: float) -> float:
    if y <= 0:
        raise ValueError("softplus target must be positive")
    return float(np.log(np.expm1(y)))


def _bspline_basis_matrix(x, knots, degree: int) -> np.ndarray:
    """Evaluate a non-uniform B-spline basis with NumPy only.

    This is the Cox--de Boor recursion.  It reproduces the clamped cubic
    basis previously obtained from ``scipy.interpolate.BSpline`` without
    importing FITPACK or any SciPy interpolation module.
    """
    knots = np.asarray(knots, dtype=float)
    xarr = np.asarray(x, dtype=float)
    scalar = xarr.ndim == 0
    xx = np.atleast_1d(xarr).astype(float, copy=True)

    left = float(knots[degree])
    right = float(knots[-degree - 1])
    if np.any(xx < left - 1e-12) or np.any(xx > right + 1e-12):
        raise ValueError("evaluation point outside spline domain")

    # The clamped basis is defined at the right endpoint by its left limit.
    at_right = np.isclose(xx, right, rtol=0.0, atol=1e-14)
    xx[at_right] = np.nextafter(right, left)

    n0 = len(knots) - 1
    B = np.zeros((len(xx), n0), dtype=float)
    for i in range(n0):
        if knots[i] < knots[i + 1]:
            B[:, i] = ((xx >= knots[i]) & (xx < knots[i + 1])).astype(float)

    for p in range(1, degree + 1):
        ncols = n0 - p
        nxt = np.zeros((len(xx), ncols), dtype=float)
        for i in range(ncols):
            dl = knots[i + p] - knots[i]
            if dl > 0.0:
                nxt[:, i] += ((xx - knots[i]) / dl) * B[:, i]
            dr = knots[i + p + 1] - knots[i + 1]
            if dr > 0.0:
                nxt[:, i] += ((knots[i + p + 1] - xx) / dr) * B[:, i + 1]
        B = nxt

    return B[0] if scalar else B


def _bspline_derivative_matrix(x, knots, degree: int, order: int) -> np.ndarray:
    """Evaluate first/second derivatives of a B-spline basis."""
    if order == 0:
        return _bspline_basis_matrix(x, knots, degree)
    if order < 0 or order > 2:
        raise ValueError("Only derivative orders 0, 1, and 2 are required")

    xarr = np.asarray(x, dtype=float)
    scalar = xarr.ndim == 0
    xx = np.atleast_1d(xarr)
    knots = np.asarray(knots, dtype=float)
    n = len(knots) - degree - 1

    lower = np.atleast_2d(_bspline_basis_matrix(xx, knots, degree - 1))

    if order == 1:
        out = np.zeros((len(xx), n), dtype=float)
        p = degree
        for i in range(n):
            dl = knots[i + p] - knots[i]
            if dl > 0.0:
                out[:, i] += (p / dl) * lower[:, i]
            dr = knots[i + p + 1] - knots[i + 1]
            if dr > 0.0:
                out[:, i] -= (p / dr) * lower[:, i + 1]
        return out[0] if scalar else out

    # Second derivative: differentiate the degree-(p-1) basis first, then
    # apply the usual derivative identity once more.
    p = degree
    lower2 = np.atleast_2d(_bspline_basis_matrix(xx, knots, degree - 2))
    nlower = len(knots) - (degree - 1) - 1
    dlow = np.zeros((len(xx), nlower), dtype=float)
    q = degree - 1
    for j in range(nlower):
        dl = knots[j + q] - knots[j]
        if dl > 0.0:
            dlow[:, j] += (q / dl) * lower2[:, j]
        dr = knots[j + q + 1] - knots[j + 1]
        if dr > 0.0:
            dlow[:, j] -= (q / dr) * lower2[:, j + 1]

    out = np.zeros((len(xx), n), dtype=float)
    for i in range(n):
        dl = knots[i + p] - knots[i]
        if dl > 0.0:
            out[:, i] += (p / dl) * dlow[:, i]
        dr = knots[i + p + 1] - knots[i + 1]
        if dr > 0.0:
            out[:, i] -= (p / dr) * dlow[:, i + 1]
    return out[0] if scalar else out


class _CoarseSplineBasis:
    def __init__(self, breaks, degree=3):
        b = np.unique(np.asarray(breaks, dtype=float))
        if len(b) < 2:
            raise ValueError("Need at least two volatility breaks")
        self.start = float(b[0])
        self.end = float(b[-1])
        self.degree = int(degree)
        interior = b[1:-1]
        self.knots = np.concatenate([
            np.repeat(self.start, self.degree + 1),
            interior,
            np.repeat(self.end, self.degree + 1),
        ])
        self.n_basis = len(self.knots) - self.degree - 1

    def B(self, x):
        return np.asarray(_bspline_basis_matrix(x, self.knots, self.degree), dtype=float)

    def B1(self, x):
        return np.asarray(_bspline_derivative_matrix(x, self.knots, self.degree, 1), dtype=float)

    def B2(self, x):
        return np.asarray(_bspline_derivative_matrix(x, self.knots, self.degree, 2), dtype=float)


@dataclass(frozen=True)
class MertonInferenceResult:
    theta: float
    grid: np.ndarray
    sigma: np.ndarray
    sigma_prime: np.ndarray
    sigma_second: np.ndarray
    mu_prime: np.ndarray
    observed_fpp: np.ndarray
    model_fpp: np.ndarray
    physical_curvature_component: np.ndarray
    mpr_curvature_component: np.ndarray
    convexity_curvature_component: np.ndarray
    vol_coefficients: np.ndarray
    mu_prime_coefficients: np.ndarray
    residuals: np.ndarray
    success: bool
    message: str
    cost: float
    condition_number: float


class MertonFisherInference:
    """Post-calibration one-factor Merton/Fisher diagnostic.

    One scalar theta is common across all maturities on the calibration date.
    The fitted identity is
        f'' = mu_P' - theta * sigma' - sigma^2.
    """

    def __init__(self, settings: MertonSettings | None = None):
        self.settings = settings or MertonSettings()

    def fit(self, curve, convexity_sigma_anchor: float | None = None) -> MertonInferenceResult:
        s = self.settings
        start = max(s.inference_start_years, curve.join_time + 1e-6)
        end = min(s.inference_end_years, curve.spline_basis.end)
        grid = np.arange(start, end + 0.5 * s.grid_step_years, s.grid_step_years)
        grid[-1] = min(grid[-1], end)
        observed = np.asarray(curve.forward(grid, derivative_order=2), dtype=float)

        breaks = [x for x in s.vol_breaks if start <= x <= end]
        if not breaks or breaks[0] > start + 1e-10:
            breaks = [start] + breaks
        else:
            breaks[0] = start
        if breaks[-1] < end - 1e-10:
            breaks.append(end)
        else:
            breaks[-1] = end
        vb = _CoarseSplineBasis(breaks)
        B = vb.B(grid); B1 = vb.B1(grid); B2 = vb.B2(grid)

        degree = int(s.mu_prime_degree)
        xscaled = (grid - start) / max(end - start, 1e-12)
        M = np.column_stack([xscaled ** k for k in range(degree + 1)])

        v0 = np.full(vb.n_basis, _inverse_softplus(s.vol_initial))
        m0 = np.zeros(degree + 1); m0[0] = s.mu_prime_initial
        x0 = np.concatenate([[s.theta_initial], v0, m0])

        dt = s.grid_step_years
        anchor = s.vol_initial if convexity_sigma_anchor is None else float(convexity_sigma_anchor)
        anchor_mask = grid <= min(5.0, end)

        def unpack(x):
            theta = float(x[0])
            vc = x[1:1 + vb.n_basis]
            mc = x[1 + vb.n_basis:]
            v = B @ vc
            vp = B1 @ vc
            vpp = B2 @ vc
            sig = _softplus(v)
            q = _sigmoid(v)
            sigp = q * vp
            sigpp = q * (1.0 - q) * vp * vp + q * vpp
            mup = M @ mc
            return theta, vc, mc, sig, sigp, sigpp, mup

        def residual(x):
            theta, vc, mc, sig, sigp, sigpp, mup = unpack(x)
            model = mup - theta * sigp - sig * sig
            rr = list((observed - model) / s.curvature_scale)
            rr.append((float(np.mean(sig[anchor_mask])) - anchor) / s.vol_anchor_scale)
            rr.extend(np.sqrt(s.vol_smooth_lambda * dt) * sigpp)
            rr.append(np.sqrt(s.tail_lambda) * (sig[-1] - s.tail_vol_floor))
            if s.mu_prime_lambda > 0:
                rr.extend(np.sqrt(s.mu_prime_lambda) * mc / s.mu_prime_scale)
            return np.asarray(rr, dtype=float)

        sol = least_squares(residual, x0, x_scale="jac", max_nfev=4000, xtol=1e-11, ftol=1e-11, gtol=1e-11)
        theta, vc, mc, sig, sigp, sigpp, mup = unpack(sol.x)
        model = mup - theta * sigp - sig * sig
        cond = condition_diagnostics(np.asarray(sol.jac, dtype=float))
        return MertonInferenceResult(
            theta=theta,
            grid=grid,
            sigma=sig,
            sigma_prime=sigp,
            sigma_second=sigpp,
            mu_prime=mup,
            observed_fpp=observed,
            model_fpp=model,
            physical_curvature_component=mup,
            mpr_curvature_component=-theta * sigp,
            convexity_curvature_component=-sig * sig,
            vol_coefficients=vc,
            mu_prime_coefficients=mc,
            residuals=residual(sol.x),
            success=bool(sol.success),
            message=str(sol.message),
            cost=float(sol.cost),
            condition_number=cond.condition_number,
        )
