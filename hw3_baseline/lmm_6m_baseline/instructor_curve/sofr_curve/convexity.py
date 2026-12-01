from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence
import numpy as np
from scipy.optimize import minimize_scalar


@dataclass(frozen=True)
class QuadraticHullConvexity:
    sigma: float

    def adjustment(self, t1: float | np.ndarray, t2: float | np.ndarray):
        t1a = np.asarray(t1, dtype=float)
        t2a = np.asarray(t2, dtype=float)
        return 0.5 * self.sigma * self.sigma * t1a * t2a

    def forward_from_futures(self, futures_rate, t1, t2):
        return np.asarray(futures_rate, dtype=float) - self.adjustment(t1, t2)


@dataclass(frozen=True)
class ConvexityCalibrationResult:
    sigma: float
    objective: float
    success: bool
    message: str


class ConvexityCalibrator:
    """One-dimensional calibration of the Hull-style convexity volatility.

    The callback receives sigma and returns model-minus-market overlap swap
    residuals in decimal rate units. This keeps the convexity module independent
    of the particular temporary-curve construction.
    """

    def __init__(self, sigma_min: float = 1e-5, sigma_max: float = 0.10):
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max

    def calibrate(self, overlap_residuals: Callable[[float], np.ndarray], weights=None) -> ConvexityCalibrationResult:
        def objective(sig: float) -> float:
            r = np.asarray(overlap_residuals(sig), dtype=float)
            if weights is not None:
                r = np.sqrt(np.asarray(weights, dtype=float)) * r
            return float(np.dot(r, r))

        res = minimize_scalar(objective, bounds=(self.sigma_min, self.sigma_max), method="bounded")
        return ConvexityCalibrationResult(
            sigma=float(res.x),
            objective=float(res.fun),
            success=bool(res.success),
            message=str(res.message),
        )


@dataclass(frozen=True)
class StitchedPillarDiscountCurve:
    """Temporary curve for convexity calibration.

    Uses the calibrated short curve through its join and log-linear discount
    interpolation over futures-bootstrapped discount pillars thereafter.
    """
    short_curve: object
    pillar_times: np.ndarray
    pillar_discounts: np.ndarray

    def __post_init__(self):
        t = np.asarray(self.pillar_times, dtype=float)
        p = np.asarray(self.pillar_discounts, dtype=float)
        if len(t) != len(p) or len(t) == 0:
            raise ValueError("pillar times/discounts mismatch")
        if abs(t[0] - self.short_curve.end) > 1e-10:
            raise ValueError("first pillar must be short-curve join")
        if np.any(np.diff(t) <= 0) or np.any(p <= 0):
            raise ValueError("invalid pillar curve")
        object.__setattr__(self, "pillar_times", t)
        object.__setattr__(self, "pillar_discounts", p)
        object.__setattr__(self, "_logp", np.log(p))

    def _log_discount_scalar(self, x: float) -> float:
        if x <= self.short_curve.end + 1e-14:
            return float(np.log(self.short_curve.discount(x)))
        t = self.pillar_times; lp = self._logp
        if x <= t[-1]:
            j = np.searchsorted(t, x, side="right") - 1
            j = min(max(j, 0), len(t) - 2)
            w = (x - t[j]) / (t[j+1] - t[j])
            return float((1-w)*lp[j] + w*lp[j+1])
        if len(t) >= 2:
            slope = (lp[-1] - lp[-2]) / (t[-1] - t[-2])
        else:
            slope = -float(self.short_curve.join_rate)
        return float(lp[-1] + slope * (x - t[-1]))

    def discount(self, x):
        a = np.asarray(x, dtype=float)
        scalar = a.ndim == 0
        flat = np.atleast_1d(a)
        out = np.exp([self._log_discount_scalar(float(v)) for v in flat])
        return float(out[0]) if scalar else np.asarray(out).reshape(a.shape)

    def simple_forward(self, t1: float, t2: float, accrual_fraction: float) -> float:
        return float((self.discount(t1) / self.discount(t2) - 1.0) / accrual_fraction)


def bootstrap_futures_pillar_curve(
    short_curve,
    futures,
    valuation_date,
    sigma: float,
    model_time_fn,
):
    """Bootstrap a temporary discount curve from contiguous/near-contiguous SR3 futures.

    Gaps are filled using the last available continuously compounded forward slope;
    this curve is only used in the one-dimensional convexity calibration.
    """
    conv = QuadraticHullConvexity(sigma)
    join = float(short_curve.end)
    times = [join]
    discounts = [float(short_curve.discount(join))]
    last_log_slope = -float(short_curve.join_rate)

    usable = []
    for fut in futures:
        t1 = float(model_time_fn(valuation_date, fut.reference_start))
        t2 = float(model_time_fn(valuation_date, fut.reference_end))
        if t1 >= join - 1e-10 and t2 > join + 1e-10:
            usable.append((t1, t2, fut))
    usable.sort(key=lambda q: q[0])
    if not usable:
        raise ValueError("No SOFR futures start at/after short-curve join")

    def logp_at(x: float) -> float:
        # Current pillars are ordered and x should not exceed far future by much.
        t = np.asarray(times); lp = np.log(np.asarray(discounts))
        if x <= t[-1] + 1e-12:
            if len(t) == 1:
                return float(lp[-1] + last_log_slope * (x - t[-1]))
            j = np.searchsorted(t, x, side="right") - 1
            if j >= len(t) - 1:
                return float(lp[-1])
            w = (x - t[j]) / (t[j+1] - t[j])
            return float((1-w)*lp[j] + w*lp[j+1])
        return float(lp[-1] + last_log_slope * (x - t[-1]))

    for t1, t2, fut in usable:
        p1 = float(np.exp(logp_at(t1)))
        target = float(conv.forward_from_futures(fut.futures_rate, t1, t2))
        D = (fut.reference_end - fut.reference_start).days
        factor = 1.0 + target * D / 360.0
        if factor <= 0:
            raise ValueError("invalid adjusted SOFR futures rate")
        p2 = p1 / factor
        # Update slope over the actual futures interval.
        last_log_slope = (np.log(p2) - np.log(p1)) / (t2 - t1)
        if t2 > times[-1] + 1e-10:
            times.append(t2); discounts.append(p2)
        elif abs(t2 - times[-1]) <= 1e-10:
            discounts[-1] = p2

    return StitchedPillarDiscountCurve(short_curve, np.asarray(times), np.asarray(discounts))
