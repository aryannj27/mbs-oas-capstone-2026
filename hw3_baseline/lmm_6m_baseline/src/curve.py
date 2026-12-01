"""Part I: SOFR/OIS discount curve and LMM initial state.

THIS IS A STAND-IN for the instructor's production curve code. If that code is supplied,
replace `bootstrap()` with a thin wrapper that returns an object exposing `.df(T)`.
Everything downstream only calls `curve.df(T)` with T in years.

Instruments (simplified, calendar-free; see README "Curve conventions"):
  * tenor <= 1Y : SOFR OIS pays a single compounded amount at maturity
                  P(T) = 1 / (1 + r * T * 365/360)
  * tenor  > 1Y : annual fixed vs annual compounded SOFR, Act/360 both legs.
                  Single-curve OIS par condition:
                  r * sum_k acc_k P(t_k) = 1 - P(T_n),   acc_k = (t_k - t_{k-1}) * 365/360
Interpolation: piecewise-linear in log P (piecewise-flat continuously compounded forwards),
flat-forward extrapolation beyond the last pillar.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from scipy.optimize import brentq

ACT360 = 365.0 / 360.0  # year-fraction scale from ACT/365F time to ACT/360 accrual


def tenor_to_years(label: str) -> float:
    """'1W','3M','18M','1Y','30Y' -> years."""
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([DWMY])\s*", str(label).upper())
    if not m:
        raise ValueError(f"bad tenor label {label!r}")
    n, u = float(m.group(1)), m.group(2)
    return {"D": n / 365.0, "W": 7 * n / 365.0, "M": n / 12.0, "Y": n}[u]


class Curve:
    """Discount curve P(0,T) with log-linear interpolation on pillars (times[0] = 0)."""

    def __init__(self, times, log_dfs):
        self.times = np.asarray(times, float)
        self.log_dfs = np.asarray(log_dfs, float)

    def log_df(self, T):
        T = np.asarray(T, float)
        t, y = self.times, self.log_dfs
        out = np.interp(T, t, y)
        if len(t) > 1:  # flat-forward extrapolation
            f_last = -(y[-1] - y[-2]) / (t[-1] - t[-2])
            out = np.where(T > t[-1], y[-1] - f_last * (T - t[-1]), out)
        return out

    def df(self, T):
        return np.exp(self.log_df(T))

    def zero(self, T):
        T = np.maximum(np.asarray(T, float), 1e-8)
        return -self.log_df(T) / T


# ---------------------------------------------------------------------------- instruments
def _swap_schedule(T: float) -> np.ndarray:
    """Annual payment times ending at T (front stub if T not an integer)."""
    pts = [T]
    while pts[-1] - 1.0 > 1e-9:
        pts.append(pts[-1] - 1.0)
    return np.array(sorted(pts))


def instrument_par_rate(curve: Curve, T: float) -> float:
    """Model par rate (decimal) of the OIS instrument with maturity T under `curve`."""
    if T <= 1.0 + 1e-9:
        return (1.0 / curve.df(T) - 1.0) / (T * ACT360)
    pay = _swap_schedule(T)
    acc = np.diff(np.concatenate([[0.0], pay])) * ACT360
    return (1.0 - curve.df(T)) / np.sum(acc * curve.df(pay))


def bootstrap(quotes: pd.DataFrame) -> Curve:
    """quotes: columns ['tenor', 'rate_pct'] (par OIS rates in percent)."""
    q = quotes.copy()
    q["T"] = q["tenor"].map(tenor_to_years)
    q["r"] = q["rate_pct"].astype(float) / 100.0
    q = q.sort_values("T").drop_duplicates("T")
    times, logs = [0.0], [0.0]
    for T, r in zip(q["T"], q["r"]):
        def err(x):
            c = Curve(times + [T], logs + [x])
            return instrument_par_rate(c, T) - r
        x = brentq(err, -10.0, 1.0, xtol=1e-15)
        times.append(T)
        logs.append(x)
    return Curve(times, logs)


def reprice_report(curve: Curve, quotes: pd.DataFrame) -> pd.DataFrame:
    """Part I(d): reprice every input instrument; errors in bp."""
    rows = []
    for tenor, rp in zip(quotes["tenor"], quotes["rate_pct"]):
        T = tenor_to_years(tenor)
        model = instrument_par_rate(curve, T)
        rows.append(dict(tenor=tenor, T_years=T, market_pct=float(rp), model_pct=100 * model,
                         error_bp=1e4 * (model - float(rp) / 100.0)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------- LMM state
def lmm_forwards(curve: Curve, grid: np.ndarray, delta: float | None = None):
    """L_i(0) = (P(0,T_i)/P(0,T_{i+1}) - 1)/delta_i  on the tenor grid (decimal).

    delta_i = T_{i+1} - T_i in model year fractions (0.5). The same delta is used in the
    swap annuity and the MC drift, so the convention is internally consistent.
    """
    P = curve.df(grid)
    d = np.diff(grid) if delta is None else np.full(len(grid) - 1, delta)
    L = (P[:-1] / P[1:] - 1.0) / d
    return L, P, d


def check_forward_consistency(L, P, d) -> float:
    """Rebuild P(0,T_i) from the forwards; return max abs error in DF."""
    rebuilt = np.concatenate([[1.0], 1.0 / np.cumprod(1.0 + d * L)])
    return float(np.max(np.abs(rebuilt * P[0] - P)))
