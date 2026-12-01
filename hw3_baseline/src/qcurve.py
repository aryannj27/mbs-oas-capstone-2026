"""Stage A/B: initial curve on the quarterly LMM grid.

Source of P(0,T): the UNCHANGED production SOFR/OIS curve (lmm_6m_baseline/instructor_curve), queried
directly at every grid date. The production curve is itself a continuous object (event-time flat forwards
to 2Y, cubic B-spline in the instantaneous forward to 30Y), so "interpolation between curve points" is the
production curve's own construction; no 6M rate is duplicated.

30-50Y extrapolation policy (Stage B, an ASSUMPTION, not market data):
    f(T) = f30 + f'30 * kappa * (1 - exp(-(T-30)/kappa)),   T > 30,
  i.e. the instantaneous forward continues from its 30Y level and slope and relaxes to the flat level
  f30 + f'30*kappa (kappa = 2Y). Discount factors and forwards are continuous at 30Y by construction:
    log P(0,T) = log P(0,30) - f30 (T-30) - f'30 kappa [ (T-30) - kappa (1 - exp(-(T-30)/kappa)) ].

Accrual: delta_i = (T_{i+1} - T_i) * 365/360 (ACT/360 on the ACT/365F model-time grid). The same delta_i
is used in the forward definition, the spot discount account and every swap annuity, so the convention
is internally consistent (the HW2 6M model used the instructor's 360/730.5; see report).
"""
from __future__ import annotations

import numpy as np

from lmm_6m_baseline.src.instructor import InstructorCurve


class ExtendedCurve:
    """P(0,T) = production curve for T <= T_liq, documented forward tail beyond."""

    def __init__(self, prod: InstructorCurve | None, T_liq: float = 30.0, kappa: float = 2.0, h: float = 1e-3,
                 df_fn=None):
        self.prod = prod
        self._df = df_fn if df_fn is not None else prod.df
        self.T_liq, self.kappa = T_liq, kappa
        lp = lambda t: float(np.log(self._df(np.array([t]))[0]))
        # one-sided (left) derivatives so nothing beyond 30Y of the production object is used
        self.logP30 = lp(T_liq)
        self.f30 = -(3 * lp(T_liq) - 4 * lp(T_liq - h) + lp(T_liq - 2 * h)) / (2 * h)
        f_m = -(3 * lp(T_liq - h) - 4 * lp(T_liq - 2 * h) + lp(T_liq - 3 * h)) / (2 * h)
        f_mm = -(3 * lp(T_liq - 2 * h) - 4 * lp(T_liq - 3 * h) + lp(T_liq - 4 * h)) / (2 * h)
        self.df30 = (3 * self.f30 - 4 * f_m + f_mm) / (2 * h)          # f'(30-)
        self.f_inf = self.f30 + self.df30 * kappa

    def log_df(self, T):
        T = np.asarray(T, float)
        out = np.empty_like(T)
        inside = T <= self.T_liq
        if inside.any():
            out[inside] = np.log(self._df(T[inside]))
        x = T[~inside] - self.T_liq
        k = self.kappa
        out[~inside] = self.logP30 - self.f30 * x - self.df30 * k * (x - k * (1.0 - np.exp(-x / k)))
        return out

    def df(self, T):
        return np.exp(self.log_df(T))

    def inst_forward(self, T, h=1e-4):
        T = np.asarray(T, float)
        return -(self.log_df(T + h) - self.log_df(np.maximum(T - h, 0.0))) / (T + h - np.maximum(T - h, 0.0))


class NodeCurve:
    """Log-linear interpolation of P(0,.) between the quarterly LMM nodes (piecewise-flat continuously
    compounded forwards inside each quarter). This is EXACTLY the curve the LMM spot discount account
    reproduces at zero volatility (stub convention), so it is the analytic reference for Stage D."""

    def __init__(self, grid, P):
        self.grid = np.asarray(grid, float)
        self.logP = np.log(np.asarray(P, float))

    def log_df(self, t):
        return np.interp(np.asarray(t, float), self.grid, self.logP)

    def df(self, t):
        return np.exp(self.log_df(t))


def accruals(grid, scale):
    return np.diff(grid) * scale


def forwards_from_curve(curve, grid, scale):
    """L_i(0) = (P(0,T_i)/P(0,T_{i+1}) - 1)/delta_i on the grid."""
    P = curve.df(grid)
    d = accruals(grid, scale)
    return (P[:-1] / P[1:] - 1.0) / d, P, d


def rebuild_dfs(L, d):
    return np.concatenate([[1.0], 1.0 / np.cumprod(1.0 + d * L)])
