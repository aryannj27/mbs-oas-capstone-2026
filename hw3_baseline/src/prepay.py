"""Four-factor rate-only prepayment model (course note "A Simple Prepayment Model ...", instructor companion v4 sec. 3).

CPR_m = S_m * ( CPR_turn + H_m * CPR_max * G(I_m) )
  I_m = WAC - (S10_m + s_mort)                 refinance incentive (decimal)
  G(I) = 1 / (1 + exp(-gamma (I - I*)))        logistic refi response
  S_m = min(1, age_m / 30)                     seasoning ramp (fixed)
  A_m = A_{m-1} + max(I_m, 0) / 12, A_0 = 0    cumulative in-the-money exposure (years x decimal)
  H_m = exp(-beta A_m)                         burnout multiplier
SMM_m = 1 - (1 - CPR_m)^(1/12)

All rates are decimals; gamma is per unit decimal rate; CPRs are decimals.
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass, astuple

SEASONING_MONTHS = 30.0
PARAM_NAMES = ("cpr_turn", "cpr_max", "i_star", "gamma", "beta")


@dataclass(frozen=True)
class PrepayParams:
    cpr_turn: float
    cpr_max: float
    i_star: float
    gamma: float
    beta: float

    def as_array(self) -> np.ndarray:
        return np.array(astuple(self), dtype=float)

    @classmethod
    def from_array(cls, x) -> "PrepayParams":
        return cls(*[float(v) for v in x])


def logistic(i, i_star, gamma):
    z = np.clip(-gamma * (np.asarray(i) - i_star), -700.0, 700.0)
    return 1.0 / (1.0 + np.exp(z))


def seasoning(age_months):
    return np.minimum(1.0, np.asarray(age_months, dtype=float) / SEASONING_MONTHS)


def cpr_paths(incentive, age_months, p: PrepayParams, a0=None):
    """Vectorised CPR along paths.

    incentive, age_months: arrays shaped (n_paths, n_months), months in time order.
    a0: optional starting burnout state per path (default 0).
    Returns (cpr, burnout_state A) with the same shape.
    """
    inc = np.atleast_2d(np.asarray(incentive, dtype=float))
    age = np.broadcast_to(np.atleast_2d(np.asarray(age_months, dtype=float)), inc.shape)
    a_start = np.zeros(inc.shape[0]) if a0 is None else np.asarray(a0, dtype=float)
    A = a_start[:, None] + np.cumsum(np.maximum(inc, 0.0) / 12.0, axis=1)
    H = np.exp(-p.beta * A)
    cpr = seasoning(age) * (p.cpr_turn + H * p.cpr_max * logistic(inc, p.i_star, p.gamma))
    return cpr, A


def smm_from_cpr(cpr):
    return 1.0 - (1.0 - np.asarray(cpr)) ** (1.0 / 12.0)
