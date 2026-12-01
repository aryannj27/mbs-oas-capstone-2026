"""Extended four-factor prepayment model with component-specific seasoning.

HW3 (control):   CPR = S(age) [ CPR_turn + H CPR_max G(I) ],              S = min(1, age/30)
Extension:       CPR = S_t(age) CPR_turn + S_r(age) H CPR_max G(I)
                 S_t(age) = f_t + (1 - f_t) min(1, age/M_t)      (turnover ramp with a floor)
                 S_r(age) = min(1, age/M_r)                       (refinance ramp)
G(I) = 1/(1+exp(-gamma (I - I*))),  A_m = A_{m-1} + max(I_m,0)/12,  H = exp(-beta A).
The HW3 model is the special case f_t = 0, M_t = M_r = 30 (nested), so the control is reproduced exactly.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, replace

import numpy as np

from . import HW3  # noqa: F401  (sets sys.path)
from src.prepay import PrepayParams, logistic, smm_from_cpr  # HW3 code, unchanged

NAMES = ("cpr_turn", "cpr_max", "i_star", "gamma", "beta", "turn_floor", "turn_months", "refi_months")


@dataclass(frozen=True)
class ExtParams:
    cpr_turn: float
    cpr_max: float
    i_star: float
    gamma: float
    beta: float
    turn_floor: float = 0.0
    turn_months: float = 30.0
    refi_months: float = 30.0

    @classmethod
    def from_hw3(cls, p: PrepayParams) -> "ExtParams":
        return cls(p.cpr_turn, p.cpr_max, p.i_star, p.gamma, p.beta)

    def as_array(self):
        return np.array([getattr(self, k) for k in NAMES], float)

    @classmethod
    def from_array(cls, x):
        return cls(*map(float, x))

    def with_(self, **kw):
        return replace(self, **kw)

    def as_dict(self):
        return asdict(self)


def seasoning_turn(age, p: ExtParams):
    return p.turn_floor + (1.0 - p.turn_floor) * np.minimum(1.0, np.asarray(age, float) / p.turn_months)


def seasoning_refi(age, p: ExtParams):
    return np.minimum(1.0, np.asarray(age, float) / p.refi_months)


def cpr_static(incentive, age, p: ExtParams, burnout_h=1.0):
    """CPR for given incentive/age with a given burnout multiplier (used for the aggregated HW1 cells)."""
    g = logistic(np.asarray(incentive, float), p.i_star, p.gamma)
    return seasoning_turn(age, p) * p.cpr_turn + seasoning_refi(age, p) * burnout_h * p.cpr_max * g


def cpr_paths(incentive, age_months, p: ExtParams, a0=None):
    """Path version (same conventions as HW3 src.prepay.cpr_paths): returns (cpr, A)."""
    inc = np.asarray(incentive, float)
    A = np.cumsum(np.maximum(inc, 0.0) / 12.0, axis=-1)
    if a0 is not None:
        A = A + np.asarray(a0, float)[..., None]
    H = np.exp(-p.beta * A)
    return cpr_static(inc, age_months, p, H), A


__all__ = ["ExtParams", "NAMES", "seasoning_turn", "seasoning_refi", "cpr_static", "cpr_paths", "smm_from_cpr"]
