"""Empirical calibration to the HW1 Recursion data.

Targets (data_hw1): FNM30 S-curve (fit), turnover seasoning (Q66386), refinance seasoning (Q66375).
Weighting: every data SET gets equal total weight (each residual scaled by 1/sqrt(n_points in its set)); within a set
points are equally weighted.  Loan-month weights are not used: cells hold 10^7-10^8 loan-months, so sampling error is
negligible and the residuals are specification error; loan-month weighting would let the deep out-of-the-money
bucket (half of all loan-months) dominate.  A loan-month-weighted refit is reported as a robustness check.

Burnout: the HW1 cells pool all factor months (Aggregate Dates) and regroup loans by current incentive every month, so
no cohort is followed along its own rate history; beta is NOT identified.  The aggregated cells are fitted with H = 1,
i.e. the fitted CPR_max is an effective level that already averages the panel's burnout.

Variants:
  C   HW3 control (synthetic-panel fit), unchanged.
  E1  S-curve refit only (CPR_turn, CPR_max, I*, gamma) with the HW3 seasoning ramp (30m linear) -- calibration only.
  E2  joint refit with component seasoning (adds turnover floor f_t, turnover ramp M_t, refinance ramp M_r)
      -- calibration plus a data-supported model change.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from . import data_hw1 as D
from .model import NAMES, ExtParams, cpr_static

BOUNDS = dict(cpr_turn=(0.0, 0.25), cpr_max=(0.0, 1.0), i_star=(-0.02, 0.03), gamma=(1.0, 2000.0), beta=(0.0, 100.0),
              turn_floor=(0.0, 1.0), turn_months=(1.0, 120.0), refi_months=(1.0, 120.0))


def datasets(max_age=36):
    return dict(scurve=D.scurve_fit_set(), turn_season=D.turnover_seasoning(max_age), refi_season=D.refi_seasoning(max_age))


def residuals(p: ExtParams, sets: dict, weights="set"):
    out = []
    for s in sets.values():
        r = cpr_static(s.incentive, s.age, p) - s.cpr
        if weights == "set":
            r = r / np.sqrt(len(r))
        elif weights == "loan_months":
            r = r * np.sqrt(s.n / sum(x.n.sum() for x in sets.values()))
        out.append(r)
    return np.concatenate(out)


def fit(start: ExtParams, free, sets: dict, weights="set", starts=None):
    free = list(free)
    idx = [NAMES.index(k) for k in free]
    lb = np.array([BOUNDS[k][0] for k in free])
    ub = np.array([BOUNDS[k][1] for k in free])
    base = start.as_array()

    def unpack(x):
        y = base.copy()
        y[idx] = x
        return ExtParams.from_array(y)

    best = None
    for s0 in (starts or [start]):
        x0 = np.clip(s0.as_array()[idx], lb + 1e-9, ub - 1e-9)
        r = least_squares(lambda x: residuals(unpack(x), sets, weights), x0, bounds=(lb, ub), x_scale="jac",
                          xtol=1e-13, ftol=1e-13, gtol=1e-13, max_nfev=20000)
        if best is None or r.cost < best.cost:
            best = r
    p = unpack(best.x)
    J = best.jac
    dof = max(1, J.shape[0] - J.shape[1])
    cov = np.linalg.pinv(J.T @ J) * (2 * best.cost / dof)
    se = dict(zip(free, np.sqrt(np.maximum(np.diag(cov), 0))))
    sv = np.linalg.svd(J, compute_uv=False)
    at_bound = [k for k, v, l, u in zip(free, best.x, lb, ub) if min(v - l, u - v) < 1e-6 * max(1.0, u - l)]
    return p, dict(se=se, cond=float(sv[0] / sv[-1]), rank=int(np.sum(sv > sv[0] * 1e-10)), n_free=len(free),
                   at_bound=at_bound, cost=float(best.cost), nfev=int(best.nfev))


def rmse_table(models: dict, sets: dict) -> pd.DataFrame:
    rows = []
    for mname, p in models.items():
        for sname, s in sets.items():
            r = cpr_static(s.incentive, s.age, p) - s.cpr
            rows.append(dict(model=mname, data=s.name, n_points=len(r), rmse_cpr_pts=100 * float(np.sqrt(np.mean(r ** 2))),
                             max_abs_cpr_pts=100 * float(np.max(np.abs(r))), mean_err_cpr_pts=100 * float(np.mean(r))))
    return pd.DataFrame(rows)


FREE_E1 = ["cpr_turn", "cpr_max", "i_star", "gamma"]
FREE_E2 = ["cpr_turn", "cpr_max", "i_star", "gamma", "turn_floor", "turn_months", "refi_months"]


def e2_starts(p0: ExtParams):
    return [p0.with_(turn_floor=f, turn_months=mt, refi_months=mr)
            for f in (0.3, 0.7) for mt in (12.0, 30.0) for mr in (6.0, 12.0, 30.0)]


def run(control: ExtParams):
    """Returns (target sets, fitted models, fit diagnostics).  beta = 0 in E1/E2 (not identified; see docstring)."""
    sets = datasets(36)
    p0 = control.with_(beta=0.0)
    e1, i1 = fit(p0, FREE_E1, {"scurve": sets["scurve"]},
                 starts=[p0, p0.with_(gamma=100.0), p0.with_(gamma=400.0, i_star=0.006)])
    e2, i2 = fit(p0, FREE_E2, sets, starts=e2_starts(p0))
    e2w, i2w = fit(p0, FREE_E2, sets, weights="loan_months", starts=e2_starts(p0))
    return sets, dict(C=control, E1=e1, E2=e2, E2_loanmonth_weights=e2w), dict(E1=i1, E2=i2, E2_loanmonth_weights=i2w)
