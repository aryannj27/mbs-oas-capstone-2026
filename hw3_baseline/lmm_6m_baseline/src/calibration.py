"""Part IV (futures-only ABCD) and Part VII (joint futures + swaption calibration).

Joint objective (all errors in normal-vol bp):
  L = wF * sum_k (sF_model - sF_mkt)^2 + wS * sum_a (sS_model - sS_mkt)^2 + lambda_q * ∫ q''(T)^2 dT
solved as a nonlinear least-squares problem with scipy.optimize.least_squares (TRF, bounds).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from .vol import QSpline, ConstQ, g_abcd, futures_option_model_vol

G_NAMES = ("a", "b", "c", "d")
G_LB = np.array([-0.5, -2.0, 0.01, 0.0])
G_UB = np.array([0.5, 2.0, 10.0, 0.6])


def rmse(x):
    x = np.asarray(x, float)
    return float(np.sqrt(np.mean(x ** 2))) if len(x) else np.nan


def _fut_arrays(fut: pd.DataFrame):
    return fut.fut_rate_pct.values / 100.0, fut.T_exp.values, fut.T_reset.values, fut.atm_vol_bp.values


# ---------------------------------------------------------------------------- Part IV
def fit_futures_only(fut: pd.DataFrame, d_fixed: float | None = None, starts=None):
    F, Te, Ts, mkt = _fut_arrays(fut)
    q = ConstQ()
    free = [0, 1, 2] if d_fixed is not None else [0, 1, 2, 3]

    def unpack(x):
        g = np.empty(4)
        g[free] = x
        if d_fixed is not None:
            g[3] = d_fixed
        return g

    def res(x):
        return 1e4 * futures_option_model_vol(F, Te, Ts, unpack(x), q) - mkt

    starts = starts or [(0.0, 0.2, 0.8, 0.15), (0.1, 0.1, 1.5, 0.05), (-0.05, 0.3, 0.6, 0.2),
                        (0.15, 0.05, 0.5, 0.0), (0.0, 0.4, 1.2, 0.1)]
    best = None
    for s in starts:
        x0 = np.clip(np.array(s)[free], G_LB[free] + 1e-6, G_UB[free] - 1e-6)
        r = least_squares(res, x0, bounds=(G_LB[free], G_UB[free]), method="trf", x_scale="jac")
        if best is None or r.cost < best.cost:
            best = r
    g = unpack(best.x)
    model = mkt + best.fun
    return dict(g=g, model_bp=model, resid_bp=best.fun, rmse_bp=rmse(best.fun), jac=best.jac)


def d_profile(fut: pd.DataFrame, d_grid=np.linspace(0.0, 0.35, 15)):
    """Profile the fit over a fixed asymptote d: shows which features the strip identifies."""
    rows = []
    for d in d_grid:
        f = fit_futures_only(fut, d_fixed=float(d))
        a, b, c, _ = f["g"]
        rows.append(dict(d=d, a=a, b=b, c=c, rmse_bp=f["rmse_bp"], a_plus_d=a + d, b_minus_ac=b - a * c,
                         g_0=g_abcd(0, a, b, c, d), g_2=g_abcd(2, a, b, c, d),
                         g_10=g_abcd(10, a, b, c, d), g_30=g_abcd(30, a, b, c, d)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------- Part VII
@dataclass
class JointResult:
    spec_name: str
    g: np.ndarray
    q: QSpline
    corr_x: np.ndarray
    E_ext: np.ndarray
    fut_model_bp: np.ndarray
    fut_resid_bp: np.ndarray
    sw_model_bp: np.ndarray
    sw_resid_bp: np.ndarray
    inside: np.ndarray
    x: np.ndarray
    param_names: list
    jac: np.ndarray
    cost: float
    stats: dict = field(default_factory=dict)


def joint_calibrate(spec, fut: pd.DataFrame, sw, cfg, g0, extra_corr_starts=()):
    F, Te, Ts, mkt_f = _fut_arrays(fut)
    mkt_s = sw.mkt_bp
    fit_mask = np.ones(len(mkt_s), bool) if cfg.swaption_fit_domain == "all" else sw.inside
    q = QSpline(cfg.q_knots, norm_T=cfg.q_norm_T)
    nq, nc = q.n_free, len(spec.param_names)
    T_ext = sw.T

    def split(x):
        return x[:4], x[4:4 + nq], x[4 + nq:]

    def residuals(x):
        g, lq, cx = split(x)
        q.set(lq)
        E = spec.loadings(T_ext, cx)
        rf = 1e4 * futures_option_model_vol(F, Te, Ts, g, q) - mkt_f
        rs = (1e4 * sw.vols(g, q, E) - mkt_s)[fit_mask]
        rq = q.roughness_residuals()
        return np.concatenate([np.sqrt(cfg.w_fut) * rf, np.sqrt(cfg.w_swpt) * rs, np.sqrt(cfg.lambda_q) * rq])

    lb = np.concatenate([G_LB, np.full(nq, -2.0), spec.lb])
    ub = np.concatenate([G_UB, np.full(nq, 2.0), spec.ub])
    starts = [np.asarray(spec.x0, float)] + [np.asarray(s, float) for s in extra_corr_starts]
    best = None
    for cs in starts:
        x0 = np.clip(np.concatenate([g0, np.zeros(nq), cs]), lb + 1e-8, ub - 1e-8)
        r = least_squares(residuals, x0, bounds=(lb, ub), method="trf", x_scale="jac",
                          max_nfev=400 * len(x0))
        if best is None or r.cost < best.cost:
            best = r

    g, lq, cx = split(best.x)
    q.set(lq)
    E = spec.loadings(T_ext, cx)
    fm = 1e4 * futures_option_model_vol(F, Te, Ts, g, q)
    sm = 1e4 * sw.vols(g, q, E)
    names = list(G_NAMES) + [f"logq({k:g})" for i, k in enumerate(cfg.q_knots) if i != q.norm_idx] + list(spec.param_names)
    res = JointResult(spec.name, g, q, cx, E, fm, fm - mkt_f, sm, sm - mkt_s, sw.inside, best.x, names,
                      best.jac, float(best.cost))
    at_bound = [n for n, x, l, u in zip(names, best.x, lb, ub) if min(x - l, u - x) <= 1e-6 * max(1.0, abs(u - l))]
    res.stats = dict(model=spec.name, params_at_bound=", ".join(at_bound) or "none",
                     futures_rmse_bp=rmse(fm - mkt_f),
                     swaption_rmse_all_bp=rmse(sm - mkt_s),
                     swaption_rmse_inside_bp=rmse((sm - mkt_s)[sw.inside]),
                     swaption_rmse_outside_bp=rmse((sm - mkt_s)[~sw.inside]),
                     n_futures=len(mkt_f), n_swpt_inside=int(sw.inside.sum()),
                     n_swpt_outside=int((~sw.inside).sum()), objective=2 * best.cost,
                     **{n: v for n, v in zip(G_NAMES, g)},
                     **{n: v for n, v in zip(spec.param_names, cx)})
    return res


def identification_table(res: JointResult):
    """Local identification from the Jacobian at the optimum: relative std errors from
    (J^T J)^{-1} s^2 and the weakest direction of J (smallest singular vector)."""
    J = res.jac
    n_obs, k = J.shape
    s2 = 2 * res.cost / max(n_obs - k, 1)
    U, sv, Vt = np.linalg.svd(J, full_matrices=False)
    cov = (Vt.T / np.maximum(sv, 1e-12) ** 2) @ Vt * s2
    se = np.sqrt(np.maximum(np.diag(cov), 0))
    weak = Vt[-1]
    tab = pd.DataFrame(dict(param=res.param_names, value=res.x, std_err=se,
                            t_stat=np.abs(res.x) / np.maximum(se, 1e-300), weakest_direction=weak))
    return tab, dict(condition_number=float(sv[0] / max(sv[-1], 1e-300)), singular_values=sv)
