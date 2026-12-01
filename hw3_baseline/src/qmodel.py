"""Stage A4/B2 and H9: three-factor volatility/correlation on the quarterly grid, and (re)calibration.

Re-uses the tested HW2 code unchanged (lmm_6m_baseline/src): ABCD g(tau), q(T) log-spline, Rebonato
frozen-weight swaption vol, joint futures-option + swaption least squares.

Correlation (HW2's "Deformed PCA3", the memo's challenger to Structured 3F; choice explained in the report): historical 6M-forward PCA loadings B (60 x 3, forward
starts 0..29.5Y) are LINEARLY INTERPOLATED in forward-start maturity to the quarterly starts, held flat
beyond the last historical start (29.5Y; model tail assumption for 30-50Y), deformed, and each row is
renormalised to unit length, so R = E E^T has unit diagonal and is PSD.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from lmm_6m_baseline.src import calibration as cal
from lmm_6m_baseline.src import correlation as corr
from lmm_6m_baseline.src import futures_options as fo
from lmm_6m_baseline.src import rebonato
from lmm_6m_baseline.src.instructor import instructor_history_forwards
from lmm_6m_baseline.src.vol import QSpline, g_abcd

HIST_TENOR = 0.5


def historical_loadings():
    """Raw (un-normalised) rank-3 PCA loadings of daily 6M-forward changes (HW2 Part III)."""
    h = instructor_history_forwards()                    # decimal, instructor convention (changes are convention-free)
    dX = corr.daily_changes_bp(100.0 * h)
    _, R = corr.cov_corr(dX)
    B, E, lam, Q = corr.truncated_loadings(R, 3)
    T_hist = np.asarray(h.columns, float)
    return T_hist, B, R


class InterpDeformedPCA3(corr.DeformedPCA3):
    """Deformed PCA3 with linear-in-maturity interpolation of the raw loadings (quarterly grid)."""
    name = "Deformed PCA3 (interp)"

    def __init__(self, T_hist, B):
        self.T_hist, self.Bh = np.asarray(T_hist, float), np.asarray(B, float)

    def _rows(self, T):
        T = np.clip(np.asarray(T, float), self.T_hist[0], self.T_hist[-1])
        return np.column_stack([np.interp(T, self.T_hist, self.Bh[:, k]) for k in range(self.Bh.shape[1])])


@dataclass
class VolModel:
    """sigma_i(t) = q(T_i) g(T_i - t)  (lognormal), loadings E (n_fwd x 3, unit rows)."""
    g: np.ndarray
    q: QSpline
    eta: np.ndarray
    spec: InterpDeformedPCA3

    def E(self, T):
        return self.spec.loadings(np.asarray(T, float), self.eta)

    def sigma(self, T, t):
        """Lognormal vol of forwards resetting at T, evaluated at time t (0 once reset)."""
        T = np.asarray(T, float)
        return np.where(T > t + 1e-12, self.q(T) * g_abcd(T - t, *self.g), 0.0)

    def params(self) -> dict:
        d = dict(zip(("a", "b", "c", "d"), self.g))
        d.update({f"logq({k:g})": v for k, v in zip(self.q.knots, self.q.logq)})
        d.update(dict(zip(("eta0", "eta1", "eta2", "eta3"), self.eta)))
        return d


class Market:
    """Calibration inputs: futures-option ATM normal vols and the 32 ATM swaption normal vols."""

    def __init__(self, prod_curve, cfg, data_dir):
        quotes = fo.load_instructor_xlsx(f"{data_dir}/SOFRFuturesOptionsData.xlsx", cfg.valuation_date)
        self.fut = fo.extract_atm(quotes, prod_curve, cfg.valuation_date)
        self.sw_df = rebonato.load_instructor_xlsx(f"{data_dir}/USDNvols.xlsx", cfg.valuation_date)
        self.sw_df = self.sw_df.sort_values(["Te", "tenor_y"]).reset_index(drop=True)

    def swaption_set(self, curve, grid, tenor, delta, liquid=30.0, vols_bp=None):
        df = self.sw_df.copy()
        if vols_bp is not None:
            df["vol_bp"] = np.asarray(vols_bp, float)
        return rebonato.SwaptionSet(df, curve, grid, liquid, tenor, delta)


class _CalCfg:
    def __init__(self, cfg):
        for k in ("q_knots", "q_norm_T", "w_fut", "w_swpt", "lambda_q", "swaption_fit_domain"):
            setattr(self, k, getattr(cfg, k))


def calibrate(market: Market, sw, spec, cfg, g0=None, eta_starts=((0.5, 0.5, 0.5, 0.5), (-0.5, 1.0, -0.5, 1.0)),
              x0_full=None, fix_corr=False):
    """Joint futures-option + swaption calibration (HW2 objective) on the given swaption set.
    x0_full (optional): warm start [g, free logq, eta] -- used for the vega recalibrations so every +/-
    shock restarts the SAME documented procedure from the SAME base point.
    fix_corr: hold the correlation (Deformed PCA3 eta) parameters at their x0_full values and refit only the
    volatility parameters g (ABCD) and q (spline) -- the handout's vega policy (H7/H9)."""
    t0 = time.time()
    ccfg = _CalCfg(cfg)
    if g0 is None:
        g0 = cal.fit_futures_only(market.fut)["g"]
    if x0_full is not None:
        res = _calibrate_from(market, sw, spec, ccfg, np.asarray(x0_full, float), fix_corr)
    else:
        res = cal.joint_calibrate(spec, market.fut, sw, ccfg, g0, eta_starts)
    model = VolModel(np.asarray(res.g), res.q, np.asarray(res.corr_x), spec)
    res.stats["seconds"] = time.time() - t0
    return model, res


def _calibrate_from(market, sw, spec, ccfg, x0, fix_corr=False):
    """Same objective as HW2 joint_calibrate, single warm start (optionally with correlation fixed)."""
    from scipy.optimize import least_squares
    F, Te, Ts, mkt_f = cal._fut_arrays(market.fut)
    mkt_s = sw.mkt_bp
    q = QSpline(ccfg.q_knots, norm_T=ccfg.q_norm_T)
    nq = q.n_free
    from lmm_6m_baseline.src.vol import futures_option_model_vol

    n_free = 4 + nq if fix_corr else len(x0)
    cx_fixed = np.asarray(x0[4 + nq:], float)

    def split(x):
        if fix_corr:
            return x[:4], x[4:4 + nq], cx_fixed
        return x[:4], x[4:4 + nq], x[4 + nq:]

    def residuals(x):
        g, lq, cx = split(x)
        q.set(lq)
        E = spec.loadings(sw.T, cx)
        rf = 1e4 * futures_option_model_vol(F, Te, Ts, g, q) - mkt_f
        rs = 1e4 * sw.vols(g, q, E) - mkt_s
        return np.concatenate([np.sqrt(ccfg.w_fut) * rf, np.sqrt(ccfg.w_swpt) * rs,
                               np.sqrt(ccfg.lambda_q) * q.roughness_residuals()])

    lb = np.concatenate([cal.G_LB, np.full(nq, -2.0), spec.lb])[:n_free]
    ub = np.concatenate([cal.G_UB, np.full(nq, 2.0), spec.ub])[:n_free]
    r = least_squares(residuals, np.clip(x0[:n_free], lb + 1e-8, ub - 1e-8), bounds=(lb, ub), method="trf",
                      x_scale="jac", max_nfev=400 * n_free, xtol=1e-12, ftol=1e-12, gtol=1e-12)
    g, lq, cx = split(r.x)
    q.set(lq)
    E = spec.loadings(sw.T, cx)
    fm = 1e4 * futures_option_model_vol(F, Te, Ts, g, q)
    sm = 1e4 * sw.vols(g, q, E)
    names = (list(cal.G_NAMES) + [f"logq({k:g})" for i, k in enumerate(ccfg.q_knots) if i != q.norm_idx] +
             list(spec.param_names))[:n_free]
    out = cal.JointResult(spec.name, g, q, cx, E, fm, fm - mkt_f, sm, sm - mkt_s, sw.inside, r.x, names, r.jac,
                          float(r.cost))
    at_bound = [n for n, x, l, u in zip(names, r.x, lb, ub) if min(x - l, u - x) <= 1e-6 * max(1.0, abs(u - l))]
    out.stats = dict(model=spec.name, params_at_bound=", ".join(at_bound) or "none",
                     futures_rmse_bp=cal.rmse(fm - mkt_f), swaption_rmse_all_bp=cal.rmse(sm - mkt_s),
                     swaption_max_abs_bp=float(np.max(np.abs(sm - mkt_s))), objective=2 * r.cost,
                     nfev=int(r.nfev), status=int(r.status))
    return out


def model_swaption_vols_bp(model: VolModel, sw) -> np.ndarray:
    return 1e4 * sw.vols(model.g, model.q, model.E(sw.T))


def full_x(model: VolModel) -> np.ndarray:
    lq = np.delete(model.q.logq, model.q.norm_idx)
    return np.concatenate([model.g, lq, model.eta])


def save_model(model: VolModel, path: str, extra: dict | None = None):
    d = model.params()
    d.update(extra or {})
    pd.Series(d).to_csv(path, header=["value"])
