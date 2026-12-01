"""Part IX: 10Y-30Y long-end diagnostics -- physical (historical) vs risk-neutral (calibrated).

Physical : sample covariance/correlation of daily absolute forward changes (bp), annualised x252.
Risk-neutral (model, instantaneous at t=0):
  Cov_ij = L_i L_j sigma_i(0) sigma_j(0) rho_ij   (normal, decimal^2 / yr)
  implied absolute vol (instantaneous)  = L_i sigma_i(0)
  implied absolute vol (term, caplet)   = sqrt( (1/T_i) ∫_0^{T_i} (L_i sigma_i(t))^2 dt )
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .correlation import variance_shares
from .vol import g_abcd, gl_nodes

PAIRS = [(10, 15), (10, 20), (10, 25), (10, 29.5), (15, 20), (20, 29.5)]


def _idx(T, x):
    return int(np.argmin(np.abs(T - x)))


def model_cov(L0, T, g, q, E):
    sig0 = q(T) * g_abcd(T, *g)
    a = L0 * sig0
    R = E @ E.T
    return np.outer(a, a) * R, R, a


def term_abs_vol(L0, T, g, q):
    out = np.empty(len(T))
    for i, Ti in enumerate(T):
        if Ti <= 0:
            out[i] = L0[i] * q(Ti) * g_abcd(0.0, *g)
            continue
        t, w = gl_nodes(Ti, seg=0.5, n=4)
        out[i] = L0[i] * np.sqrt(np.sum(w * (q(Ti) * g_abcd(Ti - t, *g)) ** 2) / Ti)
    return out


def compare(T, C_hist_bp_daily, R_hist, L0, models: dict, start=10.0):
    """models: {name: JointResult}. Returns (shares_df, pairs_df, vol_df)."""
    blk = T >= start - 1e-9
    share_rows, pair_rows, vol = [], [], pd.DataFrame({"T": T[blk]})
    hist_cov_ann = C_hist_bp_daily * 252.0
    share_rows.append(dict(model="Historical (corr)", **_sh(R_hist[np.ix_(blk, blk)])))
    share_rows.append(dict(model="Historical (cov)", **_sh(hist_cov_ann[np.ix_(blk, blk)])))
    for a, b in PAIRS:
        pair_rows.append(dict(pair=f"{a:g}Y / {b:g}Y", Historical=R_hist[_idx(T, a), _idx(T, b)]))
    vol["Historical realized"] = np.sqrt(np.diag(hist_cov_ann))[blk]
    for name, res in models.items():
        E = res.E_ext[: len(T)]
        C, R, a = model_cov(L0, T, res.g, res.q, E)
        share_rows.append(dict(model=f"{name} (corr)", **_sh(R[np.ix_(blk, blk)])))
        share_rows.append(dict(model=f"{name} (cov)", **_sh(C[np.ix_(blk, blk)])))
        for row, (x, y) in zip(pair_rows, PAIRS):
            row[name] = R[_idx(T, x), _idx(T, y)]
        vol[f"{name} implied (inst.)"] = 1e4 * a[blk]
        vol[f"{name} implied (term)"] = 1e4 * term_abs_vol(L0, T, res.g, res.q)[blk]
    return pd.DataFrame(share_rows), pd.DataFrame(pair_rows), vol


def _sh(M):
    s = variance_shares(M)
    return {"PC1_%": 100 * s[0], "PC2_%": 100 * s[1], "PC3_%": 100 * s[2], "PC4+_%": 100 * s[3:].sum()}
