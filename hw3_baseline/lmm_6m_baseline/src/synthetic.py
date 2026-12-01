"""Synthetic data with a KNOWN truth, used only in tests/ to check that the extraction and
calibration machinery recovers inputs it was given (e.g. Bachelier ATM extraction).
The production run (src/main.py) never uses this module.

The synthetic 'truth' (written to data/synthetic/truth.json):
  * Nelson-Siegel zero curve (continuous comp.)
  * g_true(tau) = (a + b tau) e^{-c tau} + d,  q_true(T) smooth
  * a FULL-RANK forward correlation from four factors + idiosyncratic noise (so none of the
    three candidate specs is the true model)
  * swaption 'market' vols = Rebonato vols of the true model + noise
SYNTHETIC RESULTS SAY NOTHING ABOUT WHICH MODEL IS BEST ON REAL DATA.
"""
from __future__ import annotations

import datetime as dt
import json
import os

import numpy as np
import pandas as pd

from . import bachelier
from .curve import Curve, instrument_par_rate, tenor_to_years, lmm_forwards
from .correlation import FullRank
from .rebonato import SwaptionSet
from .vol import QSpline, g_abcd, futures_option_model_vol

CURVE_TENORS = ["1W", "2W", "1M", "2M", "3M", "4M", "5M", "6M", "9M", "1Y", "18M", "2Y", "3Y", "4Y",
                "5Y", "6Y", "7Y", "8Y", "9Y", "10Y", "12Y", "15Y", "20Y", "25Y", "30Y", "40Y", "50Y"]
SWPT_EXP = ["3M", "6M", "1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "15Y", "20Y", "25Y", "30Y"]
SWPT_TEN = ["1Y", "2Y", "5Y", "10Y", "20Y", "30Y"]
G_TRUE = (0.02, 0.21, 0.70, 0.13)
QK_TRUE = (0.0, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0)
LOGQ_TRUE = (-0.06, -0.03, -0.01, 0.0, 0.02, 0.05, 0.08, 0.09, 0.09)   # free knots (5Y fixed at 0)


def ns_zero(T, b0=0.0445, b1=-0.0055, b2=-0.022, lam=1.8):
    T = np.maximum(np.asarray(T, float), 1e-6)
    x = T / lam
    f = (1 - np.exp(-x)) / x
    return b0 + b1 * f + b2 * (f - np.exp(-x))


def true_curve():
    t = np.linspace(0, 70, 701)
    return Curve(t, -ns_zero(t) * t)


def true_corr(T):
    f = np.column_stack([np.ones_like(T), 1.4 * np.exp(-T / 1.2), 0.9 * (T / 2.5) * np.exp(-T / 2.5),
                         0.30 * np.tanh((T - 15.0) / 6.0)])
    C = f @ f.T + 0.004 * np.eye(len(T))
    s = np.sqrt(np.diag(C))
    return C / np.outer(s, s)


def third_wed(y, m):
    d = dt.date(y, m, 1)
    d += dt.timedelta(days=(2 - d.weekday()) % 7)
    return d + dt.timedelta(days=14)


def generate(cfg, seed=7, out=None):
    """Used only by the unit tests (known-truth recovery checks)."""
    rng = np.random.default_rng(seed)
    out = out or f"{cfg.root}/data/synthetic"
    os.makedirs(out, exist_ok=True)
    val = cfg.valuation_date
    curve = true_curve()
    q = QSpline(QK_TRUE, LOGQ_TRUE, norm_T=5.0)

    # 1. curve quotes
    pd.DataFrame(dict(tenor=CURVE_TENORS,
                      rate_pct=[round(100 * instrument_par_rate(curve, tenor_to_years(t)), 5) for t in CURVE_TENORS])
                 ).to_csv(f"{out}/curve_quotes.csv", index=False)

    # 2. SOFR futures options (quarterly SFR, Sep-26 .. Dec-28)
    months = [(2026, 9), (2026, 12), (2027, 3), (2027, 6), (2027, 9), (2027, 12),
              (2028, 3), (2028, 6), (2028, 9), (2028, 12)]
    code = {3: "H", 6: "M", 9: "U", 12: "Z"}
    rows = []
    for y, m in months:
        s = third_wed(y, m)
        e = third_wed(y + (m + 3 > 12), (m + 3 - 1) % 12 + 1)
        x = s - dt.timedelta(days=5)                         # Friday before 3rd Wednesday
        Te, Ts, Tend = [(d - val).days / 365.0 for d in (x, s, e)]
        F = (curve.df(Ts) / curve.df(Tend) - 1) / ((e - s).days / 360.0)
        Fp = round((100 - 100 * F) / 0.0025) * 0.0025
        F = (100 - Fp) / 100
        atm = futures_option_model_vol([F], [Te], [Ts], G_TRUE, q)[0] + rng.normal(0, 0.4e-4)
        A = float(curve.df(Te))
        k0 = np.floor(Fp / 0.125) * 0.125
        for KP in k0 + 0.125 * np.arange(-4, 6):
            K = (100 - KP) / 100
            vol = atm + 0.08 * (K - F) + 12.0 * (K - F) ** 2
            for cp in ("C", "P"):
                cpr = -1 if cp == "C" else +1
                prem = 100 * float(bachelier.price(F, K, vol, Te, cpr, A))
                rows.append(dict(contract=f"SFR{code[m]}{y % 10}", expiry_date=x.isoformat(),
                                 reset_start=s.isoformat(), reset_end=e.isoformat(), fut_price=round(Fp, 4),
                                 strike_price=round(KP, 4), cp=cp, premium=round(prem / 0.0005) * 0.0005))
    pd.DataFrame(rows).to_csv(f"{out}/futures_options.csv", index=False)

    # 3. swaption ATM normal vols (Rebonato vols of the true model + noise)
    grid = np.arange(int(cfg.ext_horizon / cfg.tenor) + 1) * cfg.tenor
    T_ext = grid[:-1]
    R_ext = true_corr(T_ext)
    sw_df = pd.DataFrame([dict(expiry=e, tenor=t, vol_bp=0.0) for e in SWPT_EXP for t in SWPT_TEN])
    sw_df["Te"] = sw_df.expiry.map(tenor_to_years)
    sw_df["tenor_y"] = sw_df.tenor.map(tenor_to_years)
    sw = SwaptionSet(sw_df, curve, grid, cfg.horizon, cfg.tenor)
    v = 1e4 * sw.vols(G_TRUE, q, FullRank(R_ext).loadings(T_ext))
    vols = dict(zip([s.label for s in sw.items], v))
    sw_df["vol_bp"] = [round(vols.get(f"{e}x{t}", np.nan) + rng.normal(0, 0.5), 2)
                       if f"{e}x{t}" in vols else 90.0 for e, t in zip(sw_df.expiry, sw_df.tenor)]
    sw_df[["expiry", "tenor", "vol_bp"]].to_csv(f"{out}/swaption_vols.csv", index=False)

    # 4. historical six-month forward panel (percent), ~6 years of business days
    T = cfg.grid[:-1]
    L0, _, _ = lmm_forwards(curve, cfg.grid, cfg.tenor)
    R = true_corr(T)
    ann_bp = 0.72 * 1e4 * L0 * q(T) * g_abcd(T, *G_TRUE) + 8.0
    D = np.diag(ann_bp / np.sqrt(252.0))
    Lc = np.linalg.cholesky(D @ R @ D + 1e-10 * np.eye(len(T)))
    dates = pd.bdate_range(end=pd.Timestamp(val), periods=1500)
    dX = rng.standard_normal((len(dates) - 1, len(T))) @ Lc.T / 100.0          # pct
    lev = 100 * L0[None, :] - np.vstack([np.cumsum(dX[::-1], axis=0)[::-1], np.zeros(len(T))])
    hist = pd.DataFrame(lev, index=dates, columns=[f"{t:.1f}" for t in T])
    hist.index.name = "date"
    hist.to_csv(f"{out}/hist_forwards.csv")

    json.dump(dict(g_true=G_TRUE, q_knots=QK_TRUE, logq_free=LOGQ_TRUE,
                   note="Nelson-Siegel curve; 4-factor + noise full-rank correlation; see synthetic.py"),
              open(f"{out}/truth.json", "w"), indent=1)
    return out
