"""Part II: ATM normal vol from SOFR (3M) futures options.

Input file futures_options.csv (one row per quoted option):
  contract      e.g. SFRZ6
  expiry_date   option last trade date (YYYY-MM-DD)
  reset_start   start of the futures reference quarter (YYYY-MM-DD)
  reset_end     end of the reference quarter
  fut_price     underlying futures price (e.g. 96.255)
  strike_price  option strike in PRICE space (e.g. 96.250)
  cp            'C' or 'P' -- call/put on the futures PRICE
  premium       option premium in price points (e.g. 0.0925)

Price/rate mapping:  R = 100 - P,  K_r = 100 - K_P.
A put on price pays (K_P - P)^+ = ((100-K_r) - (100-R))^+ = (R - K_r)^+  -> call on the rate.
Absolute price moves equal absolute rate moves, so the Bachelier vol is the same in either
space; only the option type flips.

Discounting: SOFR options are premium-paid up front, so A = P(0, T_expiry).
Every valid quote near the money is inverted (the 31-Aug file contains puts on price only, i.e.
calls on the rate, on both sides of ATM). If a call and a put share a strike, the OTM one is kept.

Option expiry: CME quarterly SR3 options terminate on the Friday before the third Wednesday of
the contract month; the futures reference quarter runs from that third Wednesday to the third
Wednesday three months later (same convention as the instructor's curve code).
"""
from __future__ import annotations

import datetime as dt
import re

import numpy as np
import pandas as pd

from . import bachelier


def year_frac(d, val_date):
    return (pd.to_datetime(d) - pd.Timestamp(val_date)).days / 365.0


MONTHS = {"F": 1, "G": 2, "H": 3, "J": 4, "K": 5, "M": 6, "N": 7, "Q": 8, "U": 9, "V": 10, "X": 11, "Z": 12}


def third_wednesday(y, m):
    d = dt.date(y, m, 1)
    d += dt.timedelta(days=(2 - d.weekday()) % 7)
    return d + dt.timedelta(days=14)


def contract_dates(code: str):
    """'SFRZ6' -> (option expiry, reference start, reference end)."""
    m = MONTHS[code[3]]
    y = 2020 + int(code[4])
    start = third_wednesday(y, m)
    end = third_wednesday(y + (m + 3 > 12), (m + 3 - 1) % 12 + 1)
    expiry = start - dt.timedelta(days=5)          # Friday before the third Wednesday
    return expiry, start, end


def load(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["cp"] = df["cp"].str.upper().str[0]
    return df


def load_instructor_xlsx(path: str, val_date) -> pd.DataFrame:
    """Parse the instructor's SOFRFuturesOptionsData.xlsx (one 15-column block per contract:
    date, futures price, 4 strikes, 4 Bloomberg option tickers, 4 option prices) into the long
    schema above, for the valuation date only. '#N/A Invalid Security' cells are dropped."""
    raw = pd.read_excel(path, header=None)
    rows = []
    for col, name in raw.iloc[1].items():
        if not (isinstance(name, str) and name.startswith("SFR")):
            continue
        dcol, fcol, tcol, pcol = col - 6, col - 5, col, col + 4
        dates = pd.to_datetime(raw[dcol], errors="coerce", format="mixed")
        hit = raw.index[dates == pd.Timestamp(val_date)]
        if not len(hit):
            continue
        r = raw.loc[hit[0]]
        expiry, start, end = contract_dates(name)
        if expiry <= val_date:
            continue                               # option already expired
        for k in range(4):
            tick, prem = r[tcol + k], pd.to_numeric(r[pcol + k], errors="coerce")
            m = re.match(r"SFR\w\d([CP])\s+([\d.]+)", str(tick))
            if not m or not np.isfinite(prem):
                continue
            rows.append(dict(contract=name, expiry_date=expiry.isoformat(), reset_start=start.isoformat(),
                             reset_end=end.isoformat(), fut_price=float(r[fcol]), strike_price=float(m.group(2)),
                             cp=m.group(1), premium=float(prem), ticker=str(tick)))
    return pd.DataFrame(rows)


def invert_strikes(df: pd.DataFrame, curve, val_date) -> pd.DataFrame:
    """One row per (contract, strike): rate-space strike and implied normal vol (bp)."""
    out = []
    for _, r in df.iterrows():
        T = year_frac(r.expiry_date, val_date)
        F = (100.0 - r.fut_price) / 100.0          # decimal futures rate
        K = (100.0 - r.strike_price) / 100.0       # decimal rate strike
        cp_rate = +1 if r.cp == "P" else -1        # put on price = call on rate
        otm = (cp_rate == 1 and K >= F - 1e-12) or (cp_rate == -1 and K <= F + 1e-12)
        if T <= 0:
            continue
        A = float(curve.df(T))
        vol = bachelier.implied_vol(r.premium / 100.0, F, K, T, cp_rate, A)
        out.append(dict(contract=r.contract, T_exp=T, F=F, K=K, cp_rate=cp_rate, otm=otm,
                        premium=r.premium, vol_bp=1e4 * vol))
    s = pd.DataFrame(out).dropna(subset=["vol_bp"])
    # one vol per strike: keep the OTM quote when both a call and a put exist
    s = s.sort_values(["contract", "K", "otm"], ascending=[True, True, False])
    return s.drop_duplicates(["contract", "K"]).reset_index(drop=True)


def extract_atm(df: pd.DataFrame, curve, val_date) -> pd.DataFrame:
    """Linear interpolation of sigma_N(K_r) to K_r = F_r between the bracketing strikes."""
    smiles = invert_strikes(df, curve, val_date)
    meta = df.groupby("contract").agg(expiry_date=("expiry_date", "first"),
                                      reset_start=("reset_start", "first"),
                                      reset_end=("reset_end", "first"),
                                      fut_price=("fut_price", "first")).reset_index()
    rows = []
    for _, m in meta.iterrows():
        s = smiles[smiles.contract == m.contract].sort_values("K")
        F = (100.0 - m.fut_price) / 100.0
        lo, hi = s[s.K <= F], s[s.K >= F]
        if len(lo) and len(hi):
            a, b = lo.iloc[-1], hi.iloc[0]
            if b.K - a.K < 1e-12:
                atm, method = a.vol_bp, "exact strike"
            else:
                atm = a.vol_bp + (F - a.K) / (b.K - a.K) * (b.vol_bp - a.vol_bp)
                method = "linear bracket"
            klo, khi, vlo, vhi = a.K, b.K, a.vol_bp, b.vol_bp
        else:  # no bracket: nearest strike (flagged)
            n = s.iloc[(s.K - F).abs().argmin()]
            atm, method, klo, khi, vlo, vhi = n.vol_bp, "nearest (no bracket)", n.K, n.K, n.vol_bp, n.vol_bp
        rows.append(dict(contract=m.contract, expiry_date=m.expiry_date,
                         reset_start=m.reset_start, reset_end=m.reset_end,
                         T_exp=year_frac(m.expiry_date, val_date),
                         T_reset=year_frac(m.reset_start, val_date),
                         fut_price=m.fut_price, fut_rate_pct=100 * F,
                         K_lo_pct=100 * klo, K_hi_pct=100 * khi,
                         vol_lo_bp=vlo, vol_hi_bp=vhi, atm_vol_bp=atm,
                         n_strikes_inverted=len(s), interp=method))
    return pd.DataFrame(rows).sort_values("T_exp").reset_index(drop=True)
