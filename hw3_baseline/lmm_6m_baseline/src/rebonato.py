"""Part V: Rebonato / frozen-weight normal swaption volatility.

S_{m,n}(t) = sum_i w_i(t) L_i(t),  w_i = delta_i P(t,T_{i+1}) / A_{m,n}(t)
Frozen weights:  dS ≈ sum_i w_i(0) dL_i,  dL_i ≈ L_i(0) sigma_i(t) e_i^T dW
  Var(dS)/dt = sum_ij w_i w_j L_i L_j sigma_i sigma_j rho_ij        (scalar form)
             = a(t)^T R a(t),  a_i = w_i L_i sigma_i(t)              (matrix form)
             = || E^T a(t) ||^2                                       (factor form, R = E E^T)
sigma_N^2 ≈ (1/T_e) ∫_0^{T_e} a(t)^T R a(t) dt
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .curve import tenor_to_years, lmm_forwards
from .vol import g_abcd, gl_nodes


def load_swaptions(path: str) -> pd.DataFrame:
    """swaption_vols.csv: columns expiry, tenor (labels like '6M','5Y'), vol_bp."""
    df = pd.read_csv(path)
    df["Te"] = df["expiry"].map(tenor_to_years)
    df["tenor_y"] = df["tenor"].map(tenor_to_years)
    return df


def load_instructor_xlsx(path: str, val_date) -> pd.DataFrame:
    """Parse the instructor's USDNvols.xlsx (Bloomberg USSN* ICPL ATM normal vols, bp).
    Uses the first wide block whose label row holds 'expiry+tenor' codes like '6m2y', '10y30y'."""
    import re
    raw = pd.read_excel(path, header=None)
    lab_row = raw.index[raw.apply(lambda r: r.astype(str).str.fullmatch(r"\d+[my]\d+y").sum(), axis=1) > 10][0]
    labels = raw.loc[lab_row]
    cols = [c for c, v in labels.items() if re.fullmatch(r"\d+[my]\d+y", str(v))]
    block = [cols[0]]
    for c in cols[1:]:                       # first contiguous block only (the file repeats it)
        if c != block[-1] + 1:
            break
        block.append(c)
    dcol = block[0] - 1
    dates = pd.to_datetime(raw[dcol], errors="coerce", format="mixed")
    hit = raw.index[dates == pd.Timestamp(val_date)]
    if not len(hit):
        raise ValueError(f"no swaption vols for {val_date}")
    rows = []
    for c in block:
        m = re.fullmatch(r"(\d+[my])(\d+y)", str(labels[c]))
        v = pd.to_numeric(raw.loc[hit[0], c], errors="coerce")
        rows.append(dict(expiry=m.group(1).upper(), tenor=m.group(2).upper(), vol_bp=float(v),
                         ticker=str(raw.loc[lab_row + 1, c])))
    df = pd.DataFrame(rows).dropna(subset=["vol_bp"])
    df["Te"] = df["expiry"].map(tenor_to_years)
    df["tenor_y"] = df["tenor"].map(tenor_to_years)
    return df


@dataclass
class Swaption:
    label: str
    Te: float
    tenor: float
    m: int
    n: int
    w: np.ndarray       # frozen weights (len n-m)
    L: np.ndarray       # L_i(0)
    S0: float
    A0: float
    t: np.ndarray       # quadrature nodes on [0, Te]
    tw: np.ndarray      # quadrature weights
    inside: bool        # expiry + tenor <= historical horizon
    mkt_bp: float = np.nan


class SwaptionSet:
    def __init__(self, df: pd.DataFrame, curve, ext_grid: np.ndarray, horizon: float, tenor: float = 0.5,
                 delta: float | None = None):
        self.grid = ext_grid
        self.L, self.P, self.d = lmm_forwards(curve, ext_grid, tenor if delta is None else delta)
        self.T = ext_grid[:-1]
        self.items: list[Swaption] = []
        self.dropped = []
        for _, r in df.iterrows():
            m, n = r.Te / tenor, (r.Te + r.tenor_y) / tenor
            if abs(m - round(m)) > 1e-6 or abs(n - round(n)) > 1e-6 or round(m) < 1 or round(n) > len(self.T):
                self.dropped.append(f"{r.expiry}x{r.tenor}")
                continue
            m, n = int(round(m)), int(round(n))
            idx = np.arange(m, n)
            A0 = np.sum(self.d[idx] * self.P[idx + 1])
            w = self.d[idx] * self.P[idx + 1] / A0
            t, tw = gl_nodes(r.Te, seg=0.5, n=4)
            self.items.append(Swaption(f"{r.expiry}x{r.tenor}", r.Te, r.tenor_y, m, n, w, self.L[idx],
                                       float(np.sum(w * self.L[idx])), float(A0), t, tw,
                                       r.Te + r.tenor_y <= horizon + 1e-9, float(r.vol_bp)))

    @property
    def mkt_bp(self):
        return np.array([s.mkt_bp for s in self.items])

    @property
    def inside(self):
        return np.array([s.inside for s in self.items])

    def frame(self):
        return pd.DataFrame([dict(label=s.label, Te=s.Te, tenor=s.tenor, S0_pct=100 * s.S0,
                                  A0=s.A0, inside=s.inside, mkt_bp=s.mkt_bp) for s in self.items])

    def vols(self, gp, q, E_ext: np.ndarray) -> np.ndarray:
        """Normal vols (decimal) for all swaptions. E_ext: loadings for every forward on the
        extended grid (rows unit length)."""
        qT = q(self.T)
        out = np.empty(len(self.items))
        for k, s in enumerate(self.items):
            idx = np.arange(s.m, s.n)
            sig = qT[idx][None, :] * g_abcd(self.T[idx][None, :] - s.t[:, None], *gp)   # (K, n-m)
            a = (s.w * s.L)[None, :] * sig
            beta = a @ E_ext[idx]                                                      # factor form
            out[k] = np.sqrt(np.sum(s.tw * np.sum(beta ** 2, axis=1)) / s.Te)
        return out


# ---- three algebraically equivalent forms of the instantaneous variance (used in tests) ----
def var_scalar(w, L, sig, R):
    n = len(w)
    return sum(w[i] * w[j] * L[i] * L[j] * sig[i] * sig[j] * R[i, j] for i in range(n) for j in range(n))


def var_matrix(w, L, sig, R):
    a = w * L * sig
    return float(a @ R @ a)


def var_factor(w, L, sig, E):
    a = w * L * sig
    return float(np.sum((E.T @ a) ** 2))


def pc_contributions(w, L, sig, R):
    """a^T R a = sum_k lambda_k z_k^2, z = Q^T a  (slide 28)."""
    lam, Q = np.linalg.eigh(R)
    z = Q.T @ (w * L * sig)
    c = lam * z ** 2
    o = np.argsort(lam)[::-1]
    return lam[o], c[o]
