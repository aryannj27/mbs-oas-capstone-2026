"""Part III + VI: historical forward correlation, PCA, row-normalisation, and the three
correlation specifications used in calibration.

Every specification returns a loading matrix E (n x k) whose rows e_i are UNIT vectors;
the model correlation is R = E E^T, so diag(R) = 1 and R is PSD by construction.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------- history
def load_history(path: str) -> pd.DataFrame:
    """hist_forwards.csv: 'date' + one column per forward start (e.g. '0.0','0.5',...,'29.5'),
    values = six-month forward rates in PERCENT."""
    df = pd.read_csv(path, parse_dates=["date"]).set_index("date").sort_index()
    df.columns = [float(c) for c in df.columns]
    return df


def daily_changes_bp(panel_pct: pd.DataFrame) -> pd.DataFrame:
    """Absolute daily changes in bp (normal-model convention, matches normal-vol units)."""
    return (panel_pct.diff().dropna(how="any") * 100.0)


def cov_corr(changes: pd.DataFrame):
    X = changes.values
    C = np.cov(X, rowvar=False)
    s = np.sqrt(np.diag(C))
    R = C / np.outer(s, s)
    np.fill_diagonal(R, 1.0)
    return C, R


# ---------------------------------------------------------------------------- PCA
def pca(R: np.ndarray):
    """Eigen-decomposition sorted descending with a reproducible sign convention:
    PC1 positive on average (level), PC2 rising with maturity (slope), PC3 positive in the
    middle third (curvature)."""
    lam, Q = np.linalg.eigh(R)
    idx = np.argsort(lam)[::-1]
    lam, Q = lam[idx], Q[:, idx].copy()
    n = len(lam)
    if Q[:, 0].sum() < 0:
        Q[:, 0] *= -1
    if n > 1 and Q[-1, 1] - Q[0, 1] < 0:
        Q[:, 1] *= -1
    if n > 2:
        mid = Q[n // 3: 2 * n // 3, 2].mean() - 0.5 * (Q[: n // 3, 2].mean() + Q[2 * n // 3:, 2].mean())
        if mid < 0:
            Q[:, 2] *= -1
    return lam, Q


def truncated_loadings(R: np.ndarray, k: int = 3):
    """B = Q_k Lambda_k^{1/2}  (rows NOT unit length after truncation),
    E = row-normalised B   (rows unit length)."""
    lam, Q = pca(R)
    B = Q[:, :k] * np.sqrt(np.maximum(lam[:k], 0.0))
    E = row_normalize(B)
    return B, E, lam, Q


def row_normalize(B: np.ndarray) -> np.ndarray:
    return B / np.linalg.norm(B, axis=1, keepdims=True)


def corr_from_loadings(E: np.ndarray) -> np.ndarray:
    return E @ E.T


# ---------------------------------------------------------------------------- diagnostics
def offdiag_rmse(A: np.ndarray, B: np.ndarray) -> float:
    m = ~np.eye(A.shape[0], dtype=bool)
    return float(np.sqrt(np.mean((A[m] - B[m]) ** 2)))


def min_eig(R: np.ndarray) -> float:
    return float(np.linalg.eigvalsh(0.5 * (R + R.T)).min())


def is_psd(R: np.ndarray, tol: float = 1e-10) -> bool:
    return min_eig(R) >= -tol


def unit_diag_err(R: np.ndarray) -> float:
    return float(np.max(np.abs(np.diag(R) - 1.0)))


def variance_shares(M: np.ndarray) -> np.ndarray:
    lam = np.sort(np.linalg.eigvalsh(0.5 * (M + M.T)))[::-1]
    lam = np.maximum(lam, 0.0)
    return lam / lam.sum()


# ---------------------------------------------------------------------------- specifications
class CorrSpec:
    """Parameterised loading map  T (array of forward start times) -> E (len(T) x k)."""
    name = "base"
    param_names: tuple = ()
    x0: np.ndarray = np.zeros(0)
    lb: np.ndarray = np.zeros(0)
    ub: np.ndarray = np.zeros(0)

    def loadings(self, T: np.ndarray, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class _GridPCA(CorrSpec):
    """Shared helper: historical loadings live on the 0..29.5 grid; for T beyond the last
    historical forward the last row is held flat (documented extrapolation)."""

    def __init__(self, B: np.ndarray, tenor: float = 0.5):
        self.B = B
        self.tenor = tenor

    def _rows(self, T):
        idx = np.clip(np.rint(np.asarray(T) / self.tenor).astype(int), 0, self.B.shape[0] - 1)
        return self.B[idx]


class RawPCA3(_GridPCA):
    name = "Raw PCA3"
    param_names = ()
    x0 = lb = ub = np.zeros(0)

    def loadings(self, T, x=None):
        return row_normalize(self._rows(T))


class DeformedPCA3(_GridPCA):
    """e~(T) ∝ [b1(T), exp(eta0 + eta1 h) b2(T), exp(eta2 + eta3 h) b3(T)],  h = min(T,30)/30.
    eta = 0 reproduces Raw PCA3 exactly (tested)."""
    name = "Deformed PCA3"
    param_names = ("eta0", "eta1", "eta2", "eta3")
    x0 = np.zeros(4)
    lb = np.full(4, -4.0)
    ub = np.full(4, 4.0)

    def loadings(self, T, x):
        T = np.asarray(T, float)
        h = np.minimum(T, 30.0) / 30.0
        b = self._rows(T).copy()
        b[:, 1] *= np.exp(x[0] + x[1] * h)
        b[:, 2] *= np.exp(x[2] + x[3] * h)
        return row_normalize(b)


class Structured3F(CorrSpec):
    """v(T) = [1, a2 exp(-T/t2), a3 (T/t3) exp(-T/t3)],  e(T) = v/|v|.
    Analytic in T, so it extrapolates beyond 30Y without a flat-row assumption."""
    name = "Structured 3F"
    param_names = ("alpha2", "tau2", "alpha3", "tau3")
    x0 = np.array([2.0, 1.5, 1.0, 3.0])
    lb = np.array([0.0, 0.05, 0.0, 0.05])
    ub = np.array([30.0, 40.0, 30.0, 40.0])

    def loadings(self, T, x):
        T = np.asarray(T, float)
        a2, t2, a3, t3 = x
        v = np.column_stack([np.ones_like(T), a2 * np.exp(-T / t2), a3 * (T / t3) * np.exp(-T / t3)])
        return row_normalize(v)


class FullRank(CorrSpec):
    """Wraps a given full correlation matrix (used only for the synthetic 'true' world)."""
    name = "Full rank"

    def __init__(self, R: np.ndarray, tenor: float = 0.5):
        lam, Q = np.linalg.eigh(R)
        self.E = Q * np.sqrt(np.maximum(lam, 0.0))
        self.tenor = tenor

    def loadings(self, T, x=None):
        idx = np.clip(np.rint(np.asarray(T) / self.tenor).astype(int), 0, self.E.shape[0] - 1)
        return self.E[idx]
