"""Marginal volatility  sigma_i(t) = q(T_i) g(T_i - t),  g(tau) = (a + b tau) e^{-c tau} + d.

sigma is a LOGNORMAL (relative) vol: dL_i/L_i = mu dt + sigma_i(t) e_i^T dW.
The equivalent instantaneous normal vol of forward i is L_i(0) sigma_i(t).
"""
from __future__ import annotations

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import CubicSpline


def g_abcd(tau, a, b, c, d):
    tau = np.asarray(tau, float)
    return (a + b * tau) * np.exp(-c * tau) + d


def g_taylor(tau, a, b, c, d, order=2):
    """Short-horizon expansion g ≈ (a+d) + (b-ac) tau + (a c^2/2 - b c) tau^2."""
    tau = np.asarray(tau, float)
    out = (a + d) + (b - a * c) * tau
    if order >= 2:
        out = out + (0.5 * a * c ** 2 - b * c) * tau ** 2
    return out


def dg_dparams(tau, a, b, c, d):
    """Analytic gradient of g wrt (a,b,c,d) -- checked against finite differences in tests."""
    tau = np.asarray(tau, float)
    e = np.exp(-c * tau)
    return np.stack([e, tau * e, -(a + b * tau) * tau * e, np.ones_like(tau)])


class QSpline:
    """q(T) = exp(S(T)), S a natural cubic spline through (knots, logq), with logq(T_norm) = 0.
    Flat extrapolation outside the knot range."""

    def __init__(self, knots, free_logq=None, norm_T=5.0):
        self.knots = np.asarray(knots, float)
        self.norm_idx = int(np.argmin(np.abs(self.knots - norm_T)))
        self.n_free = len(self.knots) - 1
        self.set(np.zeros(self.n_free) if free_logq is None else free_logq)

    def set(self, free_logq):
        logq = np.insert(np.asarray(free_logq, float), self.norm_idx, 0.0)
        self.logq = logq
        self._s = CubicSpline(self.knots, logq, bc_type="natural")
        return self

    def __call__(self, T):
        T = np.clip(np.asarray(T, float), self.knots[0], self.knots[-1])
        return np.exp(self._s(T))

    def roughness_residuals(self, n=121):
        """Residual vector r with sum r^2 ≈ ∫ q''(T)^2 dT over the knot range."""
        T = np.linspace(self.knots[0], self.knots[-1], n)
        q = np.exp(self._s(T))
        s1, s2 = self._s(T, 1), self._s(T, 2)
        q2 = q * (s2 + s1 ** 2)                       # d2/dT2 exp(S)
        return q2 * np.sqrt(T[1] - T[0])


class ConstQ:
    def __call__(self, T):
        return np.ones_like(np.asarray(T, float))


def gl_nodes(T_end, seg=0.5, n=4):
    """Gauss-Legendre nodes/weights on [0, T_end], split into segments of length <= seg."""
    k = max(1, int(np.ceil(T_end / seg - 1e-9)))
    x, w = leggauss(n)
    edges = np.linspace(0.0, T_end, k + 1)
    t = np.concatenate([0.5 * (b - a) * x + 0.5 * (a + b) for a, b in zip(edges[:-1], edges[1:])])
    ww = np.concatenate([0.5 * (b - a) * w for a, b in zip(edges[:-1], edges[1:])])
    return t, ww


def futures_option_model_vol(F, T_exp, T_reset, gp, q):
    """Normal ATM vol (decimal) implied by the LMM for a futures option.
    sigma_N^2 = F^2 / T_exp * ∫_0^{T_exp} [q(T_reset) g(T_reset - t)]^2 dt.
    (Futures convexity adjustment and the 3M-vs-6M tenor mismatch are ignored -- documented.)"""
    out = np.empty(len(F))
    for k, (f, te, ts) in enumerate(zip(F, T_exp, T_reset)):
        t, w = gl_nodes(te, seg=0.25, n=6)
        s = q(ts) * g_abcd(ts - t, *gp)
        out[k] = f * np.sqrt(np.sum(w * s ** 2) / te)
    return out
