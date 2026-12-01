"""Bachelier (normal) model.

C = A * [ (F-K) Phi(d) + sigma sqrt(T) phi(d) ],   d = (F-K)/(sigma sqrt(T))
P = A * [ (K-F) Phi(-d) + sigma sqrt(T) phi(d) ]
F, K decimal rates; sigma decimal per sqrt(yr); A = discount factor (futures options) or
annuity (swaptions).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

SQRT_2PI = np.sqrt(2.0 * np.pi)


def price(F, K, sigma, T, cp=1, A=1.0):
    """cp=+1 call, -1 put (on the RATE)."""
    F, K, sigma, T = map(lambda x: np.asarray(x, float), (F, K, sigma, T))
    s = sigma * np.sqrt(T)
    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.where(s > 0, (F - K) / s, np.sign(F - K) * np.inf)
    intrinsic_like = cp * (F - K) * norm.cdf(cp * d)
    return A * (intrinsic_like + s * norm.pdf(d))


def atm_price(sigma, T, A=1.0):
    return A * sigma * np.sqrt(T) / SQRT_2PI


def atm_implied_vol(premium, T, A=1.0):
    """Exact inversion at K = F."""
    return premium * SQRT_2PI / (A * np.sqrt(T))


def implied_vol(premium, F, K, T, cp=1, A=1.0, lo=1e-7, hi=0.2):
    """Scalar inversion by Brent. Returns nan if the premium violates no-arbitrage bounds."""
    intrinsic = A * max(cp * (F - K), 0.0)
    if premium <= intrinsic + 1e-14 * A or T <= 0:
        return np.nan
    f = lambda s: float(price(F, K, s, T, cp, A)) - premium
    if f(hi) < 0:
        return np.nan
    return brentq(f, lo, hi, xtol=1e-14, rtol=1e-12, maxiter=200)


def vega(F, K, sigma, T, A=1.0):
    s = sigma * np.sqrt(T)
    return A * np.sqrt(T) * norm.pdf((F - K) / s)
