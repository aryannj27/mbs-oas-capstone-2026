"""Stage H1-H4 (also used by D10/D11): synthetic semiannual par-SOFR-swap risk coordinates.

From the UNCHANGED production curve output P0(0,T) (never its market calibration instruments):
  H1  S_n = (1 - P0(0,T_n)) / (0.5 sum_{i<=n} P0(0,T_i)),  T_n = n/2, n = 1..60 (fixed accrual 0.5)
  H2  bootstrap  P~_n = (1 - 0.5 S_n sum_{i<n} P~_i) / (1 + 0.5 S_n),  P~_0 = 1
  H3  flat 6M forwards: log P(0,t) linear between consecutive 6M nodes (t <= 30Y);
      beyond 30Y keep the base 30-50Y tail SHAPE and splice it to the shocked P(0,30):
          log P(0,T) = log P~(30) + [log P_base(0,T) - log P_base(0,30)],  T > 30
      (the shocked curve's forwards beyond 30Y equal the base tail forwards; no 30-50Y quotes are invented)
  H4  11 tent weights w_j(T) on keys {0.5,1,2,3,5,7,10,15,20,25,30}: piecewise linear, 1 at K_j, 0 at
      the neighbouring keys, flat shoulders (w=1) below the first and above the last key  ->  sum_j w_j = 1.
Because the quarterly LMM nodes subdivide every 6M segment, the LMM node curve (log-linear between quarterly
nodes) reproduces the flat-forward risk curve EXACTLY for T <= 30Y.
"""
from __future__ import annotations

import numpy as np

KEYS = (0.5, 1, 2, 3, 5, 7, 10, 15, 20, 25, 30)


def synthetic_par(P0_fn, n=60, acc=0.5):
    Tn = np.arange(1, n + 1) * acc
    P = P0_fn(Tn)
    return Tn, (1.0 - P) / (acc * np.cumsum(P))


def bootstrap(S, acc=0.5):
    P = np.empty(len(S))
    run = 0.0
    for i, s in enumerate(S):
        P[i] = (1.0 - acc * s * run) / (1.0 + acc * s)
        run += P[i]
    return P


def tent_weights(T, keys=KEYS):
    T = np.asarray(T, float)
    k = np.asarray(keys, float)
    W = np.zeros((len(k), len(T)))
    for j in range(len(k)):
        e = np.zeros(len(k))
        e[j] = 1.0
        W[j] = np.interp(T, k, e)          # np.interp holds end values flat -> shoulders
    return W


class RiskCurve:
    """Flat-forward (log-linear DF) curve from 60 par rates, with the base 30-50Y tail shape spliced on."""

    def __init__(self, S, base_curve, acc=0.5, T_liq=30.0):
        self.S = np.asarray(S, float)
        self.acc = acc
        self.Tn = np.concatenate([[0.0], np.arange(1, len(self.S) + 1) * acc])
        self.Pn = np.concatenate([[1.0], bootstrap(self.S, acc)])
        self.logPn = np.log(self.Pn)
        self.base = base_curve
        self.T_liq = T_liq
        self._lb30 = float(base_curve.log_df(np.array([T_liq]))[0])

    def log_df(self, T):
        T = np.asarray(T, float)
        out = np.interp(T, self.Tn, self.logPn)
        tail = T > self.T_liq
        if np.any(tail):
            out[tail] = self.logPn[-1] + (self.base.log_df(T[tail]) - self._lb30)
        return out

    def df(self, T):
        return np.exp(self.log_df(T))


class RiskSystem:
    def __init__(self, base_curve, n=60, acc=0.5):
        self.base = base_curve
        self.Tn, self.S0 = synthetic_par(base_curve.df, n, acc)
        self.W = tent_weights(self.Tn)
        self.acc = acc

    def curve(self, shift=None):
        S = self.S0 if shift is None else self.S0 + shift
        return RiskCurve(S, self.base, self.acc)

    def parallel(self, h):
        return self.curve(np.full(len(self.S0), h))

    def tent(self, j, h):
        return self.curve(h * self.W[j])
