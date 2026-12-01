"""Stage G engine: same-path prepayment, cash flows and spot discounting; OAS solver.

On LMM path p at monthly date t_m the path curve gives S10_p(t_m) (handout F1: I_m = WAC - R_mort(t_m)); then
  R_mort = S10 + s_mort (+ optional sweep offset),  I = WAC - R_mort,  age = m months,
  CPR_m from the four-factor model (burnout state A accumulated along the same path), SMM_m,
and the month-m cash flow is paid at t_m and discounted with D_p(0,t_m) = 1/B_p(t_m).
Only information available at t_m sets the month-m prepayment speed (no look-ahead beyond the payment date);
the 10Y swap is built from the path curve at t_m only (stub uses L_k(T_k), never a later quarter-end).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from . import cashflows, lmm_spot, prepay


@dataclass
class PathSet:
    Dp: np.ndarray      # (K, M+1) discount D(0,t_m), + paths
    Dm: np.ndarray      # (K, M+1) - paths
    Sp: np.ndarray      # (K, M) S10 at t_1..t_M
    Sm: np.ndarray
    checksums: list
    s10_0: float = float("nan")   # S10 at t_0 (deterministic)


def simulate_set(ctx, curve=None, model=None, n_pairs=None, seed=None, sub=1, vol_scale=1.0) -> PathSet:
    cfg = ctx.cfg
    c = curve or ctx.ext
    st = lmm_spot.make_setup(c.df, ctx.grid, cfg.accrual_scale, model or ctx.model, vol_scale)
    out, sums = lmm_spot.collect(st, n_pairs or cfg.n_pairs, cfg.seed if seed is None else seed, cfg.n_months,
                                 lambda r: dict(D=r.D, S=r.S10, S0=r.S10_0), cfg.batch_pairs, sub, want_s10=True,
                                 accrual_scale=cfg.accrual_scale)
    return PathSet(out["D"][0], out["D"][1], out["S"][0], out["S"][1], sums, float(out["S0"][0][0]))


def mbs_schedule(S10, p: prepay.PrepayParams, cfg, rate_offset=0.0):
    inc = cfg.note_rate - (S10 + cfg.s_mort + rate_offset)
    age = np.arange(1, S10.shape[1] + 1)[None, :]
    cpr, A = prepay.cpr_paths(inc, np.broadcast_to(age, inc.shape), p)
    if np.any(cpr >= 1) or np.any(cpr < 0):
        raise ValueError("invalid CPR (outside [0,1)) -- calibration rejected")
    sch = cashflows.mortgage_cashflows(prepay.smm_from_cpr(cpr), 100.0, cfg.note_rate, cfg.investor_coupon, S10.shape[1])
    return sch, cpr


def lifetime_cpr(sch, cpr):
    """Balance-weighted lifetime CPR (pooled over paths and months)."""
    return float(np.sum(sch.bal_begin * cpr) / np.sum(sch.bal_begin))


class Valuation:
    """Per-path cash flows on a PathSet, priced at any spread s: V(s) = mean_p sum_m CF D e^{-s t}."""

    def __init__(self, ps: PathSet, cfg, p: prepay.PrepayParams | None, rate_offset=0.0):
        self.cfg, self.ps = cfg, ps
        self.t = np.arange(1, cfg.n_months + 1) / 12.0
        if p is None:                                    # fixed annuity control
            a = cashflows.annuity_schedule(100.0, cfg.note_rate, cfg.investor_coupon, cfg.n_months)
            self.cfp = np.broadcast_to(a.cf, ps.Sp.shape)
            self.cfm = self.cfp
            self.sch = None
        else:
            self.sch_p, self.cpr_p = mbs_schedule(ps.Sp, p, cfg, rate_offset)
            self.sch_m, self.cpr_m = mbs_schedule(ps.Sm, p, cfg, rate_offset)
            self.cfp, self.cfm = self.sch_p.cf, self.sch_m.cf
            self.sch = self.sch_p

    def path_pv(self, s=0.0):
        disc = np.exp(-s * self.t)[None, :]
        return np.sum(self.cfp * self.ps.Dp[:, 1:] * disc, axis=1), np.sum(self.cfm * self.ps.Dm[:, 1:] * disc, axis=1)

    def value(self, s=0.0):
        """(mean, pair SE)"""
        m, se, _ = lmm_spot.pair_stats(*self.path_pv(s))
        return m, se

    def oas(self, target=100.0, lo=-0.05, hi=0.10):
        f = lambda s: self.value(s)[0] - target
        s = brentq(f, lo, hi, xtol=1e-12)
        v, se = self.value(s)
        dvds = (self.value(s + 1e-5)[0] - self.value(s - 1e-5)[0]) / 2e-5
        return s, se / abs(dvds), v, dvds

    def wal(self):
        if self.sch is None:
            return np.nan
        return float(np.mean(np.concatenate([self.sch_p.wal(), self.sch_m.wal()])))

    def lifetime_cpr(self):
        num = np.sum(self.sch_p.bal_begin * self.cpr_p) + np.sum(self.sch_m.bal_begin * self.cpr_m)
        den = np.sum(self.sch_p.bal_begin) + np.sum(self.sch_m.bal_begin)
        return float(num / den)
