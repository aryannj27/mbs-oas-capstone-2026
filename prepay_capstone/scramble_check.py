"""Scramble test of the largest LMM-SMM hedge-notional discrepancy (requested by A. Chatterjee).

Point tested: E2 prepayment model, IO strip, pool WAC 7.25% (coupon 6.00%): the largest absolute LMM-SMM gap in the
single-scramble WAC sweep (hedge notional LMM 1.149 vs SMM 1.341, gap -0.192; PO +0.167, PT -0.026).

Per scramble k and rates model m: OAS solved to price 100 for the pass-through on the base set, then IO / PO / PT
Vega01 = [V(vol +1bp) - V(vol -1bp)] / 2 at that OAS, and hedge notional = -100 x Vega01 / 3.591 (ATM 3Y x 7Y
swaption vega, bp per vol bp).  All three sets of a scramble use the same Sobol points in both models.

Tests (R scrambles):
  1. p5-p95 overlap (A. Chatterjee): do the 5-95% ranges of the per-scramble hedge notionals of LMM and SMM overlap?
     This describes the error of a single-scramble estimate, which is what the current results are.
  2. paired difference: the LMM - SMM gap per scramble (same points in both models); its p5-p95 range, and the RQMC
     estimate mean +/- SE with SE = sd / sqrt(R).  The gap is significant if the 5-95% range excludes 0 and
     |mean| > 3 SE.

How to run on the team models (no path files needed -- only scalars are kept per scramble):
    from prepay_capstone.scramble_check import run
    def simulate(model, scenario, seed):          # model in {"LMM","SMM"}, scenario in {"base","vol_up","vol_dn"}
        ...                                       # return D (P, 361) deflators, S10 (P, 360), s10_0 (float)
    run(simulate, seeds=range(1, 201))            # writes outputs/valuation/scramble_check_*.csv
Same calibrated parameters for every scramble (vol +/-1bp = the recalibrated theta from vol_recalibration.csv); only
the scramble seed changes, identical across models and scenarios.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from . import ROOT
from src import context, lmm_spot                         # HW3, unchanged

from . import paths_ext as PX
from .model import ExtParams
from .valuation import ExtValuation, pass_through_schedule

OUT = ROOT / "outputs" / "valuation"
V_HEDGE_BP = 3.591           # ATM 3Y x 7Y swaption: premium bp per normal-vol bp (rates paper, eq. 8.1)
STRIP = 0.0125
R_MORT0 = 0.04336568043896 + 0.025                        # HW3 R_mort(0) = 6.8366%


def _paths(D, S, s10_0):
    return PX.Paths(np.asarray(D, float), np.asarray(S, float), np.zeros(len(D), int), float(s10_0),
                    PX.s_mort_matching(float(s10_0), R_MORT0))


def hedge_one_scramble(sets: dict, cfg, p: ExtParams, wac: float) -> dict:
    """sets: {"base","vol_up","vol_dn"} -> Paths of one scramble.  Returns IO/PO/PT Vega01 and hedge notionals."""
    s_mort = sets["base"].s_mort
    sets = {k: PX.replace(v, s_mort=s_mort) for k, v in sets.items()}
    s = ExtValuation(sets["base"], cfg, p).oas(cfg.market_price)[0]
    t = np.arange(1, cfg.n_months + 1) / 12.0
    pv = {}
    for sc in ("vol_up", "vol_dn"):
        ps = sets[sc]
        sch, _ = pass_through_schedule(ps, cfg, p, wac=wac, coupon=wac - STRIP)
        disc = ps.D[:, 1:] * np.exp(-s * t)[None, :]
        io, po = float(np.mean(np.sum(sch.interest * disc, 1))), float(np.mean(np.sum(sch.principal * disc, 1)))
        pv[sc] = dict(IO=io, PO=po, PT=io + po)
    out = dict(oas_bp=1e4 * s)
    for prod in ("IO", "PO", "PT"):
        vega = (pv["vol_up"][prod] - pv["vol_dn"][prod]) / 2.0
        out[f"vega_{prod}"] = vega
        out[f"hedge_{prod}"] = -100.0 * vega / V_HEDGE_BP
    return out


def run(simulate, models=("LMM", "SMM"), seeds=range(1, 201), wac=0.0725, prepay="E2", tag="team"):
    ctx = context.get()
    cfg = ctx.cfg
    P = pd.read_csv(ROOT / "config" / "prepay_params_capstone.csv", index_col=0)
    p = ExtParams(**P[prepay].to_dict())
    rows, t0 = [], time.time()
    for k, seed in enumerate(seeds):
        for m in models:
            sets = {sc: _paths(*simulate(m, sc, seed)) for sc in ("base", "vol_up", "vol_dn")}
            rows.append(dict(scramble=k, seed=seed, rates_model=m, **hedge_one_scramble(sets, cfg, p, wac)))
        if (k + 1) % 10 == 0:
            print(f"  {k + 1} scrambles, {time.time() - t0:.0f}s", flush=True)
    per = pd.DataFrame(rows)
    per.to_csv(OUT / f"scramble_check_{tag}_per_scramble.csv", index=False)
    summ = summarize(per, models)
    summ.to_csv(OUT / f"scramble_check_{tag}_summary.csv", index=False)
    return per, summ


def summarize(per: pd.DataFrame, models) -> pd.DataFrame:
    R = per.scramble.nunique()
    rows = []
    for prod in ("IO", "PO", "PT"):
        col = f"hedge_{prod}"
        w = per.pivot(index="scramble", columns="rates_model", values=col)
        row = dict(product=prod, scrambles=R)
        for m in models:
            x = w[m]
            row.update({f"{m}_mean": x.mean(), f"{m}_se": x.std(ddof=1) / np.sqrt(R), f"{m}_p5": x.quantile(0.05),
                        f"{m}_p95": x.quantile(0.95)})
        if len(models) == 2:
            a, b = models
            d = w[a] - w[b]
            row.update(diff_mean=d.mean(), diff_se=d.std(ddof=1) / np.sqrt(R), diff_p5=d.quantile(0.05), diff_p95=d.quantile(0.95),
                       ranges_overlap=bool(max(row[f"{a}_p5"], row[f"{b}_p5"]) <= min(row[f"{a}_p95"], row[f"{b}_p95"])))
            row["diff_range_excludes_0"] = bool(row["diff_p5"] > 0 or row["diff_p95"] < 0)
            row["diff_significant"] = bool(row["diff_range_excludes_0"] and abs(row["diff_mean"]) > 3 * row["diff_se"])
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------- stand-in: HW3 LMM, Sobol + antithetic
def hw3_simulator(n_points=2048):
    """HW3 LMM driven like the team handoff: n_points scrambled Sobol points (30Y Brownian bridge) plus their
    antithetic partners.  vol_up / vol_dn use HW3's saved parallel +/-1bp recalibrations."""
    from .valuation import load_vega_model
    ctx = context.get()
    cfg = ctx.cfg
    setups = {"base": lmm_spot.make_setup(ctx.ext.df, ctx.grid, cfg.accrual_scale, ctx.model),
              "vol_up": lmm_spot.make_setup(ctx.ext.df, ctx.grid, cfg.accrual_scale, load_vega_model(ctx, "parallel_p_1bp")),
              "vol_dn": lmm_spot.make_setup(ctx.ext.df, ctx.grid, cfg.accrual_scale, load_vega_model(ctx, "parallel_m_1bp"))}
    cache = {}

    def simulate(model, scenario, seed):
        if seed not in cache:
            cache.clear()
            eps = PX.sobol_monthly_shocks(n_points, cfg.n_months, 3, seed)
            cache[seed] = np.repeat(np.concatenate([eps, -eps]) / np.sqrt(2.0), 2, axis=1)
        Zh = cache[seed]
        d, s = [], []
        for b in range(0, len(Zh), cfg.batch_pairs):
            r = lmm_spot.simulate(setups[scenario], Zh[b:b + cfg.batch_pairs], cfg.n_months, 1, want_s10=True,
                                  accrual_scale=cfg.accrual_scale)
            d.append(r.D), s.append(r.S10)
            s0 = float(r.S10_0[0])
        return np.concatenate(d), np.concatenate(s), s0

    return simulate


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="HW3-LMM stand-in: single-scramble noise of the hedge notionals at the test point")
    ap.add_argument("--scrambles", type=int, default=10)
    ap.add_argument("--points", type=int, default=1024)
    a = ap.parse_args()
    per, summ = run(hw3_simulator(a.points), models=("HW3LMM",), seeds=range(1, a.scrambles + 1), tag="hw3_standin")
    print(summ.round(4).to_string(index=False))
