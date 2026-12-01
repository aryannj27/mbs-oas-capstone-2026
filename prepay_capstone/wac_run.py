"""WAC sweep across rates models (team request, A. Chatterjee 27 Nov): vega of the pass-through from discount to
premium, LMM vs SMM on common draws.  Uses the fitted parameters in config/prepay_params_capstone.csv.

  python -m prepay_capstone.wac_run --handoff <folder>        (~4 min: HW3 paths are re-simulated, team paths cached)
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import ROOT
from src import context
from src.plotting import C, plt, save

from . import paths_ext as PX
from . import valuation as V
from .model import ExtParams

OUT = ROOT / "outputs" / "valuation"
NAMES = {"C": "C: HW3 control", "E1": "E1: S-curve refit", "E2": "E2: joint refit + component seasoning"}


def load_models(keys=("C", "E1", "E2")):
    par = pd.read_csv(ROOT / "config" / "prepay_params_capstone.csv", index_col=0)
    return {NAMES[k]: ExtParams(**{n: float(par.loc[n, k]) for n in par.index}) for k in keys}


def fig_wac(df, path):
    rms = list(dict.fromkeys(df.rates_model))
    fig, ax = plt.subplots(2, 3, figsize=(13, 6.6))
    for j, m in enumerate((NAMES["C"], NAMES["E2"])):
        for c, rm in zip(C, rms):
            d = df[(df.model == m) & (df.rates_model == rm)].sort_values("wac_pct")
            ax[j, 0].plot(d.wac_pct, d.price, "o-", ms=3, color=c, label=rm)
            ax[j, 1].errorbar(d.wac_pct, d.eff_duration, yerr=2 * d.dv01_se / (d.price * 1e-4), fmt="o-", ms=3, color=c, label=rm)
            ax[j, 2].errorbar(d.wac_pct, d.vega01_parallel, yerr=2 * d.vega01_se, fmt="o-", ms=3, color=c, label=rm)
        tag = m.split(":")[0]
        ax[j, 0].set(ylabel="price (pts per 100)", title=f"{tag}: price at fixed OAS")
        ax[j, 1].set(ylabel="effective duration (years)", title=f"{tag}: effective duration (synthetic-par +/-1bp)")
        ax[j, 2].set(ylabel="Vega01 (pts per 1bp normal vol)", title=f"{tag}: parallel Vega01")
    r0 = float((df.wac_pct - df.incentive0_bp / 100).iloc[0])
    for a in ax.ravel():
        a.set_xlabel("WAC (%); coupon = WAC - 1.25%")
        a.axvline(r0, color="k", lw=0.5, ls=":")
        a.legend(fontsize=6)
    for a in ax[:, 0]:
        a.axhline(100, color="k", lw=0.4)
    for a in ax[:, 2]:
        a.axhline(0, color="k", lw=0.4)
    fig.suptitle(f"WAC sweep on fixed paths (same draws per rates model): OAS, curve, vol calibration and the 1.25% servicing strip held "
                 f"constant; dotted line = R_mort(0) = {r0:.2f}% (zero initial incentive); error bars = 2 SE", fontsize=8)
    save(fig, path)


def run(handoff: str | None, n_pairs=None, models=("LMM", "SMM")):
    t0 = time.time()
    ctx = context.get()
    cfg = ctx.cfg
    banks = [PX.HW3Bank(ctx, n_pairs=n_pairs)]
    r_mort0 = banks[0].base.s10_0 + cfg.s_mort
    if handoff:
        banks += [PX.HandoffBank(Path(handoff), m, cfg, r_mort0, cache=ROOT / "data" / "rates_handoff") for m in models]
    pm = load_models()
    df = pd.concat([V.wac_sweep(b, pm) for b in banks], ignore_index=True)
    df.to_csv(OUT / "wac_sweep.csv", index=False)
    fig_wac(df, OUT / "wac_sweep.png")
    print(f"[wac sweep] {time.time() - t0:.0f}s")
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--handoff", default=None)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    run(a.handoff, n_pairs=128 if a.quick else None)
