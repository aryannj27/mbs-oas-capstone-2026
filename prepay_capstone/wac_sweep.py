"""WAC sweep (requested by A. Chatterjee): hold the rates paths, prepayment model and OAS fixed and move the collateral
WAC (investor coupon = WAC - 1.25%) from discount to premium; compare price, DV01 and parallel Vega01 across the
rates models.  Uses the fitted parameters in config/prepay_params_capstone.csv (no recalibration).

Run:  python -m prepay_capstone.wac_sweep --rates data/rates_handoff_raw/capstone_mbs_path_handoff
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import ROOT
from src import context                                    # HW3, unchanged
from src.plotting import C, plt, save

from . import paths_ext as PX
from . import valuation as V
from .model import ExtParams

OUT = ROOT / "outputs" / "valuation"
MODELS = {"C": "C: HW3 control", "E2": "E2: joint refit + component seasoning"}


def load_models():
    P = pd.read_csv(ROOT / "config" / "prepay_params_capstone.csv", index_col=0)
    return {lab: ExtParams(**P[k].to_dict()) for k, lab in MODELS.items()}


def figure(sw: pd.DataFrame, path: Path):
    fig, ax = plt.subplots(2, 2, figsize=(11, 7))
    styles = {MODELS["E2"]: "-", MODELS["C"]: ":"}
    for (rm, d0), c in zip(sw.groupby("rates_model", sort=False), C):
        for lab, ls in styles.items():
            d = d0[d0.model == lab].sort_values("wac_pct")
            tag = f"{rm}, {lab.split(':')[0]}"
            ax[0, 0].plot(d.coupon_pct, d.price, ls, marker="o", ms=2.5, color=c, label=tag)
            ax[0, 1].plot(d.coupon_pct, d.eff_duration, ls, marker="o", ms=2.5, color=c, label=tag)
            ax[1, 0].errorbar(d.coupon_pct, d.vega01_parallel, yerr=2 * d.vega01_se, fmt=ls, marker="o", ms=2.5, color=c, label=tag)
            if lab == MODELS["E2"]:
                ax[1, 1].plot(d.incentive0_bp, d.vega01_parallel / d.price * 100, ls, marker="o", ms=2.5, color=c, label=tag)
    ax[0, 0].axhline(100, color="k", lw=0.4)
    ax[0, 0].set(xlabel="investor coupon (%) = WAC - 1.25%", ylabel="price at fixed OAS (pts per 100)", title="price: discount -> premium")
    ax[0, 1].set(xlabel="investor coupon (%)", ylabel="effective duration (years)", title="effective duration (synthetic-par +/-1bp)")
    ax[1, 0].set(xlabel="investor coupon (%)", ylabel="Vega01 (pts per 100 per 1bp normal vol)", title="parallel Vega01 (+/-1bp quotes, recalibrated)")
    ax[1, 1].set(xlabel="initial refi incentive WAC - R_mort(0) (bp)", ylabel="Vega01 per 100 of price", title="E2: Vega01 / price vs incentive")
    for a in ax.ravel():
        a.legend(fontsize=6)
        if a is not ax[0, 0]:
            a.axhline(0, color="k", lw=0.4)
    fig.suptitle("WAC sweep: rates paths, prepayment model and OAS fixed (each model's base OAS at WAC 7.25%); "
                 "WAC 4.50-9.50% with coupon = WAC - 1.25%;\nerror bars = 2 SE on the HW3 LMM (i.i.d. pairs); team models: one Sobol scramble, no SE", fontsize=8)
    save(fig, path)


def main(rates_dir=None, models=("LMM", "SMM"), n_pairs=None):
    t0 = time.time()
    ctx = context.get()
    cfg = ctx.cfg
    pm = load_models()
    hw3 = PX.HW3Bank(ctx, n_pairs=n_pairs)
    r0 = hw3.base.s10_0 + cfg.s_mort
    banks = [hw3] + ([PX.HandoffBank(Path(rates_dir), m, cfg, r0) if PX.is_handoff(rates_dir) else PX.NpzBank(Path(rates_dir), m, cfg, r0)
                      for m in models] if rates_dir else [])
    sw = pd.concat([V.wac_sweep(b, pm) for b in banks], ignore_index=True)
    sw.to_csv(OUT / "wac_sweep.csv", index=False)
    figure(sw, OUT / "wac_sweep.png")
    print(f"[wac sweep] {time.time() - t0:.0f}s")
    return sw


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rates", default=None, help="team path handoff folder; omit for the HW3 LMM only")
    ap.add_argument("--models", default="LMM,SMM")
    a = ap.parse_args()
    main(a.rates, tuple(m for m in a.models.split(",") if m))
