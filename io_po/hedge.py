"""Vega hedge of the IO and PO strips with the ATM 3Y x 7Y payer swaption (Chatterjee, practical_calibration_lmm_smm,
section 8): hedge notional per unit long strip = -V_strip / V_hedge.

V_hedge = 3.591 premium bp per normal-vol bp per unit notional: the market (Bachelier) vega of the ATM 3Y x 7Y swaption
at 83.8 normal-vol bp, A0 sqrt(3) / sqrt(2 pi) with A0 = 5.197.  It is not model implied, so the same V_hedge is used
for the team LMM and the team SMM; any difference in hedge notional between the two comes from the strips' vegas only.

Units: io_po_wac_sweep.csv gives Vega01 in points per 100 face per normal-vol bp (1 point = 1% of face = 100 bp), so
V_strip in premium bp of face per vol bp = 100 * Vega01, and
    hedge notional (swaption notional per 1 of strip face) = -100 * Vega01 / 3.591.
Positive = long the swaption (buy vol), negative = short.

Run after io_po.wac_sweep:   python -m io_po.hedge
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from prepay_capstone import ROOT                                 # puts hw3_baseline on sys.path
from src.plotting import C as COLORS, plt, save

from .wac_sweep import OUT, MODELS, RATES, PROD_COLOR, RATES_STYLE, _regions, _setup

V_HEDGE_BP = 3.591                     # premium bp per normal-vol bp per unit notional (ATM 3Y x 7Y, paper eq. 8.1 text)
PTS_TO_BP = 100.0                      # 1 point per 100 face = 100 bp of face
BASE_WAC = 7.25


def hedge_table(sw: pd.DataFrame) -> pd.DataFrame:
    h = sw[sw["product"].isin(["IO", "PO", "PT"])].copy()
    h["vega_bp"] = PTS_TO_BP * h.vega01
    h["vega_bp_se"] = PTS_TO_BP * h.vega01_se
    h["hedge_notional"] = -h.vega_bp / V_HEDGE_BP
    h["hedge_notional_se"] = h.vega_bp_se / V_HEDGE_BP
    return h[["rates_model", "prepay_model", "product", "wac_pct", "incentive0_bp", "region", "vega01", "vega_bp",
              "hedge_notional", "hedge_notional_se"]]


def discrepancy(h: pd.DataFrame, gp: pd.DataFrame) -> pd.DataFrame:
    """LMM - SMM hedge-notional discrepancy; SE from the paired (common-draw) vega gap."""
    w = h.pivot_table(index=["prepay_model", "product", "wac_pct"], columns="rates_model", values="hedge_notional")
    g = gp[gp.comparison == "LMM - SMM"].rename(columns={"held_fixed": "prepay_model"})
    g = g.set_index(["prepay_model", "product", "wac_pct"])
    out = pd.DataFrame({"hedge_LMM": w["LMM"], "hedge_SMM": w["SMM"]})
    out["diff_LMM_minus_SMM"] = out.hedge_LMM - out.hedge_SMM
    out["diff_se"] = PTS_TO_BP * g.vega_gap_se.reindex(out.index) / V_HEDGE_BP
    out["diff_t"] = out.diff_LMM_minus_SMM / out.diff_se
    avg = 0.5 * (out.hedge_LMM.abs() + out.hedge_SMM.abs())
    out["diff_pct_of_hedge"] = np.where(avg > 0.05, 100 * out.diff_LMM_minus_SMM.abs() / avg, np.nan)   # undefined near zero
    out["region"] = g.region.reindex(out.index)
    return out.reset_index()


def plot(h: pd.DataFrame, r0_pct: float, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for ax, mk in zip(axes, MODELS):
        for prod in ("IO", "PO"):
            for rm in RATES:
                d = h[(h.prepay_model == mk) & (h.rates_model == rm) & (h["product"] == prod)].sort_values("wac_pct")
                ax.plot(d.wac_pct, d.hedge_notional, RATES_STYLE[rm], color=PROD_COLOR[prod], lw=1.6, marker="o", ms=2.5,
                        label=f"{prod}, team {rm}")
                ax.fill_between(d.wac_pct, d.hedge_notional - 2 * d.hedge_notional_se, d.hedge_notional + 2 * d.hedge_notional_se,
                                color=PROD_COLOR[prod], alpha=0.12, lw=0)
        ax.axvline(BASE_WAC, color="k", lw=0.6, ls="--")
        ax.set(xlabel="pool WAC (%)", title=f"Vega hedge notional: prepayment model {MODELS[mk]}")
        _regions(ax, r0_pct)
    axes[0].set_ylabel("ATM 3Yx7Y swaption notional per 1 of strip face\n(+ = buy vol)")
    axes[0].legend(fontsize=7, loc="upper right")
    fig.suptitle(f"Hedge notional = -V_strip / V_hedge,  V_hedge = {V_HEDGE_BP} premium bp per normal-vol bp (market Bachelier vega, "
                 f"same for LMM and SMM).  Dashed vertical = actual pool (WAC {BASE_WAC}%); single Sobol scramble: point estimates, no SE", fontsize=8)
    save(fig, path)


def plot_discrepancy(dz: pd.DataFrame, r0_pct: float, path):
    """LMM - SMM hedge-notional discrepancy vs WAC: IO and PO panels, C and E2 lines, PT for reference."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    mcol = {"C": COLORS[2], "E2": COLORS[3]}
    for ax, prod in zip(axes, ("IO", "PO")):
        for mk in MODELS:
            d = dz[(dz.prepay_model == mk) & (dz["product"] == prod)].sort_values("wac_pct")
            ax.errorbar(d.wac_pct, d.diff_LMM_minus_SMM, yerr=2 * d.diff_se, fmt="-o", color=mcol[mk], ms=3, capsize=2,
                        lw=1.5, label=f"{prod}, prepayment model {MODELS[mk]}")
            p = dz[(dz.prepay_model == mk) & (dz["product"] == "PT")].sort_values("wac_pct")
            ax.plot(p.wac_pct, p.diff_LMM_minus_SMM, ":", color=mcol[mk], lw=1.0, label=f"PT (= IO + PO), {mk}")
        ax.axvline(BASE_WAC, color="k", lw=0.6, ls="--")
        ax.set(xlabel="pool WAC (%)", title=f"{prod}: hedge-notional discrepancy, team LMM - team SMM")
        _regions(ax, r0_pct)
        ax.legend(fontsize=7, loc="lower left")
    axes[0].set_ylabel("LMM - SMM, ATM 3Yx7Y swaption notional\nper 1 of strip face")
    fig.suptitle(f"Hedge-notional discrepancy between rates models (V_hedge = {V_HEDGE_BP} bp per vol bp, identical in both, so the "
                 f"gap is -100 x (Vega_LMM - Vega_SMM) / {V_HEDGE_BP}).\nDifferenced path by path on common Sobol points; single scramble: point estimates, no SE; "
                 f"dashed vertical = actual pool (WAC {BASE_WAC}%)", fontsize=8)
    save(fig, path)


def plot_lmm_vs_smm_grid(h: pd.DataFrame, dz: pd.DataFrame, r0_pct: float, path):
    """2x2: rows = prepayment model (C, E2), columns = strip (IO, PO); team LMM vs team SMM hedge notional overlaid,
    the gap between them shaded and its value at the actual pool annotated."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey=True)
    for i, mk in enumerate(MODELS):
        for j, prod in enumerate(("IO", "PO")):
            ax = axes[i, j]
            c = PROD_COLOR[prod]
            d = {rm: h[(h.prepay_model == mk) & (h.rates_model == rm) & (h["product"] == prod)].sort_values("wac_pct") for rm in RATES}
            for rm in RATES:
                ax.plot(d[rm].wac_pct, d[rm].hedge_notional, RATES_STYLE[rm], color=c, lw=1.7, marker="o", ms=2.8,
                        label=f"team {rm}")
            ax.fill_between(d["LMM"].wac_pct, d["LMM"].hedge_notional.to_numpy(), d["SMM"].hedge_notional.to_numpy(),
                            color=c, alpha=0.25, lw=0, label="gap (LMM vs SMM)")
            ax.axvline(BASE_WAC, color="k", lw=0.6, ls="--")
            _regions(ax, r0_pct)
            row = dz[(dz.prepay_model == mk) & (dz["product"] == prod) & np.isclose(dz.wac_pct, BASE_WAC)].iloc[0]
            ax.annotate(f"WAC {BASE_WAC}%:\nLMM {row.hedge_LMM:+.2f}, SMM {row.hedge_SMM:+.2f}\ngap {row.diff_LMM_minus_SMM:+.2f} "
                        f"(t = {row.diff_t:.0f})", xy=(BASE_WAC, row.hedge_LMM), xytext=(0.04, 0.06) if prod == "IO" else (0.66, 0.06), textcoords="axes fraction",
                        fontsize=7, arrowprops=dict(arrowstyle="-", color="0.4", lw=0.6),
                        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.7", lw=0.5))
            ax.set_title(f"{prod} hedge: prepayment model {MODELS[mk]}")
            if i == 1:
                ax.set_xlabel("pool WAC (%)   [investor coupon = WAC - 1.25%]")
            if j == 0:
                ax.set_ylabel("ATM 3Yx7Y swaption notional\nper 1 of strip face (+ = buy vol)")
            ax.legend(fontsize=7, loc="center right" if prod == "IO" else "center left")
    fig.suptitle(f"Vega hedge notional, team LMM (solid) vs team SMM (dashed); shaded = gap between rates models.  "
                 f"Hedge = -V_strip / {V_HEDGE_BP} bp per vol bp (market vega, same in both).\nDashed vertical = actual pool "
                 f"(WAC {BASE_WAC}%); grey = |initial incentive| >= 100bp", fontsize=8)
    save(fig, path)


def main():
    r_mort0, _ = _setup()
    sw = pd.read_csv(OUT / "io_po_wac_sweep.csv")
    gp = pd.read_csv(OUT / "io_po_vega_gaps.csv")
    h = hedge_table(sw)
    dz = discrepancy(h, gp)
    h.to_csv(OUT / "io_po_hedge_notional.csv", index=False)
    dz.to_csv(OUT / "io_po_hedge_discrepancy.csv", index=False)
    plot(h, 100 * r_mort0, OUT / "hedge_notional_io_po.png")
    plot_discrepancy(dz, 100 * r_mort0, OUT / "hedge_discrepancy_lmm_minus_smm.png")
    plot_lmm_vs_smm_grid(h, dz, 100 * r_mort0, OUT / "hedge_lmm_vs_smm_by_model.png")

    pd.set_option("display.width", 200)
    base = h[np.isclose(h.wac_pct, BASE_WAC)].pivot_table(index=["prepay_model", "product"], columns="rates_model",
                                                           values=["vega_bp", "hedge_notional"])
    print(f"\nActual pool (WAC {BASE_WAC}%, coupon 6%): vega in premium bp of face per vol bp, hedge notional per 1 face")
    print(base.round(4).to_string())

    d = dz[dz["product"].isin(["IO", "PO"])]
    print("\nLMM - SMM hedge-notional discrepancy at the actual pool:")
    print(d[np.isclose(d.wac_pct, BASE_WAC)].round(4).to_string(index=False))
    print("\nLargest |discrepancy| by region (swaption notional per 1 face):")
    agg = d.assign(abs_diff=d.diff_LMM_minus_SMM.abs()).groupby(["prepay_model", "product", "region"]).abs_diff.max().unstack()
    print(agg[["deep discount", "near the money", "deep premium"]].round(4).to_string())
    print(f"\n-> {OUT}")


if __name__ == "__main__":
    main()
