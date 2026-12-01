"""IO/PO WAC sweep: price, DV01 and parallel Vega01 of the IO and PO strips from deep discount to deep premium.

Set-up (same as the pass-through WAC sweep in prepay_capstone/valuation.py::wac_sweep):
  * rates models: team LMM and team SMM (A. Chatterjee's handoff, 2048 antithetic pairs, common Sobol draws);
  * prepayment models: C (HW3 control) and E2 (empirical refit), parameters from config/prepay_params_capstone.csv;
  * WAC 4.50% -> 9.50% in 25bp steps, investor coupon = WAC - 1.25% (servicing strip held fixed);
  * OAS: the pass-through's own OAS (price 100 at WAC 7.25% on the base paths), per rates x prepayment model, held
    fixed across the sweep and applied to both strips, so IO + PO = PT exactly at every point;
  * Vega01 = [V(vol +1bp) - V(vol -1bp)] / 2,  DV01 = [V(curve -1bp) - V(curve +1bp)] / 2, both at fixed OAS,
    differenced path by path (common random numbers), SE across antithetic pairs.
Model gaps (LMM - SMM, C - E2) are also differenced path by path: the LMM and SMM share the same Sobol draws.

Run from the capstone folder:
    python -m io_po.wac_sweep --rates capstone_mbs_path_handoff
Outputs go to outputs/io_po/.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from prepay_capstone import ROOT                                 # puts hw3_baseline on sys.path
from prepay_capstone import paths_ext as PX
from prepay_capstone import valuation as V
from prepay_capstone.model import ExtParams
from src import context                                          # HW3, unchanged
from src.plotting import C as COLORS, plt, save

OUT = ROOT / "outputs" / "io_po"
RATES = ("LMM", "SMM")
MODELS = {"C": "C (HW3 control)", "E2": "E2 (empirical refit)"}
PRODUCTS = ("IO", "PO", "PT")
SCENARIOS = ("base", "vol_up", "vol_dn", "par_up", "par_dn")
SERVICING = 0.0125                                               # WAC - investor coupon (7.25% - 6.00%)
WAC_GRID = np.round(np.arange(0.0450, 0.09501, 0.0025), 6)
DEEP_BP = 100.0                                                  # |initial incentive| beyond this = deep discount/premium

PROD_COLOR = {"IO": COLORS[0], "PO": COLORS[1], "PT": COLORS[4]}
RATES_STYLE = {"LMM": "-", "SMM": "--"}
MODEL_STYLE = {"C": ":", "E2": "-"}


# --------------------------------------------------------------------------------------------------- valuation
def strip_pvs(paths: PX.Paths, cfg, p: ExtParams, s: float, wac: float) -> dict:
    """Per-path PV of the IO, PO and pass-through at spread s, for a pool with note rate `wac`."""
    sch, _ = V.pass_through_schedule(paths, cfg, p, wac=wac, coupon=wac - SERVICING)
    n = sch.cf.shape[1]
    t = np.arange(1, n + 1) / 12.0
    disc = paths.D[:, 1:n + 1] * np.exp(-s * t)[None, :]
    return {"IO": np.sum(sch.interest * disc, axis=1),
            "PO": np.sum(sch.principal * disc, axis=1),
            "PT": np.sum(sch.cf * disc, axis=1)}


def region(inc_bp: float) -> str:
    if inc_bp <= -DEEP_BP:
        return "deep discount"
    if inc_bp >= DEEP_BP:
        return "deep premium"
    return "near the money"


def sweep(banks: dict, models: dict, cfg):
    """Returns (results table, per-path vega arrays keyed by (rates, model, wac, product))."""
    rows, vega_paths = [], {}
    for rm, bank in banks.items():
        g, G = bank.base.group, bank.base.n_groups
        r0 = bank.base.s10_0 + bank.base.s_mort
        hb = bank.bump / 1e-4
        for mk, p in models.items():
            s = V.ExtValuation(bank.base, cfg, p).oas(cfg.market_price)[0]
            for wac in WAC_GRID:
                pv = {sc: strip_pvs(getattr(bank, sc), cfg, p, s, float(wac)) for sc in SCENARIOS}
                inc = 1e4 * (wac - r0)
                for prod in PRODUCTS:
                    price, price_se = PX.group_stats(pv["base"][prod], g, G)
                    vp = (pv["vol_up"][prod] - pv["vol_dn"][prod]) / 2.0
                    vega, vega_se = PX.group_stats(vp, g, G)
                    dv01, dv01_se = PX.group_stats((pv["par_dn"][prod] - pv["par_up"][prod]) / (2.0 * hb), g, G)
                    vega_paths[(rm, mk, float(wac), prod)] = vp
                    rows.append(dict(rates_model=rm, prepay_model=mk, product=prod, wac_pct=100 * wac,
                                     coupon_pct=100 * (wac - SERVICING), incentive0_bp=inc, region=region(inc),
                                     oas_bp=1e4 * s, price=price, price_se=price_se, dv01=dv01, dv01_se=dv01_se,
                                     eff_duration=dv01 / (price * 1e-4), vega01=vega, vega01_se=vega_se))
            print(f"  {rm} / {mk}: OAS {1e4 * s:.1f}bp, {len(WAC_GRID)} WAC points done")
    return pd.DataFrame(rows), vega_paths


def gaps(sw: pd.DataFrame, vega_paths: dict, banks: dict) -> pd.DataFrame:
    """Paired vega differences: rates-model gap (LMM - SMM) and prepayment-model gap (C - E2)."""
    g, G = banks["LMM"].base.group, banks["LMM"].base.n_groups
    meta = sw.drop_duplicates(["wac_pct"]).set_index("wac_pct")[["incentive0_bp", "region"]]
    rows = []
    for wac in WAC_GRID:
        w = float(wac)
        for prod in PRODUCTS:
            for mk in MODELS:
                d, se = PX.group_stats(vega_paths[("LMM", mk, w, prod)] - vega_paths[("SMM", mk, w, prod)], g, G)
                rows.append(dict(comparison="LMM - SMM", held_fixed=mk, product=prod, wac_pct=100 * w, vega_gap=d, vega_gap_se=se))
            for rm in RATES:
                d, se = PX.group_stats(vega_paths[(rm, "C", w, prod)] - vega_paths[(rm, "E2", w, prod)], g, G)
                rows.append(dict(comparison="C - E2", held_fixed=rm, product=prod, wac_pct=100 * w, vega_gap=d, vega_gap_se=se))
    out = pd.DataFrame(rows)
    return out.join(meta, on="wac_pct")


# ------------------------------------------------------------------------------------------------------ checks
def checks(sw: pd.DataFrame, gp: pd.DataFrame) -> pd.DataFrame:
    rows = []
    piv = sw.pivot_table(index=["rates_model", "prepay_model", "wac_pct"], columns="product", values=["vega01", "price"])
    add = (piv["vega01"]["IO"] + piv["vega01"]["PO"] - piv["vega01"]["PT"]).abs().max()
    addp = (piv["price"]["IO"] + piv["price"]["PO"] - piv["price"]["PT"]).abs().max()
    rows.append(dict(check="IO + PO = PT (price)", value=addp, passed=bool(addp < 1e-9), note="max abs error, pts"))
    rows.append(dict(check="IO + PO = PT (vega)", value=add, passed=bool(add < 1e-9), note="max abs error, pts/bp"))

    ref_path = ROOT / "outputs" / "valuation" / "wac_sweep.csv"
    if ref_path.exists():
        ref = pd.read_csv(ref_path)
        ref = ref[ref.rates_model.isin(["team LMM", "team SMM"])].copy()
        ref["rates_model"] = ref.rates_model.str.replace("team ", "", regex=False)
        ref["prepay_model"] = ref.model.str.split(":").str[0]
        mine = sw[sw["product"] == "PT"].merge(ref, on=["rates_model", "prepay_model", "wac_pct"], suffixes=("", "_ref"))
        dv = (mine.vega01 - mine.vega01_parallel).abs().max()
        dp = (mine.price - mine.price_ref).abs().max()
        rows.append(dict(check="PT price matches prepay_capstone wac_sweep.csv", value=dp, passed=bool(dp < 1e-8),
                         note=f"max abs diff over {len(mine)} points"))
        rows.append(dict(check="PT vega matches prepay_capstone wac_sweep.csv", value=dv, passed=bool(dv < 1e-8),
                         note=f"max abs diff over {len(mine)} points"))

    v = sw.pivot_table(index=["rates_model", "prepay_model", "wac_pct"], columns="product", values="vega01")
    vse = sw.pivot_table(index=["rates_model", "prepay_model", "wac_pct"], columns="product", values="vega01_se", dropna=False)
    opp = np.sign(v["IO"]) != np.sign(v["PO"])
    has_se = vse.reindex(v.index)[["IO", "PO"]].notna().all(axis=1)       # single Sobol scramble -> no SE
    insig = has_se & ((v["IO"].abs() < 2 * vse["IO"]) | (v["PO"].abs() < 2 * vse["PO"]))
    bad = v[~opp & ~insig]
    rows.append(dict(check="IO and PO vegas have opposite signs", value=float(opp.mean()), passed=bool(len(bad) == 0),
                     note=f"{int(opp.sum())}/{len(opp)} points opposite; same-sign points"
                          + (" outside 2 SE of zero: " if has_se.all() else " (no SE: single Sobol scramble): ")
                          + (", ".join(f"{a}/{b}/{c:.2f}%" for a, b, c in bad.index) or "none")))

    g = gp[(gp.comparison == "LMM - SMM") & gp["product"].isin(["IO", "PO"])]
    for (mk, prod), d in g.groupby(["held_fixed", "product"]):
        wing = d[d.region != "near the money"].vega_gap.abs().max()
        atm = d[d.region == "near the money"].vega_gap.abs().max()
        rows.append(dict(check=f"LMM-SMM vega gap larger in the wings ({prod}, {mk})", value=wing / atm if atm > 0 else np.inf,
                         passed=bool(wing > atm), note=f"max |gap| wings {wing:.5f} vs near the money {atm:.5f}"))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------------- plots
def _regions(ax, r0_pct):
    lo, hi = r0_pct - DEEP_BP / 100, r0_pct + DEEP_BP / 100
    x0, x1 = 100 * WAC_GRID[0] - 0.1, 100 * WAC_GRID[-1] + 0.1
    ax.axvspan(x0, lo, color="0.5", alpha=0.10, lw=0)
    ax.axvspan(hi, x1, color="0.5", alpha=0.10, lw=0)
    ax.axvline(r0_pct, color="0.4", lw=0.7, ls=":")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlim(x0, x1)
    ymax = ax.get_ylim()[1]
    for x, txt in ((0.5 * (x0 + lo), "deep\ndiscount"), (0.5 * (hi + x1), "deep\npremium"), (r0_pct, "ATM")):
        ax.text(x, ymax, txt, ha="center", va="top", fontsize=7, color="0.35")


def plot_lmm_vs_smm(sw, r0_pct, path, value="vega01", ylabel="Vega01 (pts per 100 per 1bp normal vol)", title="Vega01"):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    se = value + "_se"
    for ax, mk in zip(axes, MODELS):
        for prod in PRODUCTS:
            for rm in RATES:
                d = sw[(sw.prepay_model == mk) & (sw.rates_model == rm) & (sw["product"] == prod)].sort_values("wac_pct")
                lw = 0.9 if prod == "PT" else 1.6
                ax.plot(d.wac_pct, d[value], RATES_STYLE[rm], color=PROD_COLOR[prod], lw=lw, marker="o", ms=2.5,
                        label=f"{prod}, team {rm}")
                if se in d:
                    ax.fill_between(d.wac_pct, d[value] - 2 * d[se], d[value] + 2 * d[se], color=PROD_COLOR[prod], alpha=0.12, lw=0)
        ax.set(xlabel="pool WAC (%)   [investor coupon = WAC - 1.25%]", title=f"{title}: prepayment model {MODELS[mk]}")
        _regions(ax, r0_pct)
    axes[0].set_ylabel(ylabel)
    axes[0].legend(fontsize=7, ncol=3, loc="lower left")
    fig.suptitle(f"IO / PO {title} across the WAC sweep, team LMM (solid) vs team SMM (dashed). OAS fixed at the pass-through's "
                 f"base OAS; R_mort(0) = {r0_pct:.2f}%; shaded = |incentive| >= {DEEP_BP:.0f}bp; single Sobol scramble: no SE", fontsize=8)
    save(fig, path)


def logistic_g(inc, p: ExtParams):
    """Refinance S-curve G(I) = 1 / (1 + exp(-gamma (I - I*))), I in decimals."""
    return 1.0 / (1.0 + np.exp(-p.gamma * (np.asarray(inc, float) - p.i_star)))


def plot_vega_with_g(sw, models: dict, r0_pct, path):
    """Top row: IO/PO Vega01 vs WAC (LMM solid, SMM dashed), one panel per prepayment model.
    Bottom row: G(I) for C and E2 on the same WAC axis (I = WAC - R_mort(0)), the panel's model in bold."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.6), sharex=True, sharey="row", gridspec_kw=dict(height_ratios=[2.2, 1]))
    wac_fine = np.linspace(100 * WAC_GRID[0], 100 * WAC_GRID[-1], 400)
    inc_fine = (wac_fine - r0_pct) / 100.0
    g_color = {"C": COLORS[2], "E2": COLORS[3]}
    for j, mk in enumerate(MODELS):
        ax = axes[0, j]
        for prod in PRODUCTS:
            for rm in RATES:
                d = sw[(sw.prepay_model == mk) & (sw.rates_model == rm) & (sw["product"] == prod)].sort_values("wac_pct")
                lw = 0.9 if prod == "PT" else 1.6
                ax.plot(d.wac_pct, d.vega01, RATES_STYLE[rm], color=PROD_COLOR[prod], lw=lw, marker="o", ms=2.5,
                        label=f"{prod}, team {rm}")
                ax.fill_between(d.wac_pct, d.vega01 - 2 * d.vega01_se, d.vega01 + 2 * d.vega01_se,
                                color=PROD_COLOR[prod], alpha=0.12, lw=0)
        ax.set(title=f"Vega01: prepayment model {MODELS[mk]}")
        _regions(ax, r0_pct)
        ax.axvline(r0_pct + 100 * models[mk].i_star, color=g_color[mk], lw=0.9, ls="-.")

        ag = axes[1, j]
        for mk2, p in models.items():
            own = mk2 == mk
            ag.plot(wac_fine, logistic_g(inc_fine, p), "-" if own else "--", color=g_color[mk2],
                    lw=2.0 if own else 1.0, alpha=1.0 if own else 0.6,
                    label=f"G(I), {MODELS[mk2]}: I* = {100 * p.i_star:.2f}%, gamma = {p.gamma:.0f}")
            ag.axvline(r0_pct + 100 * p.i_star, color=g_color[mk2], lw=0.9 if own else 0.6, ls="-.", alpha=1.0 if own else 0.6)
        ag.axhline(0.5, color="0.6", lw=0.5, ls=":")
        ag.set_ylim(-0.03, 1.08)
        ag.set(xlabel="pool WAC (%)   [investor coupon = WAC - 1.25%]")
        _regions(ag, r0_pct)
        for txt in list(ag.texts):                                # region labels only on the top row
            txt.remove()
        ag.legend(fontsize=6.5, loc="upper left")
        sec = ag.secondary_xaxis("top", functions=(lambda w: w - r0_pct, lambda i: i + r0_pct))
        sec.set_xlabel("initial incentive I = WAC - R_mort(0) (%)", fontsize=7)
        sec.tick_params(labelsize=7)
    axes[0, 0].set_ylabel("Vega01 (pts per 100 per 1bp normal vol)")
    axes[1, 0].set_ylabel("refinance S-curve G(I)")
    axes[0, 0].legend(fontsize=7, ncol=3, loc="lower left")
    fig.suptitle(f"Top: IO / PO Vega01 (team LMM solid, team SMM dashed; single Sobol scramble: point estimates).  Bottom: refinance S-curve G(I) of each "
                 f"prepayment model on the same WAC axis.\nDash-dot line = S-curve midpoint I*;  dotted line = ATM, "
                 f"R_mort(0) = {r0_pct:.2f}%;  shaded = |initial incentive| >= {DEEP_BP:.0f}bp", fontsize=8)
    save(fig, path)


def plot_gap(gp, r0_pct, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    g = gp[gp.comparison == "LMM - SMM"]
    for ax, prod in zip(axes, ("IO", "PO")):
        for mk, c in zip(MODELS, (COLORS[2], COLORS[3])):
            d = g[(g.held_fixed == mk) & (g["product"] == prod)].sort_values("wac_pct")
            ax.errorbar(d.wac_pct, d.vega_gap, yerr=2 * d.vega_gap_se, fmt=MODEL_STYLE[mk], color=c, marker="o", ms=3,
                        capsize=2, lw=1.4, label=f"prepayment model {MODELS[mk]}")
        ax.set(xlabel="pool WAC (%)", ylabel="Vega01 gap, LMM - SMM (pts per 100 per 1bp)", title=f"{prod}: rates-model vega gap")
        _regions(ax, r0_pct)
        ax.legend(fontsize=7, loc="lower left")
    fig.suptitle("Rates-model vega gap (team LMM minus team SMM), differenced path by path on the common Sobol draws; "
                 "single Sobol scramble: point estimates, no SE", fontsize=8)
    save(fig, path)


def plot_c_vs_e2(sw, r0_pct, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for ax, rm in zip(axes, RATES):
        for prod in ("IO", "PO"):
            for mk in MODELS:
                d = sw[(sw.prepay_model == mk) & (sw.rates_model == rm) & (sw["product"] == prod)].sort_values("wac_pct")
                ax.plot(d.wac_pct, d.vega01, MODEL_STYLE[mk], color=PROD_COLOR[prod], lw=1.6, marker="o", ms=2.5,
                        label=f"{prod}, {MODELS[mk]}")
                ax.fill_between(d.wac_pct, d.vega01 - 2 * d.vega01_se, d.vega01 + 2 * d.vega01_se, color=PROD_COLOR[prod], alpha=0.12, lw=0)
        ax.set(xlabel="pool WAC (%)", title=f"Vega01: rates model team {rm}")
        _regions(ax, r0_pct)
    axes[0].set_ylabel("Vega01 (pts per 100 per 1bp normal vol)")
    axes[0].legend(fontsize=7, loc="lower left")
    fig.suptitle("IO / PO Vega01, prepayment model C (dotted) vs E2 (solid); each at its own pass-through OAS; single Sobol scramble: no SE", fontsize=8)
    save(fig, path)


# -------------------------------------------------------------------------------------------------------- main
def _setup():
    run = pd.read_json(ROOT / "config" / "capstone_run_config.json", typ="series")
    r_mort0 = float(run["r_mort0"])                                          # 6.8366%, common to every rates model
    P = pd.read_csv(ROOT / "config" / "prepay_params_capstone.csv", index_col=0)
    return r_mort0, {k: ExtParams(**P[k].to_dict()) for k in MODELS}


def make_plots(sw, gp, models, r0_pct):
    plot_lmm_vs_smm(sw, r0_pct, OUT / "vega_io_po_lmm_vs_smm.png")
    plot_vega_with_g(sw, models, r0_pct, OUT / "vega_io_po_with_scurve.png")
    plot_gap(gp, r0_pct, OUT / "vega_gap_lmm_minus_smm.png")
    plot_c_vs_e2(sw, r0_pct, OUT / "vega_io_po_c_vs_e2.png")
    plot_lmm_vs_smm(sw, r0_pct, OUT / "price_io_po.png", "price", "price at fixed OAS (pts per 100 face)", "Price")
    plot_lmm_vs_smm(sw, r0_pct, OUT / "dv01_io_po.png", "dv01", "DV01 (pts per 100 per 1bp)", "DV01")


def plots_only():
    """Redraw every figure from the saved CSVs (no path loading, no repricing)."""
    r_mort0, models = _setup()
    sw = pd.read_csv(OUT / "io_po_wac_sweep.csv")
    gp = pd.read_csv(OUT / "io_po_vega_gaps.csv")
    make_plots(sw, gp, models, 100 * r_mort0)
    print(f"[io_po plots] redrawn -> {OUT}")


def main(rates_dir: str):
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = context.get().cfg
    r_mort0, models = _setup()

    print("loading rates paths ...")
    banks = {rm: PX.HandoffBank(Path(rates_dir), rm, cfg, r_mort0) for rm in RATES}
    print(f"  loaded in {time.time() - t0:.0f}s; running sweep ...")

    sw, vega_paths = sweep(banks, models, cfg)
    gp = gaps(sw, vega_paths, banks)
    ck = checks(sw, gp)

    sw.to_csv(OUT / "io_po_wac_sweep.csv", index=False)
    gp.to_csv(OUT / "io_po_vega_gaps.csv", index=False)
    ck.to_csv(OUT / "io_po_checks.csv", index=False)

    make_plots(sw, gp, models, 100 * r_mort0)

    pd.set_option("display.width", 200)
    print("\nchecks:")
    print(ck.to_string(index=False))
    show = sw[sw["product"] != "PT"].pivot_table(index="wac_pct", columns=["prepay_model", "product", "rates_model"], values="vega01")
    print("\nVega01 (pts per 100 per 1bp):")
    print(show.iloc[::4].round(4).to_string())
    print(f"\n[io_po wac sweep] {time.time() - t0:.0f}s -> {OUT}")
    return sw, gp, ck


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rates", default=str(ROOT / "capstone_mbs_path_handoff"), help="capstone_mbs_path_handoff folder")
    ap.add_argument("--plots-only", action="store_true", help="redraw figures from the saved CSVs")
    a = ap.parse_args()
    plots_only() if a.plots_only else main(a.rates)
