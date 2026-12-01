"""Capstone (prepayment modeling, Aryan Jha): empirical calibration, validation and pass-through sensitivities,
run on every rates model of the team.

Run (from the repository root):
  python -m prepay_capstone.main                                                   HW3 LMM only (~8 min)
  python -m prepay_capstone.main --rates capstone_mbs_path_handoff --models LMM,SMM   + team LMM / SMM (~15 min)
  python -m prepay_capstone.main --sobol 10 2048     + HW3 LMM on scrambled Sobol paths (self-test)
  python -m prepay_capstone.main --quick             128 pairs and a small Sobol self-test, for testing
--rates accepts the team CSV handoff (one folder per scramble, or scramble_<k>/ subfolders) or .npz scramble files.

Pipeline
  1. calibrate   C (HW3 control, unchanged), E1 (S-curve refit), E2 (joint refit + component seasoning) to HW1 data
  2. validate    V1 nesting, V2 parameter recovery, V3 holdout, V4 universe reconciliation, V5 Pool A vs BAM
  3. rates       every rates model: acceptance checks R1-R5 (martingale, annuity, common draws, R_mort(0), C's OAS)
  4. value       per rates model, common draws: price at HW3 base OAS, OAS at 100, WAL, CPR, DV01, parallel Vega01;
                 prepayment-parameter sensitivities
  5. sweep       per rates model: sensitivities to turnover and to the refinance response lambda (CPR_max) against
                 refi incentive (HW3 final-figure frozen-path translations)
  6. WAC sweep   price, DV01 and parallel Vega01 from discount to premium (WAC 4.5-9.5%, 1.25% strip), every rates model
  7. compare     rates model x prepayment model table (outputs/valuation/rates_x_prepay.csv)
IO/PO/PT prepayment-parameter risk and the scramble check are separate modules (strip_prepay_risk, scramble_check).
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import ROOT, HW3
from src import context                                    # HW3, unchanged
from src.plotting import C, plt, save
from src.prepay import PrepayParams

from . import calibrate as K
from . import data_hw1 as D
from . import paths_ext as PX
from . import validate as Q
from . import valuation as V
from .model import ExtParams, cpr_static, seasoning_refi, seasoning_turn

OUT = ROOT / "outputs"
CFG = ROOT / "config"
LABELS = {"C": "C: HW3 control", "E1": "E1: S-curve refit", "E2": "E2: joint refit + component seasoning",
          "E2_loanmonth_weights": "E2 with loan-month weights (robustness)", "E2_hw3_beta": "E2 + HW3 burnout beta (bracket)"}
RISK_MODELS = ("C", "E1", "E2", "E2_loanmonth_weights", "E2_hw3_beta")
SWEEP_MODELS = ("C", "E1", "E2")


def load_control() -> tuple[ExtParams, float]:
    v = pd.read_csv(HW3 / "config" / "prepay_params.csv", index_col=0)["value"]
    p3 = PrepayParams(*[float(v[k]) for k in ("cpr_turn", "cpr_max", "i_star", "gamma", "beta")])
    s_ref = float((HW3 / "config" / "base_oas.txt").read_text().split()[0])
    return ExtParams.from_hw3(p3), s_ref


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")


# ------------------------------------------------------------------------------------------------------------ figures
def fig_calibration(models, sets, holdout, path):
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    s = sets["scurve"]
    x = np.linspace(-0.03, 0.03, 241)
    a = ax[0]
    a.plot(1e4 * s.incentive, 100 * s.cpr, "ko", ms=4, label="fit: Q66409 FNM30 (50bp buckets)")
    a.plot(1e4 * holdout.incentive, 100 * holdout.cpr, "k^", mfc="none", ms=5, label="holdout: Q66377 (25bp buckets)")
    age_ref = 36.0
    for c, m in zip(C, SWEEP_MODELS):
        a.plot(1e4 * x, 100 * cpr_static(x, age_ref, models[m]), color=c, lw=1.3, label=LABELS[m])
    a.set(xlabel="refi incentive I = note rate - PMMS (bp)", ylabel="CPR (%)",
          title=f"S-curve (model curves at age {age_ref:.0f}m, H = 1)")
    a.legend(fontsize=6)
    for a, key, ttl in ((ax[1], "turn_season", "turnover seasoning: Q66386, I < -100bp"),
                        (ax[2], "refi_season", "refinance seasoning: Q66375, I in (25,150]bp")):
        st = sets[key]
        full = D.age_curve(66386 if key == "turn_season" else 66375, st.incentive[0], 60, "")
        a.plot(full.age, 100 * full.cpr, "ko", ms=3, label="Recursion CPR 1M (ages 0-36 fitted)")
        a.axvspan(36.5, 60, color="0.9", lw=0)
        ages = np.arange(0, 61)
        for c, m in zip(C, SWEEP_MODELS):
            a.plot(ages, 100 * cpr_static(np.full(ages.shape, st.incentive[0]), ages, models[m]), color=c, lw=1.3, label=LABELS[m])
        a.set(xlabel="loan age (months); shaded = not fitted", ylabel="CPR (%)", title=ttl)
        a.legend(fontsize=6)
    save(fig, path)


def fig_seasoning(models, path):
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    ages = np.arange(0, 61)
    ax.plot(ages, seasoning_turn(ages, models["C"]), color=C[0], lw=1.3, label="C: S = min(1, age/30) (both components)")
    ax.plot(ages, seasoning_turn(ages, models["E2"]), color=C[2], lw=1.3, label="E2 turnover S_t (floor + ramp)")
    ax.plot(ages, seasoning_refi(ages, models["E2"]), color=C[3], lw=1.3, ls="--", label="E2 refinance S_r (ramp)")
    ax.set(xlabel="loan age (months)", ylabel="seasoning multiplier", title="Seasoning ramps: control vs E2")
    ax.legend(fontsize=7)
    save(fig, path)


def fig_sweep(sw, path, paths_desc):
    fig, ax = plt.subplots(2, 3, figsize=(13, 6.6))
    base_i0 = float((sw.incentive0_bp + sw.translation_bp).iloc[0])
    for c, m in zip(C, SWEEP_MODELS):
        d = sw[sw.model == m].sort_values("incentive0_bp")
        x = d.incentive0_bp
        ax[0, 0].plot(x, d.price, "o-", ms=3, color=c, label=LABELS[m])
        ax[0, 1].plot(x, d.eff_duration, "o-", ms=3, color=c, label=LABELS[m])
        ax[0, 2].plot(x, d.lifetime_cpr_pct, "o-", ms=3, color=c, label=LABELS[m])
        ax[1, 0].errorbar(x, d.dP_cpr_max_10pct, yerr=2 * d.dP_cpr_max_10pct_se, fmt="o-", ms=3, color=c, label=LABELS[m])
        ax[1, 1].errorbar(x, d.dP_cpr_turn_10pct, yerr=2 * d.dP_cpr_turn_10pct_se, fmt="o-", ms=3, color=c, label=LABELS[m])
        ax[1, 2].plot(x, d.dOAS_bp_cpr_max_10pct_par, "o-", ms=3, color=c, label=f"{m}: lambda +10%")
        ax[1, 2].plot(x, d.dOAS_bp_cpr_turn_10pct_par, "s--", ms=3, color=c, label=f"{m}: turnover +10%")
    ax[0, 0].set(ylabel="price at own base OAS (pts per 100)", title="price (OAS fixed at each model's base OAS)")
    ax[0, 1].set(ylabel="effective duration (years)", title="effective duration (+/-25bp translations, OAS fixed)")
    ax[0, 2].set(ylabel="balance-weighted lifetime CPR (%)", title="lifetime CPR")
    ax[1, 0].set(ylabel="price change (pts per 100)", title="refi response lambda = CPR_max +10% (OAS fixed)")
    ax[1, 1].set(ylabel="price change (pts per 100)", title="turnover CPR_turn +10% (OAS fixed)")
    ax[1, 2].set(ylabel="OAS change at price 100 (bp)", title="OAS sensitivity at price 100 (HW3 convention)")
    for a in ax.ravel():
        a.set_xlabel("initial refi incentive I0 = 7.25% - R_mort(0) (bp)")
        a.axvline(base_i0, color="k", lw=0.5, ls=":")
        a.axhline(0 if a is not ax[0, 0] else 100, color="k", lw=0.4)
        a.legend(fontsize=6)
    fig.suptitle(f"6% pass-through, 7.25% note: frozen-path parallel translations of {paths_desc} (same draws for every model and "
                 f"bump); dotted line = base curve (I0 = {base_i0:.0f}bp); error bars = 2 SE", fontsize=8)
    save(fig, path)


def fig_rates_compare(cmp, sweeps, path):
    """E2 sensitivities against refi incentive, one line per rates model."""
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    for c, (rm, sw) in zip(C, sweeps.items()):
        d = sw[sw.model == "E2"].sort_values("incentive0_bp")
        ax[0].plot(d.incentive0_bp, d.eff_duration, "o-", ms=3, color=c, label=rm)
        ax[1].errorbar(d.incentive0_bp, d.dP_cpr_max_10pct, yerr=2 * d.dP_cpr_max_10pct_se, fmt="o-", ms=3, color=c, label=rm)
        ax[2].errorbar(d.incentive0_bp, d.dP_cpr_turn_10pct, yerr=2 * d.dP_cpr_turn_10pct_se, fmt="o-", ms=3, color=c, label=rm)
    ax[0].set(ylabel="effective duration (years)", title="E2: effective duration by rates model")
    ax[1].set(ylabel="price change (pts per 100)", title="E2: lambda = CPR_max +10% (OAS fixed)")
    ax[2].set(ylabel="price change (pts per 100)", title="E2: turnover CPR_turn +10% (OAS fixed)")
    for a in ax:
        a.set_xlabel("initial refi incentive I0 (bp)")
        a.axhline(0, color="k", lw=0.4)
        a.legend(fontsize=6)
    save(fig, path)


# ------------------------------------------------------------------------------------------------------------ steps
def calibrate_step(control, t0):
    sets, models, info = K.run(control)
    holdout = D.scurve_holdout_set()
    models["E2_hw3_beta"] = models["E2"].with_(beta=control.beta)
    pd.DataFrame({k: v.as_dict() for k, v in models.items()}).to_csv(CFG / "prepay_params_capstone.csv")
    diag = []
    for k, v in info.items():
        for name, se in v["se"].items():
            diag.append(dict(model=k, parameter=name, value=getattr(models[k], name), std_error=se, condition_number=v["cond"],
                             jacobian_rank=v["rank"], n_free=v["n_free"], at_bound=",".join(v["at_bound"]) or "none",
                             weighted_cost=v["cost"]))
    pd.DataFrame(diag).to_csv(OUT / "calibration" / "fit_diagnostics.csv", index=False)
    evalsets = dict(sets, holdout=holdout,
                    turn_37_60=D.age_curve(66386, D.OTM_INCENTIVE, 60, "out-of-sample ages: Q66386 ages 0-60"),
                    refi_37_60=D.age_curve(66375, D.itm_incentive(), 60, "out-of-sample ages: Q66375 ages 0-60"))
    fitm = {k: models[k] for k in ("C", "E1", "E2", "E2_loanmonth_weights")}
    rm = K.rmse_table(fitm, evalsets)
    rm.to_csv(OUT / "calibration" / "fit_rmse.csv", index=False)
    pts = pd.concat([s.frame() for s in evalsets.values()], ignore_index=True)
    for k, p in fitm.items():
        pts[f"cpr_{k}"] = np.concatenate([cpr_static(s.incentive, s.age, p) for s in evalsets.values()])
    pts.to_csv(OUT / "calibration" / "fit_points.csv", index=False)
    fig_calibration(models, sets, holdout, OUT / "calibration" / "calibration_fit.png")
    fig_seasoning(models, OUT / "calibration" / "seasoning_ramps.png")
    print(f"[calibrate] {time.time() - t0:.0f}s\n", rm.pivot_table(index="data", columns="model", values="rmse_cpr_pts").round(2))
    return sets, models, info, holdout, rm


def validate_step(control, models, info, holdout, rm, bank, cfg, s_ref, n_rep, checks):
    v1 = Q.v1_nesting(control, bank, cfg, s_ref)
    v1.to_csv(OUT / "validation" / "V1_nesting.csv", index=False)
    checks += [dict(check=r.check, observed=r.observed, status="PASS" if r.ok else "FLAG") for r in v1.itertuples()]
    v2, noise = Q.v2_recovery(models["E2"], info["E2"], n_rep=n_rep)
    v2.to_csv(OUT / "validation" / "V2_parameter_recovery.csv", index=False)
    ok_nf = bool(v2.noise_free_rel_err.max() < 1e-6)
    ok_mc = bool((np.abs(v2.mc_bias) < 3 * v2.mc_sd / np.sqrt(n_rep) + 0.05 * v2.mc_sd).all() and v2.sd_over_se.between(0.5, 2.0).all())
    checks.append(dict(check="V2a noise-free recovery of the 7 E2 parameters from a far start", observed=f"max rel. error {v2.noise_free_rel_err.max():.1e}", status="PASS" if ok_nf else "FLAG"))
    checks.append(dict(check=f"V2b {n_rep} noisy replications: |bias| small vs MC sd, MC sd / reported SE in [0.5, 2]",
                       observed=f"max |bias|/sd {np.max(np.abs(v2.mc_bias) / v2.mc_sd):.2f}; sd/SE {v2.sd_over_se.min():.2f}-{v2.sd_over_se.max():.2f}",
                       status="PASS" if ok_mc else "FLAG"))
    ho = rm[rm.data == holdout.name].set_index("model").rmse_cpr_pts
    checks.append(dict(check="V3 holdout RMSE (Q66377 25bp buckets), CPR pts: C / E1 / E2",
                       observed=f"{ho['C']:.2f} / {ho['E1']:.2f} / {ho['E2']:.2f}", status="PASS" if ho["E2"] <= 1.5 * ho["C"] + 0.25 else "FLAG"))
    v4 = Q.v4_reconciliation()
    v4.to_csv(OUT / "validation" / "V4_universe_reconciliation.csv", index=False)
    checks.append(dict(check="V4 universe reconciliation (5 exact overlaps): max |CPR diff| pts; loan-months equal",
                       observed=f"{v4.diff_pts.abs().max():.2f}; {bool((v4.loan_months_1 == v4.loan_months_2).all())}",
                       status="PASS" if v4.diff_pts.abs().max() < 0.25 and (v4.loan_months_1 == v4.loan_months_2).all() else "FLAG"))
    v5 = Q.v5_pool_a({LABELS[k]: models[k] for k in SWEEP_MODELS}, bank.base, cfg)
    v5.to_csv(OUT / "validation" / "V5_pool_a_vs_bam.csv", index=False)
    e2y1 = float(v5.loc[v5.model == LABELS["E2"], "cpr_1y"].iloc[0])
    cy1 = float(v5.loc[v5.model == LABELS["C"], "cpr_1y"].iloc[0])
    checks.append(dict(check="V5 Pool A 1Y projected CPR vs BAM 11.7%: |E2 - BAM| vs |C - BAM| (pts)",
                       observed=f"E2 {e2y1:.1f} ({e2y1 - 11.7:+.1f}); C {cy1:.1f} ({cy1 - 11.7:+.1f})",
                       status="PASS" if abs(e2y1 - 11.7) < abs(cy1 - 11.7) else "FLAG"))
    return noise


def hw3_reproduction(risk, bank, cfg):
    """V1d: control C on the HW3 bank reproduces the published HW3 numbers (same paths)."""
    h = HW3 / "outputs"
    g = pd.read_csv(h / "G" / "G_oas.csv")
    oas3 = float(g[(g.pairs == bank.n_pairs) & (g.seed == bank.seed)].oas_bp.iloc[0])
    rr = pd.read_csv(h / "H" / "H_rate_risk.csv")
    dv3 = float(rr[(rr.instrument == "6% pass-through") & (rr.key == "par")].mc.iloc[0])
    vg = pd.read_csv(h / "H" / "H_vega01.csv")
    vg3 = float(vg[(vg.direction == "parallel") & (vg.eta_bp == 1.0) & (vg.instrument == "6% pass-through")].vega01.iloc[0])
    c = risk.iloc[0]
    dif = (abs(c.oas_bp - oas3), abs(c.dv01 - dv3), abs(c.vega01_parallel - vg3))
    return dict(check="V1d control C reproduces published HW3 OAS / DV01 / parallel Vega01 (same paths)",
                observed=f"{c.oas_bp:.4f} vs {oas3:.4f} bp; {c.dv01:.5f} vs {dv3:.5f}; {c.vega01_parallel:.5f} vs {vg3:.5f}",
                status="PASS" if dif[0] < 1e-6 and dif[1] < 1e-10 and dif[2] < 1e-10 else "FLAG")


def value_rates_model(bank, models, s_ref, out_dir: Path, paths_desc: str, t0):
    """Risk table, base sensitivities and incentive sweep for one rates model."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = bank.cfg
    risk = pd.DataFrame([V.risk_report(bank, models[k], s_ref, LABELS[k]) for k in RISK_MODELS])
    risk.to_csv(out_dir / "risk_table.csv", index=False)
    sens = pd.DataFrame(sum((V.prepay_sensitivities(bank, models[k], LABELS[k]) for k in SWEEP_MODELS), []))
    sens.to_csv(out_dir / "prepay_sensitivities_base.csv", index=False)
    print(f"[value: {bank.label}] {time.time() - t0:.0f}s\n", risk.drop(columns="rates_model").round(4).to_string(index=False))
    sw = V.incentive_sweep(bank, {k: models[k] for k in SWEEP_MODELS})
    sw.to_csv(out_dir / "incentive_sweep.csv", index=False)
    fig_sweep(sw, out_dir / "incentive_sweep.png", paths_desc)
    print(f"[sweep: {bank.label}] {time.time() - t0:.0f}s")
    return risk, sens, sw


def compare_table(risks: dict, senss: dict) -> pd.DataFrame:
    rows = []
    for rm, risk in risks.items():
        sens = senss[rm]
        for r in risk.itertuples():
            if r.model not in (LABELS[k] for k in SWEEP_MODELS):
                continue
            s = sens[sens.model == r.model].set_index("parameter")
            rows.append(dict(rates_model=rm, prepay_model=r.model, oas_bp=r.oas_bp, oas_se_bp=r.oas_se_bp, WAL=r.WAL,
                             dv01=r.dv01, dv01_se=r.dv01_se, vega01=r.vega01_parallel, vega01_se=r.vega01_se,
                             dP_lambda_10pct=s.loc["cpr_max", "dPrice_per_bump"], dP_lambda_se=s.loc["cpr_max", "dPrice_se"],
                             dP_turnover_10pct=s.loc["cpr_turn", "dPrice_per_bump"], dP_turnover_se=s.loc["cpr_turn", "dPrice_se"]))
    return pd.DataFrame(rows)


def sampling_invariance(risk_anti: pd.DataFrame, risk_sobol: pd.DataFrame) -> dict:
    """V6: the HW3 LMM gives the same answers on antithetic and on Sobol paths (independent draws, combined SE)."""
    zs = []
    for k in SWEEP_MODELS:
        a = risk_anti[risk_anti.model == LABELS[k]].iloc[0]
        b = risk_sobol[risk_sobol.model == LABELS[k]].iloc[0]
        zs += [(a.oas_bp - b.oas_bp) / np.hypot(a.oas_se_bp, b.oas_se_bp), (a.dv01 - b.dv01) / np.hypot(a.dv01_se, b.dv01_se)]
    zmax = float(np.max(np.abs(zs)))
    return dict(check="V6 HW3 LMM antithetic vs Sobol paths: OAS and DV01 of C/E1/E2 agree (max |z|, combined SE)",
                observed=f"max |z| = {zmax:.2f}", status="PASS" if zmax < 3 else "FLAG")


# ------------------------------------------------------------------------------------------------------------ main
def main(n_pairs: int | None = None, n_rep: int = 200, rates_dir: str | None = None, rates_models=("LMM", "SMM"),
         sobol: tuple[int, int] | None = None, handoff: str | None = None):
    t0 = time.time()
    for d in ("calibration", "validation", "valuation"):
        (OUT / d).mkdir(parents=True, exist_ok=True)
    CFG.mkdir(exist_ok=True)
    control, s_ref = load_control()

    sets, models, info, holdout, rm = calibrate_step(control, t0)

    ctx = context.get()
    cfg = ctx.cfg
    hw3 = PX.HW3Bank(ctx, n_pairs=n_pairs)
    r_mort0 = hw3.base.s10_0 + cfg.s_mort
    checks = []
    noise = validate_step(control, models, info, holdout, rm, hw3, cfg, s_ref, n_rep, checks)

    banks = {hw3.label: (hw3, OUT / "valuation", f"the {hw3.n_pairs}-pair HW3 LMM paths (antithetic)")}
    if sobol:
        sb = PX.SobolHW3Bank(ctx, R=sobol[0], N=sobol[1])
        banks[sb.label] = (sb, OUT / "valuation" / slug(sb.label), f"HW3 LMM, {sobol[0]} Sobol scrambles x {sobol[1]} paths")
    if handoff:                                                          # team CSV handoff (alias of --rates)
        for m in rates_models:
            hb = PX.HandoffBank(Path(handoff), m, cfg, r_mort0, cache=ROOT / "data" / "rates_handoff")
            banks[hb.label] = (hb, OUT / "valuation" / slug(hb.label), hb.describe_paths())
    if rates_dir:
        for m in rates_models:
            if PX.is_handoff(rates_dir):                                 # team CSV handoff (Sobol scrambles)
                nb = PX.HandoffBank(Path(rates_dir), m, cfg, r_mort0, cache=ROOT / "data" / "rates_handoff")
                desc = nb.describe_paths()
            else:                                                        # .npz scramble files
                nb = PX.NpzBank(Path(rates_dir), m, cfg, r_mort0)
                desc = f"{m}, {nb.base.n_groups} Sobol scrambles x {nb.base.n_paths // nb.base.n_groups} paths"
            banks[nb.label] = (nb, OUT / "valuation" / slug(nb.label), desc)

    g = pd.read_csv(HW3 / "outputs" / "G" / "G_oas.csv")
    g_ref = g[(g.pairs == cfg.n_pairs_final) & (g.seed == cfg.seed)].iloc[0]     # published HW3 LMM OAS (2048 pairs)
    acc = []
    for label, (bank, _, _) in banks.items():
        P0 = bank.base.meta.get("P0")
        if P0 is not None:
            p0 = lambda t, a=P0: np.interp(t, np.arange(len(a)) / 12.0, a)
        else:                                                            # HW3 LMM: node curve (log-linear between nodes)
            p0 = lambda t: np.exp(np.interp(t, ctx.grid, np.log(ctx.ext.df(ctx.grid))))
        a = Q.rates_acceptance(bank, cfg, p0, control, g_ref.oas_bp, g_ref.oas_se_bp, r_mort0)
        acc.append(a)
        checks += [dict(check=r.check, observed=r.observed, status="PASS" if r.ok else "FLAG") for r in a.itertuples()]
    pd.concat(acc).to_csv(OUT / "validation" / "rates_acceptance.csv", index=False)
    pd.DataFrame([b.describe() for b, _, _ in banks.values()]).to_csv(OUT / "validation" / "rates_models.csv", index=False)
    print(f"[validate] {time.time() - t0:.0f}s\n", pd.DataFrame(checks).to_string(index=False))

    risks, senss, sweeps = {}, {}, {}
    for label, (bank, out_dir, desc) in banks.items():
        risks[label], senss[label], sweeps[label] = value_rates_model(bank, models, s_ref, out_dir, desc, t0)
        if bank is hw3 and hw3.n_pairs == cfg.n_pairs_final:
            checks.insert(3, hw3_reproduction(risks[label], hw3, cfg))
    if sobol:
        checks.append(sampling_invariance(risks[hw3.label], risks["HW3 LMM (Sobol)"]))
    pd.DataFrame(checks).to_csv(OUT / "validation" / "checks_summary.csv", index=False)
    from . import wac_sweep as W                                         # WAC sweep, all rates models (team request)
    wac = pd.concat([V.wac_sweep(bank, {LABELS[k]: models[k] for k in W.MODELS}) for bank, _, _ in banks.values()], ignore_index=True)
    wac.to_csv(OUT / "valuation" / "wac_sweep.csv", index=False)
    W.figure(wac, OUT / "valuation" / "wac_sweep.png")
    cmp = compare_table(risks, senss)
    cmp.to_csv(OUT / "valuation" / "rates_x_prepay.csv", index=False)
    if len(banks) > 1:
        fig_rates_compare(cmp, sweeps, OUT / "valuation" / "rates_x_prepay_sweep.png")

    run_cfg = dict(valuation_date=cfg.valuation_date, seed=hw3.seed, n_pairs=hw3.n_pairs, hw3_base_oas=s_ref,
                   note_rate=cfg.note_rate, investor_coupon=cfg.investor_coupon, s_mort=cfg.s_mort, r_mort0=r_mort0,
                   rates_models=[b.describe() for b, _, _ in banks.values()],
                   data=dict(fit="Q66409 FNM30 S-curve (50bp buckets, LTV cells summed, balance-weighted CPR)",
                             turnover_seasoning="Q66386 (I<-100bp, purpose P+N), ages 0-36, representative I = -200bp",
                             refi_seasoning=f"Q66375 (I in (25,150]bp), ages 0-36, representative I = {1e4 * D.itm_incentive():.2f}bp (Q66377 loan-month weighted)",
                             holdout="Q66377 interior 25bp buckets (25-150bp)", window="factor dates 2020-01..2026-10, New Issue = N"),
                   weighting="equal weight per data set (residual / sqrt(n_points)); loan-month weights as robustness",
                   burnout="beta = 0 in E1/E2 (not identified by Aggregate-Dates cells); E2_hw3_beta bracket",
                   statistics="mean of group means, SE across groups (antithetic pairs or Sobol scrambles)",
                   mortgage_rate="R_mort = S10 + s_mort; s_mort set per rates model so that R_mort(0) equals HW3's",
                   bumps=dict(prepay="+/-10% relative (CPR_turn, CPR_max, gamma), +/-10bp I*, +/-3 months ramps",
                              dv01="synthetic-par parallel +/-1bp (HW3 RiskSystem)",
                              vega="HW3: saved parallel_p/m_1bp recalibrations; team models: theta +/- h J^+ 1",
                              duration="+/-25bp frozen-path translation"),
                   recovery_noise_rmse=noise, runtime_seconds=time.time() - t0)
    (CFG / "capstone_run_config.json").write_text(json.dumps(run_cfg, indent=2, default=str))
    print(pd.DataFrame(checks).to_string(index=False))
    print(f"[done] {time.time() - t0:.0f}s")
    return dict(models=models, risks=risks, senss=senss, sweeps=sweeps, compare=cmp, checks=pd.DataFrame(checks))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="128 pairs, 20 recovery replications, Sobol self-test 4 x 256")
    ap.add_argument("--rates", default=None, help="team path handoff folder (CSV) or folder of <model>_<scenario>.npz scramble files")
    ap.add_argument("--handoff", default=None, help="same as --rates for a CSV handoff folder (kept for compatibility)")
    ap.add_argument("--models", default="LMM,SMM", help="rates models to load from --rates / --handoff (comma separated)")
    ap.add_argument("--sobol", nargs=2, type=int, default=None, metavar=("R", "N"), help="HW3 LMM on R Sobol scrambles x N paths")
    a = ap.parse_args()
    sob = tuple(a.sobol) if a.sobol else ((4, 256) if a.quick else None)
    main(n_pairs=128 if a.quick else None, n_rep=20 if a.quick else 200, rates_dir=a.rates,
         rates_models=tuple(m for m in a.models.split(",") if m), sobol=sob, handoff=a.handoff)
