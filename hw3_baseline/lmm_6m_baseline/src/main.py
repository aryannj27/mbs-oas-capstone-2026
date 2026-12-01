"""Single entry point:  python -m src.main  [--val-date 2026-08-31] [--fast]

All inputs come from the instructor package in instructor_curve/ (curve code + data):
  curve      : instructor_curve/sofr_curve (production SOFR/OIS curve), data/*.csv
  futures opt: instructor_curve/data/SOFRFuturesOptionsData.xlsx
  swaptions  : instructor_curve/data/USDNvols.xlsx
  history    : instructor_curve/full_history_outputs/csv/six_month_forwards.csv
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import time

import numpy as np
import pandas as pd

from . import calibration as cal
from . import correlation as corr
from . import curve as crv
from . import futures_options as fo
from . import longend, montecarlo as mc, plots, rebonato
from .instructor import InstructorCurve, instructor_history_forwards
from .config import Config
from .vol import g_abcd, g_taylor, ConstQ, futures_option_model_vol


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_history(cfg) -> pd.DataFrame:
    """Instructor's daily six-month forwards (decimal, his delta) -> forwards under cfg.delta, in %.
    1 + delta_h L_h = P(T)/P(T+0.5) is convention-free, so the conversion is exact."""
    h = instructor_history_forwards()
    d_h = 1.0 / ((365.25 / 360.0) * 2.0)
    return 100.0 * ((1.0 + d_h * h) - 1.0) / cfg.delta


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-date", default="2026-08-31")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--root", default=".")
    a = ap.parse_args(argv)
    cfg = Config(valuation_date=dt.date.fromisoformat(a.val_date), root=a.root, mc_fast=a.fast)
    if a.fast:
        cfg.mc_paths, cfg.mc_scrambles = 2 ** 12, 2
    FIG, TAB = f"{cfg.out_dir}/figures", f"{cfg.out_dir}/tables"
    os.makedirs(FIG, exist_ok=True), os.makedirs(TAB, exist_ok=True)
    sheets = {}

    # ------------------------------------------------------------------ Part I
    log("Part I: curve and LMM state")
    curve = InstructorCurve(cfg.valuation_date)
    swp_rep = curve.swap_repricing()
    fut_rep = curve.futures_repricing()
    T_grid = cfg.grid
    L0, P0, delta = crv.lmm_forwards(curve, T_grid, cfg.delta)
    T = T_grid[:-1]
    hist_row = instructor_history_forwards().loc[pd.Timestamp(cfg.valuation_date)].values
    L_his_conv = (P0[:-1] / P0[1:] - 1.0) * (365.25 / 360.0) * 2.0
    rep = pd.DataFrame([
        dict(check="max |swap par-rate error| (bp), instructor pricer", value=swp_rep.error_bp_model_minus_market.abs().max()),
        dict(check="RMS swap par-rate error (bp)", value=float(np.sqrt((swp_rep.error_bp_model_minus_market ** 2).mean()))),
        dict(check="max |SR3 futures full-rate error| (bp)", value=fut_rep.full_rate_error_bp_model_minus_market.abs().max()),
        dict(check="max |L_i(0) - instructor six_month_forwards.csv row| (bp), his convention",
             value=1e4 * float(np.max(np.abs(L_his_conv - hist_row)))),
        dict(check="max |P(0,T_i) rebuilt from L_i - P(0,T_i)|", value=crv.check_forward_consistency(L0, P0, delta)),
        dict(check="P(0,0)", value=float(P0[0])),
        dict(check="previous_state used", value=curve.previous_state_file),
        dict(check="valuation date", value=str(cfg.valuation_date))])
    swp_rep.to_csv(f"{TAB}/01_swap_repricing.csv", index=False)
    fut_rep.to_csv(f"{TAB}/01_sofr_futures_repricing.csv", index=False)
    sheets.update({"swap_repricing": swp_rep, "futures_repricing": fut_rep})
    fwd = pd.DataFrame(dict(i=np.arange(1, len(T) + 1), T_start=T, T_end=T_grid[1:], P_start=P0[:-1],
                            P_end=P0[1:], delta=delta, L0_decimal=L0, L0_pct=100 * L0, L0_bp=1e4 * L0))
    units = pd.DataFrame([
        ("rates (internal)", "decimal", "0.0412"), ("rates (tables)", "percent", "4.12"),
        ("rate differences / errors", "basis points", "1 bp = 1e-4"),
        ("time", "years, ACT/365F from valuation date", "0.5 = six months"),
        ("forward accrual delta_i", "instructor convention 360/(2*365.25)", f"{cfg.delta:.6f}"),
        ("normal vol", "bp per sqrt(year)", "decimal x 1e4"),
        ("lognormal vol sigma_i(t)", "decimal per sqrt(year)", "0.20 = 20%"),
        ("futures-option premium", "price points (/100 -> decimal)", "0.0925")],
        columns=["quantity", "unit", "example"])
    max_df_err = crv.check_forward_consistency(L0, P0, delta)
    rep.to_csv(f"{TAB}/01_curve_repricing.csv", index=False)
    fwd.to_csv(f"{TAB}/01_initial_forwards.csv", index=False)
    plots.forward_curve(T, L0, f"{FIG}/01_initial_forwards.png")
    sheets.update({"units": units, "curve_repricing": rep, "initial_forwards": fwd})
    log("  " + "; ".join(f"{r.check}: {r.value}" for r in rep.itertuples()))

    # ------------------------------------------------------------------ Part II
    log("Part II: futures-option ATM normal vols")
    quotes = fo.load_instructor_xlsx(f"{cfg.data_dir}/SOFRFuturesOptionsData.xlsx", cfg.valuation_date)
    quotes.to_csv(f"{TAB}/02_futures_option_quotes.csv", index=False)
    smiles = fo.invert_strikes(quotes, curve, cfg.valuation_date)
    smiles.to_csv(f"{TAB}/02_futures_option_strike_vols.csv", index=False)
    fut = fo.extract_atm(quotes, curve, cfg.valuation_date)
    fut.to_csv(f"{TAB}/02_futures_atm_vols.csv", index=False)
    sheets["futures_atm"] = fut

    # ------------------------------------------------------------------ Part III
    log("Part III: historical correlation and PCA")
    hist = load_history(cfg)
    dX = corr.daily_changes_bp(hist)
    C_hist, R_hist = corr.cov_corr(dX)
    B, E3, lam, Q = corr.truncated_loadings(R_hist, 3)
    R3 = corr.corr_from_loadings(E3)
    R3_unnorm = B @ B.T
    share = lam / lam.sum()
    pca_tab = pd.DataFrame(dict(PC=np.arange(1, 11), eigenvalue=lam[:10], share_pct=100 * share[:10],
                                cumulative_pct=100 * np.cumsum(share)[:10]))
    pca_diag = pd.DataFrame([dict(
        n_days=len(dX), sample_start=str(dX.index[0].date()), sample_end=str(dX.index[-1].date()),
        PC1_3_cum_pct=100 * share[:3].sum(),
        offdiag_rmse_R3_vs_hist=corr.offdiag_rmse(R3, R_hist),
        offdiag_rmse_unnormalised_B_vs_hist=corr.offdiag_rmse(R3_unnorm, R_hist),
        min_diag_BBt_before_norm=float(np.diag(R3_unnorm).min()),
        max_abs_diag_err_R3=corr.unit_diag_err(R3), min_eig_R3=corr.min_eig(R3),
        min_eig_hist=corr.min_eig(R_hist))])
    pca_tab.to_csv(f"{TAB}/03_pca_variance.csv", index=False)
    pca_diag.to_csv(f"{TAB}/03_pca_diagnostics.csv", index=False)
    plots.heat(R_hist, T, "Historical 60×60 forward correlation", f"{FIG}/04_hist_corr_heatmap.png")
    plots.pc_loadings(T, Q, lam, f"{FIG}/05_pc_loadings.png")
    plots.scree(lam, f"{FIG}/05b_scree.png")
    plots.heat(R3, T, "Rank-3 row-normalised correlation $R^{(3)}$", f"{FIG}/06_rank3_corr_heatmap.png")
    plots.heat(R3 - R_hist, T, "$R^{(3)} - R^{hist}$", f"{FIG}/06b_rank3_minus_hist.png", cmap="RdBu_r",
               vmin=-0.1, vmax=0.1, label="difference")
    lab = [f"{t:g}Y" for t in T]
    mats = {"hist_covariance_bp2": pd.DataFrame(C_hist, index=lab, columns=lab),
            "hist_correlation": pd.DataFrame(R_hist, index=lab, columns=lab),
            "rank3_correlation": pd.DataFrame(R3, index=lab, columns=lab),
            "eigenvectors_PC1_10": pd.DataFrame(Q[:, :10], index=lab, columns=[f"PC{k}" for k in range(1, 11)]),
            "rank3_loadings_E": pd.DataFrame(E3, index=lab, columns=["e1", "e2", "e3"])}
    for k, m in mats.items():
        m.to_csv(f"{TAB}/03_{k}.csv")
    sheets.update({"pca_variance": pca_tab, "pca_diagnostics": pca_diag})
    sheets.update({k: m.reset_index(names="forward") for k, m in mats.items()})

    # ------------------------------------------------------------------ Part IV
    log("Part IV: futures-only ABCD")
    fo_fit = cal.fit_futures_only(fut)
    gF = fo_fit["g"]
    prof = cal.d_profile(fut)
    tau_f = np.linspace(0, 2.5, 26)
    taylor = pd.DataFrame(dict(tau=tau_f, g_exact=g_abcd(tau_f, *gF), g_taylor1=g_taylor(tau_f, *gF, order=1),
                               g_taylor2=g_taylor(tau_f, *gF, order=2)))
    fut_res = fut[["contract", "T_exp", "T_reset", "fut_rate_pct", "atm_vol_bp"]].copy()
    fut_res["futonly_model_bp"] = fo_fit["model_bp"]
    fut_res["futonly_resid_bp"] = fo_fit["resid_bp"]
    abcd_tab = pd.DataFrame([dict(model="futures-only (q=1)", a=gF[0], b=gF[1], c=gF[2], d=gF[3],
                                  rmse_bp=fo_fit["rmse_bp"], a_plus_d=gF[0] + gF[3], b_minus_ac=gF[1] - gF[0] * gF[2],
                                  g_inf=gF[3])])
    prof.to_csv(f"{TAB}/04_d_profile.csv", index=False)
    taylor.to_csv(f"{TAB}/04_taylor_check.csv", index=False)
    plots.d_profile(prof, f"{FIG}/07b_d_profile.png")
    sheets.update({"abcd_futures_only": abcd_tab, "d_profile": prof, "taylor_check": taylor})
    log(f"  futures-only RMSE {fo_fit['rmse_bp']:.2f} bp, g = {np.round(gF, 4)}")

    # ------------------------------------------------------------------ Parts VI-VII
    log("Parts VI-VII: joint calibration")
    sw_df = rebonato.load_instructor_xlsx(f"{cfg.data_dir}/USDNvols.xlsx", cfg.valuation_date)
    sw = rebonato.SwaptionSet(sw_df, curve, cfg.ext_grid, cfg.horizon, cfg.tenor, cfg.delta)
    if sw.dropped:
        log(f"  dropped {len(sw.dropped)} swaptions not on the 6M grid: {sw.dropped[:6]}...")
    specs = [corr.RawPCA3(B, cfg.tenor), corr.DeformedPCA3(B, cfg.tenor), corr.Structured3F()]
    extra = {"Structured 3F": [(3.39, 0.92, 1.12, 1.87), (1.0, 3.0, 0.5, 10.0), (0.5, 10.0, 2.0, 1.0)],
             "Deformed PCA3": [(0.5, 0.5, 0.5, 0.5), (-0.5, 1.0, -0.5, 1.0)]}
    results = {}
    for sp in specs:
        t0 = time.time()
        results[sp.name] = cal.joint_calibrate(sp, fut, sw, cfg, gF, extra.get(sp.name, ()))
        log(f"  {sp.name}: {json.dumps({k: round(v, 3) for k, v in results[sp.name].stats.items() if 'rmse' in k})}"
            f" ({time.time() - t0:.0f}s)")
    stats = pd.DataFrame([r.stats for r in results.values()])
    stats.to_csv(f"{TAB}/07_joint_calibration_summary.csv", index=False)
    sheets["joint_summary"] = stats
    swtab = sw.frame()
    for n, r in results.items():
        swtab[f"{n} model_bp"] = r.sw_model_bp
        swtab[f"{n} resid_bp"] = r.sw_resid_bp
        fut_res[f"{n} model_bp"] = r.fut_model_bp
        fut_res[f"{n} resid_bp"] = r.fut_resid_bp
        tab, info = cal.identification_table(r)
        tab.to_csv(f"{TAB}/07_identification_{n.replace(' ', '_')}.csv", index=False)
        sheets[f"ident_{n}"[:31]] = tab
    swtab.to_csv(f"{TAB}/07_swaption_model_vs_market.csv", index=False)
    fut_res.to_csv(f"{TAB}/04_futures_residuals.csv", index=False)
    sheets.update({"swaptions": swtab, "futures_residuals": fut_res})

    # correlation checks + figures
    checks, cmats = [], {"Historical": R_hist}
    for n, r in results.items():
        Rm = corr.corr_from_loadings(r.E_ext[: len(T)])
        cmats[n] = Rm
        checks.append(dict(model=n, min_eig=corr.min_eig(Rm), psd=corr.is_psd(Rm),
                           max_abs_diag_err=corr.unit_diag_err(Rm),
                           offdiag_rmse_vs_hist=corr.offdiag_rmse(Rm, R_hist)))
    checks.insert(0, dict(model="Historical", min_eig=corr.min_eig(R_hist), psd=corr.is_psd(R_hist),
                          max_abs_diag_err=corr.unit_diag_err(R_hist), offdiag_rmse_vs_hist=0.0))
    checks = pd.DataFrame(checks)
    checks.to_csv(f"{TAB}/06_correlation_checks.csv", index=False)
    sheets["corr_checks"] = checks
    plots.heat_grid(cmats, T, f"{FIG}/12_model_corr_heatmaps.png", 0.0, 1.0, "Forward correlation: history vs calibrated models")

    # futures figure with smooth curves
    Tx = np.linspace(fut.T_exp.min(), fut.T_exp.max(), 120)
    Fx = np.interp(Tx, fut.T_exp, fut.fut_rate_pct / 100)
    gap = float(np.median(fut.T_reset - fut.T_exp))
    curves = {"Futures-only ABCD (q=1)": (Tx, 1e4 * futures_option_model_vol(Fx, Tx, Tx + gap, gF, ConstQ()))}
    for n, r in results.items():
        curves[f"Joint ABCD+q + {n}"] = (Tx, 1e4 * futures_option_model_vol(Fx, Tx, Tx + gap, r.g, r.q))
    plots.futures_fit(fut, curves, f"{FIG}/02_futures_atm_fit.png")
    plots.residual_bars(fut, {"Futures-only": fo_fit["resid_bp"], **{n: r.fut_resid_bp for n, r in results.items()}},
                        f"{FIG}/03_futures_residuals.png")
    Tl = np.linspace(0, 40, 401)
    plots.vol_extrap({"Futures-only g(τ)": (Tl, 100 * g_abcd(Tl, *gF)),
                      **{f"Joint {n}: g(τ)": (Tl, 100 * g_abcd(Tl, *r.g)) for n, r in results.items()}},
                     fut.T_reset.max(), f"{FIG}/07_abcd_extrapolation.png", "g(τ) (% lognormal vol)",
                     "ABCD extrapolation to 40Y")
    Tq = np.linspace(0, 30, 301)
    plots.vol_extrap({"Futures-only q·g": (Tq, 100 * g_abcd(Tq, *gF)),
                      **{f"Joint {n}: q(T)g(T)": (Tq, 100 * r.q(Tq) * g_abcd(Tq, *r.g)) for n, r in results.items()}},
                     fut.T_reset.max(), f"{FIG}/07c_vol_norm_qg.png", "q(T) g(T) (% relative vol)",
                     "Instantaneous forward vol at t=0: q(T)·g(T)")
    long_sw = swtab.rename(columns={"tenor": "tenor"})
    plots.swaption_heat(long_sw, "mkt_bp", "Market ATM normal swaption vols (bp)", f"{FIG}/08_swaption_market.png")
    for n in results:
        k = n.replace(" ", "_")
        plots.swaption_heat(long_sw, f"{n} model_bp", f"{n}: Rebonato model vols (bp)", f"{FIG}/09_swaption_model_{k}.png")
        plots.swaption_heat(long_sw, f"{n} resid_bp", f"{n}: model − market (bp)", f"{FIG}/10_swaption_resid_{k}.png",
                            cmap="RdBu_r", center=True, label="bp")
    plots.q_plot(results, f"{FIG}/11_q_of_T.png")
    qtab = pd.DataFrame({"T": Tq, **{n: r.q(Tq) for n, r in results.items()}})
    gtab = pd.DataFrame({"tau": Tl, "futures_only": g_abcd(Tl, *gF), **{n: g_abcd(Tl, *r.g) for n, r in results.items()}})
    qtab.to_csv(f"{TAB}/07_q_of_T.csv", index=False)
    gtab.to_csv(f"{TAB}/07_g_of_tau.csv", index=False)

    # ------------------------------------------------------------------ Part VIII
    ranked = stats.sort_values("swaption_rmse_inside_bp").model.tolist()
    top2 = ranked[:2]
    log(f"Part VIII: Monte Carlo for {top2} (ranked by inside-domain swaption RMSE)")
    inside_sw = [s for s in sw.items if s.inside]
    P0N = float(P0[-1])
    mkt_in = np.array([s.mkt_bp for s in inside_sw])
    cmp = pd.DataFrame(dict(Swaption=[s.label for s in inside_sw], Market=mkt_in))
    conv_rows = []
    for k, n in enumerate(top2):
        r = results[n]
        E = r.E_ext[: len(T)]
        rb = 1e4 * sw.vols(r.g, r.q, r.E_ext)[sw.inside]
        t0 = time.time()
        v, se = mc.run_mc(L0, T, cfg.delta, P0, r.g, r.q, E, inside_sw, cfg.mc_dt, cfg.mc_paths, cfg.mc_seed)
        log(f"  {n}: base MC {time.time() - t0:.0f}s")
        cmp[f"Rebonato {n}"] = rb
        cmp[f"MC {n}"] = 1e4 * v
        cmp[f"MC {n} 2se"] = 2e4 * se
        cmp[f"MC−Reb {n}"] = 1e4 * v - rb
        # time-step test (same Sobol scramble)
        hs = [0.5, 0.25] if cfg.mc_fast else [0.5, 0.25, 0.125]
        for h in hs:   # common random numbers: all dt share Brownian paths drawn on the finest grid
            vv, _ = mc.run_mc(L0, T, cfg.delta, P0, r.g, r.q, E, inside_sw, h, cfg.mc_paths, cfg.mc_seed,
                              base_dt=min(hs))
            conv_rows.append(dict(model=n, test="dt", dt=h, n_paths=cfg.mc_paths, seed=cfg.mc_seed,
                                  rmse_vs_market_bp=cal.rmse(1e4 * vv - mkt_in), vols=1e4 * vv,
                                  rmse_vs_rebonato_bp=cal.rmse(1e4 * vv - rb), mean_vol_bp=1e4 * vv.mean()))
        # path-count test
        for npth in ([2 ** 10, 2 ** 11, 2 ** 12] if cfg.mc_fast else [2 ** 11, 2 ** 12, 2 ** 13, 2 ** 14, 2 ** 15]):
            vv, ss = mc.run_mc(L0, T, cfg.delta, P0, r.g, r.q, E, inside_sw, cfg.mc_dt, npth, cfg.mc_seed)
            conv_rows.append(dict(model=n, test="paths", dt=cfg.mc_dt, n_paths=npth, seed=cfg.mc_seed,
                                  rmse_vs_market_bp=cal.rmse(1e4 * vv - mkt_in), mean_se_bp=1e4 * ss.mean(),
                                  rmse_vs_rebonato_bp=cal.rmse(1e4 * vv - rb), mean_vol_bp=1e4 * vv.mean()))
        # scramble (seed) test
        sv = []
        for sd in range(cfg.mc_scrambles):
            vv, _ = mc.run_mc(L0, T, cfg.delta, P0, r.g, r.q, E, inside_sw, cfg.mc_dt, cfg.mc_paths, 1000 + sd)
            sv.append(1e4 * vv)
            conv_rows.append(dict(model=n, test="seed", dt=cfg.mc_dt, n_paths=cfg.mc_paths, seed=1000 + sd,
                                  rmse_vs_market_bp=cal.rmse(1e4 * vv - mkt_in),
                                  rmse_vs_rebonato_bp=cal.rmse(1e4 * vv - rb), mean_vol_bp=1e4 * vv.mean()))
        cmp[f"MC {n} scramble sd"] = np.std(sv, axis=0, ddof=1)
    conv = pd.DataFrame(conv_rows)
    # time-step error measured against the finest-dt run on the same Brownian paths
    fine = {m: g_.loc[g_.dt.idxmin(), "vols"] for m, g_ in conv[conv.test == "dt"].groupby("model")}
    conv["max_abs_diff_vs_finest_dt_bp"] = [np.max(np.abs(v - fine[m])) if t == "dt" else np.nan
                                            for m, t, v in zip(conv.model, conv.test, conv.get("vols"))]
    conv = conv.drop(columns=["vols"])
    mc_sum = pd.DataFrame([dict(model=n, rebonato_rmse_bp=cal.rmse(cmp[f"Rebonato {n}"] - cmp.Market),
                                mc_rmse_bp=cal.rmse(cmp[f"MC {n}"] - cmp.Market),
                                mean_mc_minus_reb_bp=cmp[f"MC−Reb {n}"].mean(),
                                max_abs_mc_minus_reb_bp=cmp[f"MC−Reb {n}"].abs().max(),
                                mean_2se_bp=cmp[f"MC {n} 2se"].mean()) for n in top2])
    cmp.to_csv(f"{TAB}/08_mc_vs_rebonato.csv", index=False)
    A, Bm = top2
    req = pd.DataFrame({"Swaption": cmp.Swaption, "Market": cmp.Market,
                        f"Rebonato (A: {A})": cmp[f"Rebonato {A}"], f"Rebonato (B: {Bm})": cmp[f"Rebonato {Bm}"],
                        f"MC Model A ({A})": cmp[f"MC {A}"], f"MC Model B ({Bm})": cmp[f"MC {Bm}"]}).round(2)
    req.to_csv(f"{TAB}/08_required_mc_table.csv", index=False)
    sheets["required_mc_table"] = req
    conv.to_csv(f"{TAB}/08_mc_convergence.csv", index=False)
    mc_sum.to_csv(f"{TAB}/08_mc_summary.csv", index=False)
    plots.mc_compare(cmp, top2, f"{FIG}/13_rebonato_vs_mc.png")
    plots.mc_convergence(conv, f"{FIG}/14_mc_convergence.png")
    sheets.update({"mc_vs_rebonato": cmp, "mc_convergence": conv, "mc_summary": mc_sum})

    # ------------------------------------------------------------------ Part IX
    log("Part IX: long-end diagnostics")
    shares, pairs, lvol = longend.compare(T, C_hist, R_hist, L0, results, cfg.longend_start)
    shares.to_csv(f"{TAB}/09_longend_eigen_shares.csv", index=False)
    pairs.to_csv(f"{TAB}/09_longend_pair_corr.csv", index=False)
    lvol.to_csv(f"{TAB}/09_longend_abs_vol.csv", index=False)
    plots.eigen_shares(shares, f"{FIG}/15_longend_eigen_shares.png")
    plots.longend_vol(lvol, f"{FIG}/16_longend_abs_vol.png")
    sheets.update({"longend_shares": shares, "longend_pairs": pairs, "longend_vol": lvol})

    # ------------------------------------------------------------------ outputs
    with pd.ExcelWriter(f"{cfg.out_dir}/calibration_summary.xlsx") as xw:
        meta = pd.DataFrame([dict(valuation_date=str(cfg.valuation_date), data="instructor package",
                                  mc_paths=cfg.mc_paths, mc_dt=cfg.mc_dt, lambda_q=cfg.lambda_q,
                                  w_fut=cfg.w_fut, w_swpt=cfg.w_swpt, fit_domain=cfg.swaption_fit_domain,
                                  dropped_swaptions=", ".join(sw.dropped), run_at=time.strftime("%Y-%m-%d %H:%M"))])
        meta.to_excel(xw, sheet_name="run_info", index=False)
        for name, df in sheets.items():
            df.to_excel(xw, sheet_name=name[:31], index=False)
    log("done -> output/")
    return dict(stats=stats, mc=mc_sum, shares=shares, pairs=pairs, checks=checks)


if __name__ == "__main__":
    main()
