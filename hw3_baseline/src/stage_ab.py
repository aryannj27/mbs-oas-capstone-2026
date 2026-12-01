"""Stages A and B: quarterly initial forwards (120 to 30Y, 200 to 50Y), reconciliation, correlation and
volatility re-fit on the quarterly grid, 30Y splice and maturity-roll checks."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from lmm_6m_baseline.src import correlation as corr, rebonato

from . import lmm_spot, qcurve, qmodel
from .context import OUT, CFG_DIR, Context
from .plotting import C, plt, save

DELTA_6M_BASELINE = 360.0 / 730.5          # HW2 / instructor 6M accrual (lmm_6m_baseline/src/config.py)


class NodeCurveAdapter:
    """Exposes the two methods the instructor's SofrSwapPricer uses (discount, simple_forward) for a curve
    rebuilt ONLY from the quarterly LMM nodes (log-linear DF interpolation between nodes)."""

    def __init__(self, node: qcurve.NodeCurve):
        self.node = node

    def discount(self, t):
        return float(self.node.df(np.array([float(t)]))[0])

    def simple_forward(self, t0, t1, alpha):
        return (self.discount(t0) / self.discount(t1) - 1.0) / alpha


def _hw2_six_month_model(ctx: Context):
    """HW2 baseline (60 x 6M forwards, nearest-row Deformed PCA3, instructor delta), recalibrated live."""
    sw6 = rebonato.SwaptionSet(ctx.market.sw_df, ctx.prod, np.arange(121) * 0.5, 30.0, 0.5, DELTA_6M_BASELINE)
    spec6 = corr.DeformedPCA3(ctx.B_hist, 0.5)
    m6, r6 = qmodel.calibrate(ctx.market, sw6, spec6, ctx.cfg)
    return sw6, m6, r6


def run_stage_a(ctx: Context) -> dict:
    cfg = ctx.cfg
    out = OUT / "A"
    out.mkdir(parents=True, exist_ok=True)
    gridA = np.arange(121) * cfg.tenor                      # 120 quarterly forwards to 30Y
    L, P, d = qcurve.forwards_from_curve(ctx.prod, gridA, cfg.accrual_scale)

    # ---- A1 curve recovery
    Pr = qcurve.rebuild_dfs(L, d)
    a1 = pd.DataFrame(dict(test="A1", T=gridA, P_sofr=P, P_rebuilt=Pr, abs_err=Pr - P, rel_err=Pr / P - 1.0))
    # ---- A2 two quarters reproduce six months (each delta on its own convention)
    g6 = np.arange(61) * 0.5
    P6 = ctx.prod.df(g6)
    L6 = (P6[:-1] / P6[1:] - 1.0) / DELTA_6M_BASELINE
    lhs = 1.0 + DELTA_6M_BASELINE * L6
    rhs = (1.0 + d[0::2] * L[0::2]) * (1.0 + d[1::2] * L[1::2])
    a2 = pd.DataFrame(dict(test="A2", T=g6[:-1], L6m=L6, L3m_a=L[0::2], L3m_b=L[1::2], growth_6m=lhs,
                           growth_two_quarters=rhs, abs_err=rhs - lhs, rel_err=rhs / lhs - 1.0))
    naive = 0.5 * (L[0::2] + L[1::2])      # "split equally" construction for Q1 (what NOT to do), diagnostic only
    rec = pd.concat([a1, a2], ignore_index=True)
    rec.to_csv(out / "A_reconciliation.csv", index=False)

    # ---- instrument repricing: production curve (unchanged) and the curve rebuilt from the quarterly nodes
    swp = ctx.prod.swap_repricing()
    # node curve rebuilt from the quarterly forwards; the 50Y node set is used so that the 30Y swap's last
    # payment (30.02Y) is interpolated, not clamped (nodes <= 30Y are identical to the 120-forward set)
    L200, _, d200 = qcurve.forwards_from_curve(ctx.ext, ctx.grid, cfg.accrual_scale)
    node = NodeCurveAdapter(qcurve.NodeCurve(ctx.grid, qcurve.rebuild_dfs(L200, d200)))
    swn = pd.DataFrame(ctx.prod._drv._swap_fit_rows(ctx.prod.snapshot, node))
    rep = swp[["tenor", "maturity_years_act365f", "market_rate", "model_par_rate", "error_bp_model_minus_market"]].copy()
    rep.columns = ["tenor", "T", "market_rate", "par_rate_production", "err_bp_production"]
    rep["par_rate_quarterly_nodes"] = swn["model_par_rate"].values
    rep["err_bp_quarterly_nodes"] = swn["error_bp_model_minus_market"].values
    rep["nodes_minus_production_bp"] = rep.err_bp_quarterly_nodes - rep.err_bp_production
    fut = ctx.prod.futures_repricing()
    rep.to_csv(out / "A_instrument_repricing.csv", index=False)

    # ---- correlation on the 120-forward grid
    E = ctx.model.E(gridA[:-1])
    R = E @ E.T
    corr_chk = dict(n=len(E), max_asym=float(np.max(np.abs(R - R.T))), max_unit_diag_err=float(np.max(np.abs(np.diag(R) - 1))),
                    min_eig=float(np.linalg.eigvalsh(R).min()), rank=int(np.linalg.matrix_rank(R, tol=1e-10)))

    # ---- A4 volatility: HW2 parameters on the quarterly grid vs recalibration (same observed quotes)
    sw6, m6, r6 = _hw2_six_month_model(ctx)
    hw2_on_q = qmodel.VolModel(m6.g, m6.q, m6.eta, ctx.spec)
    swq = ctx.sw
    v_hw2_q = qmodel.model_swaption_vols_bp(hw2_on_q, swq)
    v_recal = qmodel.model_swaption_vols_bp(ctx.model, swq)
    lab6 = [s.label for s in sw6.items]
    v6 = dict(zip(lab6, r6.sw_model_bp))
    vt = pd.DataFrame(dict(label=[s.label for s in swq.items], Te=[s.Te for s in swq.items], tenor=[s.tenor for s in swq.items],
                           market_bp=swq.mkt_bp, hw2_6m_model_bp=[v6.get(s.label, np.nan) for s in swq.items],
                           hw2_params_quarterly_bp=v_hw2_q, recalibrated_quarterly_bp=v_recal))
    vt["err_hw2_params_quarterly_bp"] = vt.hw2_params_quarterly_bp - vt.market_bp
    vt["err_recalibrated_bp"] = vt.recalibrated_quarterly_bp - vt.market_bp
    vt.to_csv(out / "A_swaption_vols.csv", index=False)
    rm = lambda x: float(np.sqrt(np.nanmean(np.asarray(x) ** 2)))
    from lmm_6m_baseline.src.vol import futures_option_model_vol
    from lmm_6m_baseline.src import calibration as cal
    F, Te, Ts, mf = cal._fut_arrays(ctx.market.fut)
    fut_hw2 = 1e4 * futures_option_model_vol(F, Te, Ts, m6.g, m6.q) - mf
    vsum = pd.DataFrame([
        dict(model="HW2 6M baseline (60 fwds, own grid)", swaption_rmse_bp=r6.stats["swaption_rmse_all_bp"],
             futures_rmse_bp=r6.stats["futures_rmse_bp"], n_swaptions=len(sw6.items), params_at_bound=r6.stats["params_at_bound"]),
        dict(model="HW2 parameters on quarterly grid (no refit)", swaption_rmse_bp=rm(vt.err_hw2_params_quarterly_bp),
             futures_rmse_bp=rm(fut_hw2), n_swaptions=len(swq.items), params_at_bound=""),
        dict(model="Recalibrated quarterly (base model)", swaption_rmse_bp=ctx.cal_result.stats["swaption_rmse_all_bp"],
             futures_rmse_bp=ctx.cal_result.stats["futures_rmse_bp"], n_swaptions=len(swq.items),
             params_at_bound=ctx.cal_result.stats["params_at_bound"]),
    ])
    vsum.to_csv(out / "A_vol_fit_summary.csv", index=False)
    pp = pd.DataFrame({"HW2_6M": pd.Series(m6.params()), "quarterly_recalibrated": pd.Series(ctx.model.params())})
    pp.to_csv(out / "A_vol_parameters.csv")
    qmodel.save_model(ctx.model, CFG_DIR / "lmm_base_params.csv",
                      dict(swaption_rmse_bp=ctx.cal_result.stats["swaption_rmse_all_bp"],
                           futures_rmse_bp=ctx.cal_result.stats["futures_rmse_bp"]))

    # ---- figure
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].step(g6[:-1], 100 * L6, where="post", color=C[4], lw=1.2,
               label="6M baseline $L_{6M}$ (60 fwds, $\\delta$=360/730.5)")
    ax[0].step(gridA[:-1], 100 * L, where="post", color=C[0], lw=1.2, label="quarterly $L_i(0)$ (120 fwds, ACT/360)")
    ax[0].set(xlabel="forward start $T_i$ (years)", ylabel="simple forward rate (%)", title="Initial forwards, 0-30Y")
    ax[0].legend(fontsize=7)
    ax[1].semilogy(gridA, np.maximum(np.abs(a1.abs_err.values), 1e-18), ".", color=C[0], ms=3, label="A1 |P rebuilt - P|")
    ax[1].semilogy(g6[1:], np.maximum(np.abs(a2.abs_err.values), 1e-18), "x", color=C[1], ms=4, label="A2 |two quarters - 6M|")
    ax[1].set(xlabel="maturity (years)", ylabel="absolute error (exact 0 plotted at 1e-18)", title="A1/A2 reconciliation errors")
    ax[1].legend(fontsize=7)
    save(fig, out / "A_initial_forwards.png")

    summary = dict(
        A1_max_abs=float(np.max(np.abs(a1.abs_err))), A1_max_rel=float(np.max(np.abs(a1.rel_err))),
        A2_max_abs=float(np.max(np.abs(a2.abs_err))), A2_max_rel=float(np.max(np.abs(a2.rel_err))),
        naive_split_max_bp=float(1e4 * np.max(np.abs(naive - L6))),
        swaps_prod_max_bp=float(rep.err_bp_production.abs().max()),
        swaps_nodes_max_bp=float(rep.err_bp_quarterly_nodes.abs().max()),
        swaps_nodes_vs_prod_max_bp=float(rep.nodes_minus_production_bp.abs().max()),
        futures_prod_max_bp=float(np.max(np.abs(fut.filter(like="error").values))) if len(fut) else np.nan,
        **{f"corr120_{k}": v for k, v in corr_chk.items()},
        vol_rmse_hw2_on_q=rm(vt.err_hw2_params_quarterly_bp), vol_rmse_recal=ctx.cal_result.stats["swaption_rmse_all_bp"],
    )
    pd.Series(summary).to_csv(out / "A_summary.csv", header=["value"])
    import shutil
    shutil.copy(Path(__file__).with_name("ai_log_a.txt"), out / "A_ai_log.txt")
    return summary


def run_stage_b(ctx: Context) -> dict:
    cfg = ctx.cfg
    out = OUT / "B"
    out.mkdir(parents=True, exist_ok=True)
    ext, grid = ctx.ext, ctx.grid
    L, P, d = qcurve.forwards_from_curve(ext, grid, cfg.accrual_scale)
    assert len(L) == cfg.n_fwd == 200 and np.all(np.isfinite(P)) and np.all(P > 0) and np.all(np.diff(P) < 0)

    # ---- B1 splice at 30Y
    eps = 1e-6
    lp_left = float(np.log(ctx.prod.df(np.array([30.0]))[0]))
    x = 0.0
    lp_right = ext.logP30 - ext.f30 * x - ext.df30 * ext.kappa * (x - ext.kappa * (1 - np.exp(-x / ext.kappa)))
    f_left = float(ext.inst_forward(np.array([30.0 - 0.01]), h=1e-4)[0])
    f_right = float(ext.inst_forward(np.array([30.0 + 0.01]), h=1e-4)[0])
    i30 = int(round(30 / cfg.tenor))
    E = ctx.model.E(grid[:-1])
    R = E @ E.T
    sig = ctx.model.q(grid[:-1])
    b1 = pd.DataFrame([
        dict(check="P(0,30) production side", value=np.exp(lp_left)),
        dict(check="P(0,30) extrapolation side (x=0)", value=np.exp(lp_right)),
        dict(check="P(0,30) difference", value=np.exp(lp_left) - np.exp(lp_right)),
        dict(check="P(0,30+1e-6) - P(0,30)", value=float(ext.df(np.array([30 + eps]))[0] - np.exp(lp_left))),
        dict(check="inst. forward f(29.99) (%)", value=100 * f_left),
        dict(check="inst. forward f(30.01) (%)", value=100 * f_right),
        dict(check="f30 (%) / f'30 (%/yr) / flat level f_inf (%)", value=f"{100*ext.f30:.6f} / {100*ext.df30:.3e} / {100*ext.f_inf:.6f}"),
        dict(check="quarterly L(29.5) L(29.75) L(30) L(30.25) (%)", value=" ".join(f"{100*v:.5f}" for v in L[i30-2:i30+2])),
        dict(check="max |2nd diff of quarterly L| near 30Y (bp)", value=float(1e4 * np.max(np.abs(np.diff(L[i30-4:i30+4], 2))))),
        dict(check="max |2nd diff of quarterly L| 20-29Y (bp, reference)", value=float(1e4 * np.max(np.abs(np.diff(L[80:116], 2))))),
        dict(check="max |E_i - E_{i-1}| across 30Y (loading rows)", value=float(np.max(np.abs(E[i30] - E[i30 - 1])))),
        dict(check="max |E_i - E_{i-1}| anywhere 0-50Y", value=float(np.max(np.abs(np.diff(E, axis=0))))),
        dict(check="q(T) at 29.75 / 30 / 40 / 49.75", value=" ".join(f"{v:.5f}" for v in ctx.model.q(np.array([29.75, 30, 40, 49.75])))),
        dict(check="corr(200): max asym / unit-diag err / min eig", value=f"{np.max(np.abs(R-R.T)):.2e} / {np.max(np.abs(np.diag(R)-1)):.2e} / {np.linalg.eigvalsh(R).min():.2e}"),
        dict(check="all 200 initial forwards finite and positive", value=bool(np.all(np.isfinite(L)) and np.all(L > 0))),
    ])
    b1.to_csv(out / "B_splice.csv", index=False)

    # ---- B2 maturity rolls on a tiny deterministic (zero-vol) simulation
    st = ctx.setup(vol_scale=0.0)
    Z = np.zeros((1, 2 * 60, 3))
    res = lmm_spot.simulate(st, Z, 60, sub=1, snap_times=(0.0, 1.0, 5.0))
    rows = []
    for t in (0.0, 1.0, 5.0):
        Ls, k, stub = res.snapshots[t]
        live = np.where(grid[:-1] > t + 1e-12)[0]
        P30 = float(lmm_spot.path_df(res.snapshots[t], st.delta, i30)[0])
        P50 = float(lmm_spot.path_df(res.snapshots[t], st.delta, len(grid) - 1)[0])
        Pt = ext.df(np.array([t]))[0] if t > 0 else 1.0
        rows.append(dict(t=t, n_live_forwards=len(live), first_live_reset=grid[live[0]], last_live_reset=grid[live[-1]],
                         last_maturity=grid[-1], reset_forwards_dropped=int(len(grid) - 1 - len(live)),
                         P_t_30=P30, P0_30_over_P0_t=float(ext.df(np.array([30.0]))[0] / Pt),
                         P_t_50=P50, P0_50_over_P0_t=float(ext.df(np.array([50.0]))[0] / Pt)))
    b2 = pd.DataFrame(rows)
    b2["P_t_30_finite"] = np.isfinite(b2.P_t_30)
    b2.to_csv(out / "B_roll_check.csv", index=False)

    # ---- figure
    Tf = np.linspace(0.01, 50, 2000)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].axvspan(30, 50, color=C[1], alpha=0.08, label="unobserved: extrapolation assumption")
    ax[0].plot(Tf, 100 * ext.inst_forward(Tf), color=C[4], lw=1, label="instantaneous forward $f(0,T)$")
    ax[0].step(grid[:-1], 100 * L, where="post", color=C[0], lw=1.1, label="quarterly $L_i(0)$ (200)")
    ax[0].axvline(30, color="k", lw=0.6, ls="--")
    ax[0].set(xlabel="maturity / forward start (years)", ylabel="rate (%)", title="Initial curve to 50Y, splice at 30Y")
    ax[0].legend(fontsize=7, loc="lower left")
    for j in range(3):
        ax[1].plot(grid[:-1], E[:, j], color=C[j], label=f"factor {j+1} loading $e_{{i,{j+1}}}$")
    ax[1].plot(grid[:-1], ctx.model.q(grid[:-1]), color=C[4], ls=":", label="$q(T_i)$")
    ax[1].axvspan(30, 50, color=C[1], alpha=0.08)
    ax[1].axvline(30, color="k", lw=0.6, ls="--")
    ax[1].set(xlabel="forward start $T_i$ (years)", ylabel="loading / multiplier", title="Factor-loading and vol tail (model assumption)")
    ax[1].legend(fontsize=7)
    save(fig, out / "B_long_end.png")

    rule = (
        "30-50Y extrapolation rule (assumption, not market data)\n"
        f"For T <= {cfg.liquid_horizon:g}Y: P(0,T) = production SOFR/OIS curve (unchanged).\n"
        f"For T > 30Y: f(0,T) = f30 + f'30 * kappa * (1 - exp(-(T-30)/kappa)),  kappa = {cfg.tail_kappa:g}Y,\n"
        "  f30, f'30 = one-sided (left) instantaneous forward level and slope of the production curve at 30Y;\n"
        "  log P(0,T) = log P(0,30) - f30 (T-30) - f'30 kappa [ (T-30) - kappa (1 - exp(-(T-30)/kappa)) ].\n"
        f"  Measured: f30 = {100*ext.f30:.5f}%, f'30 = {100*ext.df30:.3e} %/yr, flat level = {100*ext.f_inf:.5f}%.\n"
        "Continuity: P(0,T) and f(0,T) are continuous at 30Y by construction; f' is continuous too.\n"
        "Vol/correlation tail: q(T) flat beyond the last knot (30Y); historical PCA loading rows held at their\n"
        "  29.5Y value beyond 29.5Y, then deformed and row-normalised (unit diagonal, PSD).\n"
        "Simulation: forwards are labelled by absolute reset date T_i = i/4, i = 0..199; reset forwards are frozen\n"
        "  and dropped; the 50Y horizon is NOT replenished.\n")
    (out / "B_extrapolation_rule.txt").write_text(rule)
    (CFG_DIR / "extrapolation_rule.txt").write_text(rule)
    return dict(P30_diff=float(np.exp(lp_left) - np.exp(lp_right)), f_left=f_left, f_right=f_right,
                roll=b2.to_dict("records"))
