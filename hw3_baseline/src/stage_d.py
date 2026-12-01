"""Stage D: the annuity laboratory (D0-D12). Fixed-cash-flow, fully amortising annuity as the LMM control."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from . import cashflows, lmm_spot, qcurve
from .context import OUT, Context
from .plotting import C, plt, save
from .risk_curve import RiskSystem


def pv_analytic(cf, t, curve, s=0.0):
    return float(np.sum(cf * curve.df(t) * np.exp(-s * t)))


def annuity_mc(ctx: Context, curve, n_pairs, seed, sub=1, vol_scale=1.0, keep_D=False):
    """Per-path PVs of the fixed annuity (plus, minus) on the LMM initialised from `curve`."""
    sched = cashflows.annuity_schedule(100.0, ctx.cfg.note_rate, ctx.cfg.investor_coupon, ctx.cfg.n_months)
    st = lmm_spot.make_setup(curve.df, ctx.grid, ctx.cfg.accrual_scale, ctx.model, vol_scale)
    fn = (lambda r: dict(V=r.D[:, 1:] @ sched.cf, D=r.D)) if keep_D else (lambda r: dict(V=r.D[:, 1:] @ sched.cf))
    out, sums = lmm_spot.collect(st, n_pairs, seed, ctx.cfg.n_months, fn, ctx.cfg.batch_pairs, sub,
                                 accrual_scale=ctx.cfg.accrual_scale)
    return out, sums


def run_stage_d(ctx: Context, n_final=None) -> pd.DataFrame:
    cfg = ctx.cfg
    out_dir = OUT / "D"
    out_dir.mkdir(parents=True, exist_ok=True)
    n_final = n_final or cfg.n_pairs_final
    rows = []

    def add(test, analytic, mc, se, status, note=""):
        diff = (mc - analytic) if (analytic is not None and mc is not None) else np.nan
        z = diff / se if (se is not None and se > 0 and np.isfinite(diff)) else np.nan
        rows.append(dict(test=test, analytic=analytic, mc=mc, difference=diff, pair_se=se, z=z, status=status, note=note))

    # ---------------------------------------------------------------- D0/D1 schedule
    sch = cashflows.annuity_schedule(100.0, cfg.note_rate, cfg.investor_coupon, cfg.n_months)
    t, cf = sch.t, sch.cf
    A = cashflows.level_payment(100.0, cfg.note_rate, cfg.n_months)
    tab = pd.DataFrame(dict(month=np.arange(1, cfg.n_months + 1), t=t, bal_begin=sch.bal_begin, sched_prin=sch.sched_prin,
                            interest_6pct=sch.interest, cash_flow=cf, bal_end=sch.bal_end,
                            borrower_payment=A))
    tab.to_csv(out_dir / "D0_annuity_schedule.csv", index=False)
    b360 = float(sch.bal_end[-1])
    sum_sp = float(sch.sched_prin.sum())
    bal_chg = float(np.max(np.abs((sch.bal_begin - sch.bal_end) - sch.sched_prin)))
    ok = abs(b360) < 1e-9 and abs(sum_sp - 100) < 1e-9 and bal_chg < 1e-12
    add("D0 level payment A = 100u/(1-(1+u)^-360), u=0.0725/12", None, None, None, "INFO", f"A = {A:.10f}; CF1..3 = {cf[:3].round(6).tolist()}; CF358..360 = {cf[-3:].round(6).tolist()}")
    add("D1 principal conservation", None, None, None, "PASS" if ok else "FLAG",
        f"B_360 = {b360:.2e}; sum SP - 100 = {sum_sp-100:.2e}; max |(B_m-1 - B_m) - SP_m| = {bal_chg:.1e}")

    # ---------------------------------------------------------------- D2 analytic
    ext = ctx.ext
    node = ctx.node_curve()
    V_exact = pv_analytic(cf, t, ext)
    V_node = pv_analytic(cf, t, node)
    add("D2 V_exact(0) on production SOFR/OIS curve", V_exact, None, None, "REF", "analytic, no MC")
    add("D2b same, quarterly-node log-linear curve (what the LMM discount account reproduces)", V_exact, V_node, None, "INFO",
        "difference = interpolation of P(0,t_m) between quarterly nodes vs production spline")

    # ---------------------------------------------------------------- D3/D4 zero vol
    st0 = ctx.setup(vol_scale=0.0)
    r0 = lmm_spot.simulate(st0, np.zeros((1, 2 * cfg.n_months, 3)), cfg.n_months, accrual_scale=cfg.accrual_scale)
    D0p = r0.D[0]
    V0 = float(D0p[1:] @ cf)
    add("D3 zero-vol single path vs V_exact (production)", V_exact, V0, None, "PASS" if abs(V0 - V_exact) < 1e-3 else "FLAG",
        "residual = node interpolation (D2b)")
    add("D3 zero-vol single path vs node-curve analytic", V_node, V0, None, "PASS" if abs(V0 - V_node) < 1e-10 else "FLAG", "exact identity")
    d4 = []
    for m in (1, 2, 3, 4, 6, 12, 13, 60, 121, 240, 359, 360):
        d4.append(dict(month=m, t=m / 12, D_zero_vol=D0p[m], mma_B_t=1 / D0p[m], P0_production=float(ext.df(np.array([m / 12]))[0]),
                       P0_node=float(node.df(np.array([m / 12]))[0])))
    d4 = pd.DataFrame(d4)
    d4["D_minus_P0_production"] = d4.D_zero_vol - d4.P0_production
    d4["D_minus_P0_node"] = d4.D_zero_vol - d4.P0_node
    d4.to_csv(out_dir / "D4_discount_account.csv", index=False)
    add("D4 max |D(0,t_m) - P_node(0,t_m)|, zero vol, all printed dates", 0.0, float(d4.D_minus_P0_node.abs().max()), None,
        "PASS" if d4.D_minus_P0_node.abs().max() < 1e-14 else "FLAG",
        f"vs production curve max {d4.D_minus_P0_production.abs().max():.1e} (between-node interpolation)")

    # ---------------------------------------------------------------- D5/D6/D7 stochastic
    out, sums = annuity_mc(ctx, ext, n_final, cfg.seed)
    Vp, Vm = out["V"]
    m, se, _ = lmm_spot.pair_stats(Vp, Vm)
    z = (m - V_exact) / se
    add(f"D5 full MC annuity, {n_final} pairs", V_exact, m, se, "PASS" if abs(z) < 3 else "FLAG", f"z vs node-curve value {(m-V_node)/se:+.2f}")
    plain = lmm_spot.collect_plain(ctx.setup(), 2 * n_final, cfg.seed, cfg.n_months, lambda r: dict(V=r.D[:, 1:] @ cf),
                                   accrual_scale=cfg.accrual_scale)["V"]
    mp, sp_ = float(plain.mean()), float(plain.std(ddof=1) / np.sqrt(len(plain)))
    add(f"D6 plain estimator, {2*n_final} independent paths", V_exact, mp, sp_, "PASS" if abs((mp - V_exact) / sp_) < 3 else "FLAG",
        f"antithetic SE {se:.4f} vs plain SE {sp_:.4f} at equal path count: variance ratio {(sp_/se)**2:.1f}x")
    pc = []
    for K in (128, 512, n_final):
        mk, sk, _ = lmm_spot.pair_stats(Vp[:K], Vm[:K])
        pc.append(dict(pairs=K, paths=2 * K, price=mk, error=mk - V_exact, pair_se=sk, z=(mk - V_exact) / sk))
        add(f"D7 {K} pairs ({2*K} paths)", V_exact, mk, sk, "PASS" if abs((mk - V_exact) / sk) < 3 else "FLAG")
    pc = pd.DataFrame(pc)
    pc["se_ratio_vs_prev"] = pc.pair_se / pc.pair_se.shift(1)
    pc.to_csv(out_dir / "D7_path_count.csv", index=False)

    # ---------------------------------------------------------------- D8 reproducibility and seeds
    out_r, sums_r = annuity_mc(ctx, ext, n_final, cfg.seed)
    ident = bool(np.array_equal(out_r["V"][0], Vp) and np.array_equal(out_r["V"][1], Vm) and sums_r == sums)
    add(f"D8 rerun seed {cfg.seed}", m, lmm_spot.pair_stats(*out_r["V"])[0], None, "PASS" if ident else "FLAG",
        f"bitwise identical={ident}; checksums {sums[0]}...")
    seed_rows = [dict(seed=cfg.seed, price=m, error=m - V_exact, pair_se=se, z=z)]
    for sd in (1, 2):
        o, _ = annuity_mc(ctx, ext, n_final, sd)
        ms, ss, _ = lmm_spot.pair_stats(*o["V"])
        seed_rows.append(dict(seed=sd, price=ms, error=ms - V_exact, pair_se=ss, z=(ms - V_exact) / ss))
        add(f"D8 new seed {sd}, {n_final} pairs", V_exact, ms, ss, "PASS" if abs((ms - V_exact) / ss) < 3 else "FLAG")
    pd.DataFrame(seed_rows).to_csv(out_dir / "D8_seeds.csv", index=False)

    # ---------------------------------------------------------------- D9 time step
    out_h, _ = annuity_mc(ctx, ext, n_final, cfg.seed, sub=2)
    mh, sh, _ = lmm_spot.pair_stats(*out_h["V"])
    dm, ds, _ = lmm_spot.pair_stats(out_h["V"][0] - Vp, out_h["V"][1] - Vm)
    add("D9 half-monthly (dt=1/24) MC", V_exact, mh, sh, "PASS" if abs((mh - V_exact) / sh) < 3 else "FLAG")
    add("D9 half-monthly minus monthly, paired Brownian increments", 0.0, dm, ds,
        "PASS" if abs(dm) < 0.1 * se else "FLAG", f"step bias {dm:+.2e} vs sampling SE {se:.2e}")

    # ---------------------------------------------------------------- D10/D11 synthetic par-curve DV01 and convexity
    rsys = RiskSystem(ext)
    curves = {"0": rsys.curve(), "+1": rsys.parallel(1e-4), "-1": rsys.parallel(-1e-4),
              "+0.5": rsys.parallel(0.5e-4), "-0.5": rsys.parallel(-0.5e-4)}
    an = {k: pv_analytic(cf, t, c) for k, c in curves.items()}
    mcv = {k: annuity_mc(ctx, c, n_final, cfg.seed)[0]["V"] for k, c in curves.items()}
    risk = []
    for h, lab in ((1e-4, "1"), (0.5e-4, "0.5")):
        hb = h / 1e-4
        dv_an = (an[f"-{lab}"] - an[f"+{lab}"]) / 2 / hb
        dv_p, dv_m = (mcv[f"-{lab}"][0] - mcv[f"+{lab}"][0]) / 2 / hb, (mcv[f"-{lab}"][1] - mcv[f"+{lab}"][1]) / 2 / hb
        dv_mc, dv_se, _ = lmm_spot.pair_stats(dv_p, dv_m)
        cx_an = (an[f"-{lab}"] + an[f"+{lab}"] - 2 * an["0"]) / h ** 2
        cp = (mcv[f"-{lab}"][0] + mcv[f"+{lab}"][0] - 2 * mcv["0"][0]) / h ** 2
        cm = (mcv[f"-{lab}"][1] + mcv[f"+{lab}"][1] - 2 * mcv["0"][1]) / h ** 2
        cx_mc, cx_se, _ = lmm_spot.pair_stats(cp, cm)
        risk.append(dict(bump_bp=hb, DV01_analytic=dv_an, DV01_mc=dv_mc, DV01_mc_se=dv_se, DV01_z=(dv_mc - dv_an) / dv_se,
                         convexity_analytic=cx_an, convexity_mc=cx_mc, convexity_mc_se=cx_se,
                         convexity_yr2_analytic=cx_an / an["0"], convexity_yr2_mc=cx_mc / an["0"]))
        add(f"D10 synthetic-par parallel DV01 at zero spread (+/-{hb:g}bp, pts per 100 per 1bp)", dv_an, dv_mc, dv_se,
            "PASS" if abs((dv_mc - dv_an) / dv_se) < 3 or abs(dv_mc - dv_an) < 1e-3 * abs(dv_an) else "FLAG")
        v0 = an["0"]
        add(f"D11 convexity [V(-h)+V(+h)-2V(0)]/(h^2 V(0)), h={hb:g}bp (yr^2)", cx_an / v0, cx_mc / v0, cx_se / v0,
            "PASS" if cx_an > 0 and cx_mc > 0 else "FLAG")
    rk = pd.DataFrame(risk)
    rk["V0_risk_curve_analytic"] = an["0"]
    rk["V0_production_analytic"] = V_exact
    rk.to_csv(out_dir / "D10_D11_bumped_curve_risk.csv", index=False)
    eff_dur = rk.DV01_analytic.iloc[0] * 1e4 / an["0"]
    add("D10 info: analytic effective duration of the annuity (yrs) = DV01*1e4/V", None, None, None, "INFO", f"{eff_dur:.3f}")

    # ---------------------------------------------------------------- D12 known-spread recovery
    s_test = 0.01
    target = pv_analytic(cf, t, ext, s_test)
    s_an = brentq(lambda s: pv_analytic(cf, t, ext, s) - target, -0.05, 0.20, xtol=1e-14)
    Dp, Dm = annuity_mc(ctx, ext, n_final, cfg.seed, keep_D=True)[0]["D"]

    def v_mc(s, D):
        return (D[:, 1:] * np.exp(-s * t)[None, :]) @ cf

    def mc_price(s):
        return lmm_spot.pair_stats(v_mc(s, Dp), v_mc(s, Dm))[0]

    s_mc = brentq(lambda s: mc_price(s) - target, -0.05, 0.20, xtol=1e-12)
    _, se_s, _ = lmm_spot.pair_stats(v_mc(s_mc, Dp), v_mc(s_mc, Dm))
    dvds = (mc_price(s_mc + 1e-5) - mc_price(s_mc - 1e-5)) / 2e-5
    se_spread = se_s / abs(dvds)
    add("D12 recover s_test=100bp from analytic price (bp)", 1e4 * s_test, 1e4 * s_an, None,
        "PASS" if abs(s_an - s_test) < 1e-10 else "FLAG", f"target V_exact(100bp) = {target:.8f}")
    add("D12 recover s_test=100bp from MC prices (bp)", 1e4 * s_test, 1e4 * s_mc, 1e4 * se_spread,
        "PASS" if abs((s_mc - s_test) / se_spread) < 3 else "FLAG", "SE via delta method: SE(V)/|dV/ds|")
    sp_tab = pd.DataFrame([dict(spread_bp=b, analytic=pv_analytic(cf, t, ext, b / 1e4), mc=mc_price(b / 1e4)) for b in (0, 50, 100, 150, 200)])
    sp_tab.to_csv(out_dir / "D12_spread_curve.csv", index=False)

    plot_d7(pc, V_exact, out_dir)

    res = pd.DataFrame(rows)
    res.to_csv(out_dir / "D_annuity_tests.csv", index=False)
    return res


def plot_d7(pc, V_exact, out_dir):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    ticks = list(pc.paths)
    ax[0].errorbar(pc.paths, pc.price, yerr=2 * pc.pair_se, fmt="o-", color=C[0], capsize=4, label="MC price ±2 pair SE")
    ax[0].axhline(V_exact, color=C[1], ls="--", label=f"analytic V_exact = {V_exact:.4f}")
    ax[1].loglog(pc.paths, pc.pair_se, "o-", color=C[0], label="pair SE")
    ax[1].loglog(pc.paths, pc.pair_se.iloc[0] * np.sqrt(pc.paths.iloc[0] / pc.paths), "--", color=C[4], label="$\\propto 1/\\sqrt{N}$")
    for a in ax:
        a.set_xscale("log", base=2)
        a.set_xticks(ticks, [f"{int(x):,}" for x in ticks])
        a.minorticks_off()
        a.legend(fontsize=7)
    ax[0].set(xlabel="total paths (antithetic pairs x2)", ylabel="annuity price (pts per 100)", title="D7: price vs path count")
    ax[1].set(xlabel="total paths", ylabel="standard error (pts per 100)", title="D7: SE vs path count")
    save(fig, out_dir / "D_price_se_vs_paths.png")
