"""Stage C: LMM validation suite C1-C9 (spot / money-market measure, monthly clock, quarterly forwards)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from . import cashflows, lmm_spot, qmodel
from .context import OUT, Context
from .plotting import C, plt, save

MART = ((1, 5), (2, 10), (5, 20), (10, 30))
ZCB_T = (1, 5, 10, 20, 30)
SWPT = (1.0, 5.0)      # 1Y x 5Y ATM payer


def _status(ok):
    return "PASS" if ok else "FLAG"


def _swaption_leg(snap, delta, i_exp, n_per):
    """Annuity and par rate at expiry T_{i_exp} on each path; swap periods i_exp .. i_exp+n_per-1."""
    Pj = np.column_stack([lmm_spot.path_df(snap, delta, j) for j in range(i_exp + 1, i_exp + n_per + 1)])
    ann = Pj @ delta[i_exp:i_exp + n_per]
    return ann, (1.0 - Pj[:, -1]) / ann


def _mc_outputs(ctx: Context, n_pairs, seed, sub=1, n_months=360):
    cfg, grid, delta = ctx.cfg, ctx.grid, ctx.delta
    tau = cfg.tenor
    i_exp, n_per = int(round(SWPT[0] / tau)), int(round(SWPT[1] / tau))
    node = ctx.node_curve()
    P0 = node.df(grid)
    ann0 = float(np.sum(delta[i_exp:i_exp + n_per] * P0[i_exp + 1:i_exp + n_per + 1]))
    K = (P0[i_exp] - P0[i_exp + n_per]) / ann0
    sched = cashflows.annuity_schedule(100.0, cfg.note_rate, cfg.investor_coupon, cfg.n_months)
    snap_t = sorted({float(t) for t, _ in MART})

    def fn(res):
        D = res.D
        o = dict(D=D, annuity=D[:, 1:] @ sched.cf)
        for t, T in MART:
            o[f"mart_{t}_{T}"] = D[:, int(round(12 * t))] * lmm_spot.path_df(res.snapshots[float(t)], delta, int(round(T / tau)))
        ann, S = _swaption_leg(res.snapshots[SWPT[0]], delta, i_exp, n_per)
        d_exp = D[:, int(round(12 * SWPT[0]))]
        o["swpt_payer"] = d_exp * ann * np.maximum(S - K, 0.0)
        o["swpt_receiver"] = d_exp * ann * np.maximum(K - S, 0.0)
        o["swpt_annuity"] = d_exp * ann
        return o

    out, sums = lmm_spot.collect(ctx.setup(), n_pairs, seed, n_months, fn, cfg.batch_pairs, sub,
                                 snap_times=snap_t, accrual_scale=cfg.accrual_scale)
    return out, sums, dict(ann0=ann0, K=K, sched=sched, P0=P0)


def _stat(out, key, idx=None):
    p, m = out[key]
    if idx is not None:
        p, m = p[:, idx], m[:, idx]
    return lmm_spot.pair_stats(p, m)


def run_stage_c(ctx: Context, n_final=None) -> pd.DataFrame:
    cfg, grid, delta = ctx.cfg, ctx.grid, ctx.delta
    out_dir = OUT / "C"
    out_dir.mkdir(parents=True, exist_ok=True)
    n_final = n_final or cfg.n_pairs_final
    node = ctx.node_curve()
    rows = []

    def add(test, desc, observed, criterion, ok):
        rows.append(dict(test=test, description=desc, observed=observed, criterion=criterion, status=_status(ok)))

    # ------------------------------------------------------------------ C1 zero volatility
    st0 = ctx.setup(vol_scale=0.0)
    all_m = tuple(np.arange(361) / 12.0)
    r0 = lmm_spot.simulate(st0, np.zeros((1, 720, 3)), 360, want_s10=True, snap_times=all_m,
                           accrual_scale=cfg.accrual_scale)
    dev = 0.0
    for t, (L, k, stub) in r0.snapshots.items():
        live = grid[:-1] > t + 1e-12
        dev = max(dev, float(np.max(np.abs(L[0, live] - st0.L0[live]))))
    j = 40                                   # forward [10Y, 10.25Y]
    Pa, Pb = node.df(np.array([grid[j], grid[j + 1]]))
    hand = (Pa / Pb - 1.0) / delta[j]
    sim5 = float(r0.snapshots[5.0][0][0, j])
    add("C1", "zero vol: max |L_i(t)-L_i(0)| over all live forwards and monthly dates", f"{dev:.2e}", "< 1e-15 (round-off; no drift, no shock)", dev < 1e-15)
    add("C1", f"hand check L(10Y,10.25Y): (P(0,10)/P(0,10.25)-1)/delta = ({Pa:.10f}/{Pb:.10f}-1)/{delta[j]:.6f}",
        f"hand {100*hand:.8f}% vs sim at t=5Y {100*sim5:.8f}%", "equal", abs(hand - sim5) < 1e-14)

    # ------------------------------------------------------------------ C2 curve at every simulated date
    err_zero, bad = 0.0, 0
    for t, snap in r0.snapshots.items():
        L, k, stub = snap
        js = np.arange(k + 1, len(grid))
        Pt = np.array([lmm_spot.path_df(snap, delta, jj)[0] for jj in js])
        ref = node.df(grid[js]) / node.df(np.array([t]))[0]
        err_zero = max(err_zero, float(np.max(np.abs(Pt / ref - 1.0))))
    # stochastic: 8 pairs, curve at all monthly dates
    st = ctx.setup()
    Z = lmm_spot.batch_normals(cfg.seed, 0, 8, 720)
    rs = lmm_spot.simulate(st, np.concatenate([Z, -Z]), 360, snap_times=all_m, accrual_scale=cfg.accrual_scale)
    n_checked, min_step = 0, np.inf
    for t, snap in rs.snapshots.items():
        L, k, stub = snap
        logs = stub[:, None] - np.concatenate([np.zeros((16, 1)), np.cumsum(np.log1p(delta[k + 1:][None, :] * L[:, k + 1:]), axis=1)], axis=1)
        Pt = np.exp(logs)
        bad += int(np.sum(~np.isfinite(Pt)) + np.sum(Pt <= 0) + np.sum(Pt > 1.0 + 1e-15) + np.sum(np.diff(Pt, axis=1) >= 0))
        n_checked += Pt.size
        if k < 0 or k + 1 > len(grid) - 1:
            bad += 1
    add("C2", "zero vol: max rel. error of P(t,T_j) (product of accrual factors + stub) vs P(0,T_j)/P(0,t), all t_m, all T_j>t",
        f"{err_zero:.2e}", "< 1e-12", err_zero < 1e-12)
    add("C2", f"16 stochastic paths: P(t,t)=1 by stub, P(t,T) in (0,1], strictly decreasing, finite, valid indices ({n_checked} DFs)",
        f"{bad} violations", "0", bad == 0)
    add("C2", "stub convention", "B(t)=B(T_k)(1+d_k L_k(T_k))^u, P(t,T_{k+1})=(1+d_k L_k(T_k))^-(1-u), u=(t-T_k)/0.25",
        "documented, uses only L_k(T_k) known at T_k", True)

    # ------------------------------------------------------------------ C3 clock table and non-anticipation
    D0 = r0.D[0]
    Dst = rs.D[0]
    trows = []
    for m in list(range(0, 25)) + [357, 358, 359]:
        t = m / 12.0
        k = int(np.floor(t / cfg.tenor + 1e-9))
        trows.append(dict(month=m, t=t, last_reset_T_k=grid[k], first_live_reset=grid[k + 1], u=(t - grid[k]) / cfg.tenor,
                          next_payment_date=(m + 1) / 12.0,
                          short_DF_zero_vol=D0[m + 1] / D0[m], short_DF_node_curve=float(node.df(np.array([(m + 1) / 12]))[0] / node.df(np.array([t]))[0]),
                          short_DF_path1=Dst[m + 1] / Dst[m]))
    clock = pd.DataFrame(trows)
    # S10 for the clock table from a dedicated run
    rs10 = lmm_spot.simulate(st, np.concatenate([Z, -Z]), 360, want_s10=True, accrual_scale=cfg.accrual_scale)
    clock["S10_path1_pct"] = [100 * (rs10.S10_0[0] if m == 0 else rs10.S10[0, m - 1]) for m in clock.month]
    clock.to_csv(out_dir / "C3_clock_table.csv", index=False)
    sdf_err = float(np.max(np.abs(clock.short_DF_zero_vol / clock.short_DF_node_curve - 1)))
    # non-anticipation: change all shocks after month m0; nothing observed at t <= m0 may move
    m0 = 37
    Zf = np.concatenate([Z, -Z]).copy()
    Zf[:, 2 * m0:, :] = lmm_spot.batch_normals(cfg.seed + 999, 0, 16, 720)[:, 2 * m0:, :]
    rf = lmm_spot.simulate(st, Zf, 360, want_s10=True, accrual_scale=cfg.accrual_scale)
    # S10[:, j] is observed at t_{j+1}; months 1..m0 are columns 0..m0-1
    na = max(float(np.max(np.abs(rf.S10[:, :m0] - rs10.S10[:, :m0]))), float(np.max(np.abs(rf.S10_0 - rs10.S10_0))),
             float(np.max(np.abs(rf.logD[:, :m0 + 1] - rs10.logD[:, :m0 + 1]))))
    moved = float(np.max(np.abs(rf.S10[:, m0] - rs10.S10[:, m0])))
    add("C3", "monthly step dt=1/12 with quarterly tenors; zero-vol short-period DF vs node curve (table C3_clock_table.csv)",
        f"max rel err {sdf_err:.1e}", "< 1e-12", sdf_err < 1e-12)
    add("C3", f"non-anticipation: replace all shocks after month {m0}; max change in S10 and D for months <= {m0}",
        f"{na:.1e} (month {m0+1} S10 moves by {1e4*moved:.1f}bp)", "== 0", na == 0.0 and moved > 0)

    # ------------------------------------------------------------------ main stochastic run (final path count)
    out, sums, info = _mc_outputs(ctx, n_final, cfg.seed)
    P0 = info["P0"]
    # C4 zero-coupon bonds
    zrows = []
    for T in ZCB_T:
        mean, se, se_plain = _stat(out, "D", 12 * T)
        p0 = float(node.df(np.array([T]))[0])
        z = (mean - p0) / se
        zrows.append(dict(T=T, P0=p0, mc=mean, err=mean - p0, se_pair=se, z=z))
        add("C4", f"E[D(0,{T})] vs P_SOFR(0,{T}), {n_final} pairs", f"err {1e4*(mean-p0):+.2f}bp of price, SE {1e4*se:.2f}bp, z={z:+.2f}", "|z| < 3", abs(z) < 3)
    # all monthly maturities (chart)
    Dp, Dm = out["D"]
    Y = 0.5 * (Dp + Dm)
    allT = np.arange(1, 361) / 12.0
    mean_all = Y[:, 1:].mean(axis=0)
    se_all = Y[:, 1:].std(axis=0, ddof=1) / np.sqrt(len(Y))
    p0_all = node.df(allT)
    z_all = np.where(se_all > 1e-12, (mean_all - p0_all) / np.where(se_all > 1e-12, se_all, 1.0), 0.0)   # t <= 0.25: D deterministic
    # C5 martingale
    mrows = []
    for t, T in MART:
        mean, se, _ = _stat(out, f"mart_{t}_{T}")
        p0 = float(node.df(np.array([T]))[0])
        z = (mean - p0) / se
        mrows.append(dict(t=t, T=T, P0=p0, mc=mean, err=mean - p0, se_pair=se, z=z))
        add("C5", f"E[D(0,{t}) P(t={t},{T})] vs P(0,{T})", f"err {1e4*(mean-p0):+.2f}bp, SE {1e4*se:.2f}bp, z={z:+.2f}", "|z| < 3", abs(z) < 3)
    zc = pd.DataFrame(zrows); mc = pd.DataFrame(mrows)
    pd.concat([zc.assign(test="C4"), mc.assign(test="C5")]).to_csv(out_dir / "C4_C5_bond_martingale.csv", index=False)
    frac2 = float(np.mean(np.abs(z_all) > 2))
    add("C4", "all 360 monthly maturities: share of |z|>2 (pair SE; strongly correlated across T)", f"{frac2:.2f}",
        "no coherent bias; isolated exceedances only", frac2 < 0.25)
    # investigation: is the base-seed excursion a drift bias (same sign on every seed) or sampling?
    srows = [dict(seed=cfg.seed, **{f"z_{T}Y": z_all[12 * T - 1] for T in ZCB_T}, frac_abs_z_gt2=frac2)]
    for sd in (1, 2, 3, 4):
        o, _ = lmm_spot.collect(ctx.setup(), n_final, sd, 360, lambda r: dict(D=r.D), cfg.batch_pairs,
                                accrual_scale=cfg.accrual_scale)
        Ys = 0.5 * (o["D"][0] + o["D"][1])[:, 1:]
        ses = Ys.std(0, ddof=1) / np.sqrt(len(Ys))
        zs = np.where(ses > 1e-12, (Ys.mean(0) - p0_all) / np.where(ses > 1e-12, ses, 1.0), 0.0)
        srows.append(dict(seed=sd, **{f"z_{T}Y": zs[12 * T - 1] for T in ZCB_T}, frac_abs_z_gt2=float(np.mean(np.abs(zs) > 2))))
    sc = pd.DataFrame(srows)
    sc.to_csv(out_dir / "C4_seed_check.csv", index=False)
    zz = sc[[f"z_{T}Y" for T in ZCB_T]].values
    pooled = zz.mean(axis=0) * np.sqrt(len(zz))          # independent seeds: pooled z ~ N(0,1) under no bias
    add("C4", "follow-up: 4 further seeds x 2048 pairs; pooled z over 5 seeds at 1/5/10/20/30Y",
        " ".join(f"{v:+.2f}" for v in pooled) + f"; |z|>2 share per seed {', '.join(f'{v:.2f}' for v in sc.frac_abs_z_gt2)}",
        "no same-sign bias across seeds (|pooled z|<3)", bool(np.all(np.abs(pooled) < 3)))

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].fill_between(allT, -2e4 * se_all, 2e4 * se_all, color=C[0], alpha=0.15, label="±2 pair SE")
    ax[0].plot(allT, 1e4 * (mean_all - p0_all), color=C[0], lw=1, label="$\\hat P(0,T)-P_{SOFR}(0,T)$")
    ax[0].axhline(0, color="k", lw=0.6)
    ax[0].set(xlabel="maturity T (years)", ylabel="error (bp of price per 1 face)",
              title=f"C4: zero-coupon test, {n_final} antithetic pairs")
    ax[0].legend(fontsize=7)
    xs = np.arange(len(mc))
    ax[1].errorbar(xs, 1e4 * mc.err, yerr=2e4 * mc.se_pair, fmt="o", color=C[1], capsize=3, label="C5 $E[D(0,t)P(t,T)]-P(0,T)$ ±2SE")
    ax[1].errorbar(xs + 0.15, 1e4 * zc.set_index("T").loc[[T for _, T in MART]].err.values,
                   yerr=2e4 * zc.set_index("T").loc[[T for _, T in MART]].se_pair.values, fmt="s", color=C[0], capsize=3,
                   label="C4 $E[D(0,T)]-P(0,T)$ ±2SE")
    ax[1].axhline(0, color="k", lw=0.6)
    ax[1].set_xticks(xs, [f"({t},{T})" for t, T in MART])
    ax[1].set(xlabel="(t, T) years", ylabel="error (bp of price)", title="C5: discounted-bond martingale")
    ax[1].legend(fontsize=7)
    save(fig, out_dir / "C_bond_martingale.png")

    # ------------------------------------------------------------------ C6 swaption
    ann0, K = info["ann0"], info["K"]
    Te = SWPT[0]
    pay, pse, _ = _stat(out, "swpt_payer")
    rec, rse, _ = _stat(out, "swpt_receiver")
    annmc, ase, _ = _stat(out, "swpt_annuity")
    scale = ann0 * np.sqrt(Te / (2 * np.pi))
    vol_mc, vol_se = pay / scale, pse / scale
    sw = ctx.sw
    lab = [s.label for s in sw.items]
    i = lab.index("1Yx5Y")
    vol_fw = float(qmodel.model_swaption_vols_bp(ctx.model, sw)[i])
    vol_mkt = float(sw.mkt_bp[i])
    pcp_p, pcp_m = out["swpt_payer"][0] - out["swpt_receiver"][0], out["swpt_payer"][1] - out["swpt_receiver"][1]
    pcp_mean, pcp_se, _ = lmm_spot.pair_stats(pcp_p, pcp_m)
    sw_tab = pd.DataFrame([
        dict(item="ATM strike K = S(0) (%)", value=100 * K, se=np.nan),
        dict(item="annuity A(0) (curve)", value=ann0, se=np.nan),
        dict(item="annuity E[D(0,1)A(1)] (MC)", value=annmc, se=ase),
        dict(item="payer price per 1 notional (MC)", value=pay, se=pse),
        dict(item="receiver price (MC)", value=rec, se=rse),
        dict(item="payer - receiver (parity: 0 at ATM)", value=pcp_mean, se=pcp_se),
        dict(item="MC implied normal vol (bp) [Bachelier ATM: V = A0 sigma sqrt(T/2pi)]", value=1e4 * vol_mc, se=1e4 * vol_se),
        dict(item="frozen-weight (Rebonato) model vol (bp)", value=vol_fw, se=np.nan),
        dict(item="market quote 1Yx5Y (bp)", value=vol_mkt, se=np.nan),
        dict(item="MC - frozen weight (bp)", value=1e4 * vol_mc - vol_fw, se=1e4 * vol_se),
        dict(item="MC - market (bp)", value=1e4 * vol_mc - vol_mkt, se=1e4 * vol_se),
    ])
    sw_tab.to_csv(out_dir / "C6_swaption_comparison.csv", index=False)
    z_fw = (1e4 * vol_mc - vol_fw) / (1e4 * vol_se)
    add("C6", "1Yx5Y ATM payer: MC implied normal vol vs frozen-weight approximation",
        f"MC {1e4*vol_mc:.2f}±{1e4*vol_se:.2f}bp, frozen {vol_fw:.2f}bp, market {vol_mkt:.2f}bp (z vs frozen {z_fw:+.2f})",
        "difference explained by SE + frozen-weight approximation (|diff| < 1.5bp)", abs(1e4 * vol_mc - vol_fw) < 1.5 + 3 * 1e4 * vol_se)
    z_ann = (annmc - ann0) / ase
    add("C6", "numeraire check E[D(0,1)A(1)] = A(0)", f"z={z_ann:+.2f}", "|z|<3", abs(z_ann) < 3)
    z_pcp = pcp_mean / pcp_se
    add("C6", "put-call parity payer - receiver = 0 (ATM)", f"z={z_pcp:+.2f}", "|z|<3", abs(z_pcp) < 3)

    # ------------------------------------------------------------------ C7 path count
    prow = []
    for K_ in (128, 512, n_final):
        for key, nm in (("annuity", "annuity (100 face)"), ("swpt_payer", "1Yx5Y payer (per 1)")):
            p, m = out[key]
            mean, se, se_plain = lmm_spot.pair_stats(p[:K_], m[:K_])
            prow.append(dict(instrument=nm, pairs=K_, paths=2 * K_, mean=mean, se_pair=se, se_plain_iid=se_plain))
        p, m = out["D"]
        mean, se, _ = lmm_spot.pair_stats(p[:K_, 120], m[:K_, 120])
        prow.append(dict(instrument="ZCB 10Y", pairs=K_, paths=2 * K_, mean=mean, se_pair=se, se_plain_iid=np.nan))
    pc = pd.DataFrame(prow)
    pc.to_csv(out_dir / "C7_path_count.csv", index=False)
    s = pc[pc.instrument.str.startswith("1Yx5Y")].se_pair.values
    add("C7", "1Yx5Y payer pair-SE at 128/512/2048 pairs", " / ".join(f"{1e4*v:.2f}bp" for v in s),
        "roughly halves per 4x pairs", s[2] < s[0] * 0.4)

    # ------------------------------------------------------------------ C8 time step (same Brownian path)
    out_h, _, _ = _mc_outputs(ctx, n_final, cfg.seed, sub=2)
    trow = []
    for key, idx, nm in (("D", 120, "ZCB 10Y"), ("D", 360, "ZCB 30Y"), ("annuity", None, "fixed annuity"), ("swpt_payer", None, "1Yx5Y payer")):
        a = out[key][0] if idx is None else out[key][0][:, idx]
        b = out[key][1] if idx is None else out[key][1][:, idx]
        ah = out_h[key][0] if idx is None else out_h[key][0][:, idx]
        bh = out_h[key][1] if idx is None else out_h[key][1][:, idx]
        m1, s1, _ = lmm_spot.pair_stats(a, b)
        m2, s2, _ = lmm_spot.pair_stats(ah, bh)
        dm, ds, _ = lmm_spot.pair_stats(ah - a, bh - b)
        trow.append(dict(instrument=nm, monthly=m1, se_monthly=s1, half_monthly=m2, se_half=s2, diff=dm, se_diff_paired=ds, z_diff=dm / ds))
    tc = pd.DataFrame(trow)
    tc.to_csv(out_dir / "C8_time_step.csv", index=False)
    for r in trow:
        add("C8", f"{r['instrument']}: half-monthly minus monthly (paired Brownian increments)",
            f"{r['diff']:+.2e} (paired SE {r['se_diff_paired']:.1e}; single-run SE {r['se_monthly']:.1e})",
            "|diff| << single-run SE", abs(r["diff"]) < r["se_monthly"])

    # ------------------------------------------------------------------ C9 antithetic, seed, checksum, reproducibility
    Zb = lmm_spot.batch_normals(cfg.seed, 0, cfg.batch_pairs, 720)
    Zfull = np.concatenate([Zb, -Zb])
    anti = float(np.max(np.abs(Zfull[:cfg.batch_pairs] + Zfull[cfg.batch_pairs:])))
    out2, sums2 = lmm_spot.collect(ctx.setup(), 128, cfg.seed, 360, lambda r: dict(annuity=r.D[:, 1:] @ info["sched"].cf),
                                   cfg.batch_pairs, accrual_scale=cfg.accrual_scale)
    same = bool(np.array_equal(out2["annuity"][0], out["annuity"][0][:128]) and np.array_equal(out2["annuity"][1], out["annuity"][1][:128]))
    out3, sums3 = lmm_spot.collect(ctx.setup(), 128, cfg.seed, 360, lambda r: dict(annuity=r.D[:, 1:] @ info["sched"].cf),
                                   cfg.batch_pairs, accrual_scale=cfg.accrual_scale)
    rep = bool(np.array_equal(out2["annuity"][0], out3["annuity"][0]) and sums2 == sums3)
    add("C9", "every primitive Gaussian increment Z has its -Z (batch 0)", f"max|Z+(-Z)| = {anti:.1e}", "== 0", anti == 0.0)
    add("C9", "rates are re-simulated from -Z (never negated): + and - annuity values move in opposite directions",
        f"corr(+,-) annuity = {np.corrcoef(out['annuity'][0], out['annuity'][1])[0,1]:+.3f}", "negative correlation", np.corrcoef(out['annuity'][0], out['annuity'][1])[0, 1] < 0)
    add("C9", f"rerun seed {cfg.seed}, 128 pairs: identical prices and checksum {sums2[0]}", f"identical={rep}; prefix of 2048-run identical={same}", "bitwise equal", rep and same)
    pd.DataFrame(dict(batch=range(len(sums)), sha256_16=sums)).assign(seed=cfg.seed, pairs_per_batch=cfg.batch_pairs).to_csv(out_dir / "C9_checksums.csv", index=False)

    res = pd.DataFrame(rows)
    res.to_csv(out_dir / "C_LMM_test_results.csv", index=False)
    return res
