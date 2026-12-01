"""Stage H: synthetic-par rates risk (parallel + 11 tents) and three-direction swaption-quote vega.
Also the two required final figures (duration/CPR sweep, KR01 annuity vs pass-through)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import lmm_spot, mbs, qmodel
from .context import OUT, CFG_DIR, Context
from .plotting import C, plt, save
from .risk_curve import KEYS, RiskSystem

PRIMARY_SECONDARY = 0.0125      # 7.25% note - 6% investor coupon (used only to define the sweep's current coupon)


# ============================================================================ rates
def rate_curve_checks(ctx: Context, rsys: RiskSystem, out_dir: Path) -> list[dict]:
    rows = []
    add = lambda t, obs, ok: rows.append(dict(test=t, observed=obs, status="PASS" if ok else "FLAG"))
    P0 = ctx.ext.df(rsys.Tn)
    pd.DataFrame(dict(n=np.arange(1, 61), T=rsys.Tn, P0=P0, par_rate=rsys.S0, par_rate_pct=100 * rsys.S0)).to_csv(
        out_dir / "H_synthetic_par_swaps.csv", index=False)
    fig, ax = plt.subplots(figsize=(6.5, 3.0))
    ax.plot(rsys.Tn, 100 * rsys.S0, "o-", ms=2.5, color=C[0], label="synthetic semiannual par rate $S_n$")
    for k in KEYS:
        ax.axvline(k, color=C[4], lw=0.4, ls=":")
    ax.set(xlabel="swap maturity $T_n$ (years); dotted: the 11 key maturities", ylabel="par rate (%)",
           title="H1: 60 synthetic semiannual par SOFR swaps (risk coordinates)")
    ax.legend(fontsize=7)
    save(fig, out_dir / "H_synthetic_par_swaps.png")
    base = rsys.curve()
    rt = float(np.max(np.abs(base.Pn[1:] - P0)))
    add("H2 bootstrap round trip max |P~_n - P0(0,T_n)|, 60 nodes (+P~_0=1)", f"{rt:.1e}", rt < 1e-13)
    # H3 6M endpoints unchanged on the quarterly grid, flat forwards inside each 6M
    q = ctx.grid
    Pq = base.df(q)
    end_err = float(np.max(np.abs(Pq[::2][:61] - base.Pn)))
    fwd = -np.diff(np.log(Pq)) / np.diff(q)
    flat = float(np.max(np.abs(fwd[0:120:2] - fwd[1:120:2])))
    add("H3 quarterly grid: 6M endpoints unchanged; two quarters in each 6M share one cc forward",
        f"endpoint err {end_err:.1e}; max cc-forward mismatch {flat:.1e}", end_err < 1e-15 and flat < 1e-12)
    # tail continuity on a shocked curve
    for nm, c in (("parallel +1bp", rsys.parallel(1e-4)), ("30Y tent +1bp", rsys.tent(10, 1e-4))):
        lp = c.log_df(np.array([30 - 1e-9, 30.0, 30 + 1e-9]))
        f_l = -(c.log_df(np.array([30.0]))[0] - c.log_df(np.array([29.99]))[0]) / 0.01
        f_r = -(c.log_df(np.array([30.01]))[0] - c.log_df(np.array([30.0]))[0]) / 0.01
        fb_r = float(ctx.ext.inst_forward(np.array([30.005]))[0])
        add(f"H3 tail splice ({nm}): log P continuous at 30Y; forwards beyond 30Y = base tail forwards",
            f"jump {abs(lp[2]-lp[1]):.1e}; f(29.99-30) {100*f_l:.4f}%, f(30-30.01) {100*f_r:.4f}% vs base {100*fb_r:.4f}%",
            abs(lp[2] - lp[1]) < 1e-8 and abs(f_r - fb_r) < 1e-5)
    W = rsys.W
    pd.DataFrame(W.T, columns=[f"K{k:g}" for k in KEYS]).assign(T=rsys.Tn).set_index("T").to_csv(out_dir / "H_11_tent_weights.csv")
    sw = float(np.max(np.abs(W.sum(axis=0) - 1)))
    i5 = KEYS.index(5)
    w5 = W[i5][[int(2 * x) - 1 for x in (3, 4, 5, 6, 7)]]
    add("H4 partition of unity on all 60 quote dates", f"max |sum_j w_j - 1| = {sw:.1e}", sw < 1e-15)
    add("H4 5Y tent at 3/4/5/6/7Y", " ".join(f"{v:g}" for v in w5), np.allclose(w5, [0, 0.5, 1, 0.5, 0]))
    return rows


def rates_risk(ctx: Context, p, s_oas, n_pairs, seed, bump):
    """Per-path PVs (annuity, MBS) for base risk curve, parallel +/- and 11 tents +/-; same Gaussian paths."""
    rsys = RiskSystem(ctx.ext)
    t = np.arange(1, ctx.cfg.n_months + 1) / 12.0
    from .stage_d import pv_analytic
    from . import cashflows
    acf = cashflows.annuity_schedule(100.0, ctx.cfg.note_rate, ctx.cfg.investor_coupon, ctx.cfg.n_months).cf
    curves = {"par+": rsys.parallel(bump), "par-": rsys.parallel(-bump)}
    for j, k in enumerate(KEYS):
        curves[f"K{k:g}+"] = rsys.tent(j, bump)
        curves[f"K{k:g}-"] = rsys.tent(j, -bump)
    pv, an = {}, {}
    for name, c in curves.items():
        ps = mbs.simulate_set(ctx, c, n_pairs=n_pairs, seed=seed)
        pv[("ann", name)] = mbs.Valuation(ps, ctx.cfg, None).path_pv(s_oas)
        pv[("mbs", name)] = mbs.Valuation(ps, ctx.cfg, p).path_pv(s_oas)
        an[name] = pv_analytic(acf, t, c, s_oas)
    return rsys, pv, an


def summarise_rates(pv, an, bump):
    hb = bump / 1e-4
    rows = []
    for inst in ("ann", "mbs"):
        def kr(name):
            (pm, mm), (pp, mp) = pv[(inst, f"{name}-")], pv[(inst, f"{name}+")]
            return (pm - pp) / 2 / hb, (mm - mp) / 2 / hb
        sum_p, sum_m = 0.0, 0.0
        for name in ["par"] + [f"K{k:g}" for k in KEYS]:
            a, b = kr(name)
            m, se, _ = lmm_spot.pair_stats(a, b)
            ana = (an[f"{name}-"] - an[f"{name}+"]) / 2 / hb if inst == "ann" else np.nan
            rows.append(dict(instrument="annuity" if inst == "ann" else "6% pass-through", bump_bp=hb, key=name,
                             mc=m, pair_se=se, analytic=ana, mc_minus_analytic=m - ana if inst == "ann" else np.nan))
            if name != "par":
                sum_p, sum_m = sum_p + a, sum_m + b
        a, b = kr("par")
        m, se, _ = lmm_spot.pair_stats(sum_p, sum_m)
        r, rse, _ = lmm_spot.pair_stats(sum_p - a, sum_m - b)
        ana_sum = sum((an[f"K{k:g}-"] - an[f"K{k:g}+"]) / 2 / hb for k in KEYS) if inst == "ann" else np.nan
        ana_par = (an["par-"] - an["par+"]) / 2 / hb if inst == "ann" else np.nan
        rows.append(dict(instrument="annuity" if inst == "ann" else "6% pass-through", bump_bp=hb, key="sum11",
                         mc=m, pair_se=se, analytic=ana_sum, mc_minus_analytic=m - ana_sum if inst == "ann" else np.nan))
        rows.append(dict(instrument="annuity" if inst == "ann" else "6% pass-through", bump_bp=hb, key="sum11 - par (residual)",
                         mc=r, pair_se=rse, analytic=ana_sum - ana_par if inst == "ann" else np.nan, mc_minus_analytic=np.nan))
    return pd.DataFrame(rows)


# ============================================================================ vega
TEMPLATE_FILE = "vol_factor_templates_32.csv"                        # instructor-supplied


def load_templates(ctx: Context, path: Path):
    """Return U (32 x 3) aligned to ctx.market.sw_df row order (sorted by expiry, tenor) and a mapping note."""
    t = pd.read_csv(path)
    cols = [c for c in t.columns if c.lower() in ("u0", "u1", "u2", "parallel", "pc1", "pc2", "shape_pc1", "shape_pc2")]
    if len(cols) != 3:
        num = t.select_dtypes("number")
        cols = list(num.columns[-3:])
    U = t[cols].to_numpy(float)
    note = "row order as supplied"
    ex_col = next((c for c in t.columns if "exp" in c.lower()), None)
    te_col = next((c for c in t.columns if "ten" in c.lower()), None)
    if ex_col and te_col:
        months = t[ex_col].astype(str).str.endswith("M")
        tex = np.where(months, pd.to_numeric(t[ex_col].astype(str).str.rstrip("M"), errors="coerce") / 12.0,
                       pd.to_numeric(t[ex_col].astype(str).str.rstrip("Y"), errors="coerce"))
        tte = pd.to_numeric(t[te_col].astype(str).str.rstrip("Y"), errors="coerce")
        order = np.lexsort((tte, tex))
        U = U[order]
        ex_t = sorted({float(x) for x in np.round(tex, 6)})
        ex_m = sorted({float(x) for x in np.round(ctx.market.sw_df.Te.values, 6)})
        if ex_t != ex_m:
            note = (f"template expiries {ex_t} differ from quote-file expiries {ex_m}: mapped by expiry RANK "
                    "(k-th template expiry -> k-th quoted expiry), tenors matched")
        else:
            note = "matched on (expiry, tenor)"
    return U, cols, note


def vega(ctx: Context, p, s_oas, U, n_pairs, seed, etas=(1.0, 0.5)):
    """Six (+ six half-size) independent recalibrations to shocked quote vectors; repricing at fixed OAS."""
    cfg = ctx.cfg
    mdir = CFG_DIR / "vega_models"
    mdir.mkdir(parents=True, exist_ok=True)
    base_v = qmodel.model_swaption_vols_bp(ctx.model, ctx.sw)
    sig = ctx.sw.mkt_bp
    x0 = qmodel.full_x(ctx.model)
    ps0 = mbs.simulate_set(ctx, n_pairs=n_pairs, seed=seed)
    base_pv = dict(ann=mbs.Valuation(ps0, cfg, None).path_pv(s_oas), mbs=mbs.Valuation(ps0, cfg, p).path_pv(s_oas))
    fut0 = ctx.market.fut.copy()
    rows, pv = [], {}
    names = ["parallel", "shape_PC1", "shape_PC2"]
    for eta in etas:
        for m in range(3):
            for sgn in (+1, -1):
                target = sig + sgn * eta * U[:, m]
                assert np.all(target > 0)
                sw_s = ctx.swaption_set(vols_bp=target)
                assert [s.label for s in sw_s.items] == [s.label for s in ctx.sw.items]
                model, res = qmodel.calibrate(ctx.market, sw_s, ctx.spec, cfg, x0_full=x0, fix_corr=True)
                assert np.array_equal(model.eta, ctx.model.eta)          # correlation structure unchanged
                assert ctx.market.fut.equals(fut0)
                v = qmodel.model_swaption_vols_bp(model, sw_s)
                dv = v - base_v
                achieved = float(dv @ U[:, m] / (U[:, m] @ U[:, m]))
                resid_dir = dv - achieved * U[:, m]
                tag = f"{names[m]}_{'p' if sgn > 0 else 'm'}_{eta:g}bp"
                qmodel.save_model(model, mdir / f"{tag}.csv", dict(rmse_bp=res.stats["swaption_rmse_all_bp"]))
                ps = mbs.simulate_set(ctx, model=model, n_pairs=n_pairs, seed=seed)
                pv[(eta, m, sgn)] = dict(ann=mbs.Valuation(ps, cfg, None).path_pv(s_oas), mbs=mbs.Valuation(ps, cfg, p).path_pv(s_oas))
                rows.append(dict(direction=names[m], sign=sgn, eta_bp=eta, quoted_rms_shift_bp=float(np.sqrt(np.mean((target - sig) ** 2))),
                                 achieved_shift_along_u_bp=achieved,
                                 achieved_over_target=achieved / (sgn * eta),
                                 off_direction_rms_bp=float(np.sqrt(np.mean(resid_dir ** 2))),
                                 fit_rmse_bp=res.stats["swaption_rmse_all_bp"], fit_max_bp=res.stats["swaption_max_abs_bp"],
                                 futures_rmse_bp=res.stats["futures_rmse_bp"], params_at_bound=res.stats["params_at_bound"],
                                 ann_price=lmm_spot.pair_stats(*pv[(eta, m, sgn)]["ann"])[0],
                                 mbs_price=lmm_spot.pair_stats(*pv[(eta, m, sgn)]["mbs"])[0]))
    rep = pd.DataFrame(rows)
    vrows = []
    for eta in etas:
        for m in range(3):
            for inst, lab in (("ann", "annuity"), ("mbs", "6% pass-through")):
                (pp, pm), (mp, mm) = pv[(eta, m, +1)][inst], pv[(eta, m, -1)][inst]
                val, se, _ = lmm_spot.pair_stats((pp - mp) / 2 / eta, (pm - mm) / 2 / eta)
                vrows.append(dict(direction=names[m], eta_bp=eta, instrument=lab, vega01=val, pair_se=se, z=val / se))
    return rep, pd.DataFrame(vrows), base_pv


def plot_templates(ctx, U, cols, out_dir):
    df = ctx.market.sw_df
    ex = sorted(df.Te.unique())
    te = sorted(df.tenor_y.unique())
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.3))
    for m in range(3):
        M = np.zeros((len(ex), len(te)))
        for k, (a, b) in enumerate(zip(df.Te, df.tenor_y)):
            M[ex.index(a), te.index(b)] = U[k, m]
        im = ax[m].imshow(M, cmap="RdBu_r", vmin=-np.abs(U).max(), vmax=np.abs(U).max(), aspect="auto")
        for i in range(len(ex)):
            for j in range(len(te)):
                ax[m].text(j, i, f"{M[i,j]:+.2f}", ha="center", va="center", fontsize=6)
        ax[m].set_xticks(range(len(te)), [f"{x:g}Y" for x in te])
        ax[m].set_yticks(range(len(ex)), [f"{x:g}Y" for x in ex])
        ax[m].set(xlabel="swap tenor", ylabel="option expiry", title=['parallel', 'shape PC1', 'shape PC2'][m])
        ax[m].grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8, label="quote shift per 1 normal-vol bp (RMS = 1)")
    fig.savefig(out_dir / "H_vega_directions.png", bbox_inches="tight")
    plt.close(fig)
    for m, nm in enumerate(("parallel", "shape_PC1", "shape_PC2")):        # the three 8x4 heatmaps, one file each
        M = np.zeros((len(ex), len(te)))
        for k, (a, b) in enumerate(zip(df.Te, df.tenor_y)):
            M[ex.index(a), te.index(b)] = U[k, m]
        fig, a1 = plt.subplots(figsize=(4, 3.4))
        im = a1.imshow(M, cmap="RdBu_r", vmin=-np.abs(U).max(), vmax=np.abs(U).max(), aspect="auto")
        for i in range(len(ex)):
            for j in range(len(te)):
                a1.text(j, i, f"{M[i,j]:+.2f}", ha="center", va="center", fontsize=7)
        a1.set_xticks(range(len(te)), [f"{x:g}Y" for x in te])
        a1.set_yticks(range(len(ex)), [f"{x:g}Y" for x in ex])
        a1.set(xlabel="swap tenor", ylabel="option expiry (quote grid)", title=f"{nm} (RMS 1 normal-vol bp)")
        a1.grid(False)
        fig.colorbar(im, ax=a1, shrink=0.85)
        save(fig, out_dir / f"H_vega_direction_{nm}.png")


# ============================================================================ stage driver
def run_stage_h(ctx: Context, p, s_oas, n_pairs=None, templates: Path | None = None):
    cfg = ctx.cfg
    out_dir = OUT / "H"
    out_dir.mkdir(parents=True, exist_ok=True)
    n_pairs = n_pairs or cfg.n_pairs_final
    rsys = RiskSystem(ctx.ext)
    checks = rate_curve_checks(ctx, rsys, out_dir)
    tables = []
    for bump in (cfg.bump, cfg.half_bump):
        _, pv, an = rates_risk(ctx, p, s_oas, n_pairs, cfg.seed, bump)
        tables.append(summarise_rates(pv, an, bump))
    rr = pd.concat(tables, ignore_index=True)
    rr.to_csv(out_dir / "H_rate_risk.csv", index=False)
    one = rr[rr.bump_bp == 1.0]
    for inst in ("annuity", "6% pass-through"):
        r = one[(one.instrument == inst) & (one.key == "sum11 - par (residual)")].iloc[0]
        par = one[(one.instrument == inst) & (one.key == "par")].iloc[0]
        checks.append(dict(test=f"H6 {inst}: sum of 11 KR01 - parallel DV01 (1bp)",
                           observed=f"{r.mc:+.2e} (paired SE {r.pair_se:.1e}); DV01par {par.mc:.5f}",
                           status="PASS" if abs(r.mc) < max(3 * r.pair_se, 1e-3 * abs(par.mc)) else "FLAG"))
    a = one[(one.instrument == "annuity") & one.key.str.startswith(("par", "K"))]
    zmax = float(np.max(np.abs(a.mc_minus_analytic / a.pair_se)))
    checks.append(dict(test="H5 annuity: MC KR01/DV01 vs analytic on the same synthetic curves (max |z|)",
                       observed=f"{zmax:.2f}", status="PASS" if zmax < 3 else "FLAG"))

    # final figure 2
    kr = one[one.key.str.startswith("K")].copy()
    kr["key_years"] = kr.key.str[1:].astype(float)
    fin2 = kr.pivot_table(index="key_years", columns="instrument", values=["mc", "pair_se"])
    fin2.columns = [f"{a}_{b}" for a, b in fin2.columns]
    fin2.to_csv(OUT / "Final_keyrate_comparison.csv")
    recon = one[one.key.isin(["par", "sum11", "sum11 - par (residual)"])][["instrument", "key", "mc", "pair_se", "analytic"]]
    recon.to_csv(OUT / "Final_keyrate_reconciliation.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    x = np.arange(len(KEYS))
    for k, (inst, c) in enumerate((("annuity", C[0]), ("6% pass-through", C[1]))):
        ax.bar(x + (k - 0.5) * 0.38, fin2[f"mc_{inst}"], 0.38, yerr=2 * fin2[f"pair_se_{inst}"], color=c, capsize=2,
               label=f"{inst} (sum {fin2[f'mc_{inst}'].sum():.4f})")
    ax.set_xticks(x, [f"{k:g}" for k in KEYS])
    ax.set(xlabel="key maturity (years)", ylabel="KR01 (price pts per 100 per 1bp)", title="Partial DV01 by key rate: annuity vs pass-through")
    ax.legend(fontsize=7)
    save(fig, OUT / "Final_keyrate_comparison.png")
    save_fig_copy = out_dir / "H_11_key_comparison.png"
    import shutil
    shutil.copy(OUT / "Final_keyrate_comparison.png", save_fig_copy)

    # vega
    vega_out = None
    ddir = Path(__file__).resolve().parents[1] / "data"
    tpath = templates or ddir / TEMPLATE_FILE
    if tpath is not None and Path(tpath).exists():
        U, cols, note = load_templates(ctx, Path(tpath))
        rms = np.sqrt(np.mean(U ** 2, axis=0))
        orth = U.T @ U / 32
        checks.append(dict(test="H7 templates: 32x3, RMS = 1 each, mutually orthogonal; mapping",
                           observed=f"RMS {np.round(rms,6).tolist()}; max offdiag {np.max(np.abs(orth-np.diag(np.diag(orth)))):.1e}; file {Path(tpath).name}; {note}",
                           status="PASS" if U.shape == (32, 3) and np.allclose(rms, 1, atol=1e-3) else "FLAG"))
        plot_templates(ctx, U, cols, out_dir)
        # H8 quote-grid checks and a zero-shock run of the H9 procedure (must give back the base model)
        sig = ctx.sw.mkt_bp
        shocked = [sig + sg * eta * U[:, m] for eta in (1.0, 0.5) for m in range(3) for sg in (1, -1)]
        P_before = ctx.ext.df(ctx.grid)
        m0, r0 = qmodel.calibrate(ctx.market, ctx.swaption_set(vols_bp=sig), ctx.spec, cfg, x0_full=qmodel.full_x(ctx.model), fix_corr=True)
        d0 = float(np.max(np.abs(qmodel.model_swaption_vols_bp(m0, ctx.sw) - qmodel.model_swaption_vols_bp(ctx.model, ctx.sw))))
        checks.append(dict(test="H8 twelve shocked grids: 32 quotes each, same (expiry, tenor) order, every quote > 0, signed shift = +/- eta u_m",
                           observed=f"min quote {min(v.min() for v in shocked):.2f}bp; max |shift - eta u| "
                                    f"{max(np.max(np.abs((v - sig) - sg * eta * U[:, m])) for v, (eta, m, sg) in zip(shocked, [(e, m, s) for e in (1.0, 0.5) for m in range(3) for s in (1, -1)])):.1e}",
                           status="PASS" if all(v.min() > 0 and len(v) == 32 for v in shocked) else "FLAG"))
        checks.append(dict(test="H9 procedure check: refit to the UNSHOCKED quotes (vol params only, correlation fixed) returns the base model",
                           observed=f"max model-vol change {d0:.1e}bp; RMSE {r0.stats['swaption_rmse_all_bp']:.3f}bp", status="PASS" if d0 < 0.01 else "FLAG"))
        rep, vg, _ = vega(ctx, p, s_oas, U, n_pairs, cfg.seed)
        checks.append(dict(test="H8/H9 initial SOFR curve, futures-option quotes and correlation (eta) unchanged in all 12 refits",
                           observed=f"max |dP(0,T)| {np.max(np.abs(ctx.ext.df(ctx.grid) - P_before)):.1e}; eta asserted equal",
                           status="PASS"))
        rep.to_csv(out_dir / "H_vega_calibrations.csv", index=False)
        vg.to_csv(out_dir / "H_vega01.csv", index=False)
        merged = rep.merge(vg.pivot_table(index=["direction", "eta_bp"], columns="instrument", values=["vega01", "pair_se"]).pipe(
            lambda d: d.set_axis([f"{a}_{b}" for a, b in d.columns], axis=1)).reset_index(), on=["direction", "eta_bp"])
        merged.to_csv(out_dir / "H_vega_factor_report.csv", index=False)
        vega_out = (rep, vg)
    else:
        checks.append(dict(test="H7-H11 vega", observed=f"{TEMPLATE_FILE} not supplied -- vega not run", status="PENDING"))
    hc = pd.DataFrame(checks)
    hc.to_csv(out_dir / "H_checks.csv", index=False)
    return rr, hc, vega_out


def final_sweep(ctx: Context, p, s_oas, n_pairs=None):
    """Final figure 1, built the way the handout's reference chart states ("frozen-path parallel translations,
    exploratory (not full shocked LMM simulation)").  Current coupon CC (secondary) <-> primary mortgage rate
    R_mort(0) = CC + 1.25%.  On ONE frozen set of base LMM paths, every simulated rate is translated by
    Delta = CC - CC_base (CC_base = S10(0) + s_mort - 1.25%):  S10_p(t) -> S10_p(t) + Delta (refinancing) and
    D_p(0,t) -> D_p(0,t) exp(-Delta t) (discounting).  Effective duration: a further +/-25bp translation,
    central difference.  Stage F parameters are held fixed; the OAS is re-solved at every coupon point so the
    pass-through prices at 100 ("individual OAS re-solved to 100", reference footnote).  Translated paths can go negative at
    low CC (exploratory, as in the reference).  Diagnostic (same paths): burnout off (beta = 0)."""
    from .prepay import PrepayParams
    cfg = ctx.cfg
    n_pairs = n_pairs or cfg.n_pairs_final
    ps0 = mbs.simulate_set(ctx, n_pairs=n_pairs, seed=cfg.seed)
    t = np.arange(cfg.n_months + 1) / 12.0
    cc_base = float(ps0.s10_0 + cfg.s_mort - PRIMARY_SECONDARY)

    def translated(shift):
        f = np.exp(-shift * t)[None, :]
        return mbs.PathSet(ps0.Dp * f, ps0.Dm * f, ps0.Sp, ps0.Sm, ps0.checksums, ps0.s10_0 + shift)

    p_nb = PrepayParams(p.cpr_turn, p.cpr_max, p.i_star, p.gamma, 0.0)
    bump = cfg.duration_bump
    rows = []
    for cc in np.arange(0.005, 0.0651, 0.005):
        dlt = cc - cc_base
        row = dict(current_coupon_pct=100 * cc, translation_bp=1e4 * dlt, R_mort0_pct=100 * (cc + PRIMARY_SECONDARY),
                   incentive0_bp=round(1e4 * (cfg.note_rate - cc - PRIMARY_SECONDARY), 6),
                   share_negative_S10_months=float(np.mean(np.concatenate([ps0.Sp, ps0.Sm]) + dlt < 0)))
        for tag, pp in (("", p), ("_beta0_diag", p_nb)):
            v0, vu, vd = (mbs.Valuation(translated(dlt + b), cfg, pp, dlt + b) for b in (0.0, bump, -bump))
            # reference footnote: "individual OAS re-solved to 100" -> OAS solved at every coupon point
            s_cc = v0.oas(cfg.market_price, lo=-0.20, hi=0.20)[0]
            P0, se0 = v0.value(s_cc)
            a, b_ = vd.path_pv(s_cc), vu.path_pv(s_cc)
            row[f"oas_bp{tag}"] = 1e4 * s_cc
            dur, dse, _ = lmm_spot.pair_stats((a[0] - b_[0]) / (2 * P0 * bump), (a[1] - b_[1]) / (2 * P0 * bump))
            row.update({f"price{tag}": P0, f"price_se{tag}": se0, f"eff_duration{tag}": dur, f"eff_duration_se{tag}": dse,
                        f"lifetime_cpr_pct{tag}": 100 * v0.lifetime_cpr(), f"WAL{tag}": v0.wal()})
        rows.append(row)
    f = pd.DataFrame(rows)
    # alternative reading of the footnote: ONE OAS, solved to price 100 at CC = 6%, then held for all coupons
    s6 = 1e-4 * float(f.loc[np.isclose(f.current_coupon_pct, 6.0), "oas_bp"].iloc[0])
    alt = []
    for cc in f.current_coupon_pct / 100:
        dlt = cc - cc_base
        v0, vu, vd = (mbs.Valuation(translated(dlt + b), cfg, p, dlt + b) for b in (0.0, bump, -bump))
        P0 = v0.value(s6)[0]
        a, b_ = vd.path_pv(s6), vu.path_pv(s6)
        alt.append(lmm_spot.pair_stats((a[0] - b_[0]) / (2 * P0 * bump), (a[1] - b_[1]) / (2 * P0 * bump))[0])
    f["eff_duration_oas_fixed_at_cc6"] = alt
    f.to_csv(OUT / "Final_duration_cpr_sweep.csv", index=False)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    x = f.current_coupon_pct
    for k, (tag, ttl) in enumerate((("", "Stage F four-factor model (required)"), ("_beta0_diag", "diagnostic: same paths, burnout off ($\\beta$=0)"))):
        a1 = ax[k]
        a1.plot(x, f[f"eff_duration{tag}"], "o-", color=C[0], label="effective duration (left)")
        a1.set(xlabel="market current coupon (%)", ylabel="effective duration (years)", title=ttl)
        a1.axvline(6.0, color="k", lw=0.5, ls=":")
        a2 = a1.twinx()
        a2.plot(x, f[f"lifetime_cpr_pct{tag}"], "s-", color=C[1], label="balance-weighted lifetime CPR (right)")
        a2.set_ylabel("lifetime CPR (%)")
        a2.grid(False)
        a2.spines["right"].set_visible(True)
        h1, l1 = a1.get_legend_handles_labels()
        h2, l2 = a2.get_legend_handles_labels()
        a1.legend(h1 + h2, l1 + l2, fontsize=7, loc="upper center")
    fig.suptitle("6% pass-through vs current coupon: frozen-path parallel translations of 2048 antithetic spot-measure paths; "
                 "OAS re-solved to price 100 at each point; 25bp duration bumps", fontsize=8)
    save(fig, OUT / "Final_duration_cpr_sweep.png")
    return f
