"""Stage G: 6% pass-through price and OAS on the same LMM paths; borrower-economics scenarios."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import mbs
from .context import OUT, CFG_DIR, Context
from .plotting import C, plt, save
from .risk_curve import RiskSystem


def run_stage_g(ctx: Context, p, n_final=None):
    cfg = ctx.cfg
    out_dir = OUT / "G"
    out_dir.mkdir(parents=True, exist_ok=True)
    n_final = n_final or cfg.n_pairs_final
    rows = []
    # ---- G1 base OAS: 128 vs 2048 pairs, and two further seeds
    res = {}
    for n, sd in ((cfg.n_pairs, cfg.seed), (n_final, cfg.seed), (n_final, 1), (n_final, 2)):
        ps = mbs.simulate_set(ctx, n_pairs=n, seed=sd)
        v = mbs.Valuation(ps, cfg, p)
        s, s_se, price, dvds = v.oas(cfg.market_price)
        res[(n, sd)] = (v, s)
        rows.append(dict(pairs=n, seed=sd, oas_bp=1e4 * s, oas_se_bp=1e4 * s_se, price_at_oas=price,
                         price_error=price - cfg.market_price, price_pair_se=v.value(s)[1], dV_ds=dvds,
                         model_price_at_zero_oas=v.value(0.0)[0], WAL=v.wal(), lifetime_cpr=v.lifetime_cpr(),
                         S10_0_pct=100 * ps.s10_0, R_mort_0_pct=100 * (ps.s10_0 + cfg.s_mort)))
    g1 = pd.DataFrame(rows)
    v_base, s_base = res[(n_final, cfg.seed)]
    # five spreads around the root
    five = []
    for d in (-20, -10, 0, 10, 20):
        m, se = v_base.value(s_base + d * 1e-4)
        five.append(dict(spread_bp=1e4 * s_base + d, price=m, pair_se=se))
    five = pd.DataFrame(five)
    five["decreasing"] = five.price.diff().fillna(-1) < 0
    g1.to_csv(out_dir / "G_oas.csv", index=False)
    five.to_csv(out_dir / "G_price_vs_spread.csv", index=False)
    (CFG_DIR / "base_oas.txt").write_text(f"{s_base:.10f}\n# base OAS (decimal), seed {cfg.seed}, {n_final} antithetic pairs, target price {cfg.market_price}\n")

    # ---- G2 rising / falling rates: synthetic-par parallel shifts, OAS fixed
    rsys = RiskSystem(ctx.ext)
    sc = []
    for sh in (-200, -100, -50, 0, 50, 100, 200):
        ps = mbs.simulate_set(ctx, rsys.parallel(sh * 1e-4), n_pairs=n_final, seed=cfg.seed)
        v = mbs.Valuation(ps, cfg, p)
        a = mbs.Valuation(ps, cfg, None)
        m, se = v.value(s_base)
        sc.append(dict(shift_bp=sh, S10_0_pct=100 * ps.s10_0, incentive_0_bp=1e4 * (cfg.note_rate - ps.s10_0 - cfg.s_mort),
                       mbs_price=m, mbs_se=se, annuity_price=a.value(s_base)[0], WAL=v.wal(), lifetime_cpr=v.lifetime_cpr(),
                       cpr_month1=float(np.mean(np.concatenate([v.cpr_p[:, 0], v.cpr_m[:, 0]]))),
                       cpr_year3=float(np.mean(np.concatenate([v.cpr_p[:, 35], v.cpr_m[:, 35]])))))
    sc = pd.DataFrame(sc)
    # local effective durations from neighbouring shifts
    sc["eff_duration_mbs"] = np.nan
    for i in range(1, len(sc) - 1):
        dP = sc.mbs_price.iloc[i - 1] - sc.mbs_price.iloc[i + 1]
        dy = 1e-4 * (sc.shift_bp.iloc[i + 1] - sc.shift_bp.iloc[i - 1])
        sc.loc[sc.index[i], "eff_duration_mbs"] = dP / (sc.mbs_price.iloc[i] * dy)
    sc.to_csv(out_dir / "G_rate_scenarios.csv", index=False)

    fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
    ax[0].plot(sc.shift_bp, 100 * sc.lifetime_cpr, "o-", color=C[0])
    ax[0].set(xlabel="parallel synthetic-par shift (bp)", ylabel="balance-weighted lifetime CPR (%)", title="G2: prepayment speed")
    ax[1].plot(sc.shift_bp, sc.WAL, "o-", color=C[1])
    ax[1].set(xlabel="parallel synthetic-par shift (bp)", ylabel="WAL (years)", title="contraction / extension")
    ax[2].plot(sc.shift_bp, sc.mbs_price, "o-", color=C[2], label="6% pass-through")
    ax[2].plot(sc.shift_bp, sc.annuity_price, "s--", color=C[4], label="fixed annuity")
    ax[2].set(xlabel="parallel synthetic-par shift (bp)", ylabel="price at base OAS (per 100)", title="price (negative convexity)")
    ax[2].legend(fontsize=7)
    save(fig, out_dir / "G_cpr_price_wal.png")
    return s_base, g1, five, sc
