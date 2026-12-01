"""Stage E: mortgage cash flows with constant CPR (adapter on top of the Stage D schedule and LMM)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import cashflows, lmm_spot, prepay
from .context import OUT, Context
from .plotting import C, plt, save


def run_stage_e(ctx: Context, n_pairs=None) -> pd.DataFrame:
    cfg = ctx.cfg
    out_dir = OUT / "E"
    out_dir.mkdir(parents=True, exist_ok=True)
    n_pairs = n_pairs or cfg.n_pairs
    ann = cashflows.annuity_schedule(100.0, cfg.note_rate, cfg.investor_coupon, cfg.n_months)
    rows, scheds = [], {}
    for cpr in (0.0, 0.10, 0.30):
        smm = float(prepay.smm_from_cpr(cpr))
        s = cashflows.mortgage_cashflows(np.full(cfg.n_months, smm), 100.0, cfg.note_rate, cfg.investor_coupon, cfg.n_months)
        scheds[cpr] = s
        cons = float(np.max(np.abs(s.bal_begin - s.sched_prin - s.prepay_prin - s.bal_end)))
        tot = float(np.sum(s.principal) - 100.0)
        neg = int(np.sum(s.bal_end < -1e-12) + np.sum(s.prepay_prin < -1e-15))
        pv = float(np.sum(s.cf[0] * ctx.ext.df(s.t)))
        rows.append(dict(test="E1", cpr=cpr, smm=smm, max_abs_balance_identity=cons, sum_principal_minus_100=tot,
                         final_balance=float(s.bal_end[0, -1]), negative_values=neg, WAL_years=float(s.wal()[0]),
                         total_prepaid=float(s.prepay_prin.sum()), price_analytic_curve=pv,
                         status="PASS" if cons < 1e-12 and abs(tot) < 1e-9 and abs(s.bal_end[0, -1]) < 1e-9 and neg == 0 else "FLAG"))
    # E3: zero-CPR mortgage = annuity, path by path, on LMM scenarios
    sched0 = scheds[0.0]
    cf_diff = float(np.max(np.abs(sched0.cf[0] - ann.cf)))

    def fn(r):
        D = r.D[:, 1:]
        smm0 = np.zeros((D.shape[0], cfg.n_months))
        m = cashflows.mortgage_cashflows(smm0, 100.0, cfg.note_rate, cfg.investor_coupon, cfg.n_months)
        return dict(v_mort=np.sum(m.cf * D, axis=1), v_ann=D @ ann.cf)

    out, _ = lmm_spot.collect(ctx.setup(), n_pairs, cfg.seed, cfg.n_months, fn, cfg.batch_pairs, accrual_scale=cfg.accrual_scale)
    pathdiff = max(float(np.max(np.abs(out["v_mort"][k] - out["v_ann"][k]))) for k in (0, 1))
    rows.append(dict(test="E3", cpr=0.0, max_abs_balance_identity=cf_diff, negative_values=0,
                     status="PASS" if cf_diff < 1e-12 and pathdiff < 1e-10 else "FLAG",
                     note=f"max |CF_mort - CF_annuity| = {cf_diff:.1e}; max |PV_mort - PV_annuity| over {2*n_pairs} LMM paths = {pathdiff:.1e}"))
    e = pd.DataFrame(rows)
    e.to_csv(out_dir / "E_cashflow_tests.csv", index=False)

    fig, ax = plt.subplots(1, 3, figsize=(11, 3.2), sharey=True)
    for a, c, (cpr, s) in zip(ax, C, scheds.items()):
        a.fill_between(s.t, 0, s.bal_end[0], color=c, alpha=0.25, label="ending balance")
        a.plot(s.t, np.cumsum(s.sched_prin[0]), color=C[4], lw=1, label="cum. scheduled principal")
        a.plot(s.t, np.cumsum(s.prepay_prin[0]), color=c, lw=1.2, ls="--", label="cum. prepaid principal")
        a.axvline(s.wal()[0], color="k", lw=0.8, ls=":")
        a.set(xlabel="time (years)", title=f"E2: CPR {100*cpr:.0f}%  (WAL {s.wal()[0]:.2f}y, dotted)")
        a.legend(fontsize=6)
    ax[0].set_ylabel("per 100 original principal")
    save(fig, out_dir / "E_cpr_wal.png")
    return e
