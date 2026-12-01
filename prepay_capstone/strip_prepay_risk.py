"""Prepayment-parameter risk of the pass-through and its IO/PO strips (E2, team LMM and SMM).

dP/d(parameter): central differences on identical paths, OAS held at the pass-through's base OAS of each rates model
(price 100 at WAC 7.25%), parameters bumped one at a time:
  turnover CPR_turn x(1 +/- 10%), refi response lambda = CPR_max x(1 +/- 10%), S-curve steepness gamma x(1 +/- 10%),
  refi threshold I* +/- 10bp, refi seasoning ramp M_r +/- 3 months.
Reported per +1 bump (half the up-minus-down difference), pts per 100 face; across a WAC sweep 4.50-9.50%
(coupon = WAC - 1.25%).  Team paths are one Sobol scramble, so these are point estimates.

Run:  python -m prepay_capstone.strip_prepay_risk --rates capstone_mbs_path_handoff
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import ROOT
from src import context                                    # HW3, unchanged
from src.plotting import C, plt, save

from . import paths_ext as PX
from .model import ExtParams
from .valuation import ExtValuation, pass_through_schedule

OUT = ROOT / "outputs" / "valuation"
STRIP = 0.0125
BUMPS = {"cpr_turn": ("turnover CPR_turn +10%", lambda p, k: p.with_(cpr_turn=p.cpr_turn * (1 + 0.1 * k))),
         "cpr_max": ("refi response lambda +10%", lambda p, k: p.with_(cpr_max=p.cpr_max * (1 + 0.1 * k))),
         "gamma": ("S-curve steepness gamma +10%", lambda p, k: p.with_(gamma=p.gamma * (1 + 0.1 * k))),
         "i_star": ("refi threshold I* +10bp", lambda p, k: p.with_(i_star=p.i_star + 0.001 * k)),
         "refi_months": ("refi seasoning ramp M_r +3 months", lambda p, k: p.with_(refi_months=p.refi_months + 3.0 * k))}


def strip_pv(paths, cfg, p, s, wac):
    sch, _ = pass_through_schedule(paths, cfg, p, wac=wac, coupon=wac - STRIP)
    disc = paths.D[:, 1:] * np.exp(-s * np.arange(1, cfg.n_months + 1) / 12.0)[None, :]
    io, po = np.sum(sch.interest * disc, axis=1), np.sum(sch.principal * disc, axis=1)
    return dict(IO=io, PO=po, PT=io + po)


def run(banks: dict, p: ExtParams, wac_grid) -> pd.DataFrame:
    rows = []
    for rm, b in banks.items():
        cfg = b.cfg
        s = ExtValuation(b.base, cfg, p).oas(cfg.market_price)[0]
        for wac in wac_grid:
            base = strip_pv(b.base, cfg, p, s, wac)
            for key, (desc, f) in BUMPS.items():
                up, dn = strip_pv(b.base, cfg, f(p, +1), s, wac), strip_pv(b.base, cfg, f(p, -1), s, wac)
                for prod in ("IO", "PO", "PT"):
                    m, se = PX.group_stats((up[prod] - dn[prod]) / 2.0, b.base.group, b.base.n_groups)
                    rows.append(dict(rates_model=rm, product=prod, parameter=key, bump=desc, wac_pct=round(100 * wac, 4),
                                     coupon_pct=round(100 * (wac - STRIP), 4), incentive0_bp=1e4 * (wac - b.base.s10_0 - b.base.s_mort),
                                     oas_bp=1e4 * s, price=float(np.mean(base[prod])), dP=m, dP_se=se))
    return pd.DataFrame(rows)


def figure(d: pd.DataFrame, path: Path):
    params = list(BUMPS)
    fig, ax = plt.subplots(1, len(params), figsize=(17, 3.6), sharex=True)
    col = {"IO": C[0], "PO": C[1], "PT": "0.35"}
    for a, k in zip(ax, params):
        for prod in ("IO", "PO", "PT"):
            for rm, ls in (("team LMM", "-"), ("team SMM", "--")):
                x = d[(d.parameter == k) & (d["product"] == prod) & (d.rates_model == rm)].sort_values("wac_pct")
                a.plot(x.wac_pct, x.dP, ls, marker="o", ms=2.5, color=col[prod], label=f"{prod}, {rm}")
        a.axhline(0, color="k", lw=0.4)
        a.axvline(7.25, color="k", lw=0.6, ls=":")
        a.set(title=BUMPS[k][0], xlabel="pool WAC (%)  [coupon = WAC - 1.25%]")
    ax[0].set_ylabel("price change (pts per 100 face)")
    ax[0].legend(fontsize=6)
    fig.suptitle("Prepayment-parameter risk, E2 on the team LMM (solid) and SMM (dashed): dP per +1 bump, central difference on identical "
                 "paths, OAS fixed at the pass-through's base OAS; dotted = pool WAC 7.25%; single Sobol scramble: point estimates", fontsize=8)
    save(fig, path)


def main(rates_dir):
    ctx = context.get()
    cfg = ctx.cfg
    P = pd.read_csv(ROOT / "config" / "prepay_params_capstone.csv", index_col=0)
    p = ExtParams(**P["E2"].to_dict())
    r0 = 0.04336568043896 + cfg.s_mort                     # HW3 R_mort(0) = 6.8366%
    banks = {f"team {m}": PX.HandoffBank(Path(rates_dir), m, cfg, r0, cache=ROOT / "data" / "rates_handoff") for m in ("LMM", "SMM")}
    d = run(banks, p, np.round(np.arange(0.0450, 0.0951, 0.0025), 6))
    d.to_csv(OUT / "strip_prepay_risk.csv", index=False)
    figure(d, OUT / "strip_prepay_risk.png")
    return d


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rates", default=str(ROOT / "capstone_mbs_path_handoff"))
    main(ap.parse_args().rates)
