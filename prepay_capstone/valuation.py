"""Pass-through valuation with the extended prepayment model, on any rates model's paths.

Reused from HW3 without edits: context (production curve, 30-50Y tail, base LMM calibration), the spot-measure LMM
simulator, the cash-flow engine (`cashflows.mortgage_cashflows`), the synthetic-par risk system (`RiskSystem`) and
the 12 saved vega recalibrations (`config/vega_models`).  New: the CPR function (`model.cpr_paths`, nests HW3) and
the rates-path layer (`paths_ext`), so the same code values the pass-through on
  * the HW3 LMM, antithetic pairs (control engine; reproduces HW3 to machine precision),
  * the team's LMM and co-terminal SMM, scrambled Sobol paths delivered as .npz files (A. Chatterjee),
  * the HW3 LMM on scrambled Sobol paths (self-test of the external code path).
Estimates are means of group means with across-group standard errors (pairs or scrambles; see paths_ext).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from . import HW3  # noqa: F401
from src import cashflows, qmodel                           # HW3, unchanged
from src.context import CFG_DIR
from lmm_6m_baseline.src.vol import QSpline

from .model import ExtParams, cpr_paths, smm_from_cpr
from .paths_ext import Bank, Paths, group_stats

PRIMARY_SECONDARY = 0.0125     # HW3 final_sweep convention: R_mort(0) = CC + 1.25%


def ext_schedule(S10, p: ExtParams, cfg, s_mort, rate_offset=0.0, age0=0, wac=None, coupon=None, a0=None):
    """HW3 mbs.mbs_schedule conventions: I_m = WAC - (S10(t_m) + s_mort + offset), age_m = age0 + m."""
    wac = cfg.note_rate if wac is None else wac
    coupon = cfg.investor_coupon if coupon is None else coupon
    n = S10.shape[1]
    inc = wac - (S10 + s_mort + rate_offset)
    age = np.broadcast_to(age0 + np.arange(1, n + 1)[None, :], inc.shape)
    cpr, _ = cpr_paths(inc, age, p, a0)
    if np.any(cpr >= 1) or np.any(cpr < 0):
        raise ValueError("invalid CPR (outside [0,1))")
    return cashflows.mortgage_cashflows(smm_from_cpr(cpr), 100.0, wac, coupon, n), cpr


class ExtValuation:
    """Per-path cash flows of the pass-through on one Paths object; priced at any spread s:
    V(s) = mean over groups of [mean over paths in group of sum_m CF_m D(0,t_m) e^{-s t_m}]."""

    def __init__(self, paths: Paths, cfg, p: ExtParams, rate_offset=0.0, age0=0, wac=None, coupon=None, n_months=None):
        self.cfg, self.paths = cfg, paths
        n = n_months or cfg.n_months
        self.t = np.arange(1, n + 1) / 12.0
        self.D = paths.D[:, 1:n + 1]
        sch, self.cpr = ext_schedule(paths.S[:, :n], p, cfg, paths.s_mort, rate_offset, age0, wac, coupon)
        self.cf, self.bal = sch.cf, sch.bal_begin
        self.wal_path = sch.wal()
        self.g, self.G = paths.group, paths.n_groups

    def path_pv(self, s=0.0):
        return np.sum(self.cf * self.D * np.exp(-s * self.t)[None, :], axis=1)

    def value(self, s=0.0):
        """(mean, SE across groups)"""
        return group_stats(self.path_pv(s), self.g, self.G)

    def oas(self, target=100.0, lo=-0.05, hi=0.10):
        """Same solver as HW3 mbs.Valuation.oas: (s, SE of s, value at s, dV/ds)."""
        s = brentq(lambda x: self.value(x)[0] - target, lo, hi, xtol=1e-12)
        v, se = self.value(s)
        dvds = (self.value(s + 1e-5)[0] - self.value(s - 1e-5)[0]) / 2e-5
        return s, se / abs(dvds), v, dvds

    def wal(self):
        return float(np.mean(self.wal_path))

    def lifetime_cpr(self):
        return float(np.sum(self.bal * self.cpr) / np.sum(self.bal))

    def mean_cpr(self, months):
        """Balance-weighted CPR over months [0, months), pooled over all paths."""
        b = self.bal[:, :months]
        return float(np.sum(b * self.cpr[:, :months]) / np.sum(b))


def diff_stats(v_a: ExtValuation, v_b: ExtValuation, s, scale=1.0):
    """Mean and SE of (V_a - V_b)/scale, differenced path by path on common draws, then grouped."""
    return group_stats((v_a.path_pv(s) - v_b.path_pv(s)) / scale, v_a.g, v_a.G)


def load_vega_model(ctx, name):
    """Rebuild a saved HW3 vega recalibration (same code path as HW3 diagnostics.vega_node_changes)."""
    cfg = ctx.cfg
    par = pd.read_csv(CFG_DIR / "vega_models" / f"{name}.csv", index_col=0)["value"]
    q = QSpline(cfg.q_knots, norm_T=cfg.q_norm_T)
    lq = np.array([par[f"logq({k:g})"] for k in cfg.q_knots], float)
    q.set(np.delete(lq, q.norm_idx))
    return qmodel.VolModel(par[["a", "b", "c", "d"]].to_numpy(float), q, par[["eta0", "eta1", "eta2", "eta3"]].to_numpy(float), ctx.spec)


def risk_report(bank: Bank, p: ExtParams, s_ref: float, label: str) -> dict:
    """Price at the HW3 base OAS, own OAS at price 100, WAL, CPRs, DV01 and parallel Vega01 at own OAS."""
    cfg = bank.cfg
    v = ExtValuation(bank.base, cfg, p)
    price_ref, se_ref = v.value(s_ref)
    s, s_se, _, dvds = v.oas(cfg.market_price)
    hb = bank.bump / 1e-4
    dv01, dv01_se = diff_stats(ExtValuation(bank.par_dn, cfg, p), ExtValuation(bank.par_up, cfg, p), s, 2 * hb)
    vega, vega_se = diff_stats(ExtValuation(bank.vol_up, cfg, p), ExtValuation(bank.vol_dn, cfg, p), s, 2.0)
    return dict(rates_model=bank.label, model=label, price_at_hw3_oas=price_ref, price_se=se_ref, oas_bp=1e4 * s,
                oas_se_bp=1e4 * s_se, dV_ds=dvds, WAL=v.wal(), lifetime_cpr_pct=100 * v.lifetime_cpr(),
                cpr_yr1_pct=100 * v.mean_cpr(12), cpr_yr1_3_pct=100 * v.mean_cpr(36), dv01=dv01, dv01_se=dv01_se,
                eff_duration=dv01 / 1e-4 / 100.0, vega01_parallel=vega, vega01_se=vega_se)


def param_bumps(p: ExtParams) -> dict:
    """Prepayment-parameter sensitivities: +/-10% relative on levels and gamma, +/-10bp on I*, +/-3 months on ramps."""
    out = dict(cpr_turn=(p.with_(cpr_turn=1.1 * p.cpr_turn), p.with_(cpr_turn=0.9 * p.cpr_turn), 0.1 * p.cpr_turn, "turnover CPR_turn x(1 +/- 10%)"),
               cpr_max=(p.with_(cpr_max=1.1 * p.cpr_max), p.with_(cpr_max=0.9 * p.cpr_max), 0.1 * p.cpr_max, "refi response lambda = CPR_max x(1 +/- 10%)"),
               i_star=(p.with_(i_star=p.i_star + 0.001), p.with_(i_star=p.i_star - 0.001), 0.001, "refi threshold I* +/- 10bp"),
               gamma=(p.with_(gamma=1.1 * p.gamma), p.with_(gamma=0.9 * p.gamma), 0.1 * p.gamma, "S-curve steepness gamma x(1 +/- 10%)"))
    if p.refi_months != 30.0 or p.turn_months != 30.0:
        out["refi_months"] = (p.with_(refi_months=p.refi_months + 3), p.with_(refi_months=max(1.0, p.refi_months - 3)), 3.0, "refi seasoning ramp M_r +/- 3 months")
        out["turn_months"] = (p.with_(turn_months=p.turn_months + 3), p.with_(turn_months=max(1.0, p.turn_months - 3)), 3.0, "turnover seasoning ramp M_t +/- 3 months")
    return out


def prepay_sensitivities(bank: Bank, p: ExtParams, label: str, paths=None, rate_offset=0.0, s=None, keys=None) -> list[dict]:
    """Central-difference price and OAS sensitivity to each prepayment parameter, same paths: price change at fixed
    OAS, and OAS change at fixed price = -dP / (dV/ds)."""
    cfg = bank.cfg
    ps = paths if paths is not None else bank.base
    v0 = ExtValuation(ps, cfg, p, rate_offset)
    if s is None:
        s = v0.oas(cfg.market_price, lo=-0.20, hi=0.20)[0]
    P0 = v0.value(s)[0]
    dvds = (v0.value(s + 1e-5)[0] - v0.value(s - 1e-5)[0]) / 2e-5
    rows = []
    for key, (pu, pd_, step, desc) in param_bumps(p).items():
        if keys is not None and key not in keys:
            continue
        vu, vd = ExtValuation(ps, cfg, pu, rate_offset), ExtValuation(ps, cfg, pd_, rate_offset)
        dP, dP_se = diff_stats(vu, vd, s, 2.0)                       # price change per +1 bump (half of up-down)
        rows.append(dict(rates_model=bank.label, model=label, parameter=key, bump=desc, step=step, price=P0, oas_bp=1e4 * s,
                         dPrice_per_bump=dP, dPrice_se=dP_se, dOAS_bp_per_bump=-1e4 * dP / dvds,
                         dWAL_per_bump=(vu.wal() - vd.wal()) / 2, dLifeCPR_pct_per_bump=50 * (vu.lifetime_cpr() - vd.lifetime_cpr())))
        del vu, vd
    return rows


def incentive_sweep(bank: Bank, models: dict, cc_grid=None, dur_bump=None) -> pd.DataFrame:
    """Sensitivities against refinance incentive on the same rate paths (HW3 final-figure construction: frozen-path
    parallel translations of the base paths to each current coupon CC, R_mort(0) = CC + 1.25%).
    Primary convention: each model's OWN base OAS (price 100 on the base curve) held fixed across the sweep, so the
    pass-through moves to a premium / discount as the incentive changes; price sensitivities to the refinance response
    lambda (CPR_max) and to turnover (CPR_turn) are +/-10% relative bumps at that OAS; effective duration from +/-25bp
    translations.  HW3 convention also reported: OAS re-solved to price 100 at each point (suffix _par)."""
    cfg = bank.cfg
    cc_grid = np.arange(0.005, 0.0801, 0.005) if cc_grid is None else cc_grid
    db = dur_bump or cfg.duration_bump
    b = bank.base
    cc_base = float(b.s10_0 + b.s_mort - PRIMARY_SECONDARY)
    s_base = {lab: ExtValuation(b, cfg, p).oas(cfg.market_price)[0] for lab, p in models.items()}
    rows = []
    for cc in cc_grid:
        dlt = float(cc - cc_base)
        ps, pu, pdn = bank.translated(dlt), bank.translated(dlt + db), bank.translated(dlt - db)
        for label, p in models.items():
            v0 = ExtValuation(ps, cfg, p, dlt)
            vu = ExtValuation(pu, cfg, p, dlt + db)
            vd = ExtValuation(pdn, cfg, p, dlt - db)
            s_par = v0.oas(cfg.market_price, lo=-0.20, hi=0.20)[0]
            row = dict(rates_model=bank.label, model=label, current_coupon_pct=100 * cc, translation_bp=1e4 * dlt,
                       incentive0_bp=round(1e4 * (cfg.note_rate - cc - PRIMARY_SECONDARY), 6), WAL=v0.wal(),
                       lifetime_cpr_pct=100 * v0.lifetime_cpr(), oas_fixed_bp=1e4 * s_base[label], oas_par_bp=1e4 * s_par)
            for tag, s in (("", s_base[label]), ("_par", s_par)):
                P0, se0 = v0.value(s)
                dur, dur_se = diff_stats(vd, vu, s, 2 * P0 * db)
                sens = {r["parameter"]: r for r in prepay_sensitivities(bank, p, label, ps, dlt, s, keys=("cpr_turn", "cpr_max"))}
                row.update({f"price{tag}": P0, f"price_se{tag}": se0, f"eff_duration{tag}": dur, f"eff_duration_se{tag}": dur_se})
                for k in ("cpr_turn", "cpr_max"):
                    row[f"dP_{k}_10pct{tag}"] = sens[k]["dPrice_per_bump"]
                    row[f"dP_{k}_10pct_se{tag}"] = sens[k]["dPrice_se"]
                    row[f"dOAS_bp_{k}_10pct{tag}"] = sens[k]["dOAS_bp_per_bump"]
                    row[f"dLifeCPR_pct_{k}_10pct"] = sens[k]["dLifeCPR_pct_per_bump"]
            rows.append(row)
            del v0, vu, vd
        del ps, pu, pdn
    return pd.DataFrame(rows)


def wac_sweep(bank: Bank, models: dict, wac_grid=None, servicing=None, s_fixed: dict | None = None) -> pd.DataFrame:
    """WAC sweep on fixed paths (team request): the rate paths, curve, vol calibration, OAS and the servicing/g-fee
    strip (WAC - coupon = 1.25%, HW3's 7.25/6.00 stack) are held constant; only the note rate moves, so the
    pass-through goes from discount (low WAC, out-of-the-money option) to premium (high WAC, in-the-money).
    OAS: each model's own base OAS (price 100 at the HW3 WAC on the base curve), as in the incentive sweep.
    Per point: price, DV01 (synthetic-par +/-1bp sets), parallel Vega01 (vol +/-1bp sets), WAL, lifetime CPR."""
    cfg = bank.cfg
    servicing = cfg.note_rate - cfg.investor_coupon if servicing is None else servicing
    wac_grid = np.round(np.arange(0.0400, 0.10001, 0.0025), 6) if wac_grid is None else wac_grid
    s_fixed = s_fixed or {lab: ExtValuation(bank.base, cfg, p).oas(cfg.market_price)[0] for lab, p in models.items()}
    r0 = bank.base.s10_0 + bank.base.s_mort
    hb = bank.bump / 1e-4
    rows = []
    for wac in wac_grid:
        kw = dict(wac=float(wac), coupon=float(wac - servicing))
        for label, p in models.items():
            s = s_fixed[label]
            v0 = ExtValuation(bank.base, cfg, p, **kw)
            P0, se0 = v0.value(s)
            dv01, dv01_se = diff_stats(ExtValuation(bank.par_dn, cfg, p, **kw), ExtValuation(bank.par_up, cfg, p, **kw), s, 2 * hb)
            vega, vega_se = diff_stats(ExtValuation(bank.vol_up, cfg, p, **kw), ExtValuation(bank.vol_dn, cfg, p, **kw), s, 2.0)
            rows.append(dict(rates_model=bank.label, model=label, wac_pct=100 * wac, coupon_pct=100 * (wac - servicing),
                             incentive0_bp=1e4 * (wac - r0), oas_bp=1e4 * s, price=P0, price_se=se0, dv01=dv01, dv01_se=dv01_se,
                             eff_duration=dv01 / (P0 * 1e-4), vega01_parallel=vega, vega01_se=vega_se,
                             WAL=v0.wal(), lifetime_cpr_pct=100 * v0.lifetime_cpr()))
    return pd.DataFrame(rows)


SERVICING_STRIP = 0.0125       # HW3 pass-through: WAC 7.25% - investor coupon 6.00%


def wac_sweep(bank: Bank, models: dict, wac_grid=None, strip=SERVICING_STRIP, s_fixed=None) -> pd.DataFrame:
    """Product sweep (rates paths, prepayment model and OAS all held fixed; only the collateral changes): WAC moves
    across the grid with the investor coupon = WAC - servicing strip, so the pass-through goes from discount to
    premium.  OAS is each prepayment model's base OAS on this rates model (price 100 at the HW3 WAC 7.25%).
    Per point: price, DV01 (synthetic-par +/-1bp), effective duration, parallel Vega01 (vol +/-1bp), WAL, CPR."""
    cfg = bank.cfg
    wac_grid = np.round(np.arange(0.0450, 0.0951, 0.0025), 6) if wac_grid is None else wac_grid
    r0 = bank.base.s10_0 + bank.base.s_mort
    rows = []
    for label, p in models.items():
        s = s_fixed[label] if s_fixed else ExtValuation(bank.base, cfg, p).oas(cfg.market_price)[0]
        for wac in wac_grid:
            kw = dict(wac=float(wac), coupon=float(wac - strip))
            v0 = ExtValuation(bank.base, cfg, p, **kw)
            P0, se0 = v0.value(s)
            dv01, dv01_se = diff_stats(ExtValuation(bank.par_dn, cfg, p, **kw), ExtValuation(bank.par_up, cfg, p, **kw), s, 2 * bank.bump / 1e-4)
            vega, vega_se = diff_stats(ExtValuation(bank.vol_up, cfg, p, **kw), ExtValuation(bank.vol_dn, cfg, p, **kw), s, 2.0)
            rows.append(dict(rates_model=bank.label, model=label, wac_pct=100 * wac, coupon_pct=100 * (wac - strip),
                             incentive0_bp=1e4 * (wac - r0), oas_bp=1e4 * s, price=P0, price_se=se0, dv01=dv01, dv01_se=dv01_se,
                             eff_duration=dv01 / (P0 * 1e-4), vega01_parallel=vega, vega01_se=vega_se, WAL=v0.wal(),
                             lifetime_cpr_pct=100 * v0.lifetime_cpr()))
    return pd.DataFrame(rows)


def pass_through_schedule(paths: Paths, cfg, p: ExtParams, rate_offset=0.0, wac=None, coupon=None, age0=0):
    """Per-path pass-through cash-flow schedule for strip products (IO/PO, N. Pathak).
    Returns (schedule, cpr): schedule.interest = IO cash flow, schedule.principal = PO cash flow (scheduled +
    prepaid), schedule.cf = pass-through; all (n_paths, 360) per 100 face; discount with paths.D[:, 1:]."""
    return ext_schedule(paths.S, p, cfg, paths.s_mort, rate_offset, age0, wac, coupon)
