"""Validation checks for the empirical prepayment calibration and for every rates model it is run on.

V1 nesting        extended model with (f_t, M_t, M_r) = (0, 30, 30) reproduces the HW3 CPR function and the HW3
                  price/OAS exactly on the same LMM paths.
V2 recovery       the same fitter recovers known parameters: (a) noise-free targets generated from the E2 parameters
                  at the real design points; (b) noisy replications (Gaussian noise = each set's E2 residual RMSE)
                  -> bias and spread compared with the reported asymptotic standard errors.
V3 holdout        out-of-sample RMSE on Q66377 25bp buckets (incentives not in the fit set) for C, E1, E2.
V4 reconciliation the Recursion universes agree on exact bucket unions: Q66409 FNM30 vs Q66377 at (50,100],
                  (100,150], (150,inf); Q66386 vs Q66402 (I<=-100bp, P+N); Q66375 vs Q66377 (25,150].
V5 external       Pool A (FN MA5166, UMBS 6.0, WAC 6.934, WALA 35 at 2026-08-31) projected on the HW3 paths vs the
                  Bloomberg BAM projection (1Y 11.7, 3Y 12.5, LT 13.0) and realised CPR (1M 12.8, 3M 15.9).
R1-R5 rates model acceptance checks on any rates model's path sets (spec sent to A. Chatterjee, section 4):
                  R1 discount martingale, R2 fixed-annuity control vs exact, R3 common draws across the five sets,
                  R4 initial mortgage rate equal to HW3's, R5 control C's OAS vs HW3 LMM (combined-SE z).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from . import HW3  # noqa: F401
from src import cashflows, mbs, prepay                    # HW3, unchanged

from . import calibrate as K
from . import data_hw1 as D
from .model import ExtParams, cpr_paths, cpr_static
from .paths_ext import SCENARIOS, Bank, group_stats
from .valuation import ExtValuation

POOL_A = dict(name="FN MA5166 (Pool A, HW1 P7)", coupon=0.06, wac=0.06934, wala_oct26=37, warm_oct26=313,
              bam_1y=11.7, bam_3y=12.5, bam_lt=13.0, cpr_1m=12.8, cpr_1m_aug_sep=(16.8, 18.1), cpr_3m=15.9, cpr_6m=19.6, cpr_12m=27.7)


def v1_nesting(control: ExtParams, bank, cfg, s_ref) -> pd.DataFrame:
    """HW3 engine on the HW3 PathSet vs extended engine on the same paths wrapped as Paths (HW3Bank)."""
    ps = bank.base_pathset
    hw3 = prepay.PrepayParams(control.cpr_turn, control.cpr_max, control.i_star, control.gamma, control.beta)
    inc = cfg.note_rate - (ps.Sp + cfg.s_mort)
    age = np.broadcast_to(np.arange(1, inc.shape[1] + 1)[None, :], inc.shape)
    c3, _ = prepay.cpr_paths(inc, age, hw3)
    ce, _ = cpr_paths(inc, age, control)
    v3, ve = mbs.Valuation(ps, cfg, hw3), ExtValuation(bank.base, cfg, control)
    dp = abs(v3.value(s_ref)[0] - ve.value(s_ref)[0])
    dse = abs(v3.value(s_ref)[1] - ve.value(s_ref)[1])
    doas = abs(v3.oas()[0] - ve.oas()[0])
    rows = [dict(check="V1a CPR function, all paths x 360 months", observed=f"max |dCPR| = {np.max(np.abs(c3 - ce)):.1e}", ok=np.max(np.abs(c3 - ce)) < 1e-14),
            dict(check="V1b price and SE at HW3 base OAS, HW3 engine vs extended engine", observed=f"|dP| = {dp:.1e}; |dSE| = {dse:.1e}", ok=dp < 1e-10 and dse < 1e-10),
            dict(check="V1c OAS at price 100", observed=f"|dOAS| = {1e4 * doas:.1e} bp", ok=1e4 * doas < 1e-6)]
    return pd.DataFrame(rows)


def v2_recovery(truth: ExtParams, info: dict, n_rep=200, seed=7):
    sets = K.datasets(36)
    rmse = {k: float(np.sqrt(np.mean((cpr_static(s.incentive, s.age, truth) - s.cpr) ** 2))) for k, s in sets.items()}

    def synth(noise_rng=None):
        out = {}
        for k, s in sets.items():
            y = cpr_static(s.incentive, s.age, truth)
            if noise_rng is not None:
                y = y + noise_rng.normal(0.0, rmse[k], len(y))
            out[k] = D.Points(s.name, s.incentive, s.age, y, s.n, s.label)
        return out

    start = truth.with_(cpr_turn=0.05, cpr_max=0.40, i_star=0.004, gamma=200.0)       # far from truth
    p_nf, _ = K.fit(start, K.FREE_E2, synth(), starts=K.e2_starts(start))
    rng = np.random.default_rng(seed)
    reps = []
    for _ in range(n_rep):
        p, _ = K.fit(truth, K.FREE_E2, synth(rng), starts=[truth, start.with_(turn_floor=0.3, turn_months=12.0, refi_months=12.0)])
        reps.append([getattr(p, k) for k in K.FREE_E2])
    reps = np.array(reps)
    rows = []
    for j, k in enumerate(K.FREE_E2):
        t = getattr(truth, k)
        rows.append(dict(parameter=k, truth=t, noise_free_fit=getattr(p_nf, k), noise_free_rel_err=abs(getattr(p_nf, k) - t) / abs(t),
                         mc_mean=reps[:, j].mean(), mc_bias=reps[:, j].mean() - t, mc_sd=reps[:, j].std(ddof=1),
                         reported_se=info["se"][k], sd_over_se=reps[:, j].std(ddof=1) / info["se"][k]))
    return pd.DataFrame(rows), rmse


def v4_reconciliation() -> pd.DataFrame:
    rows = []
    q09 = D.load(66409)
    q09 = q09[q09["Product Type"] == "FNM30"]
    q77 = D.load(66377)

    def bw(d, mask, col="CPR 1M"):
        w = d.loc[mask, "Current Remaining Principal Balance"]
        return float(np.sum(w * d.loc[mask, col]) / np.sum(w)), float(d.loc[mask, "Item Count"].sum())

    # exact unions of buckets only (Q66377's lowest bucket is "<=25bp", so (0,50] has no exact counterpart)
    i09, i77 = q09["Refi Incentive (1/10th bp)"], q77["Refi Incentive (1/10th bp)"]
    for lab, m09, m77 in (("(50,100]", i09 == 1000, i77.isin([750, 1000])),
                          ("(100,150]", i09 == 1500, i77.isin([1250, 1500])),
                          ("(150bp,inf)", i09.isin([2000, 29999]), i77 == 29999)):
        a, na = bw(q09, m09)
        b, nb = bw(q77, m77)
        rows.append(dict(check=f"V4a S-curve {lab}: Q66409 FNM30 (LLL module) vs Q66377 (FNM module)", value_1=a, value_2=b,
                         diff_pts=a - b, loan_months_1=na, loan_months_2=nb))
    q86 = D.load(66386)
    q02 = D.load(66402)
    a, na = bw(q86, q86["Loan Age"] >= 0)
    b, nb = bw(q02, (q02["Refi Incentive (1/10th bp)"] == -1000) & q02["Loan Purpose"].isin(["P", "N"]))
    rows.append(dict(check="V4b turnover: Q66386 all ages vs Q66402 I<=-100bp purpose P+N", value_1=a, value_2=b, diff_pts=a - b,
                     loan_months_1=na, loan_months_2=nb))
    q75 = D.load(66375)
    a, na = bw(q75, q75["Loan Age"] >= 0)
    b, nb = bw(q77, (i77 > 250) & (i77 <= 1500))
    rows.append(dict(check="V4c refi: Q66375 all ages vs Q66377 (25,150bp]", value_1=a, value_2=b, diff_pts=a - b,
                     loan_months_1=na, loan_months_2=nb))
    return pd.DataFrame(rows)


def v5_pool_a(models: dict, ps, cfg) -> pd.DataFrame:  # ps: Paths
    """Aged-pool projection on the base HW3 paths: age0 = 35 (WALA 37 in Oct 2026 less 2 months), remaining term
    315 months, WAC 6.934, coupon 6.0, HW3 mortgage-rate convention R_mort = S10 + s_mort.  Burnout state A0 = 0
    for the control (pool history not modelled); beta = 0 in E1/E2."""
    age0 = POOL_A["wala_oct26"] - 2
    n = POOL_A["warm_oct26"] + 2
    rows = []
    for lab, p in models.items():
        v = ExtValuation(ps, cfg, p, age0=age0, wac=POOL_A["wac"], coupon=POOL_A["coupon"], n_months=n)
        rows.append(dict(model=lab, incentive0_bp=1e4 * (POOL_A["wac"] - ps.s10_0 - ps.s_mort), cpr_month1=100 * v.mean_cpr(1),
                         cpr_1y=100 * v.mean_cpr(12), cpr_3y=100 * v.mean_cpr(36), cpr_life=100 * v.lifetime_cpr(), WAL=v.wal()))
    rows.append(dict(model="Bloomberg BAM v1.47.1 (10/22/2026 close; WAL is OAS1 static WAL)", cpr_1y=POOL_A["bam_1y"], cpr_3y=POOL_A["bam_3y"], cpr_life=POOL_A["bam_lt"], WAL=6.09))
    rows.append(dict(model="realised (DES, factor months Aug / Sep / Oct 2026; 3M = 15.9)", cpr_month1=POOL_A["cpr_1m"],
                     cpr_1y=np.nan, cpr_3y=np.nan, cpr_life=np.nan,
                     note="1M CPR 16.8 / 18.1 / 12.8; CPR 3M 15.9; CPR 12M 27.7 (includes the low-rate spring of 2026)"))
    return pd.DataFrame(rows)


R1_DISCRETIZATION_TOL = 2e-5     # time-stepping bias allowed in E[D(0,t)]: 0.002 price points per 100 face


def rates_acceptance(bank: Bank, cfg, P0, control: ExtParams, hw3_oas_bp: float, hw3_oas_se_bp: float, r_mort0: float) -> pd.DataFrame:
    """R1-R5 on one rates model's five path sets.  P0: callable t -> P(0,t) of the curve the model actually discounts on
    (the file's P0 array for external models; for the HW3 LMM, the production curve log-linear between quarterly
    nodes, which is what its discount account reproduces -- HW3 test D2b/D4)."""
    rows, b = [], bank.base
    n = b.S.shape[1]
    t = np.arange(n + 1) / 12.0
    p0 = P0(t)
    G = b.n_groups                                                       # SEs come from G groups: Student-t critical values
    if G < 2:                                                            # single Sobol scramble: no error estimate,
        return _rates_acceptance_single(bank, cfg, p0, control, hw3_oas_bp, hw3_oas_se_bp, r_mort0)   # absolute tolerances
    k1, k2 = float(student_t.ppf(1 - 0.0005, G - 1)), float(student_t.ppf(1 - 0.0015, G - 1))
    worst, dmax, zmax = 0.0, 0.0, 0.0
    for m in range(1, n + 1):                                            # R1 discount martingale, every date
        mu, se = group_stats(b.D[:, m], b.group, b.n_groups)
        d = abs(mu - p0[m])
        dmax = max(dmax, d)
        zmax = max(zmax, d / se if se > 1e-13 else 0.0)
        worst = max(worst, d - k1 * se)                                  # excess over k1 SE (max over 360 correlated dates)
    rows.append(dict(check=f"R1 {bank.label}: E[D(0,t_m)] = P(0,t_m), all {n} dates; tolerance {k1:.1f} SE + 2e-5",
                     observed=f"max |diff| = {dmax:.1e}; max |z| = {zmax:.1f}; max excess over {k1:.1f} SE = {max(worst, 0):.1e}",
                     ok=worst < R1_DISCRETIZATION_TOL))
    a = cashflows.annuity_schedule(100.0, cfg.note_rate, cfg.investor_coupon, n)
    mu, se = group_stats(b.D[:, 1:] @ a.cf, b.group, b.n_groups)       # R2 fixed annuity vs exact on the model curve
    exact = float(a.cf @ p0[1:])
    rows.append(dict(check=f"R2 {bank.label}: fixed-annuity control vs exact (|z| < {k2:.1f})", observed=f"{mu:.4f} vs {exact:.4f} (z = {(mu - exact) / se:+.2f})", ok=abs(mu - exact) / se < k2))
    others = (bank.par_up, bank.par_dn, bank.vol_up, bank.vol_dn)        # R3 common draws: same shocks => the 10Y
    cmin = min(float(np.corrcoef(b.S[:, 119], o.S[:, 119])[0, 1]) for o in others)   # rate at 10y moves together
    rows.append(dict(check=f"R3 {bank.label}: common draws across the five sets (corr of S10 at 10y vs base)",
                     observed=f"min corr = {cmin:.6f}", ok=cmin > 0.99))
    rm = b.s10_0 + b.s_mort
    rows.append(dict(check=f"R4 {bank.label}: initial mortgage rate = HW3", observed=f"S10(0) {100 * b.s10_0:.4f}% + s {100 * b.s_mort:.4f}% = {100 * rm:.4f}%", ok=abs(rm - r_mort0) < 1e-12))
    v = ExtValuation(b, cfg, control)                                    # R5 control OAS vs HW3 LMM
    s, sse, _, _ = v.oas(cfg.market_price)
    z = (1e4 * s - hw3_oas_bp) / np.hypot(1e4 * sse, hw3_oas_se_bp)
    rows.append(dict(check=f"R5 {bank.label}: control C OAS vs HW3 LMM", observed=f"{1e4 * s:.2f} ({1e4 * sse:.2f}) vs {hw3_oas_bp:.2f} ({hw3_oas_se_bp:.2f}) bp, z = {z:+.2f}",
                     ok=abs(z) < 3 if "LMM" in bank.label else True))
    return pd.DataFrame(rows)


R1_ABS_TOL, R2_ABS_TOL = 2e-4, 0.05      # single scramble: |E[D] - P| (0.02 pts per 100) and |annuity - exact| in pts


def _rates_acceptance_single(bank: Bank, cfg, p0, control, hw3_oas_bp, hw3_oas_se_bp, r_mort0) -> pd.DataFrame:
    """R1-R5 for one Sobol scramble.  Sobol points are not iid, so no SE can be formed from the paths; the checks use
    absolute tolerances and R5 compares with the HW3 LMM's own (pseudo-random, iid) SE only."""
    rows, b = [], bank.base
    n = b.S.shape[1]
    dmax = float(np.max(np.abs(b.D[:, 1:].mean(axis=0) - p0[1:])))
    rows.append(dict(check=f"R1 {bank.label}: E[D(0,t_m)] = P(0,t_m), all {n} dates; single scramble, |diff| < {R1_ABS_TOL:g}",
                     observed=f"max |diff| = {dmax:.1e}", ok=dmax < R1_ABS_TOL))
    a = cashflows.annuity_schedule(100.0, cfg.note_rate, cfg.investor_coupon, n)
    mu, exact = float(np.mean(b.D[:, 1:] @ a.cf)), float(a.cf @ p0[1:])
    rows.append(dict(check=f"R2 {bank.label}: fixed-annuity control vs exact; single scramble, |error| < {R2_ABS_TOL:g} pts",
                     observed=f"{mu:.4f} vs {exact:.4f} (error {mu - exact:+.4f} pts)", ok=abs(mu - exact) < R2_ABS_TOL))
    others = (bank.par_up, bank.par_dn, bank.vol_up, bank.vol_dn)
    cmin = min(float(np.corrcoef(b.S[:, 119], o.S[:, 119])[0, 1]) for o in others)
    rows.append(dict(check=f"R3 {bank.label}: common draws across the five sets (corr of S10 at 10y vs base)",
                     observed=f"min corr = {cmin:.6f}", ok=cmin > 0.99))
    rm = b.s10_0 + b.s_mort
    rows.append(dict(check=f"R4 {bank.label}: initial mortgage rate = HW3", observed=f"S10(0) {100 * b.s10_0:.4f}% + s {100 * b.s_mort:.4f}% = {100 * rm:.4f}%", ok=abs(rm - r_mort0) < 1e-12))
    s = ExtValuation(b, cfg, control).oas(cfg.market_price)[0]
    d = 1e4 * s - hw3_oas_bp
    rows.append(dict(check=f"R5 {bank.label}: control C OAS vs HW3 LMM (single scramble: |diff| < 3 HW3 SE)",
                     observed=f"{1e4 * s:.2f} vs {hw3_oas_bp:.2f} bp (diff {d:+.2f}; HW3 SE {hw3_oas_se_bp:.2f})",
                     ok=abs(d) < 3 * hw3_oas_se_bp if "LMM" in bank.label else True))
    return pd.DataFrame(rows)
