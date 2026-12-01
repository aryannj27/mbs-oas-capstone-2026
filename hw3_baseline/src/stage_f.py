"""Stage F: four-factor rate-only prepayment model -- unit tests, staged fit on the synthetic panel, holdout.

Fixed before estimation (not fitted): 30-month seasoning ramp; s_mort = 2.5% (the dataset's constant
mortgage-over-10Y-swap spread column; a labelled classroom assumption); WAC = 7.25%.
Fitted: theta = (CPR_turn, CPR_max, I*, gamma, beta) by bounded least squares on CPR (decimal), training
scenarios only; holdout = 12 whole scenario paths flagged in the file.
Units: incentive I and I* in decimal rate (0.01 = 100bp); gamma in 1/(decimal rate); beta in
1/(decimal rate x year) since A accumulates max(I,0)*dt with dt in years.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from .context import DATA, OUT, CFG_DIR, Context
from .plotting import C, plt, save
from .prepay import PARAM_NAMES, PrepayParams, cpr_paths, logistic, seasoning, smm_from_cpr

LB = np.array([0.0, 0.0, -0.02, 1.0, 0.0])
UB = np.array([0.20, 1.0, 0.03, 2000.0, 100.0])


def load_panel(path=None):
    d = pd.read_csv(path or DATA / "rate_only_prepay_synthetic.csv").sort_values(["scenario_id", "month_index"])
    chk = float(np.max(np.abs(d.borrower_wac_decimal - (d.sofr_swap_10y_decimal + d.mortgage_over_swap_spread_decimal)
                              - d.refinance_incentive_decimal)))
    ids = d.scenario_id.unique()
    n_m = d.groupby("scenario_id").size().iloc[0]
    arr = lambda c: d[c].values.reshape(len(ids), n_m)
    split = d.groupby("scenario_id").train_or_holdout.first().reindex(ids).values
    return dict(df=d, ids=ids, inc=arr("refinance_incentive_decimal"), age=arr("age_months"), cpr=arr("observed_cpr_decimal"),
                s10=arr("sofr_swap_10y_decimal"), train=split == "train", identity_err=chk,
                s_mort=float(d.mortgage_over_swap_spread_decimal.unique()[0]), wac=float(d.borrower_wac_decimal.unique()[0]))


def _resid(x, panel, mask, free, fixed):
    full = fixed.copy()
    full[free] = x
    cpr, _ = cpr_paths(panel["inc"][mask], panel["age"][mask], PrepayParams.from_array(full))
    return (cpr - panel["cpr"][mask]).ravel()


def fit(panel, free, x0, mask=None, starts=None):
    mask = panel["train"] if mask is None else mask
    fixed = np.asarray(x0, float).copy()
    free = np.asarray(free)
    best = None
    for s in (starts or [x0]):
        s = np.asarray(s, float)
        r = least_squares(_resid, np.clip(s[free], LB[free] + 1e-9, UB[free] - 1e-9), bounds=(LB[free], UB[free]),
                          args=(panel, mask, free, fixed), x_scale="jac", xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=5000)
        if best is None or r.cost < best.cost:
            best = r
    full = fixed.copy()
    full[free] = best.x
    J = best.jac
    dof = max(1, J.shape[0] - J.shape[1])
    s2 = 2 * best.cost / dof
    try:
        se = np.sqrt(np.diag(np.linalg.inv(J.T @ J) * s2))
    except np.linalg.LinAlgError:
        se = np.full(len(free), np.nan)
    se_full = np.full(5, np.nan)
    se_full[free] = se
    at_bound = [PARAM_NAMES[i] for i, v in zip(free, best.x) if min(v - LB[i], UB[i] - v) < 1e-6 * max(1, UB[i] - LB[i])]
    return PrepayParams.from_array(full), se_full, at_bound


def rmse(panel, p, mask):
    cpr, _ = cpr_paths(panel["inc"][mask], panel["age"][mask], p)
    return float(np.sqrt(np.mean((cpr - panel["cpr"][mask]) ** 2)))


def unit_tests(p: PrepayParams) -> list[dict]:
    rows = []
    add = lambda t, obs, ok: rows.append(dict(test=t, observed=obs, status="PASS" if ok else "FLAG"))
    c, _ = cpr_paths(np.full((1, 60), -0.10), np.full((1, 60), 48), p)
    add("turnover: deep negative incentive -> S*CPR_turn", f"CPR(-10%) = {c[0,-1]:.6f} vs CPR_turn {p.cpr_turn:.6f}", abs(c[0, -1] - p.cpr_turn) < 1e-6)
    g = logistic(np.array([p.i_star - 0.01, p.i_star, p.i_star + 0.01]), p.i_star, p.gamma)
    add("logistic: G(I*)=0.5, increasing, bounded in (0,1)", f"G = {np.round(g,6).tolist()}",
        abs(g[1] - 0.5) < 1e-12 and g[0] < g[1] < g[2] and 0 < g[0] and g[2] < 1)
    sa = seasoning(np.array([0, 3, 12, 15, 30, 48]))
    add("seasoning: min(1, age/30)", f"S(0,3,12,15,30,48) = {sa.tolist()}", np.allclose(sa, [0, 0.1, 0.4, 0.5, 1, 1]))
    inc = np.array([[0.01, -0.02, 0.01, 0.0]])
    _, A = cpr_paths(inc, np.full((1, 4), 40), p)
    add("burnout: A accumulates max(I,0)/12 only; H=exp(-beta A) decreasing",
        f"A = {np.round(A[0],6).tolist()}", np.allclose(A[0], np.cumsum(np.maximum(inc[0], 0) / 12)))
    add("SMM = 1-(1-CPR)^(1/12)", f"SMM(0.3) = {float(smm_from_cpr(0.3)):.8f}", abs((1 - smm_from_cpr(0.3)) ** 12 - 0.7) < 1e-14)
    return rows


def run_stage_f(ctx: Context):
    out_dir = OUT / "F"
    out_dir.mkdir(parents=True, exist_ok=True)
    panel = load_panel()
    tr, ho = panel["train"], ~panel["train"]
    neg = int(np.sum(panel["cpr"] <= 0))
    steps = []
    # (i) turnover only on low-incentive, seasoned observations (refi assumed off)
    x0 = np.array([0.05, 0.0, 0.0, 100.0, 0.0])
    low = panel["inc"] < -0.005
    sel = tr[:, None] & low & (panel["age"] >= 30)
    turn_i = float(np.mean(panel["cpr"][sel]))
    p_i = PrepayParams.from_array([turn_i, 0, 0, 100, 0])
    steps.append(("(i) turnover only (seasoned, I < -50bp)", p_i, np.full(5, np.nan), []))
    # (ii) add the S-curve (CPR_max, I*, gamma), no burnout
    starts = [[turn_i, cm, ist, gm, 0.0] for cm in (0.2, 0.5) for ist in (0.0, 0.005, 0.01) for gm in (50, 200, 600)]
    p_ii, se_ii, b_ii = fit(panel, [0, 1, 2, 3], starts[0], starts=starts)
    steps.append(("(ii) + S-curve (beta = 0)", p_ii, se_ii, b_ii))
    # (iii) add burnout using the different past rate histories
    starts3 = [list(p_ii.as_array()[:4]) + [b] for b in (1.0, 5.0, 10.0, 20.0)]
    p_iii, se_iii, b_iii = fit(panel, [0, 1, 2, 3, 4], starts3[0], starts=starts3)
    steps.append(("(iii) + burnout (all five)", p_iii, se_iii, b_iii))
    rows = []
    for name, p, se, ab in steps:
        r = dict(step=name, **dict(zip(PARAM_NAMES, p.as_array())), **{f"se_{k}": v for k, v in zip(PARAM_NAMES, se)},
                 train_rmse=rmse(panel, p, tr), holdout_rmse=rmse(panel, p, ho), params_at_bound=", ".join(ab) or "none")
        rows.append(r)
    fp = pd.DataFrame(rows)
    fp.loc[0, ["cpr_max", "i_star", "gamma", "beta"]] = np.nan     # step (i) fits turnover only; others not estimated
    p = p_iii
    bounds = pd.DataFrame(dict(param=PARAM_NAMES, lower=LB, upper=UB, fitted=p.as_array(),
                               units=["decimal CPR", "decimal CPR", "decimal rate", "1/decimal rate", "1/(decimal rate x yr)"]))
    fp.to_csv(out_dir / "F_parameters.csv", index=False)
    bounds.to_csv(out_dir / "F_parameter_bounds.csv", index=False)
    pd.Series(dict(zip(PARAM_NAMES, p.as_array())) | dict(s_mort=panel["s_mort"], wac=panel["wac"], seasoning_months=30)).to_csv(
        CFG_DIR / "prepay_params.csv", header=["value"])

    # ---------------- tests F1-F4
    tests = unit_tests(p)
    add = lambda t, obs, ok: tests.append(dict(test=t, observed=obs, status="PASS" if ok else "FLAG"))
    add("data: incentive identity WAC - (S10 + s_mort) = I", f"max err {panel['identity_err']:.1e}", panel["identity_err"] < 1e-12)
    add("data: observations with CPR <= 0 (kept; synthetic noise floored at 0)", f"{neg} of {panel['cpr'].size}", True)
    I = np.linspace(-0.025, 0.025, 201)
    s_curve = p.cpr_turn + p.cpr_max * logistic(I, p.i_star, p.gamma)
    add("F1 S-curve: CPR(-250bp) near turnover, rising then levelling", f"CPR(-250bp)={s_curve[0]:.4f}, CPR(0)={s_curve[100]:.4f}, CPR(+250bp)={s_curve[-1]:.4f}, turn+max={p.cpr_turn+p.cpr_max:.4f}",
        s_curve[0] - p.cpr_turn < 0.01 and np.all(np.diff(s_curve) >= 0) and (p.cpr_turn + p.cpr_max - s_curve[-1]) < 0.01)
    ages = np.array([3, 12, 30, 48])
    cs = seasoning(ages) * (p.cpr_turn + p.cpr_max * logistic(0.01, p.i_star, p.gamma))
    add("F2 seasoning at I=+100bp, ages 3/12/30/48", " / ".join(f"{v:.4f}" for v in cs), cs[2] == cs[3] and cs[0] < cs[1] < cs[2])
    # F3 burnout: same final 10Y swap, different histories
    n = 60
    s_final = 0.045
    hist_low = np.where(np.arange(n) < 36, 0.0325, s_final)            # sustained low rates for 3 years
    hist_flat = np.full(n, s_final)
    incs = panel["wac"] - (np.vstack([hist_low, hist_flat]) + panel["s_mort"])
    age = np.arange(1, n + 1) + 30
    cpr, A = cpr_paths(incs, np.broadcast_to(age, incs.shape), p)
    H = np.exp(-p.beta * A)
    refi = H * p.cpr_max * logistic(incs, p.i_star, p.gamma)
    add("F3 burnout: same final S10, previously-incentivised path has higher A, lower H and lower refi CPR",
        f"A {A[0,-1]:.4f} vs {A[1,-1]:.4f}; H {H[0,-1]:.4f} vs {H[1,-1]:.4f}; CPR {cpr[0,-1]:.4f} vs {cpr[1,-1]:.4f}",
        A[0, -1] > A[1, -1] and H[0, -1] < H[1, -1] and cpr[0, -1] < cpr[1, -1])
    cho, _ = cpr_paths(panel["inc"][ho], panel["age"][ho], p)
    allc, _ = cpr_paths(panel["inc"], panel["age"], p)
    smm = smm_from_cpr(allc)
    add("F4 holdout CPR RMSE (12 whole scenarios)", f"{rmse(panel, p, ho):.5f} (train {rmse(panel, p, tr):.5f})", rmse(panel, p, ho) < 1.5 * rmse(panel, p, tr))
    add("F4 limits on the panel: 0 <= CPR < 1 and 0 <= SMM < 1", f"CPR in [{allc.min():.4f},{allc.max():.4f}], SMM max {smm.max():.4f}",
        allc.min() >= 0 and allc.max() < 1 and smm.min() >= 0 and smm.max() < 1)
    Ag = np.linspace(0, 0.2, 21)
    grid_inc = np.linspace(-0.03, 0.03, 121)
    dmono = np.min(np.diff(p.cpr_turn + np.exp(-p.beta * Ag)[:, None] * p.cpr_max * logistic(grid_inc, p.i_star, p.gamma)[None, :], axis=1))
    add("F4 lower mortgage rate (higher I) never lowers CPR at fixed burnout", f"min dCPR on grid = {dmono:.2e}", dmono >= 0)
    ft = pd.DataFrame(tests)
    ft.to_csv(out_dir / "F_tests.csv", index=False)

    # ---------------- figures
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    for c, a in zip(C, (0.0, 0.01, 0.03)):
        ax[0].plot(1e4 * I, 100 * (p.cpr_turn + np.exp(-p.beta * a) * p.cpr_max * logistic(I, p.i_star, p.gamma)), color=c,
                   label=f"A = {a:g} (H = {np.exp(-p.beta*a):.2f})")
    ax[0].axhline(100 * p.cpr_turn, color=C[4], ls=":", lw=0.8, label="turnover")
    ax[0].axvline(1e4 * p.i_star, color=C[4], ls="--", lw=0.6)
    ax[0].set(xlabel="refinance incentive I = WAC - R_mort (bp)", ylabel="CPR (%)", title="F1: S-curve, age >= 30m")
    ax[0].legend(fontsize=7)
    Ia = np.linspace(-0.025, 0.025, 101)
    for c, ag in zip(C, ages):
        ax[1].plot(1e4 * Ia, 100 * seasoning(ag) * (p.cpr_turn + p.cpr_max * logistic(Ia, p.i_star, p.gamma)), color=c, label=f"age {ag}m")
    ax[1].set(xlabel="refinance incentive (bp)", ylabel="CPR (%)", title="F2: seasoning ramp (A = 0)")
    ax[1].legend(fontsize=7)
    save(fig, out_dir / "F_rate_response.png")

    fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
    lab = ["3y of low rates, then 4.5%", "flat 4.5%"]
    for k in range(2):
        ax[0].plot(np.arange(1, n + 1), 100 * np.vstack([hist_low, hist_flat])[k], color=C[k], label=lab[k])
        ax[1].plot(np.arange(1, n + 1), H[k], color=C[k])
        ax[2].plot(np.arange(1, n + 1), 100 * cpr[k], color=C[k])
    ax[0].set(xlabel="month", ylabel="10Y swap (%)", title="F3: rate histories")
    ax[1].set(xlabel="month", ylabel="burnout H = exp(-beta A)", title="burnout multiplier")
    ax[2].set(xlabel="month", ylabel="CPR (%)", title="CPR (same final rate)")
    ax[0].legend(fontsize=7)
    save(fig, out_dir / "F_burnout_paths.png")

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    ax[0].scatter(100 * panel["cpr"][ho].ravel(), 100 * cho.ravel(), s=3, alpha=0.4, color=C[0])
    lim = [0, 100 * max(panel["cpr"].max(), cho.max())]
    ax[0].plot(lim, lim, color="k", lw=0.6)
    ax[0].set(xlabel="observed CPR (%)", ylabel="fitted CPR (%)", title=f"F4: holdout (12 scenarios), RMSE {100*rmse(panel,p,ho):.2f}%")
    hid = np.where(ho)[0][:3]
    for c, i in zip(C, hid):
        k = list(np.where(ho)[0]).index(i)
        ax[1].plot(panel["age"][i], 100 * panel["cpr"][i], ".", ms=2, color=c)
        ax[1].plot(panel["age"][i], 100 * cho[k], color=c, lw=1, label=f"scenario {panel['ids'][i]}")
    ax[1].set(xlabel="loan age (months)", ylabel="CPR (%)", title="holdout paths: observed (dots) vs fitted")
    ax[1].legend(fontsize=7)
    save(fig, out_dir / "F_holdout_fit.png")
    return p, fp, ft
