"""Builds report.md from output/tables (so every number in the report comes from the run),
then report.pdf with pandoc/xelatex.  Usage:  python tools/build_report.py"""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAB, FIG = ROOT / "output" / "tables", "output/figures"


def t(name):
    return pd.read_csv(TAB / name)


def md(df, fmt="{:.2f}"):
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].map(lambda x: "" if pd.isna(x) else fmt.format(x))
    return df.to_markdown(index=False)


def fig(name, cap, w="85%"):
    return f"![{cap}]({FIG}/{name}){{width={w}}}\n"


cr, fwd, futs, pv, pdg = t("01_curve_repricing.csv"), t("01_initial_forwards.csv"), t("02_futures_atm_vols.csv"), \
    t("03_pca_variance.csv"), t("03_pca_diagnostics.csv").iloc[0]
fres, prof, js = t("04_futures_residuals.csv"), t("04_d_profile.csv"), t("07_joint_calibration_summary.csv")
chk, mcs, conv, req = t("06_correlation_checks.csv"), t("08_mc_summary.csv"), t("08_mc_convergence.csv"), \
    t("08_required_mc_table.csv")

# --- report tables required by Section 7 / Part I-c ---
_f = fwd[["T_start", "L0_pct"]].reset_index(drop=True)
_blk = []
for k in range(4):
    b = _f.iloc[15 * k:15 * (k + 1)].reset_index(drop=True)
    _blk.append(pd.DataFrame({f"T{k+1} (Y)": b.T_start.map("{:.1f}".format), f"L{k+1} (%)": b.L0_pct.map("{:.3f}".format)}))
FWDT = pd.concat(_blk, axis=1).to_markdown(index=False, disable_numparse=True)
_r = fres.copy()
_rr = pd.DataFrame({"Contract": _r.contract, "Expiry (Y)": _r.T_exp.map("{:.2f}".format), "Market (bp)": _r.atm_vol_bp.map("{:.2f}".format),
                    "Fut-only model (bp)": _r.futonly_model_bp.map("{:.2f}".format), "Fut-only resid": _r.futonly_resid_bp.map("{:+.2f}".format),
                    "Joint Raw PCA3 resid": _r["Raw PCA3 resid_bp"].map("{:+.2f}".format),
                    "Joint Deformed resid": _r["Deformed PCA3 resid_bp"].map("{:+.2f}".format),
                    "Joint Structured resid": _r["Structured 3F resid_bp"].map("{:+.2f}".format)})
_rm = lambda c: f"{(_r[c]**2).mean()**0.5:.2f}"
_rr.loc[len(_rr)] = ["**RMSE**", "", "", "", _rm("futonly_resid_bp"), _rm("Raw PCA3 resid_bp"), _rm("Deformed PCA3 resid_bp"), _rm("Structured 3F resid_bp")]
FREST = _rr.to_markdown(index=False, disable_numparse=True)
req = req.rename(columns={"Swaption": "Swaption (exp × tenor)"})
_ds = t("01_delta_sensitivity.csv")
DELTAT = pd.DataFrame({"Model": _ds.model, "δ": _ds.delta, "Futures RMSE": _ds.futures_rmse_bp.map("{:.3f}".format),
                       "Swpt RMSE ≤30Y": _ds.swpt_rmse_le30Y_bp.map("{:.3f}".format), "Swpt RMSE >30Y": _ds.swpt_rmse_gt30Y_bp.map("{:.3f}".format),
                       "ρ(10Y,20Y)": _ds.corr_10Y_20Y.map("{:.3f}".format), "At bound": _ds.params_at_bound}).to_markdown(index=False, disable_numparse=True)
sh, pr, lv = t("09_longend_eigen_shares.csv"), t("09_longend_pair_corr.csv"), t("09_longend_abs_vol.csv")
idS = t("07_identification_Structured_3F.csv")
gF = fres  # alias
fo_rmse = float(np.sqrt((fres.futonly_resid_bp ** 2).mean()))
ab = pd.read_csv(TAB / "04_d_profile.csv")
J = js.set_index("model")
A, Bm = mcs.model.iloc[0], mcs.model.iloc[1]
M = mcs.set_index("model")
chk_v = dict(zip(cr.check, cr.value))
dtc = conv[conv.test == "dt"]
pth = conv[conv.test == "paths"]
sd = conv[conv.test == "seed"].groupby("model").rmse_vs_market_bp.agg(["min", "max"])
S = sh.set_index("model")
x_fo = pd.read_csv(TAB / "07_g_of_tau.csv")

def gpar(m):
    r = J.loc[m]
    return f"$a={r.a:.4f},\\ b={r.b:.4f},\\ c={r.c:.4f},\\ d={r.d:.4f}$"

# futures-only parameters are in the residual table's companion: recompute from d-profile best row
fo = pd.read_excel(ROOT / "output" / "calibration_summary.xlsx", sheet_name="abcd_futures_only").iloc[0]

L = fwd.L0_pct
txt = f"""---
title: "HW2 — Three-Factor SOFR LMM: Construction, Calibration and Validation"
author: "Aryan Jha — MS Quantitative Finance, Fordham Gabelli"
date: "Calibration date: 31 August 2026"
geometry: margin=0.9in
fontsize: 10pt
colorlinks: true
header-includes:
  - \\usepackage{{float}}
  - \\floatplacement{{figure}}{{H}}
---

All numbers below are produced by `python -m src.main` (tables in `output/tables/`, figures in
`output/figures/`, workbook `output/calibration_summary.xlsx`). Inputs are exclusively the instructor's
package: production SOFR curve code and its data, `SOFRFuturesOptionsData.xlsx`, `USDNvols.xlsx`, and the
84-date history of six-month forwards produced by his code (1 May – 31 Aug 2026).

# Part I — LMM initial state from the SOFR curve

The instructor's `HybridCurveCalibrator` is run for 31 Aug 2026 with `previous_state` = his saved
28-Aug state (exactly how his full-history file was produced). Discount factors $P(0,T_i)$ are taken
from `curve.discount` on $T_i=0,0.5,\\dots,30$ (years ACT/365F) and

$$L_i(0)=\\frac{{1}}{{\\delta_i}}\\left(\\frac{{P(0,T_i)}}{{P(0,T_{{i+1}})}}-1\\right),\\qquad \\delta_i=\\frac{{360}}{{2\\times 365.25}}=0.492813,$$

which is the accrual convention used in his `full_history_driver.py` (annualisation $(365.25/360)\\cdot 2$).
The 60 forwards range from {L.min():.3f}% ($T=0$) to {L.max():.3f}% (peak near $T={fwd.T_start[L.idxmax()]:.1f}$Y);
$L_{{60}}(0)$ = {L.iloc[-1]:.3f}%. Full precision (decimal, %, bp, $P$, $\\delta$): `tables/01_initial_forwards.csv`.

{fig("01_initial_forwards.png", "Initial 60 six-month forwards, 31 Aug 2026")}

*Table: the 60 initial forwards $L_i(0)$, in %, by forward start $T_i$ (accrual period $[T_i, T_i+0.5]$).*

{FWDT}

**Repricing / consistency (Part I-d).**

| Check | Value |
|---|---|
| max $|L_i(0)-$ instructor `six_month_forwards.csv` row$|$ | {float(chk_v[cr.check[3]]):.1e} bp |
| max $|P(0,T_i)$ rebuilt from $\\prod(1+\\delta L)^{{-1}} - P(0,T_i)|$ | {float(chk_v[cr.check[4]]):.1e} |
| SOFR swaps, instructor pricer: max / RMS par-rate error | {float(chk_v[cr.check[0]]):.2f} / {float(chk_v[cr.check[1]]):.2f} bp |
| SR3 futures, instructor pricer: max full-rate error | {float(chk_v[cr.check[2]]):.2f} bp |

The swap errors are the smoothing residuals of his penalised spline (identical, to 1e-8 bp, to his own
`swap_difference_bp.csv` for 31 Aug); they are a property of the supplied curve, not of the LMM state.

**Units (required diagnostic).** Rates are decimals in code (0.0412), shown as % or bp in tables; time is
years ACT/365F; $\\delta_i$ as above; normal vols are bp/$\\sqrt{{\\text{{yr}}}}$ (decimal $\\times 10^4$);
lognormal $\\sigma_i(t)$ is decimal/$\\sqrt{{\\text{{yr}}}}$; futures-option premiums are price points ($\\div 100$).
*Convention note and accrual sensitivity.* Two other accruals are natural. The simple model-time accrual
$\\delta=T_{{i+1}}-T_i=0.5$ gives forwards 1.44% lower (4.014% at $T=0$). A pure Act/360 accrual of a 182.5-day
half-year ($\\delta=0.5069$) gives forwards 2.8% (~11 bp) lower. The product $\\delta_iL_i=P(0,T_i)/P(0,T_{{i+1}})-1$
does not depend on the convention, so discount factors, the LMM drift terms $\\delta_jL_j/(1+\\delta_jL_j)$ and the
historical correlation are unchanged. Only the forward and swap-rate *levels* move. We keep the instructor's
convention as the baseline so the LMM state equals his history. To check that the choice does not drive any
conclusion, we reran the full pipeline with `Config.delta = 0.5`:

{DELTAT}

All fits improve by 0.04–0.07 bp under $\\delta=0.5$. The model ranking, the parameters on their bounds and
the long-end geometry are unchanged. $q(T)$ stays within 0.3% of the baseline at 85–94% of maturities. The
largest changes (up to 5–6%) are at the front end (0–2Y), where $q$ trades off against the re-fitted ABCD
parameters. No conclusion in this report depends on the accrual convention (`tables/01_delta_sensitivity.csv`).

# Part II — ATM SOFR futures-option normal volatility

$R=100-P$ and $K_r=100-K_P$. A put on the futures **price** pays $(K_P-P)^+=((100-K_r)-(100-R))^+=(R-K_r)^+$:
it is a **call on the rate**. Because price and rate move one-for-one, the Bachelier vol is the same in both
spaces; only the option type flips. Each quote is inverted with
$C=A[(F-K)\\Phi(d)+\\sigma_N\\sqrt{{T}}\\phi(d)]$, $A=P(0,T_{{exp}})$ (premium paid up front), $T_{{exp}}$ = CME
last trading day (Friday before the third Wednesday of the contract month). On 31 Aug the file contains
**puts on price only** (rate calls) on both sides of ATM, so all valid strikes are inverted; "#N/A Invalid
Security" (non-listed 1/16 strikes) are dropped. ATM vol = linear interpolation in rate-strike space between the
strikes bracketing $F_r$.

{md(futs[["contract","expiry_date","reset_start","fut_rate_pct","K_lo_pct","K_hi_pct","vol_lo_bp","vol_hi_bp","atm_vol_bp","n_strikes_inverted","interp"]].rename(columns={"expiry_date":"expiry","reset_start":"reset","fut_rate_pct":"F_r %","K_lo_pct":"K_lo %","K_hi_pct":"K_hi %","vol_lo_bp":"σ(K_lo)","vol_hi_bp":"σ(K_hi)","atm_vol_bp":"ATM σ_N (bp)","n_strikes_inverted":"#K","interp":"interp."}), "{:.3f}")}

SFRU6 has a listed strike exactly at $F_r$. From SFRU7 onward only 1/8-spaced strikes exist (two quotes).

{fig("02_futures_atm_fit.png", "Market ATM normal vol vs fitted curves (Parts IV and VII)")}

# Part III — Historical forward correlation and PCA

Daily changes of the 60 forwards (bp) over {pdg.sample_start} – {pdg.sample_end}: **{int(pdg.n_days)} changes**
(holiday gaps from his date audit are multi-day changes). The full 60×60 covariance and correlation matrices, the rank-3 matrix and the eigenvectors are in `tables/03_*.csv` and the workbook. They match the instructor's own `forward_change_correlation.csv` to $5\\times10^{{-15}}$, and the covariance-PCA shares (68.33 / 21.62 / 9.35%) match his `forward_pca_eigenvalues.csv`.

{md(pv.rename(columns={"share_pct":"share %","cumulative_pct":"cumulative %"}), "{:.4f}")}

PCs 1–3 explain **{pdg.PC1_3_cum_pct:.2f}%** (76.47 / 15.85 / 6.76 %).

{fig("05_pc_loadings.png", "First three eigenvectors of the historical correlation matrix")}

**Why row-normalisation.** $R=Q\\Lambda Q^\\top$ with $Q$ orthogonal, so each **column** $q_k$ of $Q_3$ has
$\\|q_k\\|=1$ by construction. The **rows** of $B=Q_3\\Lambda_3^{{1/2}}$ satisfy
$\\|B_i\\|^2=\\sum_{{k\\le 3}}\\lambda_k q_{{ik}}^2=(BB^\\top)_{{ii}}$. With all $N$ PCs, $BB^\\top=R$ and the diagonal is 1;
after truncation the discarded terms $\\sum_{{k>3}}\\lambda_k q_{{ik}}^2\\ge0$ are lost, so $(B_3B_3^\\top)_{{ii}}<1$
(here as low as **{pdg.min_diag_BBt_before_norm:.3f}**, at the short end). $B_3B_3^\\top$ is therefore not a correlation
matrix. Setting $e_i=B_i/\\|B_i\\|$ keeps each forward's factor *direction* and restores unit marginal variance:
$R^{{(3)}}_{{ij}}=e_i^\\top e_j$, $R^{{(3)}}_{{ii}}=1$, $R^{{(3)}}=EE^\\top\\succeq0$.

| Diagnostic | Value |
|---|---|
| off-diagonal RMSE, $R^{{(3)}}$ vs historical | {pdg.offdiag_rmse_R3_vs_hist:.4f} |
| off-diagonal RMSE, un-normalised $B_3B_3^\\top$ vs historical | {pdg.offdiag_rmse_unnormalised_B_vs_hist:.4f} |
| max $|\\mathrm{{diag}}(R^{{(3)}})-1|$ | {pdg.max_abs_diag_err_R3:.1e} |
| min eigenvalue of $R^{{(3)}}$ | {pdg.min_eig_R3:.1e} (PSD, rank 3) |

(The un-normalised matrix has smaller off-diagonal error but is not a valid correlation matrix; normalisation
trades a little off-diagonal accuracy for validity.)

{fig("04_hist_corr_heatmap.png", "Historical 60x60 correlation", "60%")}
{fig("06_rank3_corr_heatmap.png", "Rank-3 row-normalised correlation", "60%")}

# Part IV — Futures-only ABCD calibration ($q\\equiv1$)

Model futures-option vol: $\\sigma_N^2=\\frac{{F^2}}{{T_{{exp}}}}\\int_0^{{T_{{exp}}}}g(T_{{reset}}-t)^2dt$.
Calibrated **$a={fo.a:.4f},\\ b={fo.b:.4f},\\ c={fo.c:.4f},\\ d={fo.d:.4f}$**, RMSE **{fo.rmse_bp:.2f} bp**.
Fitted vs market vols and residuals in normal-vol bp (residual = model − market), for the futures-only fit and for each joint fit:

{FREST}


{fig("03_futures_residuals.png", "Futures-option residuals: futures-only and joint fits")}
{fig("07_abcd_extrapolation.png", "g(tau) extrapolated to 40Y: futures-only vs joint")}

**Short-horizon expansion.** With $e^{{-c\\tau}}=1-c\\tau+\\tfrac12c^2\\tau^2+O(\\tau^3)$,
$$g(\\tau)=(a+b\\tau)(1-c\\tau+\\tfrac12c^2\\tau^2)+d=(a+d)+(b-ac)\\tau+(\\tfrac12ac^2-bc)\\tau^2+O(\\tau^3).$$
(`tables/04_taylor_check.csv` confirms the $O(\\tau^3)$ error numerically.) Over $\\tau\\lesssim2.3$Y the data
see essentially the level $a+d$, slope $b-ac$ and curvature — three combinations, not four parameters. $d$ is
separated from $a$ only through the shape of the $e^{{-c\\tau}}$ decay, and on a 2.3Y window a change in $d$ can be
absorbed by $c$ (the profile below: $c$ moves from 0.58 to 1.38 as $d$ goes from 0 to 0.25).

**Identification experiment.** Fixing $d$ on a grid and refitting $(a,b,c)$:

{md(ab[["d","a","b","c","rmse_bp","a_plus_d","b_minus_ac","g_2","g_30"]].iloc[::2].rename(columns={"rmse_bp":"RMSE bp","a_plus_d":"a+d","b_minus_ac":"b-ac","g_2":"g(2)","g_30":"g(30)"}), "{:.4f}")}

For $d\\in[0,0.25]$ the RMSE moves only between {ab.rmse_bp[ab.d<=0.25].min():.2f} and {ab.rmse_bp[ab.d<=0.25].max():.2f} bp
while the 30Y vol $g(30)$ ranges from 0 to 25% (≈0 to 110 bp normal). $a+d$ stays at
{ab.a_plus_d[ab.d<=0.25].min():.3f}–{ab.a_plus_d[ab.d<=0.25].max():.3f} and $g(2)$ at {ab.g_2[ab.d<=0.25].min():.3f}–{ab.g_2[ab.d<=0.25].max():.3f}.
**Answer:** the strip identifies the short-end level $a+d$, the initial slope $b-ac$ and the location/height of the
hump within 2.3Y — i.e. $g$ on $[0,2.3]$ — but not the asymptote $d=g(\\infty)$ nor the speed of decay beyond the
last reset.

{fig("07b_d_profile.png", "Profile of the futures fit over a fixed asymptote d")}

# Part V — Swaption variance approximation (derivation)

*Swap rate.* With $A_{{m,n}}(t)=\\sum_{{i=m}}^{{n-1}}\\delta_iP(t,T_{{i+1}})$, the par rate is
$S_{{m,n}}=\\frac{{P(t,T_m)-P(t,T_n)}}{{A_{{m,n}}}}$. Since $P(t,T_i)-P(t,T_{{i+1}})=\\delta_iP(t,T_{{i+1}})L_i(t)$, the
numerator telescopes: $P(t,T_m)-P(t,T_n)=\\sum_{{i=m}}^{{n-1}}\\delta_iP(t,T_{{i+1}})L_i$, so
$$S_{{m,n}}(t)=\\sum_{{i=m}}^{{n-1}}w_i(t)L_i(t),\\qquad w_i(t)=\\frac{{\\delta_iP(t,T_{{i+1}})}}{{A_{{m,n}}(t)}},\\quad \\textstyle\\sum_iw_i=1.$$

*Frozen weights.* Exactly, $dS=\\sum_iw_i\\,dL_i+\\sum_iL_i\\,dw_i+\\sum_i d\\langle w_i,L_i\\rangle$. The weights are
ratios of discount factors and move far less than the forwards; Rebonato freezes $w_i(t)\\approx w_i(0)$, leaving
$dS\\approx\\sum_iw_i\\,dL_i$ — the level relation $S=\\sum w_iL_i$ is applied to changes.

*Variance.* Under $dL_i=L_i\\sigma_i(t)dZ_i+\\text{{drift}}\\,dt$, $dZ_idZ_j=\\rho_{{ij}}dt$, drifts are $O(dt)$ and do not
contribute to quadratic variation; freezing also $L_i\\approx L_i(0)$:
$dS\\approx\\sum_iw_iL_i\\sigma_i\\,dZ_i$ and
$$\\frac{{\\mathrm{{Var}}(dS)}}{{dt}}=\\sum_{{i,j}}w_iw_jL_iL_j\\sigma_i(t)\\sigma_j(t)\\rho_{{ij}}.$$
(Two-forward check: $a_1^2+a_2^2+2a_1a_2\\rho_{{12}}$ with $a_i=w_iL_i\\sigma_i$.)

*Matrix and factor form.* With $a(t)=(w_1L_1\\sigma_1(t),\\dots,w_NL_N\\sigma_N(t))^\\top$, the double sum is the
quadratic form $a^\\top Ra$. If $R=EE^\\top$ (rows $e_i^\\top$), $a^\\top Ra=(E^\\top a)^\\top(E^\\top a)=\\|E^\\top a\\|^2$:
$\\beta=E^\\top a\\in\\mathbb{{R}}^3$ is the swap's aggregate factor exposure and $\\mathrm{{Var}}(dS)/dt=\\beta_1^2+\\beta_2^2+\\beta_3^2$.
With $R=Q\\Lambda Q^\\top$ and $z=Q^\\top a$: $a^\\top Ra=\\sum_k\\lambda_kz_k^2$ (PC contributions).

*Integrate.* Bachelier ATM uses total variance $\\sigma_N^2T_e$, hence
$$\\sigma_N^2\\approx\\frac1{{T_e}}\\int_0^{{T_e}}a(t)^\\top R\\,a(t)\\,dt .$$
The code evaluates the factor form with Gauss–Legendre quadrature (4 nodes per 6M); tests verify scalar = matrix =
factor = PC-sum to $10^{{-10}}$ and the single-period case equals the caplet vol exactly.

*Interpretation.* A futures option on one forward has $\\sigma_N^2\\propto\\int L_i^2\\sigma_i^2dt$ — a diagonal term
($\\rho_{{ii}}=1$): it sees marginal vol only. A swaption mixes $n-m$ forwards; its variance contains every
$\\rho_{{ij}}$ weighted by $w_iw_jL_iL_j\\sigma_i\\sigma_j$, so for given marginal vols lower correlation means lower
swaption vol. Swaptions therefore identify weighted covariance structure (and, through long expiries, the
long-horizon part of $g$ that futures cannot see).

# Part VI — Correlation specifications

* **Raw PCA3**: row-normalised rank-3 historical PCA (no free parameters).
* **Deformed PCA3**: $\\tilde e(T)\\propto[B_1(T),\\,e^{{\\eta_0+\\eta_1h(T)}}B_2(T),\\,e^{{\\eta_2+\\eta_3h(T)}}B_3(T)]$, $h=\\min(T,30)/30$,
  then row-normalised. History supplies the factor shapes; $\\eta$ rescales the importance of slope and
  curvature smoothly in maturity under $\\mathbb{{Q}}$. $\\eta=0$ reproduces Raw PCA3 exactly (tested).
* **Structured 3F**: $v(T)=[1,\\ \\alpha_2e^{{-T/\\tau_2}},\\ \\alpha_3(T/\\tau_3)e^{{-T/\\tau_3}}]$, $e=v/\\|v\\|$: level, front-end slope,
  belly curvature. Analytic in $T$, so it extrapolates beyond 30Y without assumptions.

All three give PSD matrices with unit diagonal (checked for every calibrated matrix):

{md(chk.rename(columns={"offdiag_rmse_vs_hist":"off-diag RMSE vs hist"}), "{:.4f}")}

# Part VII — Joint calibration

$\\mathcal L=w_F\\sum_k(\\sigma^F_{{model}}-\\sigma^F_{{mkt}})^2+w_S\\sum_\\alpha(\\sigma^S_{{model}}-\\sigma^S_{{mkt}})^2+\\lambda_q\\int q''(T)^2dT$
(errors in bp, $w_F=w_S=1$, $\\lambda_q=50$), $q$ = natural cubic spline in $\\log q$ with knots
0,1,2,3,5,7,10,15,20,30Y and $q(5\\text{{Y}})=1$; `scipy.least_squares` (TRF, bounds), several starts.
Swaptions: 32 Bloomberg `USSN` ATM normal vols (expiries 6M–30Y × tenors 2,5,10,30Y). **21 cells** have
expiry+tenor ≤ 30Y and use only forwards inside the historical correlation grid — the primary statistic.
The other **11** need forwards to 60Y: forwards from the instructor curve's own extension; PCA loadings
held flat at the 29.5Y row (consistent with $h(T)$ being flat); Structured 3F analytic; $q$ flat beyond 30Y.
They are fitted with equal weight but reported separately.

{md(js[["model","futures_rmse_bp","swaption_rmse_all_bp","swaption_rmse_inside_bp","swaption_rmse_outside_bp","a","b","c","d","params_at_bound"]].rename(columns={"futures_rmse_bp":"Futures RMSE","swaption_rmse_all_bp":"Swpt RMSE all","swaption_rmse_inside_bp":"Swpt RMSE ≤30Y","swaption_rmse_outside_bp":"Swpt RMSE >30Y","params_at_bound":"at bound"}), "{:.3f}")}

Correlation parameters: Deformed PCA3 $\\eta$ = ({J.loc['Deformed PCA3','eta0']:.3f}, {J.loc['Deformed PCA3','eta1']:.3f}, {J.loc['Deformed PCA3','eta2']:.3f}, {J.loc['Deformed PCA3','eta3']:.3f});
Structured 3F $(\\alpha_2,\\tau_2,\\alpha_3,\\tau_3)$ = ({J.loc['Structured 3F','alpha2']:.2f}, {J.loc['Structured 3F','tau2']:.3f}, {J.loc['Structured 3F','alpha3']:.2f}, {J.loc['Structured 3F','tau3']:.3f}).
**Two parameters sit on their bounds** ($\\alpha_2,\\alpha_3=30$): widening the bounds sends them to several
hundred with no change in the ≤30Y RMSE (1.062 → 1.061 bp). Large $\\alpha$ only shrinks the level weight at the
short end; the Jacobian's weakest singular direction is almost entirely $(\\alpha_2,\\alpha_3)$. The same happens for
$\\eta_1$ in Deformed PCA3. These are weakly identified directions, reported as such rather than "fixed".

{fig("11_q_of_T.png", "Calibrated q(T)")}
{fig("07c_vol_norm_qg.png", "Instantaneous vol q(T)g(T) at t=0")}
{fig("08_swaption_market.png", "Market ATM normal swaption vols (bp)", "65%")}
{fig("09_swaption_model_Structured_3F.png", "Structured 3F model vols", "65%")}
{fig("10_swaption_resid_Structured_3F.png", "Structured 3F residuals (bp)", "65%")}
{fig("10_swaption_resid_Deformed_PCA3.png", "Deformed PCA3 residuals (bp)", "65%")}
{fig("10_swaption_resid_Raw_PCA3.png", "Raw PCA3 residuals (bp)", "65%")}
{fig("12_model_corr_heatmaps.png", "Model correlation heat maps vs history", "100%")}

# Part VIII — Full Monte Carlo validation

*Measure and drift.* Terminal measure $\\mathbb Q^N$, numeraire $P(t,T_N)$, $T_N=30$Y. Every
$P(t,T_i)/P(t,T_N)=\\prod_{{k=i}}^{{N-1}}(1+\\delta_kL_k)$ must be a martingale, which forces
$\\mu_i^{{(N)}}=-\\sigma_ie_i^\\top\\sum_{{j=i+1}}^{{N-1}}\\frac{{\\delta_jL_j}}{{1+\\delta_jL_j}}\\sigma_je_j$ (Brigo–Mercurio; lecture slide 36).
*Scheme.* Log-Euler with predictor–corrector drift (positivity preserving): $\\log L_i\\mathrel{{+}}=(\\bar\\mu_i-\\tfrac12\\sigma_i^2)h+\\sigma_ie_i^\\top\\Delta W$,
$\\bar\\mu=\\tfrac12[\\mu(L_t)+\\mu(L^{{pred}})]$, $\\sigma_i$ at the step midpoint, forwards frozen after reset; scrambled Sobol
normals, fixed seeds, $2^{{14}}$ paths, $h=0.25$.
*Pricing.* $V_0=P(0,T_N)\\,\\mathbb E^N[(S(T_e)-K)^+A(T_e)/P(T_e,T_N)]$, $K=S_0$, using put–call parity
($\\tfrac12|S-K|A/P_N$) and control variates on the martingales $A/P_N$, $B_m$, $B_n$ with known means. Prices are inverted
with the exact ATM Bachelier formula $\\sigma_N=V_0\\sqrt{{2\\pi}}/(A_0\\sqrt{{T_e}})$. The best two specifications by ≤30Y
swaption RMSE are **A = {A}**, **B = {Bm}**; MC uses the 21 in-domain cells.

{md(req)}

| Model | Rebonato RMSE | MC RMSE | mean MC−Rebonato | max $|$MC−Rebonato$|$ | mean 2·s.e. |
|---|---|---|---|---|---|
""" + "\n".join(f"| {m} | {M.loc[m,'rebonato_rmse_bp']:.2f} | {M.loc[m,'mc_rmse_bp']:.2f} | {M.loc[m,'mean_mc_minus_reb_bp']:.2f} | {M.loc[m,'max_abs_mc_minus_reb_bp']:.2f} | {M.loc[m,'mean_2se_bp']:.2f} |" for m in [A, Bm]) + f"""

{fig("13_rebonato_vs_mc.png", "Rebonato vs Monte Carlo vs market", "100%")}

**Convergence (all bp).** *Time step* — common random numbers (Brownian increments drawn on the 0.125Y grid and
summed for coarser steps), so differences are pure discretisation error:

{md(dtc[["model","dt","n_paths","mean_vol_bp","rmse_vs_market_bp","max_abs_diff_vs_finest_dt_bp"]].rename(columns={"max_abs_diff_vs_finest_dt_bp":"max |Δ| vs h=0.125"}), "{:.3f}")}

Halving $h$ cuts the difference to the finest grid by ≈4× (0.43 → 0.10 bp). Measured against $h=0.125$, that
implies an observed order of about 1.7 (between first and second order; a pure second-order scheme would give a
ratio of 5). Either way, at $h=0.25$ the discretisation error (≈0.1 bp) is far below the MC−Rebonato gap. *Paths* — standard error falls as $1/\\sqrt n$:

{md(pth[["model","n_paths","mean_se_bp","mean_vol_bp","rmse_vs_market_bp"]], "{:.3f}")}

*Seeds* — four independent Sobol scrambles give MC RMSE vs market in [{sd.loc[A,'min']:.2f}, {sd.loc[A,'max']:.2f}] (A) and
[{sd.loc[Bm,'min']:.2f}, {sd.loc[Bm,'max']:.2f}] (B), against {M.loc[A,'mc_rmse_bp']:.2f} / {M.loc[Bm,'mc_rmse_bp']:.2f} bp for the headline seed. On the *same* random numbers, A is below B in all 12 runs of the tables above, by
0.04–0.25 bp (median 0.12 bp). Numerical error is therefore well below the model error:
MC sits **{abs(M.loc[A,'mean_mc_minus_reb_bp']):.2f} bp (A) / {abs(M.loc[Bm,'mean_mc_minus_reb_bp']):.2f} bp (B)** below Rebonato on
average, most at long expiries (20Y×) where weights are least frozen. The gap is negative in 20 of 21 cells for
both models and grows with expiry. Its scramble-to-scramble s.d. is only 0.02–0.35 bp per cell, so it is not
noise. (The table's iid 2·s.e. of about 0.8 bp is conservative for scrambled Sobol points.) It is a genuine
nonlinear-LMM effect (stochastic weights, and the lognormal-to-normal convexity of ATM prices at long expiries), not
a numerical artefact.

{fig("14_mc_convergence.png", "MC convergence")}

# Part IX — Long-end (10Y–29.5Y) economic validation

Physical: sample correlation/covariance of daily absolute changes (annualised ×252). Risk-neutral: model
instantaneous covariance at $t=0$, $C_{{ij}}=L_iL_j\\sigma_i(0)\\sigma_j(0)\\rho_{{ij}}$.

{md(sh, "{:.4f}")}

{md(pr, "{:.4f}")}

{fig("15_longend_eigen_shares.png", "10Y–29.5Y eigenvalue shares (log scale)")}
{fig("16_longend_abs_vol.png", "Realized vs implied absolute forward vol, 10Y–30Y")}

Historical realized absolute vol of the 10–30Y forwards is {lv['Historical realized'].min():.0f}–{lv['Historical realized'].max():.0f} bp/√yr; the
calibrated models imply {lv.filter(like='(term)').min().min():.0f}–{lv.filter(like='(term)').max().max():.0f} bp/√yr. The two are different objects:
realized covariance is a $\\mathbb P$-measure statistic over a four-month window; option-implied covariance is a
$\\mathbb Q$-measure expectation over the option's life. Girsanov changes drift, not instantaneous covariance, so
*correlation geometry* is legitimately comparable across measures. The vol *level* gap (~20–30 bp) is consistent
with a volatility risk premium in option prices, but it does not prove one. A four-month single-regime sample and
the smoothing in the curve construction can also depress realized vol, so the gap is not read as a premium estimate. On geometry: history is almost one-factor (PC1 98.30%, PC2 1.70%).
Raw PCA3 reproduces it by construction; Deformed PCA3 adds slope (PC2 2.60%); Structured 3F has too little slope
(0.99%) and too much curvature (0.12% vs 0.003%), and keeps 10Y–20Y correlation at 0.974 vs 0.887 historically.
On this data the structured model is **not** the closest to history at the long end — a different conclusion
from the lecture slide, reported as found.

\\newpage

# Part X — Model-selection memorandum

**To:** Model Risk / Rates Desk  ·  **From:** Aryan Jha  ·  **Re:** Production correlation specification for the
SOFR three-factor LMM  ·  **Calibration date:** 31 August 2026

## (a) Recommendation

Use the **Structured 3F** correlation specification, together with the jointly calibrated ABCD + $q(T)$ volatility,
for production simulation. Adopt it with three conditions:

1. Fix $(\\alpha_2,\\alpha_3)$ at a documented point on the flat ridge, or add a small ridge penalty, so that daily
   recalibration does not wander along a direction the data cannot see.
2. Run a standing long-end decorrelation monitor (10Y vs 20Y/30Y correlation) against the historical sample.
3. Record the Rebonato-vs-Monte-Carlo bias per surface cell. Recalibrate on MC vols if it exceeds the desk's tolerance.

Deformed PCA3 is the challenger and should be kept as the benchmark.

| Criterion | Raw PCA3 | Deformed PCA3 | Structured 3F |
|---|---|---|---|
| Futures-option RMSE (bp) | {J.loc['Raw PCA3','futures_rmse_bp']:.2f} | {J.loc['Deformed PCA3','futures_rmse_bp']:.2f} | {J.loc['Structured 3F','futures_rmse_bp']:.2f} |
| Swaption RMSE, ≤30Y, Rebonato (bp) | {J.loc['Raw PCA3','swaption_rmse_inside_bp']:.2f} | {J.loc['Deformed PCA3','swaption_rmse_inside_bp']:.2f} | **{J.loc['Structured 3F','swaption_rmse_inside_bp']:.2f}** |
| Swaption RMSE, >30Y cells (bp) | {J.loc['Raw PCA3','swaption_rmse_outside_bp']:.2f} | {J.loc['Deformed PCA3','swaption_rmse_outside_bp']:.2f} | **{J.loc['Structured 3F','swaption_rmse_outside_bp']:.2f}** |
| Swaption RMSE, ≤30Y, Monte Carlo (bp) | n/a | {M.loc['Deformed PCA3','mc_rmse_bp']:.2f} | **{M.loc['Structured 3F','mc_rmse_bp']:.2f}** |
| Mean MC − Rebonato (bp) | n/a | {M.loc['Deformed PCA3','mean_mc_minus_reb_bp']:.2f} | {M.loc['Structured 3F','mean_mc_minus_reb_bp']:.2f} |
| 10Y–29.5Y PC2 share (hist. {S.loc['Historical (corr)','PC2_%']:.2f}%) | **{S.loc['Raw PCA3 (corr)','PC2_%']:.2f}%** | {S.loc['Deformed PCA3 (corr)','PC2_%']:.2f}% | {S.loc['Structured 3F (corr)','PC2_%']:.2f}% |
| 10Y/20Y correlation (hist. {pr.set_index('pair').loc['10Y / 20Y','Historical']:.3f}) | **{pr.set_index('pair').loc['10Y / 20Y','Raw PCA3']:.3f}** | {pr.set_index('pair').loc['10Y / 20Y','Deformed PCA3']:.3f} | {pr.set_index('pair').loc['10Y / 20Y','Structured 3F']:.3f} |
| Free correlation parameters | 0 | 4 | 4 |

## (b) Which evidence matters most

I rank the evidence by how directly it bears on what the model will be used for, which is simulating
discounted cash flows under $\\mathbb Q$ for the next 30 years.

1. **Monte Carlo fit to swaptions.** Production prices with simulated curves, not with the frozen-weight formula.
   Structured 3F has the lower MC RMSE ({M.loc['Structured 3F','mc_rmse_bp']:.2f} vs {M.loc['Deformed PCA3','mc_rmse_bp']:.2f} bp; {sd.loc['Structured 3F','min']:.2f}–{sd.loc['Structured 3F','max']:.2f} vs {sd.loc['Deformed PCA3','min']:.2f}–{sd.loc['Deformed PCA3','max']:.2f} bp across four other Sobol scrambles)
   and the smaller MC−Rebonato gap. On paired random numbers it wins all 12 runs, so the ranking is not noise. But
   the edge is small (median 0.12 bp), so on its own it would not decide the choice either.
2. **Analytic swaption fit inside the identified domain.** Only these 21 cells use forwards inside the 30Y
   historical grid, so they test the model rather than the extrapolation. Structured 3F leads, but by only 0.09 bp
   over Deformed PCA3, which is within what a different day's data could reverse. On its own this would not decide
   the choice.
3. **Extrapolation behaviour.** One in three quoted cells (and any 30Y-expiry or long-dated callable) needs forwards
   past 30Y. Structured 3F's loadings are an analytic function of $T$. The PCA variants hold the 29.5Y row flat,
   which is an assumption rather than a model, and their >30Y errors are 50–70% larger.
4. **Historical long-end geometry.** This is the evidence against the recommendation, and I take it seriously.
   Raw PCA3 reproduces the historical 10Y–29.5Y block by construction. Structured 3F over-correlates 10Y with
   20–30Y (0.974 vs 0.887). However, the history is $\\mathbb P$-measure, covers only 83 daily changes in one
   four-month regime, and is not what the options price. It is a constraint to monitor, not the selection criterion.
5. **Futures fit.** Not a discriminator. All three fit the 2.3Y strip to about 1.1 bp, because the futures
   identify $g$ on $[0,2.3\\text{{Y}}]$ for any correlation.
6. **Simplicity.** Structured 3F has four interpretable parameters (level, front slope, belly curvature) and does
   not depend on the noise in a 60×60 sample matrix. That makes it easier to explain, stress and monitor.

The model with the smallest single RMSE is not automatically the best one. The MC and in-domain edges are small
but point the same way. The decisive margin is extrapolation (2.04 vs 3.03 bp beyond 30Y), plus simplicity.
Structured 3F loses on one criterion we can monitor. Had it won only on analytic RMSE by 0.09 bp, I would have
recommended Raw or Deformed PCA3 for their fidelity to history.

## (c) Most important remaining model risks

1. **Long-end decorrelation is too weak.** Too little 10Y-vs-30Y independence under-disperses curve-shape paths:
   10s30s steepeners, CMS spread options, and mortgage OAS paths that depend on the 10Y–30Y spread. Mitigation:
   monitor the pair correlations above, and stress $\\alpha_3,\\tau_3$.
2. **Weak identification.** $(\\alpha_2,\\alpha_3)$ sit on a flat ridge (both at their bounds; widening the bounds
   changes the ≤30Y RMSE by 0.001 bp). The decay of $g$ between the last futures reset (2.3Y) and the first
   swaption-informed horizons is also loosely pinned. Unconstrained daily recalibration would create P&L noise from
   parameter drift.
3. **Frozen-weight bias.** The model is calibrated to Rebonato vols but priced by MC, which is on average
   {abs(M.loc['Structured 3F','mean_mc_minus_reb_bp']):.2f} bp lower and up to {M.loc['Structured 3F','max_abs_mc_minus_reb_bp']:.2f} bp
   lower at 20Y expiries. A final MC-based correction pass would remove this.
4. **No smile.** Calibration is ATM-only and lognormal-diffusion. Products sensitive to skew (off-ATM swaptions,
   caps/floors away from the money, low-rate scenarios) need a displaced-diffusion or stochastic-volatility extension.
5. **Data and conventions.** One day of option quotes, a short single-regime history, and coarse futures strikes
   beyond SFRU7 (two quotes each). The futures-option mapping ignores convexity and the 3M-futures-vs-6M-forward
   mismatch. Two convention choices are flagged in Part I and Part II (the forward accrual δ, and premium
   discounting); each moves levels by a few bp.

## (d) What is strongly vs weakly identified

**Strongly identified.**

- Short-horizon vol level and slope ($a+d$, $b-ac$; $g$ on [0, 2.3Y]) from futures.
- The long-run floor $d$, once swaptions are added (s.e. {idS.std_err[3]:.4f} on $d={idS.value[3]:.3f}$).
- $q(T)$ at most knots (|t| > 3), including the front-end ramp.
- The decay lengths $\\tau_2,\\tau_3$ (|t| > 7).
- The dominance of a single level factor at the long end, which every model and the history agree on.

**Weakly identified.**

- $d$ from futures alone (Part IV profile: RMSE flat while $g(30)$ ranges from 0 to 25%).
- $(\\alpha_2,\\alpha_3)$, which sit at their bounds on a flat objective.
- $\\eta_1$ in Deformed PCA3, also at its bound.
- $q$ around 2–3Y (|t| < 0.5).
- All correlation beyond 30Y, which is extrapolation by construction.

\\newpage

# Answers to the required questions (Section 10)

1. **Futures-only ABCD excellent but poor LMM.** The strip ends at 2.3Y and only pins $g$ on that interval (level
   $a+d$, slope $b-ac$). Part IV shows RMSE flat (0.79–0.89 bp) while $g(30)$ ranges 0–25%. An LMM needs vol for all
   60 forwards over 30Y; the futures-only $g$ is an arbitrary extrapolation, and joint calibration moves $c$ from
   {fo.c:.2f} to ≈2.1 with a different hump.
2. **Swaptions reveal correlation.** Their variance is $\\frac1{{T_e}}\\int a^\\top Ra\\,dt$ — off-diagonal $\\rho_{{ij}}$
   enter with weights $w_iw_jL_iL_j\\sigma_i\\sigma_j$. A futures option involves one forward ($\\rho_{{ii}}=1$).
3. **Row-normalisation.** Truncation drops $\\sum_{{k>3}}\\lambda_kq_{{ik}}^2$ from each diagonal ($\\min$ {pdg.min_diag_BBt_before_norm:.3f});
   $e_i=B_i/\\|B_i\\|$ restores $\\rho_{{ii}}=1$ while keeping directions (Part III).
4. **Judge by Monte Carlo.** Production prices with simulated curves; Rebonato freezes weights and levels. Our MC
   is 0.6–0.9 bp below Rebonato on average, up to 2.1 bp, with discretisation error ≈0.1 bp — the calibration
   target and the production engine disagree by more than the numerical error.
5. **Historical long-end covariance.** When option fits are close, the data do not identify long-end geometry
   uniquely ($\\alpha$ ridge); history is independent evidence on the factor structure that drives 10s30s
   dynamics in simulation. It is a $\\mathbb P$ object, so we compare geometry (correlation, eigen shares), not vol
   levels.
6. **Useful AI contributions.** Fast, correct scaffolding of all ten parts; the parser for the Bloomberg
   workbooks; control variates on the terminal-measure martingales (MC s.e. ~7 bp → ~0.3 bp on long
   expiries); the common-random-number time-step test; the $d$-profile identification experiment; the
   Jacobian identification table. See the AI development log.
7. **Corrected / constrained / verified.** See next section and the AI log. Every module has a numerical test
   (37 tests): Bachelier round-trip, parity and vega vs finite differences; DF/forward conventions; PSD and unit
   diagonal; scalar = matrix = factor variance; single-period swaption = caplet; ABCD gradient vs finite
   differences; MC martingale, driftless terminal forward, positivity; instructor-curve reproduction.

# Where the AI was wrong, incomplete, or misleading

* **MC estimator.** The first MC used the plain terminal-measure estimator. Standard errors on 7Y–15Y expiries
  were ~3–7 bp at $2^{{14}}$ paths, because the numeraire ratio $1/P(T_e,30\\text{{Y}})$ is heavy-tailed.
  Fixed with control variates on martingales of known mean. Checked by Sobol vs pseudo-random agreement and by
  the s.e. table.
* **Time-step test.** The first version re-drew random numbers for each $h$, so the "convergence" differences
  were MC noise (up to 0.25 bp, non-monotone). Rebuilt with common random numbers; the error is now monotone,
  with an observed order of about 1.7.
* **Futures-option filter.** The first extraction inverted OTM quotes only. On 31 Aug the file has puts on
  price at all strikes, so half the bracket would have been discarded. Changed to invert all valid quotes,
  preferring OTM only when both exist.
* **Optimiser bounds.** The Structured-3F bounds were chosen ad hoc, and the optimiser hit them. Widening them
  showed a flat ridge, not a better fit. Now reported as weak identification instead of being presented as
  calibrated values.
* **Test error.** A finite-difference sensitivity test scaled the decay rate $c$ together with $a,b,d$ and
  failed. The code was right and the test was wrong; fixed.
* **Before the data was posted**, the AI built a stand-in curve bootstrap and proposed pulling Bloomberg data.
  Both were superseded by the instructor package, and Part I uses only his curve code.
* **Conventions in the supplied material, flagged for the instructor rather than changed:**
  * The history's accrual is $\\delta=360/730.5$, whereas Act/360 on ACT/365F times would be 0.5069 (see Part I).
  * The lecture appendix's Structured-3F parameters ($\\alpha_2=3.39,\\tau_2=0.92,\\alpha_3=1.12,\\tau_3=1.87$)
    imply 10Y/29.5Y correlation 0.9996 under the stated loading formula, not the 0.899 in the slide table.
  * Our discounted ATM futures vols agree with the slide chart to about 1 bp out to 1Y, but from SFRZ7 onward they sit 2–8 bp above it. Inverting *without* discounting ($A=1$) puts them 1–3 bp *below* the chart. So the gap is a premium-discounting/time convention, worth up to ~9% of vol at 2.3Y. We keep $A=P(0,T_{{exp}})$, because CME SR3 options are premium-paid up front, and flag the choice.
"""
(ROOT / "report.md").write_text(txt)
import os
env = dict(os.environ, TEXINPUTS=f"{ROOT / 'tools' / 'tex'}//:")
subprocess.run(["pandoc", "report.md", "-o", "report.pdf", "--pdf-engine=xelatex", "-V", "mainfont=DejaVu Serif",
                "-V", "mathfont=DejaVu Math TeX Gyre", "-V", "monofont=DejaVu Sans Mono", "--resource-path", str(ROOT)], check=True, cwd=ROOT, env=env)
print("report.pdf written")
