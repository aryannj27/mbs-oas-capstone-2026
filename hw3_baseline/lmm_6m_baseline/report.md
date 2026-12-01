---
title: "HW2 — Three-Factor SOFR LMM: Construction, Calibration and Validation"
author: "Aryan Jha — MS Quantitative Finance, Fordham Gabelli"
date: "Calibration date: 31 August 2026"
geometry: margin=0.9in
fontsize: 10pt
colorlinks: true
header-includes:
  - \usepackage{float}
  - \floatplacement{figure}{H}
---

All numbers below are produced by `python -m src.main` (tables in `output/tables/`, figures in
`output/figures/`, workbook `output/calibration_summary.xlsx`). Inputs are exclusively the instructor's
package: production SOFR curve code and its data, `SOFRFuturesOptionsData.xlsx`, `USDNvols.xlsx`, and the
84-date history of six-month forwards produced by his code (1 May – 31 Aug 2026).

# Part I — LMM initial state from the SOFR curve

The instructor's `HybridCurveCalibrator` is run for 31 Aug 2026 with `previous_state` = his saved
28-Aug state (exactly how his full-history file was produced). Discount factors $P(0,T_i)$ are taken
from `curve.discount` on $T_i=0,0.5,\dots,30$ (years ACT/365F) and

$$L_i(0)=\frac{1}{\delta_i}\left(\frac{P(0,T_i)}{P(0,T_{i+1})}-1\right),\qquad \delta_i=\frac{360}{2\times 365.25}=0.492813,$$

which is the accrual convention used in his `full_history_driver.py` (annualisation $(365.25/360)\cdot 2$).
The 60 forwards range from 4.073% ($T=0$) to 5.129% (peak near $T=14.0$Y);
$L_{60}(0)$ = 4.408%. Full precision (decimal, %, bp, $P$, $\delta$): `tables/01_initial_forwards.csv`.

![Initial 60 six-month forwards, 31 Aug 2026](output/figures/01_initial_forwards.png){width=85%}


*Table: the 60 initial forwards $L_i(0)$, in %, by forward start $T_i$ (accrual period $[T_i, T_i+0.5]$).*

| T1 (Y)   | L1 (%)   | T2 (Y)   | L2 (%)   | T3 (Y)   | L3 (%)   | T4 (Y)   | L4 (%)   |
|:---------|:---------|:---------|:---------|:---------|:---------|:---------|:---------|
| 0.0      | 4.073    | 7.5      | 4.694    | 15.0     | 5.119    | 22.5     | 4.553    |
| 0.5      | 4.376    | 8.0      | 4.742    | 15.5     | 5.105    | 23.0     | 4.518    |
| 1.0      | 4.407    | 8.5      | 4.791    | 16.0     | 5.084    | 23.5     | 4.489    |
| 1.5      | 4.340    | 9.0      | 4.839    | 16.5     | 5.059    | 24.0     | 4.464    |
| 2.0      | 4.335    | 9.5      | 4.886    | 17.0     | 5.028    | 24.5     | 4.445    |
| 2.5      | 4.336    | 10.0     | 4.931    | 17.5     | 4.992    | 25.0     | 4.430    |
| 3.0      | 4.351    | 10.5     | 4.973    | 18.0     | 4.953    | 25.5     | 4.419    |
| 3.5      | 4.375    | 11.0     | 5.012    | 18.5     | 4.910    | 26.0     | 4.413    |
| 4.0      | 4.405    | 11.5     | 5.045    | 19.0     | 4.865    | 26.5     | 4.409    |
| 4.5      | 4.440    | 12.0     | 5.074    | 19.5     | 4.818    | 27.0     | 4.408    |
| 5.0      | 4.477    | 12.5     | 5.097    | 20.0     | 4.770    | 27.5     | 4.407    |
| 5.5      | 4.516    | 13.0     | 5.114    | 20.5     | 4.723    | 28.0     | 4.407    |
| 6.0      | 4.558    | 13.5     | 5.125    | 21.0     | 4.677    | 28.5     | 4.408    |
| 6.5      | 4.602    | 14.0     | 5.129    | 21.5     | 4.632    | 29.0     | 4.408    |
| 7.0      | 4.647    | 14.5     | 5.127    | 22.0     | 4.591    | 29.5     | 4.408    |

**Repricing / consistency (Part I-d).**

| Check | Value |
|---|---|
| max $|L_i(0)-$ instructor `six_month_forwards.csv` row$|$ | 6.7e-09 bp |
| max $|P(0,T_i)$ rebuilt from $\prod(1+\delta L)^{-1} - P(0,T_i)|$ | 5.6e-16 |
| SOFR swaps, instructor pricer: max / RMS par-rate error | 3.61 / 2.15 bp |
| SR3 futures, instructor pricer: max full-rate error | 1.35 bp |

The swap errors are the smoothing residuals of his penalised spline (identical, to 1e-8 bp, to his own
`swap_difference_bp.csv` for 31 Aug); they are a property of the supplied curve, not of the LMM state.

**Units (required diagnostic).** Rates are decimals in code (0.0412), shown as % or bp in tables; time is
years ACT/365F; $\delta_i$ as above; normal vols are bp/$\sqrt{\text{yr}}$ (decimal $\times 10^4$);
lognormal $\sigma_i(t)$ is decimal/$\sqrt{\text{yr}}$; futures-option premiums are price points ($\div 100$).
*Convention note and accrual sensitivity.* Two other accruals are natural. The simple model-time accrual
$\delta=T_{i+1}-T_i=0.5$ gives forwards 1.44% lower (4.014% at $T=0$). A pure Act/360 accrual of a 182.5-day
half-year ($\delta=0.5069$) gives forwards 2.8% (~11 bp) lower. The product $\delta_iL_i=P(0,T_i)/P(0,T_{i+1})-1$
does not depend on the convention, so discount factors, the LMM drift terms $\delta_jL_j/(1+\delta_jL_j)$ and the
historical correlation are unchanged. Only the forward and swap-rate *levels* move. We keep the instructor's
convention as the baseline so the LMM state equals his history. To check that the choice does not drive any
conclusion, we reran the full pipeline with `Config.delta = 0.5`:

| Model         | δ                   | Futures RMSE   | Swpt RMSE ≤30Y   | Swpt RMSE >30Y   | ρ(10Y,20Y)   | At bound       |
|:--------------|:--------------------|:---------------|:-----------------|:-----------------|:-------------|:---------------|
| Raw PCA3      | 0.492813 (baseline) | 1.145          | 1.699            | 3.414            | 0.888        | none           |
| Raw PCA3      | 0.5                 | 1.095          | 1.632            | 3.414            | 0.888        | none           |
| Deformed PCA3 | 0.492813 (baseline) | 1.121          | 1.150            | 3.030            | 0.955        | eta1           |
| Deformed PCA3 | 0.5                 | 1.079          | 1.097            | 3.036            | 0.953        | eta1           |
| Structured 3F | 0.492813 (baseline) | 1.092          | 1.062            | 2.039            | 0.974        | alpha2, alpha3 |
| Structured 3F | 0.5                 | 1.053          | 1.022            | 2.040            | 0.974        | alpha2, alpha3 |

All fits improve by 0.04–0.07 bp under $\delta=0.5$. The model ranking, the parameters on their bounds and
the long-end geometry are unchanged. $q(T)$ stays within 0.3% of the baseline at 85–94% of maturities. The
largest changes (up to 5–6%) are at the front end (0–2Y), where $q$ trades off against the re-fitted ABCD
parameters. No conclusion in this report depends on the accrual convention (`tables/01_delta_sensitivity.csv`).

# Part II — ATM SOFR futures-option normal volatility

$R=100-P$ and $K_r=100-K_P$. A put on the futures **price** pays $(K_P-P)^+=((100-K_r)-(100-R))^+=(R-K_r)^+$:
it is a **call on the rate**. Because price and rate move one-for-one, the Bachelier vol is the same in both
spaces; only the option type flips. Each quote is inverted with
$C=A[(F-K)\Phi(d)+\sigma_N\sqrt{T}\phi(d)]$, $A=P(0,T_{exp})$ (premium paid up front), $T_{exp}$ = CME
last trading day (Friday before the third Wednesday of the contract month). On 31 Aug the file contains
**puts on price only** (rate calls) on both sides of ATM, so all valid strikes are inverted; "#N/A Invalid
Security" (non-listed 1/16 strikes) are dropped. ATM vol = linear interpolation in rate-strike space between the
strikes bracketing $F_r$.

| contract   | expiry     | reset      |   F_r % |   K_lo % |   K_hi % |   σ(K_lo) |   σ(K_hi) |   ATM σ_N (bp) |   #K | interp.        |
|:-----------|:-----------|:-----------|--------:|---------:|---------:|----------:|----------:|---------------:|-----:|:---------------|
| SFRU6      | 2026-09-11 | 2026-09-16 |   3.875 |    3.875 |    3.875 |    57.82  |    57.82  |         57.82  |    4 | exact strike   |
| SFRZ6      | 2026-12-11 | 2026-12-16 |   4.085 |    4.062 |    4.125 |    70.029 |    68.984 |         69.653 |    4 | linear bracket |
| SFRH7      | 2027-03-12 | 2027-03-17 |   4.215 |    4.188 |    4.25  |    83.187 |    83.345 |         83.257 |    4 | linear bracket |
| SFRM7      | 2027-06-11 | 2027-06-16 |   4.275 |    4.25  |    4.312 |    91.728 |    91.755 |         91.739 |    4 | linear bracket |
| SFRU7      | 2027-09-10 | 2027-09-15 |   4.275 |    4.25  |    4.375 |    95.564 |    96.357 |         95.723 |    2 | linear bracket |
| SFRZ7      | 2027-12-10 | 2027-12-15 |   4.235 |    4.125 |    4.25  |    97.268 |    97.574 |         97.537 |    2 | linear bracket |
| SFRH8      | 2028-03-10 | 2028-03-15 |   4.2   |    4.125 |    4.25  |    98.721 |    99.612 |         99.256 |    2 | linear bracket |
| SFRM8      | 2028-06-16 | 2028-06-21 |   4.185 |    4.125 |    4.25  |   100.191 |   100.774 |        100.471 |    2 | linear bracket |
| SFRU8      | 2028-09-15 | 2028-09-20 |   4.185 |    4.125 |    4.25  |   100.193 |   101.109 |        100.633 |    2 | linear bracket |
| SFRZ8      | 2028-12-15 | 2028-12-20 |   4.185 |    4.125 |    4.25  |   101.575 |   102.34  |        101.942 |    2 | linear bracket |

SFRU6 has a listed strike exactly at $F_r$. From SFRU7 onward only 1/8-spaced strikes exist (two quotes).

![Market ATM normal vol vs fitted curves (Parts IV and VII)](output/figures/02_futures_atm_fit.png){width=85%}


# Part III — Historical forward correlation and PCA

Daily changes of the 60 forwards (bp) over 2026-05-04 – 2026-08-31: **83 changes**
(holiday gaps from his date audit are multi-day changes). The full 60×60 covariance and correlation matrices, the rank-3 matrix and the eigenvectors are in `tables/03_*.csv` and the workbook. They match the instructor's own `forward_change_correlation.csv` to $5\times10^{-15}$, and the covariance-PCA shares (68.33 / 21.62 / 9.35%) match his `forward_pca_eigenvalues.csv`.

|   PC |   eigenvalue |   share % |   cumulative % |
|-----:|-------------:|----------:|---------------:|
|    1 |      45.8829 |   76.4715 |        76.4715 |
|    2 |       9.5086 |   15.8477 |        92.3191 |
|    3 |       4.0554 |    6.759  |        99.0782 |
|    4 |       0.4784 |    0.7974 |        99.8756 |
|    5 |       0.0513 |    0.0856 |        99.9612 |
|    6 |       0.0093 |    0.0156 |        99.9767 |
|    7 |       0.0082 |    0.0136 |        99.9904 |
|    8 |       0.0031 |    0.0052 |        99.9956 |
|    9 |       0.0015 |    0.0025 |        99.9981 |
|   10 |       0.0007 |    0.0012 |        99.9993 |

PCs 1–3 explain **99.08%** (76.47 / 15.85 / 6.76 %).

![First three eigenvectors of the historical correlation matrix](output/figures/05_pc_loadings.png){width=85%}


**Why row-normalisation.** $R=Q\Lambda Q^\top$ with $Q$ orthogonal, so each **column** $q_k$ of $Q_3$ has
$\|q_k\|=1$ by construction. The **rows** of $B=Q_3\Lambda_3^{1/2}$ satisfy
$\|B_i\|^2=\sum_{k\le 3}\lambda_k q_{ik}^2=(BB^\top)_{ii}$. With all $N$ PCs, $BB^\top=R$ and the diagonal is 1;
after truncation the discarded terms $\sum_{k>3}\lambda_k q_{ik}^2\ge0$ are lost, so $(B_3B_3^\top)_{ii}<1$
(here as low as **0.673**, at the short end). $B_3B_3^\top$ is therefore not a correlation
matrix. Setting $e_i=B_i/\|B_i\|$ keeps each forward's factor *direction* and restores unit marginal variance:
$R^{(3)}_{ij}=e_i^\top e_j$, $R^{(3)}_{ii}=1$, $R^{(3)}=EE^\top\succeq0$.

| Diagnostic | Value |
|---|---|
| off-diagonal RMSE, $R^{(3)}$ vs historical | 0.0135 |
| off-diagonal RMSE, un-normalised $B_3B_3^\top$ vs historical | 0.0058 |
| max $|\mathrm{diag}(R^{(3)})-1|$ | 2.2e-16 |
| min eigenvalue of $R^{(3)}$ | -9.8e-15 (PSD, rank 3) |

(The un-normalised matrix has smaller off-diagonal error but is not a valid correlation matrix; normalisation
trades a little off-diagonal accuracy for validity.)

![Historical 60x60 correlation](output/figures/04_hist_corr_heatmap.png){width=60%}

![Rank-3 row-normalised correlation](output/figures/06_rank3_corr_heatmap.png){width=60%}


# Part IV — Futures-only ABCD calibration ($q\equiv1$)

Model futures-option vol: $\sigma_N^2=\frac{F^2}{T_{exp}}\int_0^{T_{exp}}g(T_{reset}-t)^2dt$.
Calibrated **$a=-0.0289,\ b=0.2377,\ c=0.8417,\ d=0.1687$**, RMSE **0.79 bp**.
Fitted vs market vols and residuals in normal-vol bp (residual = model − market), for the futures-only fit and for each joint fit:

| Contract   | Expiry (Y)   | Market (bp)   | Fut-only model (bp)   | Fut-only resid   | Joint Raw PCA3 resid   | Joint Deformed resid   | Joint Structured resid   |
|:-----------|:-------------|:--------------|:----------------------|:-----------------|:-----------------------|:-----------------------|:-------------------------|
| SFRU6      | 0.03         | 57.82         | 57.03                 | -0.79            | -0.61                  | -0.80                  | -0.81                    |
| SFRZ6      | 0.28         | 69.65         | 71.49                 | +1.84            | +2.27                  | +2.21                  | +2.16                    |
| SFRH7      | 0.53         | 83.26         | 82.76                 | -0.49            | -0.75                  | -0.42                  | -0.40                    |
| SFRM7      | 0.78         | 91.74         | 90.69                 | -1.05            | -1.37                  | -1.10                  | -1.05                    |
| SFRU7      | 1.03         | 95.72         | 95.55                 | -0.17            | -0.11                  | -0.08                  | -0.05                    |
| SFRZ7      | 1.28         | 97.54         | 98.01                 | +0.47            | +0.75                  | +0.74                  | +0.75                    |
| SFRH8      | 1.53         | 99.26         | 99.41                 | +0.16            | +0.33                  | +0.49                  | +0.48                    |
| SFRM8      | 1.79         | 100.47        | 100.49                | +0.02            | -0.25                  | +0.12                  | +0.12                    |
| SFRU8      | 2.04         | 100.63        | 101.18                | +0.55            | -0.32                  | -0.02                  | +0.02                    |
| SFRZ8      | 2.29         | 101.94        | 101.41                | -0.53            | -2.07                  | -2.21                  | -2.12                    |
| **RMSE**   |              |               |                       | 0.79             | 1.14                   | 1.12                   | 1.09                     |


![Futures-option residuals: futures-only and joint fits](output/figures/03_futures_residuals.png){width=85%}

![g(tau) extrapolated to 40Y: futures-only vs joint](output/figures/07_abcd_extrapolation.png){width=85%}


**Short-horizon expansion.** With $e^{-c\tau}=1-c\tau+\tfrac12c^2\tau^2+O(\tau^3)$,
$$g(\tau)=(a+b\tau)(1-c\tau+\tfrac12c^2\tau^2)+d=(a+d)+(b-ac)\tau+(\tfrac12ac^2-bc)\tau^2+O(\tau^3).$$
(`tables/04_taylor_check.csv` confirms the $O(\tau^3)$ error numerically.) Over $\tau\lesssim2.3$Y the data
see essentially the level $a+d$, slope $b-ac$ and curvature — three combinations, not four parameters. $d$ is
separated from $a$ only through the shape of the $e^{-c\tau}$ decay, and on a 2.3Y window a change in $d$ can be
absorbed by $c$ (the profile below: $c$ moves from 0.58 to 1.38 as $d$ goes from 0 to 0.25).

**Identification experiment.** Fixing $d$ on a grid and refitting $(a,b,c)$:

|    d |       a |       b |      c |   RMSE bp |    a+d |   b-ac |   g(2) |   g(30) |
|-----:|--------:|--------:|-------:|----------:|-------:|-------:|-------:|--------:|
| 0    |  0.1411 |  0.3258 | 0.5836 |    0.8321 | 0.1411 | 0.2434 | 0.2467 |    0    |
| 0.05 |  0.0908 |  0.3046 | 0.6322 |    0.8163 | 0.1408 | 0.2471 | 0.2477 |    0.05 |
| 0.1  |  0.0405 |  0.2802 | 0.6974 |    0.8008 | 0.1405 | 0.252  | 0.2489 |    0.1  |
| 0.15 | -0.01   |  0.2508 | 0.7926 |    0.7892 | 0.14   | 0.2587 | 0.2507 |    0.15 |
| 0.2  | -0.0606 |  0.2113 | 0.9548 |    0.7945 | 0.1394 | 0.2691 | 0.2536 |    0.2  |
| 0.25 | -0.1116 |  0.1352 | 1.384  |    0.8925 | 0.1384 | 0.2897 | 0.26   |    0.25 |
| 0.3  | -0.1509 |  0      | 1.2293 |    2.5185 | 0.1491 | 0.1855 | 0.2871 |    0.3  |
| 0.35 | -0.1922 | -0      | 0.6731 |    3.6386 | 0.1578 | 0.1294 | 0.3    |    0.35 |

For $d\in[0,0.25]$ the RMSE moves only between 0.79 and 0.89 bp
while the 30Y vol $g(30)$ ranges from 0 to 25% (≈0 to 110 bp normal). $a+d$ stays at
0.138–0.141 and $g(2)$ at 0.247–0.260.
**Answer:** the strip identifies the short-end level $a+d$, the initial slope $b-ac$ and the location/height of the
hump within 2.3Y — i.e. $g$ on $[0,2.3]$ — but not the asymptote $d=g(\infty)$ nor the speed of decay beyond the
last reset.

![Profile of the futures fit over a fixed asymptote d](output/figures/07b_d_profile.png){width=85%}


# Part V — Swaption variance approximation (derivation)

*Swap rate.* With $A_{m,n}(t)=\sum_{i=m}^{n-1}\delta_iP(t,T_{i+1})$, the par rate is
$S_{m,n}=\frac{P(t,T_m)-P(t,T_n)}{A_{m,n}}$. Since $P(t,T_i)-P(t,T_{i+1})=\delta_iP(t,T_{i+1})L_i(t)$, the
numerator telescopes: $P(t,T_m)-P(t,T_n)=\sum_{i=m}^{n-1}\delta_iP(t,T_{i+1})L_i$, so
$$S_{m,n}(t)=\sum_{i=m}^{n-1}w_i(t)L_i(t),\qquad w_i(t)=\frac{\delta_iP(t,T_{i+1})}{A_{m,n}(t)},\quad \textstyle\sum_iw_i=1.$$

*Frozen weights.* Exactly, $dS=\sum_iw_i\,dL_i+\sum_iL_i\,dw_i+\sum_i d\langle w_i,L_i\rangle$. The weights are
ratios of discount factors and move far less than the forwards; Rebonato freezes $w_i(t)\approx w_i(0)$, leaving
$dS\approx\sum_iw_i\,dL_i$ — the level relation $S=\sum w_iL_i$ is applied to changes.

*Variance.* Under $dL_i=L_i\sigma_i(t)dZ_i+\text{drift}\,dt$, $dZ_idZ_j=\rho_{ij}dt$, drifts are $O(dt)$ and do not
contribute to quadratic variation; freezing also $L_i\approx L_i(0)$:
$dS\approx\sum_iw_iL_i\sigma_i\,dZ_i$ and
$$\frac{\mathrm{Var}(dS)}{dt}=\sum_{i,j}w_iw_jL_iL_j\sigma_i(t)\sigma_j(t)\rho_{ij}.$$
(Two-forward check: $a_1^2+a_2^2+2a_1a_2\rho_{12}$ with $a_i=w_iL_i\sigma_i$.)

*Matrix and factor form.* With $a(t)=(w_1L_1\sigma_1(t),\dots,w_NL_N\sigma_N(t))^\top$, the double sum is the
quadratic form $a^\top Ra$. If $R=EE^\top$ (rows $e_i^\top$), $a^\top Ra=(E^\top a)^\top(E^\top a)=\|E^\top a\|^2$:
$\beta=E^\top a\in\mathbb{R}^3$ is the swap's aggregate factor exposure and $\mathrm{Var}(dS)/dt=\beta_1^2+\beta_2^2+\beta_3^2$.
With $R=Q\Lambda Q^\top$ and $z=Q^\top a$: $a^\top Ra=\sum_k\lambda_kz_k^2$ (PC contributions).

*Integrate.* Bachelier ATM uses total variance $\sigma_N^2T_e$, hence
$$\sigma_N^2\approx\frac1{T_e}\int_0^{T_e}a(t)^\top R\,a(t)\,dt .$$
The code evaluates the factor form with Gauss–Legendre quadrature (4 nodes per 6M); tests verify scalar = matrix =
factor = PC-sum to $10^{-10}$ and the single-period case equals the caplet vol exactly.

*Interpretation.* A futures option on one forward has $\sigma_N^2\propto\int L_i^2\sigma_i^2dt$ — a diagonal term
($\rho_{ii}=1$): it sees marginal vol only. A swaption mixes $n-m$ forwards; its variance contains every
$\rho_{ij}$ weighted by $w_iw_jL_iL_j\sigma_i\sigma_j$, so for given marginal vols lower correlation means lower
swaption vol. Swaptions therefore identify weighted covariance structure (and, through long expiries, the
long-horizon part of $g$ that futures cannot see).

# Part VI — Correlation specifications

* **Raw PCA3**: row-normalised rank-3 historical PCA (no free parameters).
* **Deformed PCA3**: $\tilde e(T)\propto[B_1(T),\,e^{\eta_0+\eta_1h(T)}B_2(T),\,e^{\eta_2+\eta_3h(T)}B_3(T)]$, $h=\min(T,30)/30$,
  then row-normalised. History supplies the factor shapes; $\eta$ rescales the importance of slope and
  curvature smoothly in maturity under $\mathbb{Q}$. $\eta=0$ reproduces Raw PCA3 exactly (tested).
* **Structured 3F**: $v(T)=[1,\ \alpha_2e^{-T/\tau_2},\ \alpha_3(T/\tau_3)e^{-T/\tau_3}]$, $e=v/\|v\|$: level, front-end slope,
  belly curvature. Analytic in $T$, so it extrapolates beyond 30Y without assumptions.

All three give PSD matrices with unit diagonal (checked for every calibrated matrix):

| model         |   min_eig | psd   |   max_abs_diag_err |   off-diag RMSE vs hist |
|:--------------|----------:|:------|-------------------:|------------------------:|
| Historical    |        -0 | True  |                  0 |                  0      |
| Raw PCA3      |        -0 | True  |                  0 |                  0.0135 |
| Deformed PCA3 |        -0 | True  |                  0 |                  0.165  |
| Structured 3F |        -0 | True  |                  0 |                  0.1941 |

# Part VII — Joint calibration

$\mathcal L=w_F\sum_k(\sigma^F_{model}-\sigma^F_{mkt})^2+w_S\sum_\alpha(\sigma^S_{model}-\sigma^S_{mkt})^2+\lambda_q\int q''(T)^2dT$
(errors in bp, $w_F=w_S=1$, $\lambda_q=50$), $q$ = natural cubic spline in $\log q$ with knots
0,1,2,3,5,7,10,15,20,30Y and $q(5\text{Y})=1$; `scipy.least_squares` (TRF, bounds), several starts.
Swaptions: 32 Bloomberg `USSN` ATM normal vols (expiries 6M–30Y × tenors 2,5,10,30Y). **21 cells** have
expiry+tenor ≤ 30Y and use only forwards inside the historical correlation grid — the primary statistic.
The other **11** need forwards to 60Y: forwards from the instructor curve's own extension; PCA loadings
held flat at the 29.5Y row (consistent with $h(T)$ being flat); Structured 3F analytic; $q$ flat beyond 30Y.
They are fitted with equal weight but reported separately.

| model         |   Futures RMSE |   Swpt RMSE all |   Swpt RMSE ≤30Y |   Swpt RMSE >30Y |     a |     b |     c |     d | at bound       |
|:--------------|---------------:|----------------:|-----------------:|-----------------:|------:|------:|------:|------:|:---------------|
| Raw PCA3      |          1.145 |           2.429 |            1.699 |            3.414 | 0.012 | 0.34  | 3.622 | 0.198 | none           |
| Deformed PCA3 |          1.121 |           2.006 |            1.15  |            3.03  | 0.036 | 0.388 | 2.28  | 0.19  | eta1           |
| Structured 3F |          1.092 |           1.473 |            1.062 |            2.039 | 0.052 | 0.424 | 2.095 | 0.184 | alpha2, alpha3 |

Correlation parameters: Deformed PCA3 $\eta$ = (0.306, -4.000, -0.873, 3.387);
Structured 3F $(\alpha_2,\tau_2,\alpha_3,\tau_3)$ = (30.00, 4.288, 30.00, 7.813).
**Two parameters sit on their bounds** ($\alpha_2,\alpha_3=30$): widening the bounds sends them to several
hundred with no change in the ≤30Y RMSE (1.062 → 1.061 bp). Large $\alpha$ only shrinks the level weight at the
short end; the Jacobian's weakest singular direction is almost entirely $(\alpha_2,\alpha_3)$. The same happens for
$\eta_1$ in Deformed PCA3. These are weakly identified directions, reported as such rather than "fixed".

![Calibrated q(T)](output/figures/11_q_of_T.png){width=85%}

![Instantaneous vol q(T)g(T) at t=0](output/figures/07c_vol_norm_qg.png){width=85%}

![Market ATM normal swaption vols (bp)](output/figures/08_swaption_market.png){width=65%}

![Structured 3F model vols](output/figures/09_swaption_model_Structured_3F.png){width=65%}

![Structured 3F residuals (bp)](output/figures/10_swaption_resid_Structured_3F.png){width=65%}

![Deformed PCA3 residuals (bp)](output/figures/10_swaption_resid_Deformed_PCA3.png){width=65%}

![Raw PCA3 residuals (bp)](output/figures/10_swaption_resid_Raw_PCA3.png){width=65%}

![Model correlation heat maps vs history](output/figures/12_model_corr_heatmaps.png){width=100%}


# Part VIII — Full Monte Carlo validation

*Measure and drift.* Terminal measure $\mathbb Q^N$, numeraire $P(t,T_N)$, $T_N=30$Y. Every
$P(t,T_i)/P(t,T_N)=\prod_{k=i}^{N-1}(1+\delta_kL_k)$ must be a martingale, which forces
$\mu_i^{(N)}=-\sigma_ie_i^\top\sum_{j=i+1}^{N-1}\frac{\delta_jL_j}{1+\delta_jL_j}\sigma_je_j$ (Brigo–Mercurio; lecture slide 36).
*Scheme.* Log-Euler with predictor–corrector drift (positivity preserving): $\log L_i\mathrel{+}=(\bar\mu_i-\tfrac12\sigma_i^2)h+\sigma_ie_i^\top\Delta W$,
$\bar\mu=\tfrac12[\mu(L_t)+\mu(L^{pred})]$, $\sigma_i$ at the step midpoint, forwards frozen after reset; scrambled Sobol
normals, fixed seeds, $2^{14}$ paths, $h=0.25$.
*Pricing.* $V_0=P(0,T_N)\,\mathbb E^N[(S(T_e)-K)^+A(T_e)/P(T_e,T_N)]$, $K=S_0$, using put–call parity
($\tfrac12|S-K|A/P_N$) and control variates on the martingales $A/P_N$, $B_m$, $B_n$ with known means. Prices are inverted
with the exact ATM Bachelier formula $\sigma_N=V_0\sqrt{2\pi}/(A_0\sqrt{T_e})$. The best two specifications by ≤30Y
swaption RMSE are **A = Structured 3F**, **B = Deformed PCA3**; MC uses the 21 in-domain cells.

| Swaption (exp × tenor)   |   Market |   Rebonato (A: Structured 3F) |   Rebonato (B: Deformed PCA3) |   MC Model A (Structured 3F) |   MC Model B (Deformed PCA3) |
|:-------------------------|---------:|------------------------------:|------------------------------:|-----------------------------:|-----------------------------:|
| 6Mx2Y                    |     91.4 |                         89.68 |                         89.84 |                        89.74 |                        89.95 |
| 6Mx5Y                    |     84.5 |                         83.16 |                         82.47 |                        83.11 |                        82.42 |
| 6Mx10Y                   |     76.1 |                         77.57 |                         77.15 |                        77.15 |                        76.72 |
| 1Yx2Y                    |     92.3 |                         93.93 |                         94.05 |                        93.86 |                        93.61 |
| 1Yx5Y                    |     85.7 |                         84.85 |                         84.88 |                        84.72 |                        84.57 |
| 1Yx10Y                   |     79.3 |                         78.99 |                         78.94 |                        78.56 |                        78.28 |
| 2Yx2Y                    |     91.1 |                         93.73 |                         93.66 |                        93.3  |                        93.02 |
| 2Yx5Y                    |     85.8 |                         85.06 |                         86.09 |                        84.76 |                        85.46 |
| 2Yx10Y                   |     81.1 |                         80.39 |                         79.95 |                        79.8  |                        79.21 |
| 5Yx2Y                    |     87.3 |                         88.4  |                         88.58 |                        87.82 |                        87.82 |
| 5Yx5Y                    |     85.2 |                         84.23 |                         83.91 |                        83.58 |                        83    |
| 5Yx10Y                   |     83.1 |                         82.46 |                         81.66 |                        81.37 |                        80.44 |
| 7Yx2Y                    |     86.1 |                         86.65 |                         87.04 |                        86.11 |                        86.24 |
| 7Yx5Y                    |     84.9 |                         84.34 |                         84.77 |                        83.68 |                        83.85 |
| 7Yx10Y                   |     83.2 |                         82.8  |                         83.15 |                        81.88 |                        81.97 |
| 10Yx2Y                   |     85.6 |                         86.46 |                         86.41 |                        85.51 |                        85.46 |
| 10Yx5Y                   |     84.5 |                         83.97 |                         84.34 |                        82.96 |                        83.22 |
| 10Yx10Y                  |     82.4 |                         82.63 |                         83.04 |                        81.6  |                        81.87 |
| 20Yx2Y                   |     82.8 |                         82    |                         81.92 |                        80.72 |                        79.94 |
| 20Yx5Y                   |     79.5 |                         79.81 |                         79.75 |                        78.46 |                        77.62 |
| 20Yx10Y                  |     77.4 |                         77.71 |                         77.19 |                        76.55 |                        75.45 |

| Model | Rebonato RMSE | MC RMSE | mean MC−Rebonato | max $|$MC−Rebonato$|$ | mean 2·s.e. |
|---|---|---|---|---|---|
| Structured 3F | 1.06 | 1.30 | -0.65 | 1.34 | 0.79 |
| Deformed PCA3 | 1.15 | 1.55 | -0.89 | 2.14 | 0.86 |

![Rebonato vs Monte Carlo vs market](output/figures/13_rebonato_vs_mc.png){width=100%}


**Convergence (all bp).** *Time step* — common random numbers (Brownian increments drawn on the 0.125Y grid and
summed for coarser steps), so differences are pure discretisation error:

| model         |    dt |   n_paths |   mean_vol_bp |   rmse_vs_market_bp |   max |Δ| vs h=0.125 |
|:--------------|------:|----------:|--------------:|--------------------:|---------------------:|
| Structured 3F | 0.5   |     16384 |        83.371 |               1.538 |                0.428 |
| Structured 3F | 0.25  |     16384 |        83.328 |               1.548 |                0.103 |
| Structured 3F | 0.125 |     16384 |        83.317 |               1.553 |                0     |
| Deformed PCA3 | 0.5   |     16384 |        83.325 |               1.662 |                0.425 |
| Deformed PCA3 | 0.25  |     16384 |        83.286 |               1.671 |                0.096 |
| Deformed PCA3 | 0.125 |     16384 |        83.274 |               1.675 |                0     |

Halving $h$ cuts the difference to the finest grid by ≈4× (0.43 → 0.10 bp). Measured against $h=0.125$, that
implies an observed order of about 1.7 (between first and second order; a pure second-order scheme would give a
ratio of 5). Either way, at $h=0.25$ the discretisation error (≈0.1 bp) is far below the MC−Rebonato gap. *Paths* — standard error falls as $1/\sqrt n$:

| model         |   n_paths |   mean_se_bp |   mean_vol_bp |   rmse_vs_market_bp |
|:--------------|----------:|-------------:|--------------:|--------------------:|
| Structured 3F |      2048 |        1.108 |        83.311 |               1.47  |
| Structured 3F |      4096 |        0.783 |        83.484 |               1.373 |
| Structured 3F |      8192 |        0.56  |        83.461 |               1.411 |
| Structured 3F |     16384 |        0.396 |        83.583 |               1.302 |
| Structured 3F |     32768 |        0.283 |        83.461 |               1.445 |
| Deformed PCA3 |      2048 |        1.191 |        83.539 |               1.596 |
| Deformed PCA3 |      4096 |        0.852 |        83.505 |               1.47  |
| Deformed PCA3 |      8192 |        0.607 |        83.356 |               1.58  |
| Deformed PCA3 |     16384 |        0.429 |        83.338 |               1.552 |
| Deformed PCA3 |     32768 |        0.303 |        83.362 |               1.567 |

*Seeds* — four independent Sobol scrambles give MC RMSE vs market in [1.43, 1.51] (A) and
[1.55, 1.62] (B), against 1.30 / 1.55 bp for the headline seed. On the *same* random numbers, A is below B in all 12 runs of the tables above, by
0.04–0.25 bp (median 0.12 bp). Numerical error is therefore well below the model error:
MC sits **0.65 bp (A) / 0.89 bp (B)** below Rebonato on
average, most at long expiries (20Y×) where weights are least frozen. The gap is negative in 20 of 21 cells for
both models and grows with expiry. Its scramble-to-scramble s.d. is only 0.02–0.35 bp per cell, so it is not
noise. (The table's iid 2·s.e. of about 0.8 bp is conservative for scrambled Sobol points.) It is a genuine
nonlinear-LMM effect (stochastic weights, and the lognormal-to-normal convexity of ATM prices at long expiries), not
a numerical artefact.

![MC convergence](output/figures/14_mc_convergence.png){width=85%}


# Part IX — Long-end (10Y–29.5Y) economic validation

Physical: sample correlation/covariance of daily absolute changes (annualised ×252). Risk-neutral: model
instantaneous covariance at $t=0$, $C_{ij}=L_iL_j\sigma_i(0)\sigma_j(0)\rho_{ij}$.

| model                |   PC1_% |   PC2_% |   PC3_% |   PC4+_% |
|:---------------------|--------:|--------:|--------:|---------:|
| Historical (corr)    | 98.2979 |  1.6993 |  0.0026 |   0.0003 |
| Historical (cov)     | 98.3407 |  1.6566 |  0.0025 |   0.0003 |
| Raw PCA3 (corr)      | 98.3168 |  1.6829 |  0.0003 |   0      |
| Raw PCA3 (cov)       | 98.2124 |  1.7873 |  0.0003 |   0      |
| Deformed PCA3 (corr) | 97.36   |  2.5994 |  0.0406 |   0      |
| Deformed PCA3 (cov)  | 97.4283 |  2.5284 |  0.0434 |   0      |
| Structured 3F (corr) | 98.8922 |  0.9869 |  0.1209 |   0      |
| Structured 3F (cov)  | 98.9077 |  0.9705 |  0.1217 |   0      |

| pair        |   Historical |   Raw PCA3 |   Deformed PCA3 |   Structured 3F |
|:------------|-------------:|-----------:|----------------:|----------------:|
| 10Y / 15Y   |       0.9251 |     0.9255 |          0.9817 |          0.9871 |
| 10Y / 20Y   |       0.8868 |     0.8875 |          0.9549 |          0.9737 |
| 10Y / 25Y   |       0.8778 |     0.8787 |          0.9094 |          0.9587 |
| 10Y / 29.5Y |       0.8767 |     0.8776 |          0.8339 |          0.9318 |
| 15Y / 20Y   |       0.9958 |     0.9959 |          0.9923 |          0.997  |
| 20Y / 29.5Y |       0.9998 |     0.9998 |          0.9569 |          0.9793 |

![10Y–29.5Y eigenvalue shares (log scale)](output/figures/15_longend_eigen_shares.png){width=85%}

![Realized vs implied absolute forward vol, 10Y–30Y](output/figures/16_longend_abs_vol.png){width=85%}


Historical realized absolute vol of the 10–30Y forwards is 57–59 bp/√yr; the
calibrated models imply 73–90 bp/√yr. The two are different objects:
realized covariance is a $\mathbb P$-measure statistic over a four-month window; option-implied covariance is a
$\mathbb Q$-measure expectation over the option's life. Girsanov changes drift, not instantaneous covariance, so
*correlation geometry* is legitimately comparable across measures. The vol *level* gap (~20–30 bp) is consistent
with a volatility risk premium in option prices, but it does not prove one. A four-month single-regime sample and
the smoothing in the curve construction can also depress realized vol, so the gap is not read as a premium estimate. On geometry: history is almost one-factor (PC1 98.30%, PC2 1.70%).
Raw PCA3 reproduces it by construction; Deformed PCA3 adds slope (PC2 2.60%); Structured 3F has too little slope
(0.99%) and too much curvature (0.12% vs 0.003%), and keeps 10Y–20Y correlation at 0.974 vs 0.887 historically.
On this data the structured model is **not** the closest to history at the long end — a different conclusion
from the lecture slide, reported as found.

\newpage

# Part X — Model-selection memorandum

**To:** Model Risk / Rates Desk  ·  **From:** Aryan Jha  ·  **Re:** Production correlation specification for the
SOFR three-factor LMM  ·  **Calibration date:** 31 August 2026

## (a) Recommendation

Use the **Structured 3F** correlation specification, together with the jointly calibrated ABCD + $q(T)$ volatility,
for production simulation. Adopt it with three conditions:

1. Fix $(\alpha_2,\alpha_3)$ at a documented point on the flat ridge, or add a small ridge penalty, so that daily
   recalibration does not wander along a direction the data cannot see.
2. Run a standing long-end decorrelation monitor (10Y vs 20Y/30Y correlation) against the historical sample.
3. Record the Rebonato-vs-Monte-Carlo bias per surface cell. Recalibrate on MC vols if it exceeds the desk's tolerance.

Deformed PCA3 is the challenger and should be kept as the benchmark.

| Criterion | Raw PCA3 | Deformed PCA3 | Structured 3F |
|---|---|---|---|
| Futures-option RMSE (bp) | 1.14 | 1.12 | 1.09 |
| Swaption RMSE, ≤30Y, Rebonato (bp) | 1.70 | 1.15 | **1.06** |
| Swaption RMSE, >30Y cells (bp) | 3.41 | 3.03 | **2.04** |
| Swaption RMSE, ≤30Y, Monte Carlo (bp) | n/a | 1.55 | **1.30** |
| Mean MC − Rebonato (bp) | n/a | -0.89 | -0.65 |
| 10Y–29.5Y PC2 share (hist. 1.70%) | **1.68%** | 2.60% | 0.99% |
| 10Y/20Y correlation (hist. 0.887) | **0.888** | 0.955 | 0.974 |
| Free correlation parameters | 0 | 4 | 4 |

## (b) Which evidence matters most

I rank the evidence by how directly it bears on what the model will be used for, which is simulating
discounted cash flows under $\mathbb Q$ for the next 30 years.

1. **Monte Carlo fit to swaptions.** Production prices with simulated curves, not with the frozen-weight formula.
   Structured 3F has the lower MC RMSE (1.30 vs 1.55 bp; 1.43–1.51 vs 1.55–1.62 bp across four other Sobol scrambles)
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
   20–30Y (0.974 vs 0.887). However, the history is $\mathbb P$-measure, covers only 83 daily changes in one
   four-month regime, and is not what the options price. It is a constraint to monitor, not the selection criterion.
5. **Futures fit.** Not a discriminator. All three fit the 2.3Y strip to about 1.1 bp, because the futures
   identify $g$ on $[0,2.3\text{Y}]$ for any correlation.
6. **Simplicity.** Structured 3F has four interpretable parameters (level, front slope, belly curvature) and does
   not depend on the noise in a 60×60 sample matrix. That makes it easier to explain, stress and monitor.

The model with the smallest single RMSE is not automatically the best one. The MC and in-domain edges are small
but point the same way. The decisive margin is extrapolation (2.04 vs 3.03 bp beyond 30Y), plus simplicity.
Structured 3F loses on one criterion we can monitor. Had it won only on analytic RMSE by 0.09 bp, I would have
recommended Raw or Deformed PCA3 for their fidelity to history.

## (c) Most important remaining model risks

1. **Long-end decorrelation is too weak.** Too little 10Y-vs-30Y independence under-disperses curve-shape paths:
   10s30s steepeners, CMS spread options, and mortgage OAS paths that depend on the 10Y–30Y spread. Mitigation:
   monitor the pair correlations above, and stress $\alpha_3,\tau_3$.
2. **Weak identification.** $(\alpha_2,\alpha_3)$ sit on a flat ridge (both at their bounds; widening the bounds
   changes the ≤30Y RMSE by 0.001 bp). The decay of $g$ between the last futures reset (2.3Y) and the first
   swaption-informed horizons is also loosely pinned. Unconstrained daily recalibration would create P&L noise from
   parameter drift.
3. **Frozen-weight bias.** The model is calibrated to Rebonato vols but priced by MC, which is on average
   0.65 bp lower and up to 1.34 bp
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
- The long-run floor $d$, once swaptions are added (s.e. 0.0028 on $d=0.184$).
- $q(T)$ at most knots (|t| > 3), including the front-end ramp.
- The decay lengths $\tau_2,\tau_3$ (|t| > 7).
- The dominance of a single level factor at the long end, which every model and the history agree on.

**Weakly identified.**

- $d$ from futures alone (Part IV profile: RMSE flat while $g(30)$ ranges from 0 to 25%).
- $(\alpha_2,\alpha_3)$, which sit at their bounds on a flat objective.
- $\eta_1$ in Deformed PCA3, also at its bound.
- $q$ around 2–3Y (|t| < 0.5).
- All correlation beyond 30Y, which is extrapolation by construction.

\newpage

# Answers to the required questions (Section 10)

1. **Futures-only ABCD excellent but poor LMM.** The strip ends at 2.3Y and only pins $g$ on that interval (level
   $a+d$, slope $b-ac$). Part IV shows RMSE flat (0.79–0.89 bp) while $g(30)$ ranges 0–25%. An LMM needs vol for all
   60 forwards over 30Y; the futures-only $g$ is an arbitrary extrapolation, and joint calibration moves $c$ from
   0.84 to ≈2.1 with a different hump.
2. **Swaptions reveal correlation.** Their variance is $\frac1{T_e}\int a^\top Ra\,dt$ — off-diagonal $\rho_{ij}$
   enter with weights $w_iw_jL_iL_j\sigma_i\sigma_j$. A futures option involves one forward ($\rho_{ii}=1$).
3. **Row-normalisation.** Truncation drops $\sum_{k>3}\lambda_kq_{ik}^2$ from each diagonal ($\min$ 0.673);
   $e_i=B_i/\|B_i\|$ restores $\rho_{ii}=1$ while keeping directions (Part III).
4. **Judge by Monte Carlo.** Production prices with simulated curves; Rebonato freezes weights and levels. Our MC
   is 0.6–0.9 bp below Rebonato on average, up to 2.1 bp, with discretisation error ≈0.1 bp — the calibration
   target and the production engine disagree by more than the numerical error.
5. **Historical long-end covariance.** When option fits are close, the data do not identify long-end geometry
   uniquely ($\alpha$ ridge); history is independent evidence on the factor structure that drives 10s30s
   dynamics in simulation. It is a $\mathbb P$ object, so we compare geometry (correlation, eigen shares), not vol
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
  were ~3–7 bp at $2^{14}$ paths, because the numeraire ratio $1/P(T_e,30\text{Y})$ is heavy-tailed.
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
  * The history's accrual is $\delta=360/730.5$, whereas Act/360 on ACT/365F times would be 0.5069 (see Part I).
  * The lecture appendix's Structured-3F parameters ($\alpha_2=3.39,\tau_2=0.92,\alpha_3=1.12,\tau_3=1.87$)
    imply 10Y/29.5Y correlation 0.9996 under the stated loading formula, not the 0.899 in the slide table.
  * Our discounted ATM futures vols agree with the slide chart to about 1 bp out to 1Y, but from SFRZ7 onward they sit 2–8 bp above it. Inverting *without* discounting ($A=1$) puts them 1–3 bp *below* the chart. So the gap is a premium-discounting/time convention, worth up to ~9% of vol at 2.3Y. We keep $A=P(0,T_{exp})$, because CME SR3 options are premium-paid up front, and flag the choice.
