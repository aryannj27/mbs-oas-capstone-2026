---
title: "HW2 — AI Development Log"
author: "Aryan Jha"
date: "AI assistant: Claude (Anthropic), October 2026"
geometry: margin=0.85in
fontsize: 10pt
---

Each stage records the prompt, the main suggestion the AI returned, what was accepted, changed or rejected, and
how the result was verified independently.

Prompts below are condensed from the chat session (several short messages are combined into one request per stage).

Verification means a numerical test (`tests/test_numerics.py`, 37 tests), an algebraic check, or a comparison with the instructor's own outputs. AI output alone was never treated as evidence.

## Stage 0: Scoping before the data was posted

* **Prompt:** \"I've attached the HW2 assignment and the lecture slides. What inputs do I need to build this model, and where do I get them? Is the professor supposed to provide the data, or should I pull it from Bloomberg?\"
* **AI suggestion:**
  * Listed the five inputs and gave Bloomberg pull steps (ICVS / OMON / VCUB / BDH).
  * Pointed out that Section 2 says the instructor provides the data, and drafted an email to him.
  * Started a pipeline on synthetic data with a stand-in OIS bootstrap.
* **Decision:**
  * Synthetic data was kept *only* for known-truth unit tests.
  * The Bloomberg plan and the stand-in bootstrap were **rejected** once the instructor package was posted; Part I uses only his curve code.
* **Verification:** Not applicable; this stage was superseded.

## Stage 1: Part I, curve → LMM state

* **Prompt:** \"The professor posted the curve code and data. Use his curve code exactly to build P(0,T) for 31 Aug 2026 and compute the 60 six-month forwards with the assignment's formula. Check that it reprices consistently with his code, and document every unit.\"
* **AI suggestion:**
  * Run `HybridCurveCalibrator` with `previous_state` = his 28-Aug state, which is how his history file was generated.
  * Use his accrual $\delta = 360/730.5$.
  * Reprice the swaps and SR3 futures with his own pricers.
* **Decision:** Accepted. The δ discrepancy (Act/360 would be 0.5069) is **flagged, not changed**.
* **Verification:**
  * $L_i(0)$ matches his `six_month_forwards.csv` 31-Aug row to $7\times10^{-9}$ bp.
  * The swap errors equal his saved `swap_difference_bp.csv`.
  * DF rebuild error is $6\times10^{-16}$.
  * Test: `test_instructor_curve_reproduces_history_and_parsers`.

## Stage 2: Part II, futures-option ATM vols

* **Prompt:** \"Parse the SOFR futures-options workbook for 31 Aug. Convert price to rate, back out Bachelier normal vols from the nearby strikes, and interpolate to ATM in rate-strike space. I need the table with contract, expiry, reset date, futures rate and ATM vol, plus the plot.\"
* **AI suggestion:**
  * A block parser keyed on the Bloomberg tickers.
  * The CME expiry rule (Friday before the third Wednesday).
  * $A=P(0,T_{exp})$.
  * Invert OTM quotes only.
* **Decision:** **Changed.** The 31-Aug file has puts on price at every strike, so an OTM-only filter drops half the bracket. Now every valid quote is inverted, and OTM is preferred only when both a call and a put exist.
* **Verification:**
  * Bachelier round-trip on 5 synthetic cases.
  * Put–call parity and the ATM closed form.
  * Vega vs finite difference.
  * Price-put = rate-call identity.
  * Synthetic ATM recovered within 1.5 bp.
  * The contract-date rule.

## Stage 3: Part III, correlation and PCA

* **Prompt:** \"Using his daily six-month forward history, build the 60x60 covariance and correlation matrices and run PCA. Then build the rank-3 B = Q3 Λ3^(1/2) with row-normalisation, and report the off-diagonal RMSE, the heat maps and the unit-diagonal check.\"
* **AI suggestion:**
  * Daily absolute changes in bp.
  * Fixed eigenvector signs.
  * Show the un-normalised $B_3B_3^\top$ as a contrast.
* **Decision:** Accepted.
* **Verification:**
  * Shares 76.47/15.85/6.76% match his slide (76.5/15.9/6.8).
  * Long-end historical numbers match too.
  * Tests: column norms of $Q_3$ = 1; diag$(B_3B_3^\top)<1$; diag$(R^{(3)})=1$; PSD.

## Stage 4: Part IV, futures-only ABCD and identification

* **Prompt:** \"Fit the ABCD function to the futures-option strip with q = 1 and extrapolate it to 30Y. Derive the short-horizon expansion and show which parts of the vol function the futures data actually identify.\"
* **AI suggestion:**
  * Multi-start least squares.
  * A **profile over fixed $d$**.
  * A numerical Taylor check.
* **Decision:** Accepted. The $d$-profile is the evidence for the identification question.
* **Verification:**
  * Profile RMSE is 0.79–0.89 bp for $d\in[0,0.25]$ while $g(30)$ spans 0–25%.
  * Test: analytic gradient vs finite differences.
  * Test: Taylor error is $O(\tau^3)$.

## Stage 5: Part V, Rebonato derivation and implementation

* **Prompt:** \"Walk me through the Rebonato frozen-weight derivation: the swap rate as weighted forwards, the variance double sum, and the matrix and factor forms. Then implement it and show the forms agree numerically.\"
* **AI suggestion:** The derivation in the report; the factor form $\|E^\top a\|^2$ with Gauss–Legendre quadrature.
* **Decision:** Accepted after re-deriving it by hand (the sum telescopes; the drift drops out of the quadratic variation).
* **Verification:**
  * Tests: scalar = matrix = factor = PC-sum ($10^{-10}$).
  * Single-period swaption = caplet vol.
  * Perfect-correlation upper bound.
  * The first finite-difference test was **wrong**: it scaled $c$ as well. The test was fixed; the code was correct.

## Stage 6: Parts VI–VII, specifications and joint calibration

* **Prompt:** \"Implement Raw PCA3, Deformed PCA3 and Structured 3F. Jointly calibrate ABCD, a smooth log-spline q(T) with q(5Y) = 1 and a roughness penalty, and the correlation parameters. Keep the swaption cells beyond 30Y separate and explain how they're extrapolated.\"
* **AI suggestion:**
  * TRF least squares with several starts, including the slide's parameters.
  * Flat-held PCA loadings beyond 30Y.
  * A Jacobian identification table.
* **Decision:** **Changed.** $\alpha_2,\alpha_3$ and $\eta_1$ hit the ad-hoc bounds. Widening the bounds gave no RMSE gain (1.062 → 1.061 bp), so these are reported as weakly identified.
* **Verification:**
  * PSD/unit-diagonal checks on every calibrated matrix.
  * Test: $\eta=0$ reproduces Raw PCA3.
  * The RMSE pattern matches the lecture.

## Stage 7: Part VIII, Monte Carlo

* **Prompt:** \"Build the full three-factor LMM Monte Carlo under the terminal measure with a log-Euler scheme. Price the ATM swaptions, invert to normal vols, compare against market and Rebonato, and run time-step and path/seed convergence tests.\"
* **AI suggestion:** Predictor–corrector log-Euler, Sobol normals, a parity-reduced payoff.
* **Decision — two corrections:**
  1. Long-expiry standard errors were 3–7 bp because the numeraire ratio is heavy-tailed. Control variates on the martingale bond ratios brought this to about 0.3–0.4 bp.
  2. The first time-step test redrew random numbers for each step size, so it measured noise. It was rebuilt with common random numbers. The differences to the finest grid are now monotone (0.43 → 0.10 → 0 bp), an observed order of about 1.7.
* **Verification:**
  * Tests: bond-ratio martingale; terminal forward driftless; positivity.
  * Sobol vs pseudo-random agreement.
  * Four scrambles.

## Stage 8: Part IX and the memo

* **Prompt:** \"Compare the 10Y–30Y historical and model eigenstructure, pairwise correlations, and realized vs implied absolute vol. Then help me write the two-page model-selection memo for Part X.\"
* **AI suggestion:** Compare correlation geometry across measures, not vol levels. Recommend Structured 3F with regularised $\alpha$.
* **Decision:** Accepted, with one point made explicit: Raw PCA3, not Structured 3F, best matches the historical long end on this data. This differs from his slide and is reported as found.
* **Verification:** The numbers are recomputed in `tables/09_*`.

## Items flagged in the supplied material (verified independently)

* **Accrual.** $\delta=360/730.5=0.4928$ vs Act/360 $0.5069$, about 11 bp in forward level. A full rerun with $\delta=0.5$ (simple model-time accrual) improved every fit by 0.04–0.07 bp and changed no ranking or conclusion (`tables/01_delta_sensitivity.csv`).
* **Slide appendix parameters.** The Structured parameters give a 10Y/29.5Y correlation of 0.9996, not 0.899.
* **Futures ATM vols beyond SFRZ7.** These are 2–8 bp above the slide chart with discounting $A=P(0,T_{exp})$, and 1–3 bp below it without discounting. The gap is a premium-discounting convention, checked by recomputing both versions.
