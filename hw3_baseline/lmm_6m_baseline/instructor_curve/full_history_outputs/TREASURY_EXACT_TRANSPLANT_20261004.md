# SOFR/OIS Curve — Exact Treasury Spline Transplant (2026-10-04)

This version replaces the provisional SOFR long-end regularization with the validated production specification from the U.S. Treasury cubic B-spline build developed on 2026-10-04.

## What is copied exactly from the Treasury production curve

For the SOFR spline sector (2Y-30Y), the following Treasury choices are copied directly:

1. **Uniform 0.5Y unclamped extended cardinal cubic B-spline basis.**
   The knot sequence extends three half-year cells beyond each endpoint. The spline remains exactly C0-matched to the event-time SOFR front end at 2Y.

2. **Second-derivative penalty schedule**

   `lambda2(t) = floor + belly*S_front(t)*(1-S_release(t)) + tail*S_tail(t)`

   with the Treasury production constants:

   - `lambda2_floor = 5.0e1`
   - `lambda2_belly = 1.0e5`
   - `lambda2_front_midpoint = 1.5`
   - `lambda2_front_steepness = 2.5`
   - `lambda2_release_midpoint = 6.5`
   - `lambda2_release_steepness = 0.8`
   - `lambda2_tail = 5.0e3`
   - `lambda2_tail_midpoint = 25.0`
   - `lambda2_tail_steepness = 1.0`

3. **Third-derivative penalty schedule**

   `lambda3(t) = short + (long-short)*S_3(t)`

   with:

   - `lambda3_short = 3.0e1`
   - `lambda3_long = 9.0e7`
   - `lambda3_midpoint = 5.5`
   - `lambda3_steepness = 0.8`

4. **Exact spanwise penalty matrices.**
   Lambda values are sampled once at the 0.5Y span midpoints. R2 and R3 are then assembled analytically from the same universal cardinal-cubic 4x4 local matrices as the Treasury production code. No quadrature is used for R2 or R3.

5. **Temporal regularization.**
   On every date after the first, the previous day's spline coefficients are both the warm start and the temporal reference. The exact same full static roughness matrix

   `R = R2 + R3 + R_tail_slope`

   is applied to `beta_t - beta_{t-1}`. There is no separate SOFR-specific `lambda_time` in this version.

6. **Three-factor movement-coherence penalty.**
   Day-on-day spline movement is projected onto the Treasury economic factor span

   `1, exp(-T/tau), (T/tau)exp(-T/tau)`

   with `tau = 2.5` and strength `1.0`. The residual movement is penalized in bp^2-year units exactly as in the Treasury calibrator.

7. **Terminal slope penalty.**

   `1.0e9 * integral_25^30 ((T-25)/5)^2 [f'(T)]^2 dT`

   using eight-point Gauss-Legendre quadrature on each half-year cell, exactly as in the Treasury production code.

8. **Treasury-style FNZ / penalized Gauss-Newton primary solve with trust-region fallback.**
   The SOFR spline has an exact linear C0 join constraint, so the same recursion is applied in the free z-parameterization.

9. **Market residual units aligned to Treasury yield-space residuals.**
   Final spline-stage SOFR futures and SOFR swap rate residuals use a 1 bp default scale.

## What necessarily remains SOFR-specific

- 0Y-2Y event-time flat forwards on FOMC intervals.
- Fed Funds futures / EFFR construction.
- SOFR-EFFR basis and funding-event terms.
- started SR3 realized/unrealized decomposition.
- Hull-style futures convexity adjustment.
- SOFR futures and SOFR OIS swap pricing equations.
- exact C0 connection of the spline to the front-end rate at 2Y.

There is no Treasury analogue of the 2Y join, so no slope constraint is imposed in the strict-copy specification.

## 30Y calendar issue

The mathematical spline endpoint is exactly 30.0Y, as in the Treasury build. Calendar-adjusted 30Y swap payment dates can fall a few ACT/365F days beyond 30.0. For those pricing-only dates the terminal instantaneous forward is held flat at f(30). This avoids changing the validated 2Y-30Y Treasury spline geometry merely to accommodate a few calendar days of schedule adjustment.

## Full-history validation: May 1-August 31, 2026

The intersection of complete same-day input cross-sections contains 84 dates. June 19, July 3 and September 1 are excluded under the no-forward-fill rule.

Key results from the exact-transplant run:

- 84 / 84 dates have negative 10Y-20Y quadratic C and therefore a real Merton volatility/MPR.
- Mean 10Y-20Y quadratic R^2: approximately 0.99759.
- Minimum daily 10Y-20Y quadratic R^2: approximately 0.99638.
- Mean MPR: approximately -0.20957.
- Standard deviation of MPR: approximately 0.00452.
- First three 6M-forward PCs explain approximately 99.30% of daily variation.
- Average daily SOFR-futures MAE: approximately 0.61 bp.
- Average daily SOFR-swap MAE: approximately 1.11 bp.

The dramatic improvement in quadratic stability relative to the provisional SOFR regularization confirms that holding the Treasury spline specification fixed materially changes the empirical conclusion.
