# IMPORTANT — Exact Treasury production spline transplant (2026-10-04)

This package now uses the **exact validated U.S. Treasury production spline specification** for the 2Y-30Y SOFR spline sector: the same unclamped extended cardinal cubic basis, exact half-year lambda2/lambda3 schedules and analytic penalty blocks, same-R temporal penalty, three-factor movement-coherence penalty, 25Y-30Y terminal-slope penalty, and Treasury-style FNZ primary solver. See `TREASURY_EXACT_TRANSPLANT_20261004.md`.

The 0Y-2Y event-time SOFR/EFFR/futures construction remains SOFR-specific.

# Hybrid SOFR/OIS Curve — Python Implementation

This package implements the first-generation architecture specified in the implementation appendix:

1. **EFFR event-time front end** on FOMC effective-date intervals, calibrated from Fed Funds futures.
2. **SOFR–EFFR structural basis** on the same intervals, with optional sparse funding-event adjustments.
3. **SOFR futures pricing** using realized fixings where available and discount-factor-consistent projected overnight compounding.
4. **Hull-style futures convexity adjustment**
   \(CA(T_1,T_2)=\tfrac12\sigma_c^2T_1T_2\), calibrated from the 2Y–5Y futures/swap overlap.
5. **Hybrid instantaneous-forward curve**: event-time flat forwards through 2Y; cubic B-spline thereafter with 6M knots by default.
6. **Exact level continuity at 2Y** through coefficient elimination / null-space parameterization.
7. **Variable roughness**: an ordinary \(f''\) penalty in the intermediate region, an \(f'''\) penalty favoring locally quadratic long-end forwards, plus optional far-tail \(f''\) control.
8. **Analytic spline Jacobians** for discount factors, SOFR futures, and swaps.
9. **Merton/Fisher diagnostic layer** with one daily MPR scalar fixed across maturity and a coarse positive short-rate volatility term structure.

## Run the supplied historical data directly from VS Code

The project root contains an explicit `main.py` entry point. Open
`sofr_curve_python/main.py` in VS Code and select **Run Python File**. No command-line
arguments are required, and the implementation does not use `openpyxl`.

The settings intended for an IDE run are grouped near the top of `main.py`:

```python
DATA_DIRECTORY = PROJECT_DIRECTORY / "data"
OUTPUT_DIRECTORY = PROJECT_DIRECTORY / "output"
VALUATION_DATE = date(2026, 5, 1)
SPLINE_END_YEARS = 30.0
RUN_MERTON_DIAGNOSTIC = False
```

The `main()` function now runs the supplied historical workflow:

1. read the four wide historical CSV files in `data/`;
2. select the exact row for `VALUATION_DATE`;
3. create monthly Fed Funds futures, quarterly SR3 futures, and 1Y--30Y SOFR swaps;
4. anchor time zero to the observed overnight SOFR rate;
5. calibrate the FOMC-step front end, SOFR--EFFR basis, futures convexity, and long-end spline;
6. write the curve state, monthly curve grid, input diagnostics, and two-panel chart; and
7. optionally run the Merton/Fisher diagnostic.

It returns the generated snapshot, configuration, calibrated curve result, Merton result,
and output path in a dictionary for convenient interactive use.

## Important modeling separation

The production curve does **not** depend on successful Merton/Fisher identification. The economic-inference layer is run after the market curve is calibrated. This is deliberate: the market curve is a pricing object; the Merton/Fisher layer is initially a diagnostic inverse problem.

## Package layout

- `csv_market_data.py` — parsers for the four historical files and contract dates.
- `fedfunds_frontend.py` — FOMC-step EFFR solve, including realized EFFR in a started monthly contract.
- `sofr_basis.py` — SOFR/EFFR basis and funding-event terms.
- `sofr_futures.py` — SR3 compounding, started-contract decomposition, and projected compounded forwards.
- `convexity.py` — quadratic Hull convexity model and 1D calibrator.
- `bspline_basis.py` — cubic B-spline basis, derivatives, antiderivatives, exact 2Y join parameterization.
- `penalty_matrices.py` — \(R_2\), \(R_3\), weighted maturity-varying roughness matrices.
- `hybrid_curve.py` — short flat-forward + long B-spline curve.
- `swap_pricer.py` — general single-curve SOFR OIS pricing and analytic spline Jacobian.
- `calibrator.py` — staged production calibration.
- `merton_inference.py` — fixed-MPR one-factor economic diagnostic.
- `risk.py`, `diagnostics.py`, `reporting.py` — diagnostics and local risk tools.
- `synthetic.py` — internally consistent synthetic market generator.

## Historical input files

The package includes the four files supplied with this version:

- `data/FedFundsFuturesData.csv`
- `data/OvernightRates202602to08.csv`
- `data/SOFRFuturesData.csv`
- `data/SOFRSwapdataCSV.csv`

Rates in the histories are percentages and are converted to decimals internally.
Futures retain their usual `100 - rate` price quotation.

The built-in FOMC knot dates are the effective dates following the scheduled
2026 and 2027 meetings, plus the January 2028 meeting. The meeting calendar is
from the Federal Reserve Board:
https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm

Quarterly SR3 contract names are interpreted as the month in which the
reference period begins. Each reference period runs from the third Wednesday
of that named month to, but excluding, the third Wednesday three months later,
consistent with CME's contract description:
https://www.cmegroup.com/education/articles-and-reports/understanding-sofr-futures

## Started SOFR futures

An active SR3 contract is not treated as a wholly forward-looking three-month
rate. Let its full reference-quarter rate be `R_full`, its total calendar-day
count be `D`, and its already-fixed daily-SOFR accumulation factor be `A_real`.
The market quote implies:

```text
A_full = 1 + R_full * D / 360
A_remaining = A_full / A_real
R_remaining = (A_remaining - 1) * 360 / D_remaining
```

`A_real` is formed by compounding the historical daily SOFR observations with
their actual calendar-day weights. Only `R_remaining` is compared with the
curve-implied rate over the unsettled interval. The Hull-style convexity
adjustment is likewise applied to the remaining interval, not to days that
have already fixed. `input_diagnostics_YYYYMMDD.json` records the realized
factor, realized days, remaining days, full quoted rate, and implied remaining
rate for every started SR3 contract.

The overnight-rate row on the valuation date supplies the time-zero SOFR
anchor. Earlier rows supply the realized SOFR and EFFR histories used to split
started SOFR and Fed Funds futures.

The loader treats the CSV date as the fixing/effective date. A fixing is
considered realized only when its date is earlier than `VALUATION_DATE`; the
valuation-date observation is used as the time-zero anchor.

## Installation

```bash
python -m pip install -e .
```

For tests:

```bash
python -m pip install -e '.[dev]'
pytest
```

## Minimal synthetic example

```python
from sofr_curve.synthetic import build_synthetic_snapshot
from sofr_curve.config import CurveConfig
from sofr_curve.calibrator import HybridCurveCalibrator
from sofr_curve.merton_inference import MertonFisherInference

snapshot, true_curve, sigma_true = build_synthetic_snapshot(spline_end_years=12.0)
config = CurveConfig(spline_end_years=12.0)

result = HybridCurveCalibrator(config).calibrate(snapshot)
print(result.diagnostics)

merton = MertonFisherInference(config.merton).fit(
    result.curve,
    convexity_sigma_anchor=result.convexity.sigma,
)
print("daily MPR =", merton.theta)
```

## Market-data conventions that must be supplied explicitly

This prototype deliberately does **not** hard-code a SIFMA/Federal Reserve holiday calendar. `BusinessCalendar` accepts an explicit holiday set. For production, supply the correct holiday calendars for SOFR publication, Fed Funds, and swap payment schedules.

Likewise, `make_sofr_swap` is a convenient schedule builder for testing and prototyping. For production use, construct `SofrSwap` from your authoritative market-convention engine so that effective dates, payment lags, roll conventions, and accrual fractions are exact. In this historical implementation the available overnight-rate dates are also used to infer weekday holidays over the observed sample; a production build should replace that inference with authoritative calendars.

## Convexity calibration

The version-1 convexity stage is intentionally modular. For each trial `sigma_c`, the code:

1. recalibrates the front SOFR/EFFR basis to front SOFR futures;
2. fits a temporary regularized spline to convexity-adjusted futures beyond 2Y;
3. prices the 2Y–5Y swap overlap;
4. chooses the `sigma_c` minimizing overlap swap errors.

If there are not enough futures and swaps in the overlap, the calibrator falls back to the configured convexity volatility and flags that the convexity calibration was not identified.

## Merton/Fisher diagnostic

The implemented curvature identity is

\[
f''(T)=\mu_P'(T)-\theta\sigma'(T)-\sigma^2(T),
\]

where **one scalar `theta` is common across all maturities on that calibration date**. The module uses:

- a coarse cubic B-spline for latent volatility;
- a softplus transform to enforce positive volatility;
- a low-degree polynomial for \(\mu_P'(T)\);
- the futures convexity volatility as a scale anchor;
- a smoothness penalty on \(\sigma''(T)\);
- a soft long-end condition that volatility approaches a small floor.

Because a single curve cross-section cannot identify arbitrary physical drift, volatility, and MPR simultaneously, this layer intentionally uses fewer degrees of freedom than the market spline and reports conditioning diagnostics.

## Next production enhancements

The most natural next steps are:

- authoritative market calendars and conventions;
- bid/ask constrained rather than residual-based fitting;
- richer, historically calibrated liquidity weights;
- persistent previous-day state / historical replay;
- full quote-bump recalibration framework;
- a model-consistent convexity formula with time-dependent volatility;
- historical calibration of the regularization strengths;
- optional three-factor dynamic regularizer after the one-factor benchmark has been tested.

## Treasury-regularized V2 update (2026-10-04)

This package has been updated to incorporate the production lessons from the U.S. Treasury cubic B-spline work while preserving the SOFR-specific event-time front end.

### What changed

- The front end remains unchanged: overnight SOFR, FOMC-step EFFR, SOFR/EFFR basis, partially realized futures, and convexity adjustment.
- The 2Y spline join remains an exact **level** (`C0`) condition.  Slope matching is only a low-weight soft stabilizer; the event-time front end is not forced to become smooth at the join.
- The 2Y+ B-spline retains dense 6M knots and maturity-varying `f''` / `f'''` roughness penalties.
- A **previous-day forward-curve penalty** is now active in sequential historical runs:
  `lambda_time_level * integral w(T) [f_t(T)-f_{t-1}(T)]^2 dT`.
  This regularizes economically observable forward movement rather than raw coefficient movement.
- A Treasury-style **terminal slope penalty** is now used from 25Y onward:
  `lambda_tail_slope * integral ramp(T) [f'(T)]^2 dT`, with a quadratic ramp that is zero at 25Y and strongest at the numerical endpoint.
- The old far-tail `f''` penalty is retained only for backward compatibility and is disabled in the V2 default configuration.
- The numerical spline domain extends to 30.5Y while normal reporting stops at 30Y.  This keeps calendar-adjusted 30Y swap cashflows inside the curve domain.
- `run_history.py` is a VS Code-friendly historical driver.  It writes the complete 60-bucket 6M forward history, calibration diagnostics, and one serialized curve state per date.

### Recommended use

For one date, edit `VALUATION_DATE` in `main.py` and run the file in VS Code.

For a history, edit `START_DATE` and `END_DATE` in `run_history.py` and run that file.  The sequential runner is the preferred way to use the temporal penalty because each date references the prior calibrated state.

The V2 lambda values in `build_default_config()` are starting production values for historical validation.  They were not copied mechanically from the Treasury curve; the SOFR swap market has different quote density and noise characteristics.

## Full-history May 1–September 1, 2026 study

`run_full_history.py` is the one-click VS Code driver for the Treasury-comparable historical study. It excludes any valuation date without a complete same-day cross-section, runs the production calibration sequentially with the previous accepted date as the temporal reference, and writes transparent CSV/JSON outputs plus six Excel workbooks to `full_history_outputs/`.

The Merton/MPR workbook uses the same 10Y–20Y quadratic and 15Y-centered reporting convention as the Treasury study. If the fitted SOFR forward quadratic has `C >= 0`, the implied one-factor Merton volatility `sqrt(-2C)` is not real and the corresponding MPR fields are intentionally blank rather than forced.
