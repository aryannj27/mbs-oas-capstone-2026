# HW2 — Three-Factor SOFR LMM (Aryan Jha)

Calibration date **31 Aug 2026** (passed as an argument; no function hard-codes it).

## Run

```bash
pip install numpy scipy pandas matplotlib openpyxl python-dateutil pytest
python -m src.main                 # full run (~5 min, MC dominates)
python -m src.main --fast          # quick run (fewer MC paths)
python -m src.main --val-date 2026-08-31
python -m pytest -q                # numerical tests (Section 9)
```

Single entry point: `src/main.py::main()`. Outputs go to `output/`.

## Inputs (all from the instructor package, unmodified, in `instructor_curve/`)

| Input | File | Used in |
|---|---|---|
| Production SOFR/OIS curve code | `instructor_curve/sofr_curve/`, `main.py`, `full_history_driver.py` | Part I |
| Curve market data | `instructor_curve/data/*.csv` | Part I |
| SOFR futures options (Bloomberg) | `instructor_curve/data/SOFRFuturesOptionsData.xlsx` | Part II |
| ATM normal swaption vols (Bloomberg `USSN… ICPL`) | `instructor_curve/data/USDNvols.xlsx` | Part VII |
| Historical six-month forwards (output of his code, 84 dates, 1 May–31 Aug 2026) | `instructor_curve/full_history_outputs/csv/six_month_forwards.csv` | Parts III, IX |

The 31-Aug curve is calibrated with `previous_state` = his saved 28-Aug state (exactly how his
history run was produced), so P(0,T) reproduces his history file to ~1e-8 bp.

## Units and conventions

| Quantity | Unit |
|---|---|
| Rates in code | decimal (0.0412) — tables show % or bp explicitly |
| Time | years ACT/365F from the valuation date (instructor `model_time`) |
| Forward grid | T_i = 0, 0.5, …, 29.5 (60 forwards), L_i = L(t; T_i, T_i+0.5) |
| Accrual δ_i | 360/(2·365.25) = 0.492813 — the instructor's convention (`LIBOR_STYLE_ANNUALIZATION`) |
| Normal vols | bp/√yr |
| Lognormal σ_i(t) | decimal/√yr |
| Futures-option premium | price points (÷100 → decimal) |

**Note on δ.** The instructor's history uses annualisation (365.25/360)·2, i.e. δ = 0.4928. A pure
Act/360 accrual of a 182.5-day half-year would be δ = 0.5069; the two differ by 2.8% in the forward
level (~11 bp). We keep his convention so the LMM state matches his supplied history. Normal-vol
outputs are essentially unaffected, because the calibrated lognormal σ rescales to absorb the
level difference. The history is converted exactly via 1 + δL = P(T)/P(T+0.5) if `Config.delta` is changed.

**Accrual sensitivity.** `output/tables/01_delta_sensitivity.csv` compares the baseline with a full rerun using
δ = 0.5 (set `delta: float = 0.5` in `src/config.py` and run `python -m src.main`). Every fit improves by 0.04–0.07 bp
and no ranking or conclusion changes.

**Futures options.**
- Rate R = 100 − P and K_r = 100 − K_P. A put on price is a call on the rate.
- Expiry follows the CME rule: the Friday before the third Wednesday of the contract month. The reset is the third Wednesday, the same convention as his curve code.
- Premiums are discounted with A = P(0, T_exp), since SOFR options are premium-paid up front.
- On 31 Aug the file holds puts on price only, so in-the-money quotes are inverted too. When a call and a put share a strike, the OTM quote is kept.
- ATM vol is the linear interpolation in rate-strike space between the strikes bracketing F_r.
- Model vol for a futures option uses σ(T_reset) integrated to the option expiry.
- Not modelled: the futures convexity adjustment and the 3M-futures-vs-6M-forward tenor mismatch.

**Swaptions beyond 30Y.**
- 21 of the 32 cells have expiry + tenor ≤ 30Y. These are the primary fit statistic, and the only cells used in MC.
- The other 11 need forwards beyond the 30Y historical correlation grid. For those cells:
  - forwards come from the instructor curve's own extension;
  - PCA-based loadings are held flat at the 29.5Y row (the h(T) = min(T,30)/30 deformation is also flat);
  - Structured 3F extrapolates analytically;
  - q(T) is held flat beyond its last knot (30Y).
- The 11 cells are calibrated with equal weight but reported separately.

## Layout

```
src/main.py            entry point, Parts I–IX, figures/tables/xlsx
src/instructor.py      adapter around the instructor curve code + history file
src/curve.py           L_i(0) from P(0,T), DF/forward consistency checks
src/futures_options.py Part II: xlsx parser, Bachelier inversion, ATM interpolation
src/bachelier.py       Bachelier price / implied vol / vega
src/correlation.py     Part III + VI: PCA, row-normalisation, Raw/Deformed PCA3, Structured 3F
src/vol.py             ABCD g(τ), Taylor expansion, q(T) log-spline, futures-option model vol
src/rebonato.py        Part V: frozen-weight swaption vol (scalar / matrix / factor forms)
src/calibration.py     Part IV futures-only fit + d-profile; Part VII joint calibration; identification
src/montecarlo.py      Part VIII: terminal-measure log-Euler predictor-corrector MC
src/longend.py         Part IX: 10Y–29.5Y physical vs risk-neutral diagnostics
src/plots.py           figures
src/synthetic.py       known-truth data used ONLY by tests
tests/test_numerics.py Section 9 checks (37 tests)
output/calibration_summary.xlsx, output/figures/, output/tables/, output/run_log.txt
```

## Required figures → files (`output/figures/`)

1. Initial forwards: `01_initial_forwards.png`
2. Futures ATM vol scatter and fits: `02_futures_atm_fit.png`
3. Futures residuals: `03_futures_residuals.png` and `tables/04_futures_residuals.csv`
4. Historical 60×60 correlation: `04_hist_corr_heatmap.png`
5. First three PC loadings: `05_pc_loadings.png` (scree in `05b`)
6. Rank-3 correlation: `06_rank3_corr_heatmap.png` (difference in `06b`)
7. ABCD long-horizon extrapolation: `07_abcd_extrapolation.png`, `07c_vol_norm_qg.png` (d-profile in `07b`)
8. Swaption market vols: `08_swaption_market.png`
9. Model swaption vols: `09_swaption_model_*.png`
10. Swaption residuals: `10_swaption_resid_*.png`
11. q(T): `11_q_of_T.png`
12. Model correlations: `12_model_corr_heatmaps.png`
13. Rebonato vs MC: `13_rebonato_vs_mc.png` and `tables/08_required_mc_table.csv`
14. MC convergence: `14_mc_convergence.png` and `tables/08_mc_convergence.csv`
15. 10Y–30Y eigen shares: `15_longend_eigen_shares.png` (absolute vols in `16`)
