# How to check this submission yourself

Run everything from inside the `jha_aryan_LMM/` folder.

## 1. Does it run and pass its tests? (5 min)
```bash
pip install numpy scipy pandas matplotlib openpyxl python-dateutil pytest tabulate
python -m pytest -q          # expect: 37 passed
python -m src.main --fast    # ~1 min smoke test
python -m src.main           # full run, ~5 min; rewrites output/
```
Then compare `output/tables/07_joint_calibration_summary.csv` with the table in report Part VII. The numbers should match exactly.

## 2. Is Part I really using the professor's curve? (2 min)
Open `output/tables/01_curve_repricing.csv`.
- **Row 4** (L_i vs his `six_month_forwards.csv`) should be about 1e-8 bp.
- **Row 1** (swap error, 3.61 bp) should equal the largest absolute value in his
  `instructor_curve/full_history_outputs/csv/swap_difference_bp.csv`, 2026-08-31 row.

## 3. Hand-check one futures-option vol (10 min, Excel is fine)
Use SFRZ6 from `output/tables/02_futures_option_quotes.csv`. Strike 95.875 (P), premium 0.125, futures 95.915, expiry 2026-12-11.
1. Rate F = 100 − 95.915 = 4.085%, K = 100 − 95.875 = 4.125%. A put on price is a call on the rate.
2. T = (Dec 11 − Aug 31)/365 = 102/365 = 0.2795.
3. A = P(0,T) ≈ 0.989. Take the exact value from the instructor curve, or use exp(−0.0405 × 0.2795).
4. Solve A[(F−K)Φ(d) + σ√T φ(d)] = 0.00125 for σ, with Excel Goal Seek. You should get about 69.0 bp
   (`02_futures_option_strike_vols.csv`, K = 4.125).

## 4. Hand-check one Rebonato swaption vol (algebra check)
Single-period sanity: for a 1-period swap, the Rebonato vol must equal the caplet vol L·√(mean σ²).
This is tested in `test_single_period_swaption_is_caplet_vol`. Read that test. It is 10 lines and
is the cleanest proof that the formula is wired correctly.

## 5. Things to eyeball in the figures (10 min)
- `02_futures_atm_fit.png`: the fitted curves pass through the dots.
- `05_pc_loadings.png`: PC1 ≈ flat (level), PC2 crosses zero once (slope), PC3 crosses twice (curvature).
- `06_rank3_corr_heatmap.png`: the diagonal is bright yellow (= 1).
- `10_swaption_resid_*.png`: no residual above about 5 bp; starred cells (>30Y) are the worst.
- `14_mc_convergence.png`: the time-step error shrinks as dt shrinks.

## 6. Questions you should be able to answer without notes
1. Why is the swap repricing error 3.6 bp and not 0? *His spline is penalised (smoothing), so it does not interpolate exactly.*
2. Why does a put on price become a call on rate? *(K_P − P)^+ = (R − K_r)^+.*
3. Why row-normalise after PCA? *Truncation drops ∑_{k>3} λ_k q_ik² from each diagonal entry.*
4. Why can't futures identify d? *They stop at 2.3Y; see the d-profile table in Part IV.*
5. Why is MC below Rebonato? *Weights and levels are not actually frozen. This is not discretisation error, which is about 0.1 bp.*
6. Why Structured 3F if it matches history worse? *See memo (b): MC fit, extrapolation, simplicity; history is a P-measure monitor.*
