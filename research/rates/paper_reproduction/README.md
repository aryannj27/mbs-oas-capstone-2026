# Reproduce the LMM and SMM working paper

Run these commands from `research/rates/` in the repository. The installation builds the Cython simulation kernels and requires a C compiler.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
# Place the market input CSVs listed below in data/ before running.
python -m paper_reproduction
```

The reference run used Python 3.14.1, NumPy 2.5.5, SciPy 1.18.1, and Matplotlib 3.11.2.

The default destination is `outputs/paper_reproduction/`. The runner regenerates the numerical data behind all 26 tables and the nine figure PDFs from the paper's market inputs and simulation seeds. Pass a stage name to run it individually and use `--output` to set the destination.

```sh
python -m paper_reproduction frozen --output /tmp/paper-run
python -m paper_reproduction sobol --output /tmp/paper-run
python -m paper_reproduction calibration --output /tmp/paper-run
python -m paper_reproduction identification --output /tmp/paper-run
python -m paper_reproduction cms-spread --output /tmp/paper-run
```

`frozen`, `sobol`, and `calibration` can start in an empty directory. `identification` reads the fits produced by `calibration`. `cms-spread` reads those fits and the Jacobians produced by `identification`. Use the same destination for dependent stages.

## Code and outputs

| Stage | Code in this directory | Output |
| --- | --- | --- |
| Frozen-weight calibration | [`frozen.py`](frozen.py) | `frozen_weight_accuracy/` for the fits, quote errors, and independent Monte Carlo validation. `frozen_weight_start_sensitivity/` for the 100 matched starts and their summary. Figures 1–2. |
| Efficient simulation | [`sobol.py`](sobol.py) | `efficient_simulation/` for all 100 replications, variance reduction and convergence, and `efficient_simulation/speedup_100k/` for the precision match and nine paired timing trials. Figures 3–5. |
| Hybrid calibration | [`calibration.py`](calibration.py) | `monte_carlo_calibration_jacobian_stop/` for bounds, fits, validation errors, timing, Jacobian comparisons, first trial steps, and seeded refits. `calibration_scramble_benchmark/` for five independent calibration scrambles and the path-count comparison. Figures 6–7. |
| PCA and parameter identification | [`identification.py`](identification.py) | `historical_pca/` for the sample and historical PCA. `correlation_constraints/` for the unrestricted hybrid-fit Jacobians and scaled and unscaled condition numbers. `hybrid_jacobian_analysis/` for singular values and signed loadings. `gauss_newton_parameter_covariance/` for both covariance matrices, marginal standard deviations, correlations, and parameter PCs. Figures 8–9. |
| European CMS spread options | [`cms_spread.py`](cms_spread.py) | `cms_spread_options/` for premiums, Bachelier implied vols, paired model differences, vegas, hedge notionals, and quote noise risk in premium and implied volatility units. |

Figure PDFs are collected in `figures/`. The stage scripts use the numerical routines under `src/rates_engine/`, `src/experiments/`, and `src/rates_research/` so the reproduction code and research code use the same pricing and calibration implementations.

## Paper table sources

The identifiers below match the `tab:` labels in the manuscript.

| Table labels | Generated source |
| --- | --- |
| `frozen_weight_accuracy`, `frozen_weight_start_sensitivity` | `frozen_weight_accuracy/summary.csv`, `frozen_weight_start_sensitivity/summary.csv` |
| `hybrid_calibration_bounds`, `hybrid_mc_calibration_accuracy`, `hybrid_mc_timing` | `bounds.csv`, `summary.csv` (hybrid rows), `timing.csv` (SMM method medians) under `monte_carlo_calibration_jacobian_stop/` |
| `hybrid_calibration_scrambles`, `hybrid_calibration_path_count` | `scrambles.csv`, `path_counts.csv` under `calibration_scramble_benchmark/` |
| `hybrid_mc_jacobian_disagreement`, `hybrid_mc_step_disagreement`, `seeded_mc_refit` | `jacobian_disagreement.csv`, `step_disagreement/summary.csv`, `seeded_refit_mc_jacobian/summary.csv` under `monte_carlo_calibration_jacobian_stop/` |
| `jacobian_condition_numbers`, `fixed_beta_condition_numbers` | `correlation_constraints/summary.csv`, `cms_spread_options/condition_numbers.csv` |
| `calibration_dominant_directions`, `calibration_dominant_directions_full` | `hybrid_jacobian_analysis/dominant_loadings.csv` |
| `gauss_newton_parameter_sd`, `gauss_newton_parameter_sd_full`, `gauss_newton_top_correlations`, `gauss_newton_covariance_lmm`, `gauss_newton_covariance_smm` | `parameter_variances.csv`, `parameter_correlations.csv`, `lmm_covariance.csv`, `smm_covariance.csv` under `gauss_newton_parameter_covariance/` |
| `historical_pca_variance` | `historical_pca/variance_explained.csv` |
| `cms_spread_premiums`, `cms_spread_hedges` | `cms_spread_options/premiums_and_hedges.csv` and `cms_spread_options/model_comparison.csv` |
| `cms_spread_quote_noise` | `cms_spread_options/quote_noise.csv` |
| `quote_noise_pc_free`, `quote_noise_pc_pinned`, `quote_noise_pc_pinned_refit` | `cms_spread_options/covariance_components.csv`, grouped by `specification` |

## Inputs and timing

The market inputs are supplied separately. The runner reads the swaption surface `USD_SOFR_ATM_Normal_Vol_2026-08-31.csv` from `data/`. It also reads `FedFundsFuturesData.csv`, `OvernightRates202602to08.csv`, `SOFRFuturesData.csv`, and `SOFRSwapdataCSV.csv` from that directory to construct the curves. The engine rebuilds the historical curve cache under `src/rates_engine/cache/` when needed and validates it against the curve code and market files. An empty results directory is sufficient to start a complete run.

The full simulation uses five workers. Most of the runtime is spent on the Sobol replications, calibration benchmarks, and CMS option repricing. Benchmarked seconds and speedup ratios vary by machine and workload. Use the reference software versions for close numerical agreement and run timing stages without concurrent heavy jobs.
