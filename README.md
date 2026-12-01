# MBS OAS capstone: prepayment modeling (Aryan Jha)

**Topic.** Empirical calibration of the HW3 four-factor prepayment model to the HW1 Recursion data, a seasoning extension the data supports, and pass-through sensitivities to the refinance response λ (CPR_max) and to turnover against refi incentive. Every rates model in the team (HW3 LMM, plus A. Chatterjee's LMM and co-terminal SMM) is run on common draws.

## How to run

Run from this folder:

| Command | What it does |
|---|---|
| `python -m prepay_capstone.main` | HW3 LMM only, 2048 antithetic pairs (about 8 minutes) |
| `python -m prepay_capstone.main --rates data/rates --models LMM,SMM` | Adds the team's LMM and SMM path files (Sobol) |
| `python -m prepay_capstone.main --sobol 10 2048` | Adds the HW3 LMM on 10 Sobol scrambles × 2048 paths: the self-test of the Sobol code path |
| `python -m prepay_capstone.main --quick` | Test run: 128 pairs and a 4 × 256 Sobol self-test |
| `python -m pytest -q` | Unit tests |

## Rates-path interface

The full spec is `report/chatterjee_interface.pdf`.

- **Files:** one `.npz` per model and scenario, named `<model>_<scenario>.npz`. Scenarios are `base`, `curve_up`, `curve_dn`, `vol_up` and `vol_dn`.
- **Arrays in each file:**
  - `D` (R, N, 361): deflator 1/B(t_m)
  - `S10` (R, N, 360): rolling 10Y par swap rate
  - `s10_0`: the 10Y par rate at t = 0
  - `meta`: JSON with model, scenario, scramble seeds and conventions
  - `P0` (361,): the model's curve; optional
- **Statistics:** means of the per-scramble means, with standard errors across scrambles. HW3's antithetic pairs go through the same code, with one group per pair.
- **Mortgage rate:** R_mort = S10 + s, where s is set for each rates model so that R_mort(0) equals HW3's 6.8366%.
- **Format example:** `data/rates_format_example/HW3LMM_*.npz` holds the HW3 LMM on 2 × 64 Sobol paths, written in exactly this format.

## Folders

| Folder | Contents |
|---|---|
| `hw3_baseline/` | HW3 machine, unchanged; imported and never edited. This is the control. |
| `prepay_capstone/` | New components only (see below) |
| `data/` | HW1 Recursion query CSVs (`hw1_recursion/`), the HW1 Bloomberg workbook (`hw1_bloomberg/`) and the rates-file format example (`rates_format_example/`) |
| `config/` | `prepay_params_capstone.csv` (fitted parameters for every variant), `capstone_run_config.json` (data, weights, bumps, rates models, seeds) |
| `outputs/calibration/` | Fitted parameters with standard errors, RMSE by data set, point-by-point fits, figures |
| `outputs/validation/` | `checks_summary.csv` (V1–V6 and R1–R5 for each rates model), with the detail behind each check |
| `outputs/valuation/` | HW3 LMM results: `risk_table.csv`, `prepay_sensitivities_base.csv`, `incentive_sweep.csv`/`.png`. One subfolder per additional rates model. `rates_x_prepay.csv`/`.png` compare across rates models. |
| `report/` | Milestone 2 note, its build script, and the rates-interface spec |
| `tests/` | Unit tests |

Modules in `prepay_capstone/`:

| Module | Role |
|---|---|
| `data_hw1.py` | HW1 targets, filters and metric definitions |
| `model.py` | Extended CPR function; nests HW3 exactly |
| `calibrate.py` | Weighted least squares; variants C, E1, E2 |
| `validate.py` | Checks V1–V5 and R1–R5 |
| `paths_ext.py` | Rates-path layer: antithetic or Sobol paths, `.npz` loader, Sobol + Brownian-bridge generator |
| `valuation.py` | Pricing, risk and sensitivities on any rates model |
| `main.py` | `main()` entry point |

## Model variants

- **C (control):** HW3 model and its synthetic-panel parameters, unchanged.
- **E1:** HW3 functional form, with (CPR_turn, CPR_max, I*, γ) refitted to the HW1 FNM30 S-curve. β = 0.
- **E2:** joint refit to the S-curve plus the turnover and refinance seasoning curves. It replaces the single 30-month ramp with a turnover ramp that has a floor (f_t, M_t) and a separate refinance ramp (M_r). HW3 is the special case f_t = 0, M_t = M_r = 30.

## Units

- Rates are decimals.
- Prices are points per 100 of face.
- DV01 is points per 100 per 1 bp of synthetic par rate.
- Vega01 is points per 100 per 1 normal-vol bp along the parallel quote direction.
