# Prepayment module: team handoff (Aryan Jha)

## What this is

The capstone prepayment module, built on the unchanged HW3 machine (`hw3_baseline/`).

- **Calibration:** to HW1 Recursion data.
- **Prepayment models:**
  - **C:** the HW3 model, unchanged.
  - **E1:** S-curve refit.
  - **E2:** refit plus separate turnover and refinance seasoning.
- **Valuation:** run on three rates models: the HW3 LMM, Chatterjee's LMM and Chatterjee's SMM.

All checks pass (`outputs/validation/checks_summary.csv`, 24 rows).

## Setup and run

Requires Python 3.10+, `numpy`, `scipy`, `pandas`, `matplotlib`, `pytest`.

Run from this folder:

| Command | What it does |
|---|---|
| `python -m pytest -q` | Unit tests, 10, a few seconds |
| `python -m prepay_capstone.main --rates <handoff>` | Full pipeline on all rates models, about 15 minutes |
| `python -m prepay_capstone.wac_sweep --rates <handoff>` | WAC sweep, about 4 minutes |
| `python examples/io_po_example.py --rates <handoff> --model SMM` | IO/PO example, seconds |

`<handoff>` is the unzipped `capstone_mbs_path_handoff` folder. It is not included here (573 MB).

## For Chatterjee: what to review

1. **Loader:** `prepay_capstone/paths_ext.py::HandoffBank`. It reads `<model>/<scenario>/{Dp,Dm,Sp,Sm,s10_0}.csv` and uses the 2048 antithetic pairs as groups for standard errors.
2. **Swap convention and mortgage rate.** Your `s10_0` = 4.470213% equals the annual 30/360 10Y par rate on the HW3 curve to 1e-12, so the curve is the same and only the convention differs. Your mortgage spread is set to 2.366% (HW3: 2.5%) so that R_mort(0) = 6.8366% in every rates model.
3. **Acceptance checks R1–R5** (`outputs/validation/rates_acceptance.csv`): all pass for both of your models.
   - R1: discount-factor martingale.
   - R2: annuity priced against the exact value.
   - R3: common draws.
   - R4: starting mortgage rate R_mort(0).
   - R5: control OAS of 109.3 / 109.6 bp against HW3's 110.9 bp.
4. **Results:**
   - `outputs/valuation/rates_x_prepay.csv` and `.png`: OAS, DV01, Vega01, and the λ and turnover sensitivities, for each rates model and prepayment model. The prepayment model moves OAS by about 15 bp; the rates model moves it by less than 1.6 bp. The SMM's DV01 is about 2.5% lower than the LMM's.
   - `outputs/valuation/wac_sweep.csv` and `.png`: the WAC sweep from 4.50% to 9.50% (coupon = WAC − 1.25%), with rates paths and OAS held fixed. It shows a vega smile, peaking at −0.040 near the money, and the LMM and SMM vegas agree to within 0.0015.
   - Per-model detail: `outputs/valuation/team_LMM/` and `outputs/valuation/team_SMM/`.

## For Nav: building IO/PO

- **Prepayment model:** `prepay_capstone/model.py::cpr_paths(incentive, age, params)` returns CPR per path and month.
- **Parameters:** `config/prepay_params_capstone.csv`. Use column `C` (HW3 control) and `E2` (empirical, the main model).
- **Cash flows:** `prepay_capstone/valuation.py::pass_through_schedule(paths, cfg, params)` returns the per-path schedule:
  - `schedule.interest` is the IO.
  - `schedule.principal` is the PO (scheduled plus prepaid).
  - `schedule.cf` is the pass-through.
  - All per 100 face, shape (paths, 360). Discount with `paths.D[:, 1:]`.
- **Example:** `examples/io_po_example.py`. It prices PT, IO and PO at the pass-through OAS and checks IO + PO = PT (exact to 1e-14). On the SMM:
  - C: IO 28.40, PO 71.60.
  - E2: IO 24.56, PO 75.44.

  E2 prepays faster early on, so its IO is worth less.
- **Conventions:**
  - Incentive I = WAC − (S10 + s_mort).
  - Loan age = month index, starting at 1.
  - Note rate 7.25%, coupon 6%, valuation date 2026-08-31.
  - Load your path sets with `PX.HandoffBank(folder, "LMM" | "SMM", cfg, r_mort0)`. Each bank has `.base`, `.par_up`, `.par_dn`, `.vol_up` and `.vol_dn` for DV01 and vega.
- **Risk functions:** `risk_report`, `prepay_sensitivities`, `incentive_sweep` and `wac_sweep` in `valuation.py` take any bank plus parameters. The same pattern works for IO/PO if you swap the cash-flow column.

## Layout

| Path | Contents |
|---|---|
| `prepay_capstone/` | New code only: `data_hw1`, `model`, `calibrate`, `validate`, `paths_ext`, `valuation`, `wac_sweep`, `main` |
| `hw3_baseline/` | HW3 engine, unchanged (needed for imports) |
| `config/` | Fitted parameters and run configuration |
| `data/` | HW1 Recursion and Bloomberg data, plus a small rates-file format example |
| `outputs/` | Calibration, validation and valuation results from the last full run on the team paths |
| `report/` | Milestone 2 note (`milestone2_jha.pdf`) and the path interface spec (`chatterjee_interface.pdf`) |
| `examples/`, `tests/` | IO/PO example and unit tests |
