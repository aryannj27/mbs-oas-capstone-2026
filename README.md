# MBS OAS Capstone: rates-model and prepayment-model risk in agency pass-throughs, IOs and POs

**Team:** Aryan Chatterjee (rates engine), Aryan Jha (prepayment model), Nav Pathak (IO/PO strips)
**Course:** MBS, Fordham Gabelli MS Quantitative Finance, Fall 2026
**Valuation date:** 2026-08-31
**Final report:** `report/final/final_report.pdf` (Milestone 2 report: `report/milestone2/milestone2_team.pdf`)
**AI collaboration log:** `AI_COLLABORATION_LOG.md` · **Contribution statement:** `CONTRIBUTIONS.md`

The project extends the Homework 3 OAS machine without changing it. `hw3_baseline/` is the HW3 code exactly as submitted; it is imported, never edited, and is the control for every comparison. Each team member adds a separate component.

| Component | Owner | Location | What it does |
|---|---|---|---|
| Rates engine: LMM and co-terminal SMM | Aryan Chatterjee | path handoff (see below); engine code maintained by A. Chatterjee | LMM and co-terminal SMM calibrated to 207 ATM SOFR swaption quotes with a hybrid Monte Carlo method; five path sets per model (base, curve ±1bp, vol ±1bp with recalibration) on common scrambled Sobol points |
| Prepayment model | Aryan Jha | `prepay_capstone/` | HW3 prepayment model calibrated to HW1 Recursion data with a seasoning extension; validation; pass-through valuation, risk and prepayment-parameter sensitivities on every rates model |
| IO/PO strips | Nav Pathak | `io_po/` | IO and PO strips on the shared paths and prepayment model: price, DV01, Vega01 and swaption vega-hedge notionals across a WAC sweep, LMM vs SMM |

## Setup

Python 3.10+; `pip install -r requirements.txt`. Run every command from the repository root.

### Team rate paths (handoff)

The team rate paths (`capstone_mbs_path_handoff/`, 573 MB) are not in the repository; they are published as the [`handoff-v1` release](https://github.com/aryannj27/mbs-oas-capstone-2026/releases/tag/handoff-v1) (255 MB zip). The HW3 LMM results and the unit tests run without them.

To put them in the repository root, run from the root:

```
python get_handoff.py
```

This downloads the zip, checks its SHA-256 and unzips it, giving:

```
mbs-oas-capstone-2026/
└── capstone_mbs_path_handoff/
    ├── settings.json, scenarios.csv, vol_recalibration.csv
    ├── LMM/  base/  curve_plus_1bp/  curve_minus_1bp/  vol_plus_1bp/  vol_minus_1bp/
    └── SMM/  (same five scenarios; each holds Dp.csv, Dm.csv, Sp.csv, Sm.csv, s10_0.csv)
```

Options:

| Command | Use |
|---|---|
| `python get_handoff.py --zip path/to/capstone_mbs_path_handoff.zip` | Use a zip you already downloaded (still verified) |
| `python get_handoff.py --force` | Replace an existing `capstone_mbs_path_handoff/` |

Without the script: download `capstone_mbs_path_handoff.zip` from the release page and unzip it in the repository root, so the folder sits next to `main.py`. The folder is in `.gitignore`, so it is never committed.

## How to run

The individual modules below are what `main.py` calls; each can also be run on its own.


| Command | What it does | Time |
|---|---|---|
| `python main.py` | **Single entry point:** runs every component in order (prepayment, IO/PO/PT prepayment risk, IO/PO sweep, vega hedges); writes `outputs/run_summary.json`. `--quick` for a fast test, `--scramble-check` to add the scramble test, `--rates <folder>` for the handoff location | ~20 min |
| `python -m pytest -q` | Unit tests | seconds |
| `python -m prepay_capstone.main --rates capstone_mbs_path_handoff --models LMM,SMM` | Calibration, validation, pass-through risk and incentive sweeps on the HW3 LMM, team LMM and team SMM | ~15 min |
| `python -m prepay_capstone.main` | Same, HW3 LMM only (no handoff needed) | ~8 min |
| `python -m prepay_capstone.wac_sweep --rates capstone_mbs_path_handoff` | Pass-through WAC sweep: price, duration, Vega01 | ~4 min |
| `python -m prepay_capstone.strip_prepay_risk --rates capstone_mbs_path_handoff` | Prepayment-parameter risk of IO, PO and PT across WAC | ~1.5 min |
| `python -m io_po.wac_sweep --rates capstone_mbs_path_handoff` | IO/PO WAC sweep and checks | ~1.5 min |
| `python -m io_po.hedge` | IO/PO swaption vega-hedge notionals and LMM−SMM discrepancy | seconds |
| `python examples/io_po_example.py --rates capstone_mbs_path_handoff --model SMM` | Minimal IO/PO pricing example (IO + PO = PT check) | seconds |
| `python -m prepay_capstone.scramble_check` | Scramble test of the largest LMM−SMM hedge gap (stand-in on the HW3 LMM; plug in the team simulator for the 200-scramble run) | ~12 min |

## Repository layout

| Path | Contents |
|---|---|
| `main.py` | Single entry point for the whole package |
| `get_handoff.py` | Downloads the team rate-path handoff from the `handoff-v1` release |
| `hw3_baseline/` | HW3 OAS machine, unchanged (control) |
| `prepay_capstone/` | Prepayment component (modules listed below) |
| `io_po/` | IO/PO component: `wac_sweep.py` (sweep and checks), `hedge.py` (vega-hedge notionals) |
| `examples/` | IO/PO usage example |
| `config/` | Fitted prepayment parameters for every variant; run configuration |
| `data/` | HW1 Recursion query CSVs, the HW1 Bloomberg workbook, and `handoff_metadata/` (settings, scenarios and vol recalibration from the team path handoff) |
| `outputs/calibration/` | Fitted parameters with standard errors, RMSE by data set, figures |
| `outputs/validation/` | All checks (`checks_summary.csv`), rates-path acceptance, parameter recovery, data reconciliation |
| `outputs/valuation/` | Pass-through risk by rates model and prepayment model, incentive and WAC sweeps, prepayment-parameter risk, scramble check |
| `outputs/io_po/` | IO/PO sweep, hedge notionals, LMM−SMM gaps, checks and figures |
| `report/final/` | Final report (Milestone 3): PDF, LaTeX source and figures |
| `report/milestone2/` | Milestone 2 report: PDF, LaTeX source and figures |
| `report/chatterjee_interface.pdf` | Specification of the rates-path interface |
| `tests/` | Unit tests |

Modules in `prepay_capstone/`:

| Module | Role |
|---|---|
| `data_hw1.py` | HW1 targets, filters and metric definitions |
| `model.py` | Extended CPR function; nests HW3 exactly |
| `calibrate.py` | Weighted least squares; variants C, E1, E2 |
| `validate.py` | Calibration checks V1–V5; rates-path acceptance R1–R5 |
| `paths_ext.py` | Rates-path layer: HW3 antithetic paths, team handoff (CSV), Sobol scrambles; across-scramble statistics |
| `valuation.py` | Pricing, OAS, DV01, Vega01, prepayment sensitivities, incentive and WAC sweeps; IO/PO cash-flow schedule |
| `wac_sweep.py`, `strip_prepay_risk.py`, `scramble_check.py` | Pass-through WAC sweep; IO/PO/PT prepayment-parameter risk; scramble test |
| `main.py` | Prepayment pipeline (step 1 of the top-level `main.py`) |

## Models and conventions

- **Prepayment models.** C is the HW3 model with its synthetic-panel parameters (baseline only). E1 refits the HW3 form to the HW1 FNM30 S-curve. E2 adds separate turnover and refinance seasoning ramps and is the main model.
- **Mortgage rate.** R_mort = S10 + s. The team paths use an annual 30/360 10Y swap rate, so s is set per rates model to give R_mort(0) = 6.8366% (the HW3 value) in every model.
- **Statistics.** HW3 LMM paths are pseudo-random antithetic pairs; their standard errors come from the pairs. Team paths are scrambled Sobol points, which are not independent; errors come from independent scrambles only, and single-scramble results are point estimates.
- **Units.** Rates are decimals; prices are points per 100 face; DV01 is points per 100 per 1bp of synthetic par rate; Vega01 is points per 100 per 1bp of normal vol.
