# MBS OAS machine — Aryan Jha

Run everything: open `src/main.py` in VS Code and press Run, or `python -m src.main` from this folder
(about 50 minutes at 2048 antithetic pairs on 2 cores). Fast unit tests: `python -m pytest -q tests/`.
Rebuild the report from the outputs: `python report/build_report.py`.

| Folder | Contents |
|---|---|
| `src/` | `config.py` (all settings), `qcurve.py` (quarterly curve, 30–50Y tail), `qmodel.py` (vol/correlation + calibration), `lmm_spot.py` (spot-measure monthly simulator, antithetic streaming), `cashflows.py`, `prepay.py`, `mbs.py` (same-path prepayment, OAS), `risk_curve.py` (synthetic par, tents), `stage_*.py` (one per stage), `main.py` |
| `lmm_6m_baseline/` | HW2 6M LMM and the instructor production curve, unchanged (imported, not edited) |
| `config/` | `run_config.json` (date, grid, seed, conventions, calibration stats), `lmm_base_params.csv`, `prepay_params.csv`, `base_oas.txt`, `extrapolation_rule.txt`, `vega_models/` (12 recalibrated parameter sets) |
| `data/` | synthetic prepayment panel, official `vol_factor_templates_32.csv`, prepayment note |
| `outputs/` | `A/`–`H/` stage outputs and the two final figures |
| `report/` | `report.pdf` (≤10 pages), its LaTeX source and generator |

Units: rates are decimals; prices are points per 100 original face; DV01/KR01 are points per 100 per 1bp of synthetic par rate; Vega01 is points per 100 per 1 normal-vol bp along an RMS-1 quote direction.
