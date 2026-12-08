# Contribution statement

**MBS OAS Capstone, Fall 2026, Fordham Gabelli School of Business**

| Member | Component | Contributions |
|---|---|---|
| **Aryan Chatterjee** | Rates engine | LMM and co-terminal SMM. Frozen-weight and hybrid Monte Carlo calibration to 207 ATM SOFR swaption quotes. Sobol and Brownian-bridge path generation. The five path sets per model (base, curve ±1bp, vol ±1bp with recalibration) and the path handoff. The rates-engine section of the report. The Sobol-statistics correction, the scramble-test design, and the requests for the WAC sweep and the prepayment-parameter risk |
| **Aryan Jha** | Prepayment model and integration | Calibration of prepayment models C, E1 and E2 to the HW1 Recursion data. Validation checks V1–V5. Rates-path loader and acceptance tests R1–R5. Pass-through valuation, risk, incentive and WAC sweeps. IO/PO/PT prepayment-parameter risk. The scramble-test harness. The single `main()` entry point, the repository, report assembly and the presentation |
| **Nav Pathak** | IO/PO strips | IO and PO valuation on the shared paths and prepayment model. The IO/PO WAC sweep, DV01, Vega01 and checks. Swaption vega-hedge notionals and the LMM−SMM discrepancy analysis. The IO/PO example |

All three members reviewed the results, the report and the presentation.
