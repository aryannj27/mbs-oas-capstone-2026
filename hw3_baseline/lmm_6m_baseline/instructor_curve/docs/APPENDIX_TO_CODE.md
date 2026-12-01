# Appendix-to-code mapping

| Appendix topic | Primary implementation |
|---|---|
| Historical CSV parsing / contract dates | `csv_market_data.py` |
| Configuration / market state | `config.py`, `market_data.py`, `state.py` |
| Dates, calendars, model time | `dates.py`, `daycount.py`, `calendars.py` |
| FOMC-step EFFR calibration | `fedfunds_frontend.py` |
| SOFR–EFFR structural basis and funding events | `sofr_basis.py`, `calibrator.py` |
| SR3 compounded-rate pricing and started-contract split | `sofr_futures.py::decompose_sofr_future`, `sofr_futures.py::projected_remaining_sofr_rate` |
| Hull quadratic convexity | `convexity.py` |
| 2Y–5Y convexity overlap calibration | `calibrator.py::calibrate_convexity` |
| Cubic B-spline basis / antiderivatives | `bspline_basis.py` |
| Exact 2Y level join | `bspline_basis.py::LevelConstrainedSpline` |
| R2 / R3 variable roughness | `penalty_matrices.py`, `calibrator.py::_make_spline_components` |
| Hybrid forward/discount curve | `hybrid_curve.py` |
| SOFR OIS pricing | `swap_pricer.py` |
| Analytic spline Jacobians | `hybrid_curve.py`, `swap_pricer.py`, `calibrator.py::_fit_spline` |
| Residual scaling | `residuals.py` |
| Staged market calibration | `calibrator.py` |
| Risk / bump analysis | `risk.py`, `bumps.py` |
| Diagnostics / reporting | `diagnostics.py`, `reporting.py` |
| Historical sequential runs | `history.py`, `state.py` |
| Fixed-MPR Merton/Fisher diagnostic | `merton_inference.py` |
| Synthetic validation | `synthetic.py`, `tests/`, `examples/synthetic_demo.py` |
