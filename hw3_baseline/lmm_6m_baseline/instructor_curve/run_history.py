"""VS Code entry point for sequential historical SOFR/OIS calibration.

This runner is intentionally simple: edit START_DATE / END_DATE below and click
"Run Python File" in VS Code.  Each day uses the previous calibrated state both
as a warm start and as the reference curve for the temporal regularization
penalty introduced in the Treasury-regularized V2 specification.
"""
from __future__ import annotations

import csv
from datetime import date
from pathlib import Path
import numpy as np

from main import DATA_DIRECTORY, OUTPUT_DIRECTORY, REPORT_END_YEARS, build_default_config
from sofr_curve.calibrator import HybridCurveCalibrator
from sofr_curve.csv_market_data import HistoricalMarketData
from sofr_curve.state import CurveState

START_DATE = date(2026, 5, 1)
END_DATE = date(2026, 9, 1)
FORWARD_STEP_YEARS = 0.5


def _six_month_forward(curve, t0: float, t1: float) -> float:
    """Continuously-compounded average forward over [t0,t1]."""
    return -np.log(curve.discount(t1) / curve.discount(t0)) / (t1 - t0)


def main():
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    history = HistoricalMarketData.from_directory(DATA_DIRECTORY)
    dates = [d for d in history.available_dates if START_DATE <= d <= END_DATE]
    if not dates:
        raise ValueError("No market dates in requested history range")

    config = build_default_config()
    calibrator = HybridCurveCalibrator(config, sofr_calendar=history.calendar)
    starts = np.arange(0.0, REPORT_END_YEARS, FORWARD_STEP_YEARS)
    ends = starts + FORWARD_STEP_YEARS

    forward_rows = []
    diagnostic_rows = []
    previous_state = None

    state_dir = OUTPUT_DIRECTORY / "history_states"
    state_dir.mkdir(exist_ok=True)

    for i, d in enumerate(dates, 1):
        snapshot = history.snapshot(d)
        result = calibrator.calibrate(snapshot, previous_state=previous_state)
        state = CurveState.from_calibration(snapshot, result)
        state.to_json(state_dir / f"curve_state_{d:%Y%m%d}.json")

        forwards = [1.0e4 * _six_month_forward(result.curve, a, b) for a, b in zip(starts, ends)]
        forward_rows.append([d.isoformat(), *forwards])
        diagnostic_rows.append([
            d.isoformat(),
            result.spline.cost,
            result.spline.condition_number,
            result.spline.r2_value,
            result.spline.r3_value,
            result.spline.tail_slope_value,
            result.spline.temporal_value,
            result.diagnostics["join_right_slope"],
            result.convexity.sigma,
        ])
        previous_state = state
        print(f"{i:3d}/{len(dates)} {d}: spline cost={result.spline.cost:.6g}, temporal={result.spline.temporal_value:.6g}")

    forward_path = OUTPUT_DIRECTORY / "six_month_forward_history.csv"
    with forward_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        labels = [f"{a:.1f}Y-{b:.1f}Y_bp" for a, b in zip(starts, ends)]
        w.writerow(["date", *labels])
        w.writerows(forward_rows)

    diagnostics_path = OUTPUT_DIRECTORY / "calibration_diagnostics_history.csv"
    with diagnostics_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "date", "spline_cost", "condition_number", "r2_unscaled", "r3_unscaled",
            "tail_slope_unscaled", "temporal_unscaled", "join_right_slope", "convexity_sigma",
        ])
        w.writerows(diagnostic_rows)

    print("\nHistorical outputs:")
    print(f"  {forward_path}")
    print(f"  {diagnostics_path}")
    print(f"  {state_dir}")
    return forward_path, diagnostics_path, state_dir


if __name__ == "__main__":
    main()
