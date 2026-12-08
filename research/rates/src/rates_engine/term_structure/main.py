"""VS Code entry point for the historical hybrid SOFR/OIS curve.

Open this file in VS Code and choose ``Run Python File``. The four CSV input
histories are read from the bundled ``data`` directory. No command-line
arguments or Excel libraries are required.
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict
from datetime import date
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from sofr_curve.calibrator import HybridCurveCalibrator
from sofr_curve.config import CurveConfig, MertonSettings, SolverSettings
from sofr_curve.csv_market_data import HistoricalMarketData
from sofr_curve.dates import model_time
from sofr_curve.merton_inference import MertonFisherInference
from sofr_curve.reporting import calibration_report
from sofr_curve.sofr_futures import decompose_sofr_future
from sofr_curve.state import CurveState


# IDE settings: edit these values, then click "Run Python File" in VS Code.
PROJECT_DIRECTORY = Path(__file__).resolve().parent
DATA_DIRECTORY = PROJECT_DIRECTORY / "data"
OUTPUT_DIRECTORY = PROJECT_DIRECTORY / "output"
VALUATION_DATE = date(2026, 5, 1)
REPORT_END_YEARS = 30.0
SPLINE_END_YEARS = 30.0  # exact Treasury production spline endpoint; pricing extends flat a few calendar days if needed
RUN_MERTON_DIAGNOSTIC = False


def build_default_config() -> CurveConfig:
    """Strict Treasury-production regularization for the SOFR long end.

    Every applicable long-end spline choice is copied from the validated
    2026-10-04 U.S. Treasury production calibrator.  Only the 0--2Y SOFR
    event-time front end and instrument pricing remain SOFR-specific.
    """
    return CurveConfig(
        spline_end_years=SPLINE_END_YEARS,
        pricing_extension_years=0.5,
        lambda2_floor=5.0e1,
        lambda2_belly=1.0e5,
        lambda2_front_midpoint=1.5,
        lambda2_front_steepness=2.5,
        lambda2_release_midpoint=6.5,
        lambda2_release_steepness=0.8,
        lambda2_tail=5.0e3,
        lambda2_tail_midpoint=25.0,
        lambda2_tail_steepness=1.0,
        lambda3_short=3.0e1,
        lambda3_long=9.0e7,
        lambda3_midpoint=5.5,
        lambda3_steepness=0.8,
        movement_factor_tau=2.5,
        movement_factor_strength=1.0,
        tail_slope_strength=1.0e9,
        tail_slope_start_years=25.0,
        tail_slope_end_years=30.0,
        tail_slope_power=2.0,
        lambda_join_slope=0.0,
        quote_scale_sofr_futures=1.0e-4,
        quote_scale_swaps=1.0e-4,
        merton=MertonSettings(
            inference_end_years=REPORT_END_YEARS,
            vol_breaks=(2.0, 5.0, 10.0, 15.0, 20.0, 25.0, REPORT_END_YEARS),
            grid_step_years=0.5,
        ),
        solver=SolverSettings(max_nfev=3000),
    )


def write_curve_grid(path: Path, curve, end_years: float) -> None:
    grid = np.linspace(0.0, end_years, int(end_years * 12) + 1)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["maturity_years", "instantaneous_forward_percent", "discount_factor"])
        for t in grid:
            writer.writerow([f"{t:.10f}", f"{100.0 * curve.forward(t):.10f}", f"{curve.discount(t):.12f}"])


def plot_market_and_curve(path: Path, snapshot, curve, end_years: float) -> None:
    grid = np.linspace(0.0, end_years, 1201)
    forwards = 100.0 * curve.forward(grid)
    swap_x = np.array([model_time(snapshot.valuation_date, s.maturity_date) for s in snapshot.sofr_swaps])
    swap_y = 100.0 * np.array([s.fixed_rate for s in snapshot.sofr_swaps])

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0))
    axes[0].plot(grid, forwards, color="navy", linewidth=1.8)
    axes[0].set_title("Instantaneous SOFR forward curve")
    axes[0].set_xlabel("Maturity (years)")
    axes[0].set_ylabel("Rate (%)")
    axes[0].grid(alpha=0.25)

    axes[1].scatter(swap_x, swap_y, color="navy", s=34)
    axes[1].set_title("Market SOFR swap yields")
    axes[1].set_xlabel("Maturity (years)")
    axes[1].set_ylabel("Par rate (%)")
    axes[1].grid(alpha=0.25)

    fig.suptitle(f"SOFR/OIS curve inputs and fit: {snapshot.valuation_date.isoformat()}")
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> dict[str, Any]:
    """Load a historical snapshot, calibrate it, and write curve outputs."""
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)

    history = HistoricalMarketData.from_directory(DATA_DIRECTORY)
    snapshot = history.snapshot(VALUATION_DATE)
    config = build_default_config()
    calibrator = HybridCurveCalibrator(config, sofr_calendar=history.calendar)

    active_splits = []
    for future in snapshot.sofr_futures:
        if future.reference_start < snapshot.valuation_date < future.reference_end:
            split = decompose_sofr_future(
                future,
                snapshot.valuation_date,
                history.calendar,
                dict(snapshot.realized_sofr),
            )
            active_splits.append({
                **asdict(split),
                "contract_code": future.contract_code,
                "projected_start": split.projected_start.isoformat(),
                "reference_end": split.reference_end.isoformat(),
            })
            print(f"\nStarted SOFR future: {future.contract_code}")
            print(f"  realized days: {split.realized_days} of {split.total_days}")
            print(f"  realized factor: {split.realized_factor:.10f}")
            print(f"  quoted full-quarter rate: {100.0 * split.quoted_full_rate:.6f}%")
            print(f"  implied remaining rate: {100.0 * split.implied_remaining_futures_rate:.6f}%")

    calibration = calibrator.calibrate(snapshot)
    report = calibration_report(calibration)
    print("\nCurve diagnostics:")
    print(report)

    stamp = snapshot.valuation_date.strftime("%Y%m%d")
    state = CurveState.from_calibration(snapshot, calibration)
    state_path = OUTPUT_DIRECTORY / f"curve_state_{stamp}.json"
    state.to_json(state_path)

    grid_path = OUTPUT_DIRECTORY / f"curve_grid_{stamp}.csv"
    write_curve_grid(grid_path, calibration.curve, REPORT_END_YEARS)

    chart_path = OUTPUT_DIRECTORY / f"curve_charts_{stamp}.png"
    plot_market_and_curve(chart_path, snapshot, calibration.curve, REPORT_END_YEARS)

    input_path = OUTPUT_DIRECTORY / f"input_diagnostics_{stamp}.json"
    input_path.write_text(json.dumps({
        "valuation_date": snapshot.valuation_date.isoformat(),
        "overnight_sofr": snapshot.overnight_sofr,
        "overnight_effr": snapshot.overnight_effr,
        "fed_funds_futures_count": len(snapshot.fed_funds_futures),
        "sofr_futures_count": len(snapshot.sofr_futures),
        "sofr_swaps_count": len(snapshot.sofr_swaps),
        "started_sofr_futures": active_splits,
    }, indent=2), encoding="utf-8")

    merton_result = None
    if RUN_MERTON_DIAGNOSTIC:
        merton_result = MertonFisherInference(config.merton).fit(
            calibration.curve,
            convexity_sigma_anchor=calibration.convexity.sigma,
        )

    print("\nOutputs:")
    for output in (state_path, grid_path, chart_path, input_path):
        print(f"  {output}")

    return {
        "history": history,
        "snapshot": snapshot,
        "config": config,
        "calibration": calibration,
        "merton": merton_result,
        "state_path": state_path,
        "grid_path": grid_path,
        "chart_path": chart_path,
        "input_diagnostics_path": input_path,
    }


if __name__ == "__main__":
    main()
