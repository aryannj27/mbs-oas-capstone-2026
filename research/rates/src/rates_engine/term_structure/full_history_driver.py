from __future__ import annotations

"""Full-history SOFR/OIS production-curve driver.

VS Code usage: edit START_DATE/END_DATE and click Run Python File.
The calibration keeps only dates with a complete same-day cross-section:
Fed Funds futures, SOFR futures, overnight SOFR/EFFR, and every SOFR swap tenor.
No forward-filling is used.

Core outputs are transparent CSV files plus daily JSON curve states.  The companion
`full_history_excel_export.py` converts those CSVs into the five Excel workbooks
used for the Treasury-comparable reporting package.
"""

from datetime import date
from pathlib import Path
import csv
import json
import math
import sys

import numpy as np
from dateutil.relativedelta import relativedelta

from main import DATA_DIRECTORY, REPORT_END_YEARS, build_default_config
from sofr_curve.calibrator import HybridCurveCalibrator
from sofr_curve.convexity import QuadraticHullConvexity
from sofr_curve.csv_market_data import HistoricalMarketData, _parse_contract, _third_wednesday
from sofr_curve.dates import model_time
from sofr_curve.instruments import make_sofr_swap
from sofr_curve.sofr_futures import decompose_sofr_future, projected_remaining_sofr_rate, pure_forward_compounded_rate
from sofr_curve.state import CurveState
from sofr_curve.swap_pricer import SofrSwapPricer

START_DATE = date(2026, 5, 1)
END_DATE = date(2026, 9, 1)
ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "full_history_outputs"
CSV_DIR = OUTPUT_DIR / "csv"
STATE_DIR = OUTPUT_DIR / "history_states"

PAR_SWAP_MATURITIES = np.arange(0.5, 30.0 + 0.0001, 0.5)
FORWARD_STARTS = np.arange(0.0, 29.5 + 0.0001, 0.5)
MPR_GRID = np.linspace(10.0, 20.0, 81)
LIBOR_STYLE_ANNUALIZATION = (365.25 / 360.0) * 2.0


def _write_csv(path: Path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def _is_full_cross_section(history: HistoricalMarketData, d: date) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    required_sets = {
        "Fed Funds futures": history.ff_rows,
        "overnight rates": history.overnight_rows,
        "SOFR futures": history.sr3_rows,
        "SOFR swaps": history.swap_rows,
    }
    for label, rows in required_sets.items():
        if d not in rows:
            reasons.append(f"missing {label} row")
    if reasons:
        return False, reasons

    overnight = history.overnight_rows[d]
    for col in ("SOFRRATE INDEX", "FEDL01 INDEX"):
        if overnight.get(col) is None:
            reasons.append(f"missing {col}")

    swap_row = history.swap_rows[d]
    missing_swaps = [c for c in history.swap_columns if swap_row.get(c) is None]
    if missing_swaps:
        reasons.append("missing swap quotes: " + ", ".join(missing_swaps))

    ff_row = history.ff_rows[d]
    missing_ff = []
    for c in history.ff_columns:
        year, month, _ = _parse_contract(c, "FF")
        contract_end = date(year, month, 1) + relativedelta(months=1)
        if contract_end > d and ff_row.get(c) is None:
            missing_ff.append(c)
    if missing_ff:
        reasons.append("missing active FF quotes: " + ", ".join(missing_ff))

    sr3_row = history.sr3_rows[d]
    missing_sr3 = []
    for c in history.sr3_columns:
        year, month, _ = _parse_contract(c, "SFR")
        contract_start = _third_wednesday(year, month)
        end_seed = date(year, month, 1) + relativedelta(months=3)
        contract_end = _third_wednesday(end_seed.year, end_seed.month)
        if contract_end > d and sr3_row.get(c) is None:
            missing_sr3.append(c)
    if missing_sr3:
        reasons.append("missing active SR3 quotes: " + ", ".join(missing_sr3))

    return (len(reasons) == 0), reasons


def _date_audit(history: HistoricalMarketData):
    all_dates = sorted(
        set(history.ff_rows) | set(history.overnight_rows) | set(history.sr3_rows) | set(history.swap_rows)
    )
    rows = []
    included = []
    for d in all_dates:
        if not (START_DATE <= d <= END_DATE):
            continue
        ok, reasons = _is_full_cross_section(history, d)
        rows.append([d.isoformat(), "Included" if ok else "Excluded", "; ".join(reasons)])
        if ok:
            included.append(d)
    return included, rows


def _six_month_simple_forwards(curve):
    d0 = np.asarray(curve.discount(FORWARD_STARTS), dtype=float)
    d1 = np.asarray(curve.discount(FORWARD_STARTS + 0.5), dtype=float)
    return (d0 / d1 - 1.0) * LIBOR_STYLE_ANNUALIZATION


def _quadratic_mpr(curve):
    x = MPR_GRID
    actual = np.asarray(curve.forward(x), dtype=float)
    C, B, A = np.polyfit(x, actual, 2)
    fitted = A + B * x + C * x * x
    residual = actual - fitted
    sse = float(residual @ residual)
    centered = actual - float(np.mean(actual))
    sst = float(centered @ centered)
    r2 = 1.0 - sse / sst if sst > 0 else np.nan
    rmse_bp = 1.0e4 * float(np.sqrt(np.mean(residual * residual)))

    sigma = math.sqrt(-2.0 * C) if C < 0.0 else np.nan
    mpr = -B / sigma if np.isfinite(sigma) and sigma > 0 else np.nan
    L15 = A + 15.0 * B + 225.0 * C
    S15 = B + 30.0 * C
    B_centered = S15 - 30.0 * C
    mpr_centered = -B_centered / sigma if np.isfinite(sigma) and sigma > 0 else np.nan
    vertex = -B / (2.0 * C) if C != 0 else np.nan

    stats = {
        "A_decimal": float(A),
        "B_decimal_per_year": float(B),
        "C_decimal_per_year2": float(C),
        "A_percent": 100.0 * float(A),
        "B_bp_per_year": 1.0e4 * float(B),
        "C_bp_per_year2": 1.0e4 * float(C),
        "L15_decimal": float(L15),
        "L15_percent": 100.0 * float(L15),
        "S15_decimal_per_year": float(S15),
        "S15_bp_per_year": 1.0e4 * float(S15),
        "B_from_centered_decimal_per_year": float(B_centered),
        "B_from_centered_bp_per_year": 1.0e4 * float(B_centered),
        "curvature_2C_bp_per_year2": 2.0e4 * float(C),
        "sigma_M_decimal_per_sqrt_year": float(sigma),
        "sigma_M_bp_per_sqrt_year": 1.0e4 * float(sigma) if np.isfinite(sigma) else np.nan,
        "risk_premium_slope_lambda_sigma_bp_per_year": -1.0e4 * float(B),
        "MPR_lambda": float(mpr),
        "MPR_lambda_from_centered": float(mpr_centered),
        "quadratic_R2": float(r2),
        "quadratic_RMSE_bp": float(rmse_bp),
        "vertex_years": float(vertex),
        "vertex_offset_from_15Y_years": float(vertex - 15.0) if np.isfinite(vertex) else np.nan,
        "forward_10Y": float(np.polyval([C, B, A], 10.0)),
        "forward_15Y": float(np.polyval([C, B, A], 15.0)),
        "forward_20Y": float(np.polyval([C, B, A], 20.0)),
    }
    return stats, actual, fitted, 1.0e4 * residual


def _futures_fit_rows(snapshot, curve, convexity_sigma, calendar):
    conv = QuadraticHullConvexity(convexity_sigma)
    out = []
    for fut in snapshot.sofr_futures:
        split = decompose_sofr_future(fut, snapshot.valuation_date, calendar, dict(snapshot.realized_sofr))
        if split.remaining_days <= 0:
            continue
        t1 = max(0.0, model_time(snapshot.valuation_date, split.projected_start))
        t2 = max(0.0, model_time(snapshot.valuation_date, split.reference_end))
        adj = float(conv.adjustment(t1, t2))
        target_fwd = float(conv.forward_from_futures(split.implied_remaining_futures_rate, t1, t2))
        model_fwd = projected_remaining_sofr_rate(split, snapshot.valuation_date, curve)
        model_remaining_futures = model_fwd + adj
        model_full_factor = split.realized_factor * (1.0 + model_remaining_futures * split.remaining_days / 360.0)
        model_full_rate = (model_full_factor - 1.0) * 360.0 / split.total_days
        model_price = 100.0 - 100.0 * model_full_rate
        out.append({
            "date": snapshot.valuation_date.isoformat(),
            "contract": fut.contract_code,
            "reference_start": fut.reference_start.isoformat(),
            "reference_end": fut.reference_end.isoformat(),
            "started": int(fut.reference_start < snapshot.valuation_date),
            "market_price": float(fut.price),
            "market_futures_rate": float(fut.futures_rate),
            "realized_days": int(split.realized_days),
            "remaining_days": int(split.remaining_days),
            "implied_remaining_futures_rate": float(split.implied_remaining_futures_rate),
            "convexity_adjustment": adj,
            "convexity_adjusted_target_forward": target_fwd,
            "model_remaining_forward": float(model_fwd),
            "forward_error_bp_model_minus_target": 1.0e4 * (model_fwd - target_fwd),
            "model_full_futures_rate": float(model_full_rate),
            "model_price": float(model_price),
            "full_rate_error_bp_model_minus_market": 1.0e4 * (model_full_rate - fut.futures_rate),
            "price_error_model_minus_market": float(model_price - fut.price),
        })
    return out


def _swap_fit_rows(snapshot, curve):
    pricer = SofrSwapPricer(snapshot.valuation_date)
    out = []
    for sw in snapshot.sofr_swaps:
        model = float(pricer.par_rate(curve, sw))
        npv = float(pricer.npv(curve, sw))
        out.append({
            "date": snapshot.valuation_date.isoformat(),
            "tenor": sw.name,
            "maturity_date": sw.maturity_date.isoformat(),
            "maturity_years_act365f": float(model_time(snapshot.valuation_date, sw.maturity_date)),
            "market_rate": float(sw.fixed_rate),
            "model_par_rate": model,
            "error_bp_model_minus_market": 1.0e4 * (model - sw.fixed_rate),
            "unit_notional_npv_model_minus_market": npv,
        })
    return out


def _par_swap_curve(snapshot, curve, calendar):
    pricer = SofrSwapPricer(snapshot.valuation_date)
    vals = []
    for t in PAR_SWAP_MATURITIES:
        months = int(round(t * 12.0))
        maturity = snapshot.valuation_date + relativedelta(months=months)
        sw = make_sofr_swap(snapshot.valuation_date, maturity, 0.0, calendar, name=f"{t:g}Y")
        vals.append(float(pricer.par_rate(curve, sw)))
    return np.asarray(vals, dtype=float)


def run():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    STATE_DIR.mkdir(parents=True, exist_ok=True)

    history = HistoricalMarketData.from_directory(DATA_DIRECTORY)
    included_dates, audit_rows = _date_audit(history)
    if not included_dates:
        raise ValueError("No complete same-day cross-sectional market dates in requested range.")
    _write_csv(OUTPUT_DIR / "date_audit.csv", ["date", "status", "reason"], audit_rows)

    config = build_default_config()
    calibrator = HybridCurveCalibrator(config, sofr_calendar=history.calendar)

    # Export the exact Treasury lambda schedules used by the SOFR spline.
    _b, _p, _l2, _l3, *_rest = calibrator._make_spline_components()
    _write_csv(
        CSV_DIR / "lambda_schedules.csv",
        ["span_start_years", "span_end_years", "midpoint_years", "lambda2", "lambda3"],
        [[float(a), float(b), float(m), float(x), float(y)]
         for a, b, m, x, y in zip(_b.breaks[:-1], _b.breaks[1:], _l2.midpoints, _l2.values, _l3.values)],
    )

    spline_rows = []
    par_rows = []
    forward_rows = []
    mpr_summary_rows = []
    mpr_actual_rows = []
    mpr_fit_rows = []
    mpr_resid_rows = []
    diagnostics_rows = []
    front_param_rows = []
    futures_detail = []
    swaps_detail = []

    previous_state = None
    spline_labels = None
    for idx, d in enumerate(included_dates, 1):
        snapshot = history.snapshot(d)
        result = calibrator.calibrate(snapshot, previous_state=previous_state)
        if not result.spline.success:
            raise RuntimeError(f"Spline calibration failed on {d}: {result.spline.message}")
        state = CurveState.from_calibration(snapshot, result)
        state.to_json(STATE_DIR / f"curve_state_{d:%Y%m%d}.json")

        if spline_labels is None:
            greville = result.curve.spline_basis.greville_abscissae()
            spline_labels = [f"beta_{i:02d}_g{g:.6f}Y" for i, g in enumerate(greville)]
        spline_rows.append([d.isoformat(), *map(float, result.spline.coefficients)])

        par_rows.append([d.isoformat(), *map(float, _par_swap_curve(snapshot, result.curve, history.calendar))])
        fwds = _six_month_simple_forwards(result.curve)
        forward_rows.append([d.isoformat(), *map(float, fwds)])

        stats, actual, fitted, resid_bp = _quadratic_mpr(result.curve)
        mpr_summary_rows.append([d.isoformat(), *[stats[k] for k in stats]])
        mpr_actual_rows.append([d.isoformat(), *map(float, actual)])
        mpr_fit_rows.append([d.isoformat(), *map(float, fitted)])
        mpr_resid_rows.append([d.isoformat(), *map(float, resid_bp)])

        futures_rows = _futures_fit_rows(snapshot, result.curve, result.convexity.sigma, history.calendar)
        swap_rows = _swap_fit_rows(snapshot, result.curve)
        futures_detail.extend(futures_rows)
        swaps_detail.extend(swap_rows)
        fut_errors = np.array([r["full_rate_error_bp_model_minus_market"] for r in futures_rows], dtype=float)
        sw_errors = np.array([r["error_bp_model_minus_market"] for r in swap_rows], dtype=float)

        diagnostics_rows.append([
            d.isoformat(), len(futures_rows), len(swap_rows),
            float(np.sqrt(np.mean(fut_errors**2))) if len(fut_errors) else np.nan,
            float(np.mean(np.abs(fut_errors))) if len(fut_errors) else np.nan,
            float(np.max(np.abs(fut_errors))) if len(fut_errors) else np.nan,
            float(np.sqrt(np.mean(sw_errors**2))) if len(sw_errors) else np.nan,
            float(np.mean(np.abs(sw_errors))) if len(sw_errors) else np.nan,
            float(np.max(np.abs(sw_errors))) if len(sw_errors) else np.nan,
            float(result.spline.cost), float(result.spline.condition_number),
            float(result.spline.r2_value), float(result.spline.r3_value),
            float(result.spline.tail_slope_value), float(result.spline.temporal_value),
            float(result.spline.factor_coherence_value), result.spline.solver_name,
            float(result.diagnostics["join_right_slope"]), float(result.convexity.sigma),
            bool(result.convexity.success),
        ])

        for j, v in enumerate(result.effr.curve.levels):
            front_param_rows.append([d.isoformat(), "EFFR_step", j, float(v)])
        for j, v in enumerate(result.sofr_basis.basis_levels):
            front_param_rows.append([d.isoformat(), "SOFR_minus_EFFR_basis", j, float(v)])
        for j, v in enumerate(result.sofr_basis.event_amplitudes):
            front_param_rows.append([d.isoformat(), "funding_event", j, float(v)])
        front_param_rows.append([d.isoformat(), "convexity_sigma", 0, float(result.convexity.sigma)])

        previous_state = state
        print(
            f"[{idx:02d}/{len(included_dates):02d}] {d.isoformat()} "
            f"fut_MAE={np.mean(np.abs(fut_errors)):.4f}bp "
            f"swap_MAE={np.mean(np.abs(sw_errors)):.4f}bp "
            f"quad_R2={stats['quadratic_R2']:.6f} MPR={stats['MPR_lambda']:.6f}"
        )

    # Core matrices.
    _write_csv(CSV_DIR / "spline_betas.csv", ["date", *spline_labels], spline_rows)
    _write_csv(CSV_DIR / "par_swap_curves.csv", ["date", *[f"{x:g}Y" for x in PAR_SWAP_MATURITIES]], par_rows)
    _write_csv(CSV_DIR / "six_month_forwards.csv", ["date", *[f"{x:g}Y" for x in FORWARD_STARTS]], forward_rows)
    mpr_keys = list(_quadratic_mpr(result.curve)[0].keys())
    _write_csv(CSV_DIR / "mpr_summary.csv", ["date", *mpr_keys], mpr_summary_rows)
    _write_csv(CSV_DIR / "mpr_actual_forwards.csv", ["date", *[f"{x:.3f}Y" for x in MPR_GRID]], mpr_actual_rows)
    _write_csv(CSV_DIR / "mpr_quadratic_forwards.csv", ["date", *[f"{x:.3f}Y" for x in MPR_GRID]], mpr_fit_rows)
    _write_csv(CSV_DIR / "mpr_residuals_bp.csv", ["date", *[f"{x:.3f}Y" for x in MPR_GRID]], mpr_resid_rows)

    # Long-form instrument and parameter detail.
    fkeys = list(futures_detail[0].keys())
    _write_csv(CSV_DIR / "sofr_futures_fitting_detail.csv", fkeys, [[r[k] for k in fkeys] for r in futures_detail])
    skeys = list(swaps_detail[0].keys())
    _write_csv(CSV_DIR / "sofr_swap_fitting_detail.csv", skeys, [[r[k] for k in skeys] for r in swaps_detail])
    _write_csv(CSV_DIR / "front_end_parameters.csv", ["date", "parameter_type", "index", "value_decimal"], front_param_rows)
    _write_csv(CSV_DIR / "calibration_diagnostics.csv", [
        "date", "n_sofr_futures", "n_sofr_swaps", "futures_rmse_bp", "futures_mae_bp", "futures_max_abs_bp",
        "swaps_rmse_bp", "swaps_mae_bp", "swaps_max_abs_bp", "spline_cost", "condition_number",
        "r2_unscaled", "r3_unscaled", "tail_slope_unscaled", "temporal_unscaled",
        "factor_coherence", "spline_solver", "join_right_slope", "convexity_sigma", "convexity_success"
    ], diagnostics_rows)

    metadata = {
        "sample_start_requested": START_DATE.isoformat(),
        "sample_end_requested": END_DATE.isoformat(),
        "included_dates": len(included_dates),
        "first_included_date": included_dates[0].isoformat(),
        "last_included_date": included_dates[-1].isoformat(),
        "excluded_dates": [r for r in audit_rows if r[1] == "Excluded"],
        "par_swap_maturities_years": PAR_SWAP_MATURITIES.tolist(),
        "six_month_forward_starts_years": FORWARD_STARTS.tolist(),
        "mpr_grid_years": MPR_GRID.tolist(),
        "mpr_assumption": "10Y-20Y quadratic; flat long-horizon physical expectations mu_P=0; sigma=sqrt(-2C); lambda=-B/sigma",
        "config": config.__dict__,
    }
    # Convert nested dataclasses/tuples for JSON.
    def clean(v):
        if hasattr(v, "__dict__"):
            return {k: clean(x) for k, x in v.__dict__.items()}
        if isinstance(v, tuple):
            return [clean(x) for x in v]
        if isinstance(v, (np.floating, np.integer)):
            return v.item()
        return v
    metadata["config"] = clean(config)
    (OUTPUT_DIR / "run_metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=True), encoding="utf-8")

    print(f"\nComplete same-day dates: {len(included_dates)}")
    print(f"Output directory: {OUTPUT_DIR}")
    return OUTPUT_DIR


if __name__ == "__main__":
    run()
