"""Adapter around the instructor-supplied production SOFR curve code (instructor_curve/, unmodified).

Part I uses ONLY this code to build P(0,T). The calibration is run for the requested valuation
date with `previous_state` = the instructor's saved curve state for the prior included business
day (exactly how his full-history run was produced), so P(0,T) reproduces his history files.
"""
from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "instructor_curve"


def _import():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import main as inst_main                                   # noqa: E402
    import full_history_driver as drv                          # noqa: E402
    from sofr_curve.calibrator import HybridCurveCalibrator
    from sofr_curve.csv_market_data import HistoricalMarketData, _third_wednesday
    from sofr_curve.state import CurveState
    return inst_main, drv, HybridCurveCalibrator, HistoricalMarketData, CurveState, _third_wednesday


class InstructorCurve:
    """Wraps the calibrated HybridCurve. df(T): T in years ACT/365F from the valuation date."""

    def __init__(self, valuation_date: date):
        inst_main, drv, Cal, HMD, CurveState, self._third_wed = _import()
        self.valuation_date = valuation_date
        self.history = HMD.from_directory(ROOT / "data")
        self.snapshot = self.history.snapshot(valuation_date)
        states = sorted((ROOT / "full_history_outputs" / "history_states").glob("curve_state_*.json"))
        prior = [p for p in states if p.stem[-8:] < valuation_date.strftime("%Y%m%d")]
        self.previous_state_file = prior[-1].name if prior else None
        prev = CurveState(**json.loads(prior[-1].read_text())) if prior else None
        self.calibrator = Cal(inst_main.build_default_config(), sofr_calendar=self.history.calendar)
        self.result = self.calibrator.calibrate(self.snapshot, previous_state=prev)
        if not self.result.spline.success:
            raise RuntimeError(f"instructor curve calibration failed: {self.result.spline.message}")
        self.curve = self.result.curve
        self._drv = drv

    def df(self, T):
        return np.asarray(self.curve.discount(np.asarray(T, float)), float)

    # ---- Part I(d): reprice the curve instruments with the instructor's own pricers
    def swap_repricing(self) -> pd.DataFrame:
        return pd.DataFrame(self._drv._swap_fit_rows(self.snapshot, self.curve))

    def futures_repricing(self) -> pd.DataFrame:
        return pd.DataFrame(self._drv._futures_fit_rows(self.snapshot, self.curve,
                                                        self.result.convexity.sigma, self.history.calendar))

    def third_wednesday(self, y, m):
        return self._third_wed(y, m)


def instructor_history_forwards() -> pd.DataFrame:
    """Instructor's full-history six-month forwards (decimal), produced by his code with
    L = (P(T)/P(T+0.5) - 1) * (365.25/360) * 2."""
    df = pd.read_csv(ROOT / "full_history_outputs" / "csv" / "six_month_forwards.csv", parse_dates=["date"])
    df = df.set_index("date").sort_index()
    df.columns = [float(c.rstrip("Y")) for c in df.columns]
    return df
