import numpy as np

from sofr_curve.config import CurveConfig
from sofr_curve.calibrator import HybridCurveCalibrator
from sofr_curve.synthetic import build_synthetic_snapshot


def test_synthetic_effr_recovery():
    snapshot, _, _ = build_synthetic_snapshot(spline_end_years=10.0)
    cfg = CurveConfig(spline_end_years=10.0, lambda_effr_weak=0.0)
    cal = HybridCurveCalibrator(cfg)
    result = cal.calibrate_effr(snapshot)
    true = np.array([0.0400, 0.0395, 0.0390, 0.0385, 0.0380, 0.0378, 0.0376, 0.0375])
    assert result.rank == len(true)
    assert np.max(np.abs(result.curve.levels - true)) < 5e-10
