from sofr_curve.synthetic import build_synthetic_snapshot
from sofr_curve.config import CurveConfig, SolverSettings, MertonSettings
from sofr_curve.calibrator import HybridCurveCalibrator
from sofr_curve.merton_inference import MertonFisherInference
from sofr_curve.reporting import calibration_report
from sofr_curve.state import CurveState


snapshot, true_curve, true_convexity_sigma = build_synthetic_snapshot(spline_end_years=12.0)

# For the shortened synthetic domain, move the far-tail regularizer inward.
config = CurveConfig(
    spline_end_years=12.0,
    lambda_fpp_2_10=1e6,
    lambda_fppp_10_plus=1e6,
    lambda_tail_fpp=1e6,
    tail_ramp_center=10.5,
    tail_ramp_steepness=2.0,
    lambda_join_slope=1e6,
    merton=MertonSettings(
        inference_end_years=12.0,
        vol_breaks=(2.0, 4.0, 7.0, 10.0, 12.0),
        grid_step_years=0.5,
    ),
    solver=SolverSettings(max_nfev=1500),
)

calibrator = HybridCurveCalibrator(config)
result = calibrator.calibrate(snapshot)
print("curve diagnostics:")
print(calibration_report(result))

state = CurveState.from_calibration(snapshot, result)
state.to_json("synthetic_curve_state.json")

merton = MertonFisherInference(config.merton).fit(
    result.curve,
    convexity_sigma_anchor=result.convexity.sigma,
)
print("\nMerton/Fisher diagnostic:")
print("  daily MPR theta:", merton.theta)
print("  inference cost:", merton.cost)
print("  condition number:", merton.condition_number)
print("  inferred sigma endpoints:", merton.sigma[0], merton.sigma[-1])
