from sofr_curve.config import CurveConfig, SolverSettings
from sofr_curve.calibrator import HybridCurveCalibrator
from sofr_curve.synthetic import build_synthetic_snapshot
from sofr_curve.swap_pricer import SofrSwapPricer


def test_end_to_end_synthetic_calibration():
    snapshot, true_curve, sigma_true = build_synthetic_snapshot(spline_end_years=12.0, convexity_sigma=0.01)
    cfg = CurveConfig(
        spline_end_years=12.0,
        lambda_effr_weak=0.0,
        # The shortened synthetic domain needs its tail ramp moved inward.
        lambda_fpp_2_10=1e6,
        lambda_fppp_10_plus=1e6,
        lambda_tail_fpp=1e6,
        tail_ramp_center=10.5,
        tail_ramp_steepness=2.0,
        lambda_join_slope=1e6,
        solver=SolverSettings(max_nfev=1500),
    )
    result = HybridCurveCalibrator(cfg).calibrate(snapshot)
    assert result.spline.success
    assert abs(result.diagnostics["join_level_error"]) < 1e-10
    assert abs(result.convexity.sigma - sigma_true) < 0.006

    # In an underdetermined curve problem we test stable recovery, not exact
    # coefficient recovery. The regularized forward shape remains close to the
    # data-generating quadratic over the supported domain.
    for t in [2.0, 3.0, 5.0, 7.0, 10.0, 11.5, 12.0]:
        assert abs(result.curve.forward(t) - true_curve.forward(t)) < 0.0030

    pricer = SofrSwapPricer(snapshot.valuation_date)
    # Non-overlap swaps are direct final-curve constraints.
    for swap in snapshot.sofr_swaps:
        if swap.name in {"7Y", "10Y"}:
            assert abs(pricer.par_rate(result.curve, swap) - swap.fixed_rate) < 0.00015
