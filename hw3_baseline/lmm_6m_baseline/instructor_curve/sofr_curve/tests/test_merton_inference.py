import numpy as np

from sofr_curve.config import MertonSettings
from sofr_curve.merton_inference import MertonFisherInference
from sofr_curve.synthetic import build_synthetic_snapshot


def test_merton_inference_runs_and_respects_fixed_scalar_mpr():
    _, curve, _ = build_synthetic_snapshot(spline_end_years=12.0)
    settings = MertonSettings(
        inference_end_years=12.0,
        vol_breaks=(2.0, 4.0, 7.0, 10.0, 12.0),
        grid_step_years=0.5,
        vol_smooth_lambda=1e2,
        tail_lambda=1e2,
        mu_prime_lambda=10.0,
    )
    res = MertonFisherInference(settings).fit(curve, convexity_sigma_anchor=0.005)
    assert res.success
    assert np.isscalar(res.theta)
    assert np.all(res.sigma > 0)
    assert len(res.model_fpp) == len(res.grid)
    assert np.isfinite(res.cost)
