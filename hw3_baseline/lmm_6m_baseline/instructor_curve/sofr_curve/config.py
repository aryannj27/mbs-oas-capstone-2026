from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class SolverSettings:
    xtol: float = 1e-11
    ftol: float = 1e-11
    gtol: float = 1e-11
    max_nfev: int = 3000
    verbose: int = 0
    x_scale: str | float = "jac"


@dataclass(frozen=True)
class MertonSettings:
    enabled: bool = True
    inference_start_years: float = 2.0
    inference_end_years: float = 50.0
    grid_step_years: float = 0.25
    vol_breaks: tuple[float, ...] = (2.0, 5.0, 10.0, 20.0, 30.0, 40.0, 50.0)
    mu_prime_degree: int = 1
    mu_prime_scale: float = 0.0025
    mu_prime_lambda: float = 1.0
    curvature_scale: float = 2.5e-4
    vol_anchor_scale: float = 0.0020
    vol_smooth_lambda: float = 1.0e3
    tail_lambda: float = 1.0e4
    tail_vol_floor: float = 1.0e-5
    theta_initial: float = -0.25
    vol_initial: float = 0.01
    mu_prime_initial: float = 0.0


@dataclass(frozen=True)
class CurveConfig:
    frontend_end_years: float = 2.0
    spline_end_years: float = 30.0
    spline_knot_spacing_years: float = 0.5
    pricing_extension_years: float = 0.5

    # Exact U.S. Treasury production roughness specification (2026-10-04).
    # These parameters are copied verbatim from HistoricalCurveConfig.
    lambda2_floor: float = 5.0e1
    lambda2_belly: float = 1.0e5
    lambda2_front_midpoint: float = 1.5
    lambda2_front_steepness: float = 2.5
    lambda2_release_midpoint: float = 6.5
    lambda2_release_steepness: float = 0.8
    lambda2_tail: float = 5.0e3
    lambda2_tail_midpoint: float = 25.0
    lambda2_tail_steepness: float = 1.0
    lambda3_short: float = 3.0e1
    lambda3_long: float = 9.0e7
    lambda3_midpoint: float = 5.5
    lambda3_steepness: float = 0.8

    # Same three-factor daily movement-coherence specification as Treasury.
    movement_factor_tau: float = 2.5
    movement_factor_strength: float = 1.0

    # Same terminal-slope penalty as Treasury.
    tail_slope_strength: float = 1.0e9
    tail_slope_start_years: float = 25.0
    tail_slope_end_years: float = 30.0
    tail_slope_power: float = 2.0

    # SOFR-specific front-end controls retained unchanged.
    lambda_effr_weak: float = 1.0e-8
    lambda_basis_smooth: float = 5.0e2
    lambda_basis_terminal: float = 2.0e3
    lambda_funding_events: float = 1.0e5

    # The 2Y join is exact C0 by parameterization. Treasury has no analogous
    # slope constraint, so the strict Treasury-copy specification leaves it off.
    lambda_join_slope: float = 0.0

    # Deprecated v2 compatibility inputs. They are intentionally ignored by
    # the strict Treasury-copy production calibrator but retained so earlier
    # synthetic examples continue to instantiate CurveConfig.
    lambda_fpp_2_10: float = 0.0
    lambda_fppp_10_plus: float = 0.0
    lambda_tail_fpp: float = 0.0
    tail_ramp_center: float = 35.0
    tail_ramp_steepness: float = 0.8

    long_run_sofr_effr_basis: float = 0.0006
    quote_scale_fedfunds: float = 0.00005
    quote_scale_sofr_futures: float = 0.00010
    quote_scale_swaps: float = 0.00010
    quote_scale_overnight: float = 0.00000001

    convexity_sigma_initial: float = 0.01
    convexity_sigma_min: float = 1.0e-5
    convexity_sigma_max: float = 0.10
    convexity_overlap_min_years: float = 2.0
    convexity_overlap_max_years: float = 5.25
    exclude_overlap_swaps_final: bool = True

    solver: SolverSettings = field(default_factory=SolverSettings)
    merton: MertonSettings = field(default_factory=MertonSettings)
