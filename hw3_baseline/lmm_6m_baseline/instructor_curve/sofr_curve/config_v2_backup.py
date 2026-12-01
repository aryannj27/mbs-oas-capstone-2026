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
    spline_end_years: float = 50.0
    spline_knot_spacing_years: float = 0.5
    ordinary_roughness_end_years: float = 10.0
    long_end_transition_years: float = 25.0

    lambda_effr_weak: float = 1.0e-8
    lambda_basis_smooth: float = 5.0e2
    lambda_basis_terminal: float = 2.0e3
    lambda_funding_events: float = 1.0e5
    lambda_fpp_2_10: float = 5.0e2
    lambda_fppp_10_plus: float = 2.0e2
    # The 2Y join is hard C0 by parameterization.  Slope continuity is only a
    # soft stabilizer because the front end is economically piecewise flat.
    lambda_join_slope: float = 2.5e1

    # Treasury-style historical and terminal regularization.  The temporal
    # penalty acts on changes in the forward curve, not directly on raw spline
    # coefficients.  The terminal penalty progressively drives f'(T) toward
    # zero from tail_slope_start_years to the spline endpoint.
    lambda_time_level: float = 2.5e4
    time_penalty_start_years: float = 2.0
    time_penalty_ramp_center: float = 5.0
    time_penalty_ramp_steepness: float = 0.75
    lambda_tail_slope: float = 2.5e4
    tail_slope_start_years: float = 25.0
    tail_slope_power: float = 2.0

    # Deprecated v1 tail curvature penalty retained for backward compatibility.
    # Set to zero in the v2 production configuration.
    lambda_tail_fpp: float = 0.0

    long_run_sofr_effr_basis: float = 0.0006
    quote_scale_fedfunds: float = 0.00005
    quote_scale_sofr_futures: float = 0.00005
    quote_scale_swaps: float = 0.00005
    quote_scale_overnight: float = 0.00000001

    convexity_sigma_initial: float = 0.01
    convexity_sigma_min: float = 1.0e-5
    convexity_sigma_max: float = 0.10
    convexity_overlap_min_years: float = 2.0
    convexity_overlap_max_years: float = 5.25
    exclude_overlap_swaps_final: bool = True

    parabolic_ramp_center: float = 10.0
    parabolic_ramp_steepness: float = 1.5
    tail_ramp_center: float = 35.0
    tail_ramp_steepness: float = 0.8

    solver: SolverSettings = field(default_factory=SolverSettings)
    merton: MertonSettings = field(default_factory=MertonSettings)
