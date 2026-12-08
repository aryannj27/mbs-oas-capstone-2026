"""Shared frozen-volatility quadrature and fitting utilities."""
from dataclasses import replace

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import OptimizeResult, least_squares, lsq_linear
from scipy.optimize._numdiff import approx_derivative

from .config import TERMINAL
from .curve import DiscountCurve
from .initialize import curve_history
from .model import Fit, abcd, historical_directions, minimum_envelope, q_basis, roughness_matrix, unit_directions
from .quotes import instruments, load_quotes, normal_from_black

LOWER = np.r_[[-0.1, -0.1, 0.01, 0.005], np.full(6, np.log(0.25)), np.full(4, -5.0)]
UPPER = np.r_[[0.75, 0.5, 3.0, 0.75], np.full(6, np.log(4.0)), np.full(4, 5.0)]
STARTS = [(0.10, 0.03, 0.20, 0.10), (0.05, 0.10, 0.50, 0.10), (0.10, 0.00, 0.05, 0.05)]
FLOOR = 1e-8
ROUGHNESS = np.sqrt(1e-3) * roughness_matrix()
MAX_ABS_ERROR_BP = 3.0
TARGET_MESSAGE = (
    f"Stopped at the surface target (normal-vol RMSE < 1 bp and max absolute error < {MAX_ABS_ERROR_BP:g} bp)."
)
STAGNATION_EVALUATIONS = 10
MIN_RMSE_IMPROVEMENT_BP = 0.01
STAGNATION_RMSE_BP = 2.0
STAGNATION_MAX_ERROR_BP = 4.0
STAGNATION_MESSAGE = (
    f"Stopped at the surface plateau (normal-vol RMSE improved by less than {MIN_RMSE_IMPROVEMENT_BP:g} bp "
    f"for {STAGNATION_EVALUATIONS} consecutive evaluations, with RMSE < {STAGNATION_RMSE_BP:g} bp "
    f"and max absolute error < {STAGNATION_MAX_ERROR_BP:g} bp)."
)


class _SurfaceStop(Exception):
    """Carry the selected fit out of SciPy from a residual evaluation."""


def surface_target_met(model_vols, market_vols):
    errors = model_vols - market_vols
    return np.mean((errors * 10_000)**2) < 1.0 and np.max(np.abs(errors)) < MAX_ABS_ERROR_BP / 10_000


def market_inputs(config, quotes, model_grid, smm=False, *, curve_samples=None):
    grid, history = curve_history(config) if curve_samples is None else curve_samples
    curve = DiscountCurve(grid, history[config.valuation_date])
    if quotes is None:
        quotes = load_quotes(config.data_dir / "USDNvols.xlsx", config.valuation_date)
    instruments_, excluded = instruments(quotes, curve, model_grid)
    historical = historical_directions(grid, history, model_grid, smm)
    return curve, instruments_, excluded, historical


class FrozenPricer:
    def __init__(self, instruments_, starts, historical, weights):
        self.expiries = np.array([item.expiry for item in instruments_])
        self.strikes = np.array([item.strike for item in instruments_])
        self.black_quotes = np.array([item.black_vol for item in instruments_])
        self.normal_quotes = np.array([item.quote.normal_vol for item in instruments_])
        self.starts = starts
        self.historical = historical
        self.basis = q_basis(starts)
        self.weights = weights
        nodes, self.quad_weights = leggauss(64)
        self.quad_weights /= 2
        self.time_to_expiry = self.expiries[:, None] * (1 + nodes) / 2
        self.distance = np.maximum(starts[None, :] - self.expiries[:, None], 0)
        if np.any(np.abs(weights[starts[None, :] < self.expiries[:, None]]) > 1e-8):
            raise ValueError("A frozen weight refers to a rate reset before expiry")

    def black(self, p):
        a, b, c, d = p[:4]
        directions = unit_directions(self.starts, self.historical, p)
        exposure = self.weights * np.exp(self.basis @ p[4:10])
        decay = exposure * np.exp(-c * self.distance)
        constant = (decay * (a + b * self.distance)) @ directions
        linear = (decay * b) @ directions
        floor = (d * exposure) @ directions
        u = self.time_to_expiry[:, :, None]
        diffusion = np.exp(-c * u) * (constant[:, None] + u * linear[:, None]) + floor[:, None]
        return np.sqrt(np.sum(diffusion**2, axis=2) @ self.quad_weights)

    def normal(self, p):
        return normal_from_black(self.black(p), self.expiries, self.strikes)


def finite_jacobian(function, p):
    columns = []
    for index, value in enumerate(p):
        step = 1e-5 * max(abs(value), 1)
        low, high = p.copy(), p.copy()
        low[index] = max(LOWER[index], value - step)
        high[index] = min(UPPER[index], value + step)
        columns.append((function(high) - function(low)) / (high[index] - low[index]))
    return np.column_stack(columns)


def best_box_step(residual, jac, p, active=slice(None)):
    diagonal = np.maximum(np.linalg.norm(jac, axis=0), 1e-12)
    linear_fit = lsq_linear(
        jac / diagonal, -residual,
        bounds=((LOWER[active] - p) * diagonal, (UPPER[active] - p) * diagonal),
        method="bvls", tol=1e-12,
    )
    if not linear_fit.success:
        raise RuntimeError(linear_fit.message)
    return linear_fit.x / diagonal


def predicted_improvement_step(residual_bp, jac_bp, parameters, active=slice(None)):
    """Return an admissible verification trial when predicted gain is below the cutoff."""
    root_count = np.sqrt(residual_bp.size)
    rmse = np.linalg.norm(residual_bp) / root_count
    if rmse >= STAGNATION_RMSE_BP or np.max(np.abs(residual_bp)) >= STAGNATION_MAX_ERROR_BP:
        return None
    step = best_box_step(residual_bp, jac_bp, parameters[active], active)
    predicted_gain = rmse - np.linalg.norm(residual_bp + jac_bp @ step) / root_count
    if predicted_gain >= MIN_RMSE_IMPROVEMENT_BP:
        return None
    candidate = parameters.copy()
    candidate[active] = np.clip(parameters[active] + step, LOWER[active], UPPER[active])
    if minimum_envelope(candidate) >= FLOOR:
        return candidate, predicted_gain
    return None


def least_squares_subset(residual, initial, active, max_nfev, jacobian=None, *,
                         target_met=None, surface_errors=None):
    def expand(x):
        parameters = initial.copy()
        parameters[active] = x
        return parameters

    kwargs = {} if jacobian is None else {"jac": lambda x: jacobian(expand(x))[:, active]}
    if surface_errors is not None and jacobian is None:
        # Keep the same bounded two-point Jacobian as SciPy's default. Bump
        # calls bypass evaluate so they cannot count toward the plateau.
        def numerical_jacobian(x):
            derivative = approx_derivative(
                lambda bumped: residual(expand(bumped)), x, method="2-point",
                bounds=(LOWER[active], UPPER[active]),
            )
            return np.atleast_2d(derivative)

        kwargs["jac"] = numerical_jacobian

    evaluations = stagnant = 0
    best_rmse = best_loss = np.inf
    best_fit = None

    def evaluate(x):
        nonlocal evaluations, stagnant, best_rmse, best_loss, best_fit
        p = expand(x)
        values = residual(p)
        evaluations += 1
        if evaluations == 1 and target_met is not None and target_met(p):
            raise _SurfaceStop(p, values, TARGET_MESSAGE)
        if surface_errors is not None:
            errors = surface_errors(p)
            if errors is None or not np.all(np.isfinite(errors)):
                stagnant = 0
                return values
            errors_bp = 10_000 * errors
            rmse = np.sqrt(np.mean(errors_bp**2))
            improvement = best_rmse - rmse
            stagnant = stagnant + 1 if improvement < MIN_RMSE_IMPROVEMENT_BP else 0
            best_rmse = min(best_rmse, rmse)
            loss = values @ values
            if loss < best_loss:
                best_loss = loss
                best_fit = p, values, rmse, np.max(np.abs(errors_bp))
            if stagnant >= STAGNATION_EVALUATIONS and best_fit is not None:
                best_p, best_values, fit_rmse, fit_max = best_fit
                if fit_rmse < STAGNATION_RMSE_BP and fit_max < STAGNATION_MAX_ERROR_BP:
                    message = TARGET_MESSAGE if target_met is not None and target_met(best_p) else STAGNATION_MESSAGE
                    raise _SurfaceStop(best_p, best_values, message)
        return values

    if target_met is not None:
        def callback(x):
            if target_met(expand(x)):
                raise StopIteration

        kwargs["callback"] = callback
    try:
        result = least_squares(evaluate, initial[active],
                               bounds=(LOWER[active], UPPER[active]), x_scale="jac",
                               max_nfev=max_nfev, ftol=1e-9, xtol=1e-9, gtol=1e-9, **kwargs)
    except _SurfaceStop as reached:
        p, values, message = reached.args
        derivative = kwargs["jac"](p[active]) if "jac" in kwargs else finite_jacobian(residual, p)[:, active]
        return p, OptimizeResult(x=p[active], success=True, message=message,
                                 early_stopped=True, nfev=evaluations, cost=0.5 * (values @ values),
                                 jac=derivative)
    result.early_stopped = result.status == -2
    if result.early_stopped:
        result.success = True
        result.message = TARGET_MESSAGE
    return expand(result.x), result


def seed_fit(pricer, max_nfev, rows=None, active=slice(None), start=None, *,
             early_stop=False, exhaustion_only=False):
    rows = np.arange(len(pricer.expiries)) if rows is None else np.asarray(rows)
    market = pricer.black_quotes[rows]
    scale = np.linalg.norm(market)
    positivity_grid = np.linspace(0, TERMINAL, 201)

    def residual(p):
        floor_violation = np.minimum(abcd(positivity_grid, p) - FLOOR, 0)
        return np.r_[(pricer.black(p)[rows] - market) / scale, ROUGHNESS @ p[4:10],
                     100 * floor_violation / np.sqrt(len(positivity_grid)),
                     100 * min(minimum_envelope(p) - FLOOR, 0)]

    seeds = [np.r_[abcd, np.zeros(10)] for abcd in STARTS] if start is None else [start]

    def target_met(p):
        return minimum_envelope(p) >= FLOOR and surface_target_met(pricer.normal(p), pricer.normal_quotes)

    def surface_errors(p):
        if minimum_envelope(p) >= FLOOR:
            return pricer.normal(p) - pricer.normal_quotes

    valid = []
    for seed in seeds:
        p, result = least_squares_subset(residual, seed, active, max_nfev,
                                         target_met=target_met if early_stop and not exhaustion_only else None,
                                         surface_errors=surface_errors if early_stop or exhaustion_only else None)
        if result.early_stopped:
            return p, result
        if minimum_envelope(p) >= FLOOR:
            valid.append((p, result))
    if not valid:
        raise RuntimeError("Frozen-weight fit produced no positive volatility envelope")
    return min(valid, key=lambda candidate: (not candidate[1].success, candidate[1].cost))


def with_frozen_fit(model, pricer, parameters, result):
    scale = np.linalg.norm(pricer.black_quotes)
    normal = pricer.normal(parameters)
    return replace(model, parameters=parameters, fit=replace(
        model.fit,
        jacobian=finite_jacobian(lambda p: pricer.black(p) / scale, parameters),
        normal_volatilities=normal,
        residuals=(pricer.black(parameters) - pricer.black_quotes) / scale,
        success=result.success,
        message=result.message,
        evaluations=result.nfev,
        optimizer_jacobian=result.jac,
        frozen_normal_volatilities=normal,
        early_stopped=result.early_stopped,
    ))


def empty_fit(instruments_, excluded):
    empty = np.array([])
    return Fit(instruments_, excluded, empty, empty, empty, False, "Unfitted", 0)
