"""Shared spot-measure calibration with frozen or Monte Carlo Jacobians."""
from dataclasses import replace

import numpy as np
from scipy.optimize._numdiff import approx_derivative

from ._calibration import (
    FLOOR, LOWER, STAGNATION_MAX_ERROR_BP, UPPER, finite_jacobian, least_squares_subset,
    predicted_improvement_step, surface_target_met,
)
from ._simulation import PricingRun
from .config import FACTORS, STEPS_PER_YEAR
from .initialize import shock_cache
from .model import minimum_envelope
from .quotes import SQRT_2PI


class _VerifyImprovement(Exception):
    """Carry the candidate from the stopping check out of the optimizer."""


def fit_mc(model, pricer, config, *, max_mc_evaluations, early_stop, rows=None, active=slice(None),
           progress=None, exhaustion_only=False, calibration_normals=None, calibration_antithetic=True,
           use_frozen_jacobian=True, evaluation_observer=None, prediction_stop=False,
           use_mc_stopping_jacobian=False):
    """Refine the seed on fixed MC paths, with a frozen Jacobian by default."""
    seed = model.parameters
    if rows is None:
        rows = np.arange(len(pricer.normal_quotes))
    run = PricingRun(model, STEPS_PER_YEAR)
    if calibration_normals is None:
        normals, _ = shock_cache(config)
        if min(config.calibration_pairs, config.validation_pairs) < 2:
            raise ValueError("Calibration and validation each require at least two pairs")
        if config.calibration_pairs + config.validation_pairs > len(normals):
            raise ValueError("The shock cache must cover disjoint calibration and validation pairs")
        draws = normals[:config.calibration_pairs, :run.steps]
    else:
        draws = np.asarray(calibration_normals, dtype=float)
        if (draws.ndim != 3 or draws.shape[0] < 2 or draws.shape[1:] != (run.steps, FACTORS)
                or not np.all(np.isfinite(draws))):
            raise ValueError("Expected finite calibration normals for every simulation step and factor")
        draws = np.ascontiguousarray(draws)
    market = pricer.normal_quotes
    scale = np.linalg.norm(market[rows])
    annuities = np.array([item.annuity for item in model.fit.instruments])
    conversion = SQRT_2PI / (annuities * np.sqrt(pricer.expiries))
    best_parameters, best_vol, best_loss = seed.copy(), None, np.inf
    trial_errors = None
    last_parameters, last_normal = None, None
    cached_jacobian_parameters, cached_jacobian = None, None
    cached_fw_parameters, cached_fw_jacobian = None, None
    evaluations = jacobian_mc_evaluations = 0

    def price_normal(parameters, *, for_jacobian=False):
        nonlocal evaluations, jacobian_mc_evaluations
        if for_jacobian:
            jacobian_mc_evaluations += 1
        else:
            evaluations += 1
        payoffs, _ = run.run(parameters, draws, config, antithetic=calibration_antithetic)
        return payoffs.mean(axis=0) * conversion

    def residual(parameters):
        nonlocal best_parameters, best_vol, best_loss, trial_errors, last_parameters, last_normal
        trial_errors = None
        margin = minimum_envelope(parameters)
        if margin < FLOOR:
            return np.full(len(rows), 100 + FLOOR - margin)
        try:
            normal = price_normal(parameters)
        except FloatingPointError:
            # Reject numerically invalid trial states without dropping any paths.
            if progress is not None:
                progress(evaluations, None)
            return np.full(len(rows), 100.0)
        last_parameters, last_normal = parameters.copy(), normal
        trial_errors = normal - market
        if progress is not None:
            progress(evaluations, trial_errors)
        if evaluation_observer is not None:
            evaluation_observer(evaluations, parameters, trial_errors)
        residuals = trial_errors[rows] / scale
        loss = residuals @ residuals
        if loss < best_loss:
            best_parameters, best_vol, best_loss = parameters.copy(), normal, loss
            if prediction_stop and evaluations < max_mc_evaluations:
                stopping_jacobian = mc_jacobian if use_mc_stopping_jacobian else frozen_jacobian
                check = predicted_improvement_step(
                    10_000 * trial_errors[rows], 10_000 * scale * stopping_jacobian(parameters)[rows][:, active],
                    parameters, active,
                )
                if check is not None:
                    raise _VerifyImprovement(*check)
        return residuals

    def frozen_jacobian(parameters):
        nonlocal cached_fw_parameters, cached_fw_jacobian
        if not np.array_equal(parameters, cached_fw_parameters):
            cached_fw_jacobian = finite_jacobian(lambda p: pricer.normal(p) / scale, parameters)
            cached_fw_parameters = parameters.copy()
        return cached_fw_jacobian

    def mc_jacobian(parameters):
        nonlocal cached_jacobian_parameters, cached_jacobian
        if np.array_equal(parameters, cached_jacobian_parameters):
            return cached_jacobian

        def bumped_residual(values):
            candidate = parameters.copy()
            candidate[active] = values
            margin = minimum_envelope(candidate)
            if margin < FLOOR:
                return np.full(len(market), 100 + FLOOR - margin)
            try:
                return (price_normal(candidate, for_jacobian=True) - market) / scale
            except FloatingPointError:
                return np.full(len(market), 100.0)

        values = parameters[active]
        if np.array_equal(parameters, last_parameters):
            base_residual = (last_normal - market) / scale
        elif best_vol is not None and np.array_equal(parameters, best_parameters):
            base_residual = (best_vol - market) / scale
        else:
            base_residual = bumped_residual(values)
        jacobian = np.zeros((len(market), len(parameters)))
        jacobian[:, active] = np.atleast_2d(approx_derivative(
            bumped_residual, values, method="2-point", f0=base_residual,
            abs_step=1e-5 * np.maximum(np.abs(values), 1), bounds=(LOWER[active], UPPER[active]),
        ))
        cached_jacobian_parameters, cached_jacobian = parameters.copy(), jacobian
        return jacobian

    def target_met(parameters):
        return (best_vol is not None and np.array_equal(parameters, best_parameters)
                and surface_target_met(best_vol, market))

    jacobian = frozen_jacobian if use_frozen_jacobian else mc_jacobian
    try:
        _, result = least_squares_subset(
            residual, seed, active, max_mc_evaluations, jacobian=lambda p: jacobian(p)[rows],
            target_met=target_met if early_stop and not exhaustion_only else None,
            surface_errors=(lambda _: trial_errors) if early_stop or exhaustion_only else None,
        )
        success, early_stopped, message = result.success, result.early_stopped, result.message
    except _VerifyImprovement as check:
        candidate, prediction = check.args
        accepted = False
        try:
            candidate_vol = price_normal(candidate)
        except FloatingPointError:
            pass
        else:
            errors = (candidate_vol - market)[rows]
            candidate_residual = errors / scale
            if (candidate_residual @ candidate_residual < best_loss
                    and np.max(np.abs(errors)) * 10_000 < STAGNATION_MAX_ERROR_BP):
                best_parameters, best_vol = candidate, candidate_vol
                accepted = True
        success = early_stopped = True
        outcome = "accepted trial" if accepted else "retained incumbent"
        message = f"Predicted gain {prediction:.6f} bp and one MC check ({outcome})"
    if best_vol is None:
        raise RuntimeError(f"The {type(model).__name__} fit produced no valid Monte Carlo evaluations")
    full_jacobian = jacobian(best_parameters)
    fit = replace(model.fit, jacobian=full_jacobian, normal_volatilities=best_vol,
                  residuals=(best_vol - market) / scale, success=success,
                  message=message, evaluations=evaluations,
                  optimizer_jacobian=full_jacobian[rows][:, active], seed_parameters=seed.copy(),
                  frozen_normal_volatilities=pricer.normal(best_parameters),
                  calibration_pairs=len(draws) if calibration_antithetic else 0,
                  calibration_paths=len(draws) * (2 if calibration_antithetic else 1),
                  calibration_seed=config.shock_seed,
                  early_stopped=early_stopped, jacobian_mc_evaluations=jacobian_mc_evaluations)
    return replace(model, parameters=best_parameters, fit=fit)
