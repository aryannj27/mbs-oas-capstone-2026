"""Co-terminal SMM calibration with frozen weights and optional MC refinement."""
import numpy as np

from .._calibration import (
    FrozenPricer, empty_fit, finite_jacobian, market_inputs, seed_fit, with_frozen_fit,
)
from .._mc_calibration import fit_mc
from ..config import Config, TERMINAL
from ..curve import AnnualCurve
from ..model import SMM, SMM_GRID, pc1_only_directions


def _co_terminal(item, annual):
    start = np.flatnonzero(annual.nodes[:-1] == item.expiry)[0]
    if item.end == TERMINAL:
        dates, accruals = annual.schedules[start]
        return np.array_equal(dates, item.dates) and np.allclose(accruals, item.accruals)
    return False


def frozen_weights(instruments, annual, *, weight_method="two_rate"):
    """Freeze annuity ratios or the full par-swap log sensitivities."""
    if weight_method not in ("two_rate", "hull_white"):
        raise ValueError("weight_method must be 'two_rate' or 'hull_white'")
    weights = np.zeros((len(instruments), len(annual.initial_rates)))
    bonds0 = annual.reconstruct(annual.initial_rates)
    np.testing.assert_allclose(bonds0, annual.initial_bonds, rtol=1e-12, atol=1e-12)
    for row, item in zip(weights, instruments):
        i = np.flatnonzero(annual.nodes[:-1] == item.expiry)[0]
        matches = np.flatnonzero(annual.nodes[:-1] == item.end)
        if _co_terminal(item, annual):
            row[i] = 1.0
            continue
        if weight_method == "two_rate" and matches.size:
            j = matches[0]
            dates, accruals = annual.schedules[i]
            split = len(dates) - len(annual.schedules[j][0])
            if (np.array_equal(dates[:split], item.dates)
                    and np.allclose(accruals[:split], item.accruals)
                    and np.array_equal(dates[split:], annual.schedules[j][0])
                    and np.allclose(accruals[split:], annual.schedules[j][1])):
                floating = bonds0[i] - bonds0[j]
                row[i], row[j] = (bonds0[i] - 1) / floating, -(bonds0[j] - 1) / floating
                continue
        mapping = annual.mapping(item.dates)

        def par(rates):
            bonds = annual.reconstruct(rates)
            payments = annual.interpolate(bonds, mapping)
            return (bonds[i] - payments[-1]) / (payments @ item.accruals)

        np.testing.assert_allclose(par(annual.initial_rates), item.strike, rtol=1e-11)
        for k in range(i, len(row)):
            initial = annual.initial_rates[k]
            bump = max(1e-7, 1e-4 * initial)
            low, high = annual.initial_rates.copy(), annual.initial_rates.copy()
            low[k] -= bump
            high[k] += bump
            row[k] = initial * (par(high) - par(low)) / (2 * bump * item.strike)
    return weights


def calibrate(config=Config(), *, quotes=None, max_nfev=600, max_mc_evaluations=100, early_stop=False,
              progress=None, frozen_only=False, exhaustion_only=False, weight_method="two_rate", start=None,
              one_factor=False, calibration_normals=None, calibration_antithetic=True, use_frozen_jacobian=True):
    """Fit the frozen-weight surface and optionally refine it with MC residuals."""
    grid = SMM_GRID.copy()
    curve, instruments, excluded, historical = market_inputs(config, quotes, grid, smm=True)
    if one_factor:
        historical = pc1_only_directions(historical)
        if start is not None:
            start = np.r_[start[:10], np.zeros(4)]
    annual = AnnualCurve(curve, grid[:-1])
    if np.any(annual.initial_rates <= 0):
        raise ValueError("The lognormal SMM requires positive initial swap rates")
    weights = frozen_weights(instruments, annual, weight_method=weight_method)
    pricer = FrozenPricer(instruments, grid[:-1], historical, weights)
    diagonal = np.flatnonzero([_co_terminal(item, annual) for item in instruments])
    staged = False
    if not one_factor and len(diagonal) >= 10:
        envelope, envelope_fit = seed_fit(pricer, max_nfev, rows=diagonal, active=slice(0, 10), start=start)
        envelope_jac = finite_jacobian(lambda p: pricer.black(p)[diagonal], envelope)[:, :10]
        staged = np.linalg.matrix_rank(envelope_jac, tol=1e-8 * np.linalg.norm(envelope_jac, 2)) == 10
    if staged:
        off_diagonal = np.setdiff1d(np.arange(len(instruments)), diagonal)
        if len(off_diagonal) < 4:
            staged = False
    if staged:
        rows = off_diagonal
        active = slice(10, 14)
        seed, result = seed_fit(pricer, max_nfev, rows=rows, active=active, start=envelope,
                                early_stop=frozen_only and early_stop,
                                exhaustion_only=frozen_only and exhaustion_only)
    else:
        rows = np.arange(len(instruments))
        active = slice(0, 10) if one_factor else slice(None)
        seed, result = seed_fit(pricer, max_nfev, active=active, start=start, early_stop=frozen_only and early_stop,
                                exhaustion_only=frozen_only and exhaustion_only)

    model = SMM(grid, curve, annual.initial_rates, historical, seed, empty_fit(instruments, excluded))
    if frozen_only:
        if staged:
            result.nfev += envelope_fit.nfev
            if not envelope_fit.success:
                result.success = False
                result.message = f"Envelope fit: {envelope_fit.message} Correlation fit: {result.message}"
        return with_frozen_fit(model, pricer, seed, result)
    return fit_mc(model, pricer, config, max_mc_evaluations=max_mc_evaluations,
                  early_stop=early_stop, rows=rows, active=active, progress=progress,
                  exhaustion_only=exhaustion_only, calibration_normals=calibration_normals,
                  calibration_antithetic=calibration_antithetic, use_frozen_jacobian=use_frozen_jacobian)
