"""Quarterly LMM calibration with frozen swap-rate weights."""
import numpy as np

from .._calibration import FrozenPricer, empty_fit, market_inputs, seed_fit, with_frozen_fit
from ..config import Config
from ..curve import forwards
from ..model import LMM, LMM_GRID


def calibrate(config=Config(), *, quotes=None, max_nfev=600, early_stop=False, exhaustion_only=False,
              start=None, weight_method="rebonato"):
    """Fit the frozen-weight Black surface and return an LMM with its Jacobian."""
    model, _ = _frozen_seed(config, quotes, max_nfev, early_stop=early_stop,
                            exhaustion_only=exhaustion_only, start=start, weight_method=weight_method)
    return model


def frozen_weights(instruments, curve, grid, *, weight_method="rebonato"):
    """Return Rebonato or full par-swap log sensitivities on the quarterly grid."""
    if weight_method not in ("rebonato", "hull_white"):
        raise ValueError("weight_method must be 'rebonato' or 'hull_white'")
    bonds = curve(grid)
    weights = np.zeros((len(instruments), len(grid) - 1))
    for row, item in zip(weights, instruments):
        start, end = round(4 * item.expiry), round(4 * item.end)
        if not np.isclose(grid[end], item.end, rtol=0, atol=1e-10):
            raise ValueError(f"{item.quote.label}: swap maturity must be on the quarterly grid")
        if weight_method == "rebonato":
            row[start:end] = (bonds[start:end] - bonds[start + 1:end + 1]) / (bonds[start] - bonds[end])
        else:
            accruals = np.diff(grid[start:end + 1])
            rates = (bonds[start:end] / bonds[start + 1:end + 1] - 1) / accruals
            nodes = np.rint(4 * item.dates).astype(int)
            np.testing.assert_allclose(grid[nodes], item.dates, rtol=0, atol=1e-10)
            payments = nodes - start - 1

            def par(forward_rates):
                discount = 1 / np.cumprod(1 + accruals * forward_rates, axis=-1)
                return (1 - discount[..., -1]) / (discount[..., payments] @ item.accruals)

            np.testing.assert_allclose(par(rates), item.strike, rtol=1e-11)
            bumps = np.maximum(1e-7, 1e-4 * np.abs(rates))
            shifts = np.diag(bumps)
            row[start:end] = rates * (par(rates + shifts) - par(rates - shifts)) / (2 * bumps * item.strike)
    return weights


def _frozen_seed(config, quotes, max_nfev, *, early_stop=False, exhaustion_only=False, start=None,
                 weight_method="rebonato"):
    grid = LMM_GRID.copy()
    curve, instruments, excluded, historical = market_inputs(config, quotes, grid)
    weights = frozen_weights(instruments, curve, grid, weight_method=weight_method)
    initial = forwards(curve, grid)
    if np.any(initial <= 0):
        raise ValueError("The lognormal LMM requires positive initial forwards")
    pricer = FrozenPricer(instruments, grid[:-1], historical, weights)
    p, result = seed_fit(pricer, max_nfev, start=start, early_stop=early_stop, exhaustion_only=exhaustion_only)
    model = LMM(grid, curve, initial, historical, p, empty_fit(instruments, excluded))
    return with_frozen_fit(model, pricer, p, result), pricer
