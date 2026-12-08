"""Model objects and deterministic deformed-PCA3 diffusion."""
from dataclasses import dataclass

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import CubicSpline

from .curve import DiscountCurve, fixed_schedule, forwards
from .config import TERMINAL
from .quotes import Swaption

Q_KNOTS = np.array([0.5, 2, 5, 10, 20, 30, 50])
FREE_Q = Q_KNOTS != 5
Q_SPLINE = CubicSpline(Q_KNOTS, np.eye(len(Q_KNOTS))[:, FREE_Q], axis=0, bc_type="natural")
LMM_GRID = np.arange(0, TERMINAL + 0.25, 0.25)
SMM_GRID = np.r_[0.5, np.arange(1, TERMINAL + 1)]


@dataclass(frozen=True)
class Fit:
    instruments: tuple[Swaption, ...]
    excluded: dict[str, str]
    jacobian: np.ndarray
    normal_volatilities: np.ndarray
    residuals: np.ndarray
    success: bool
    message: str
    evaluations: int
    optimizer_jacobian: np.ndarray | None = None
    seed_parameters: np.ndarray | None = None
    frozen_normal_volatilities: np.ndarray | None = None
    calibration_pairs: int = 0
    calibration_seed: int | None = None
    early_stopped: bool = False
    calibration_paths: int = 0
    jacobian_mc_evaluations: int = 0


@dataclass(frozen=True)
class RateModel:
    maturity_grid: np.ndarray
    curve: DiscountCurve
    initial_rates: np.ndarray
    historical_loadings: np.ndarray
    parameters: np.ndarray
    fit: Fit

    @property
    def jacobian(self):
        """Market-residual Jacobian, in the convention of the fit."""
        return self.fit.jacobian


@dataclass(frozen=True)
class LMM(RateModel):
    """Simple forward rates on the quarterly tenor grid."""


@dataclass(frozen=True)
class SMM(RateModel):
    """Co-terminal rates on the annual grid with a six-month initial state."""


def abcd(tau, parameters):
    a, b, c, d = parameters[:4]
    return (a + b * tau) * np.exp(-c * tau) + d


def minimum_envelope(parameters):
    a, b, c, _ = parameters[:4]
    times = [0, TERMINAL]
    if b != 0 and c > 0:
        stationary = (b - c * a) / (c * b)
        if 0 < stationary < TERMINAL:
            times.append(stationary)
    return float(np.min(abcd(np.array(times), parameters)))


def q_basis(starts):
    return Q_SPLINE(np.maximum(starts, Q_KNOTS[0]))


def roughness_matrix():
    nodes, weights = leggauss(3)
    left, right = Q_KNOTS[:-1, None], Q_KNOTS[1:, None]
    points = (left + right) / 2 + (right - left) * nodes / 2
    return Q_SPLINE(points.ravel(), nu=2) * np.sqrt((right - left) * weights / 2).reshape(-1, 1)


def unit_directions(starts, historical_loadings, parameters):
    alpha2, beta2, alpha3, beta3 = parameters[10:]
    h = np.minimum(starts, 30) / 30
    log_multipliers = np.column_stack((np.zeros_like(h), alpha2 + beta2 * h, alpha3 + beta3 * h))
    scaled = historical_loadings * np.exp(log_multipliers - log_multipliers.max(axis=1, keepdims=True))
    return scaled / np.linalg.norm(scaled, axis=1, keepdims=True)


def pc1_only_directions(historical_loadings):
    """Retain the first loading with zero exposure to the other shocks."""
    pc1 = historical_loadings[:, 0]
    if np.any(pc1 == 0):
        raise ValueError("A one-factor model requires a nonzero PC1 loading at every node")
    directions = np.zeros_like(historical_loadings)
    directions[:, 0] = np.sign(pc1)
    return directions


def historical_pca(grid, history, model_grid, smm):
    """Return observed reset coordinates, top-three loadings, and explained variance shares."""
    starts = model_grid[:-1]
    anchor = max(history)
    dated_curves = [
        ((anchor - day).days / 365, DiscountCurve(grid, discounts))
        for day, discounts in sorted(history.items())
    ]
    if smm:
        # Fixed absolute co-terminal contracts aligned to the valuation date.
        panel = []
        schedules = [fixed_schedule(start, TERMINAL) for start in starts]
        for lag, curve in dated_curves:
            p_end = curve(TERMINAL + lag)
            panel.append([(curve(start + lag) - p_end) / (curve(dates + lag) @ accruals)
                          for start, (dates, accruals) in zip(starts, schedules)])
        panel = np.asarray(panel)
        coordinates = starts
    else:
        # Keep calendar start and end dates fixed on the observed quarterly strip.
        panel = np.asarray([forwards(curve, grid + lag) for lag, curve in dated_curves])
        coordinates = grid[:-1]
    if len(panel) < 5 or not np.all(np.isfinite(panel) & (panel > 0)):
        raise ValueError("PCA requires at least five curves with positive finite historical rates")
    moves = panel[1:] / panel[:-1] - 1
    std = moves.std(axis=0, ddof=1)
    if np.any(std <= 0):
        raise ValueError("Historical rate changes must have positive variance")
    standardized = (moves - moves.mean(axis=0)) / std
    _, singular, vt = np.linalg.svd(standardized, full_matrices=False)
    loadings = vt[:3].T * (singular[:3] / np.sqrt(len(moves) - 1))
    for column in loadings.T:
        if column[np.argmax(np.abs(column))] < 0:
            column *= -1
    eigenvalues = singular**2 / (len(moves) - 1)
    return coordinates, loadings, eigenvalues[:3] / eigenvalues.sum()


def historical_directions(grid, history, model_grid, smm):
    starts = model_grid[:-1]
    coordinates, loadings, _ = historical_pca(grid, history, model_grid, smm)
    loadings /= np.linalg.norm(loadings, axis=1, keepdims=True)
    return np.column_stack([np.interp(starts, coordinates, column) for column in loadings.T])


def state_volatility(starts, historical, parameters, times):
    direction = unit_directions(starts, historical, parameters)
    q = np.exp(q_basis(starts) @ parameters[4:10])
    tau = starts[None, :] - times[:, None]
    return ((tau > 1e-10) * abcd(np.maximum(tau, 0), parameters) * q).reshape(*tau.shape, 1) * direction
