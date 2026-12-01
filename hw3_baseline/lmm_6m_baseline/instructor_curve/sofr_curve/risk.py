from __future__ import annotations

import numpy as np


def linearized_parameter_response(J: np.ndarray, residual_quote_bump: np.ndarray, ridge: float = 1e-12) -> np.ndarray:
    """Gauss-Newton local parameter response dx to an imposed residual shift.

    Solves (J'J + ridge I) dx = -J' dr. This is useful for fast local
    diagnostics; production risk should still be checked against full quote bumps.
    """
    J = np.asarray(J, dtype=float)
    dr = np.asarray(residual_quote_bump, dtype=float)
    A = J.T @ J + ridge * np.eye(J.shape[1])
    return np.linalg.solve(A, -J.T @ dr)


def forward_change_from_free_parameter_bump(curve, constrained_param, dz: np.ndarray, grid: np.ndarray) -> np.ndarray:
    dc = constrained_param.N @ np.asarray(dz, dtype=float)
    B = curve.spline_basis.basis(np.asarray(grid, dtype=float))
    return B @ dc
