from __future__ import annotations

import numpy as np
from numpy.polynomial.legendre import leggauss

from .bspline_basis import CubicBSplineBasis


def logistic_weight(x, center: float, steepness: float):
    x = np.asarray(x, dtype=float)
    z = np.clip(steepness * (x - center), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-z))


def roughness_matrix(
    basis: CubicBSplineBasis,
    derivative_order: int,
    start: float,
    end: float,
    weight_fn=None,
    quadrature_order: int = 8,
) -> np.ndarray:
    if start < basis.start - 1e-12 or end > basis.end + 1e-12 or end <= start:
        raise ValueError("invalid roughness interval")
    n = basis.n_basis
    R = np.zeros((n, n), dtype=float)
    nodes, weights = leggauss(quadrature_order)

    for a0, b0 in zip(basis.breaks[:-1], basis.breaks[1:]):
        a = max(float(a0), start)
        b = min(float(b0), end)
        if b <= a:
            continue
        x = 0.5 * (a + b) + 0.5 * (b - a) * nodes
        w = 0.5 * (b - a) * weights
        if weight_fn is not None:
            w = w * np.asarray(weight_fn(x), dtype=float)
        D = np.asarray(basis.derivative(x, derivative_order), dtype=float)
        R += D.T @ (w[:, None] * D)

    R = 0.5 * (R + R.T)
    eig = np.linalg.eigvalsh(R)
    if eig.min(initial=0.0) < -1e-9:
        raise ValueError("roughness matrix is not positive semidefinite")
    return R



def polynomial_ramp_weight(x, start: float, end: float, power: float = 2.0):
    """Zero at/before ``start`` and one at ``end`` with a polynomial ramp."""
    x = np.asarray(x, dtype=float)
    if end <= start:
        raise ValueError("end must exceed start")
    u = np.clip((x - start) / (end - start), 0.0, 1.0)
    return u ** float(power)


def forward_difference_matrix(
    basis: CubicBSplineBasis,
    start: float,
    end: float,
    weight_fn=None,
    quadrature_order: int = 8,
) -> np.ndarray:
    """Matrix for integral w(T) [delta f(T)]^2 dT.

    If ``delta c`` is the change in spline coefficients, then
    ``delta c.T @ R @ delta c`` equals the weighted L2 movement penalty on
    the instantaneous forward curve.
    """
    return roughness_matrix(
        basis, derivative_order=0, start=start, end=end,
        weight_fn=weight_fn, quadrature_order=quadrature_order,
    )


def terminal_slope_matrix(
    basis: CubicBSplineBasis,
    start: float,
    end: float,
    power: float = 2.0,
    quadrature_order: int = 8,
) -> np.ndarray:
    """Matrix for integral ramp(T) [f'(T)]^2 dT in the terminal sector."""
    w = lambda x: polynomial_ramp_weight(x, start, end, power)
    return roughness_matrix(
        basis, derivative_order=1, start=start, end=end,
        weight_fn=w, quadrature_order=quadrature_order,
    )

def psd_square_root(R: np.ndarray, tol: float = 1e-12) -> np.ndarray:
    R = 0.5 * (np.asarray(R, dtype=float) + np.asarray(R, dtype=float).T)
    vals, vecs = np.linalg.eigh(R)
    vals = np.where(vals > tol, vals, 0.0)
    # L satisfies L.T @ L = R
    return (np.sqrt(vals)[:, None] * vecs.T)
