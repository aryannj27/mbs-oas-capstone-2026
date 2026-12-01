from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.interpolate import BSpline


@dataclass(frozen=True)
class CubicBSplineBasis:
    start: float
    end: float
    knot_spacing: float = 0.5
    degree: int = 3

    def __post_init__(self):
        if self.degree != 3:
            raise ValueError("This implementation is designed for cubic B-splines")
        if self.end <= self.start:
            raise ValueError("end must exceed start")
        if self.knot_spacing <= 0:
            raise ValueError("knot_spacing must be positive")
        breaks = np.arange(self.start, self.end + 0.5 * self.knot_spacing, self.knot_spacing)
        if breaks[-1] < self.end - 1e-12:
            breaks = np.append(breaks, self.end)
        breaks[-1] = self.end
        interior = breaks[1:-1]
        knots = np.concatenate([
            np.repeat(self.start, self.degree + 1),
            interior,
            np.repeat(self.end, self.degree + 1),
        ])
        n_basis = len(knots) - self.degree - 1
        coeff = np.eye(n_basis)
        spline = BSpline(knots, coeff, self.degree, axis=0, extrapolate=False)
        object.__setattr__(self, "breaks", breaks)
        object.__setattr__(self, "knots", knots)
        object.__setattr__(self, "n_basis", n_basis)
        object.__setattr__(self, "_spline", spline)
        object.__setattr__(self, "_d1", spline.derivative(1))
        object.__setattr__(self, "_d2", spline.derivative(2))
        object.__setattr__(self, "_d3", spline.derivative(3))
        object.__setattr__(self, "_anti", spline.antiderivative(1))

    def _check(self, x):
        a = np.asarray(x, dtype=float)
        if np.any(a < self.start - 1e-12) or np.any(a > self.end + 1e-12):
            raise ValueError("evaluation point outside spline domain")
        return a

    def basis(self, x):
        a = self._check(x)
        return np.asarray(self._spline(a), dtype=float)

    def derivative(self, x, order: int = 1):
        a = self._check(x)
        if order == 0:
            return self.basis(a)
        if order == 1:
            return np.asarray(self._d1(a), dtype=float)
        if order == 2:
            return np.asarray(self._d2(a), dtype=float)
        if order == 3:
            return np.asarray(self._d3(a), dtype=float)
        raise ValueError("cubic B-spline derivative order must be 0..3")

    def integral(self, a, b):
        aa = self._check(a)
        bb = self._check(b)
        return np.asarray(self._anti(bb) - self._anti(aa), dtype=float)

    def integrated_from_start(self, x):
        a = self._check(x)
        return np.asarray(self._anti(a) - self._anti(self.start), dtype=float)

    def greville_abscissae(self) -> np.ndarray:
        k = self.degree
        return np.array([np.mean(self.knots[i + 1:i + k + 1]) for i in range(self.n_basis)])


@dataclass(frozen=True)
class LevelConstrainedSpline:
    """Linear parameterization c = p*level + N*z enforcing B(start)c=level."""

    basis: CubicBSplineBasis

    def __post_init__(self):
        b0 = np.asarray(self.basis.basis(self.basis.start), dtype=float).reshape(-1)
        norm2 = float(np.dot(b0, b0))
        if norm2 <= 1e-14:
            raise ValueError("degenerate start basis")
        p = b0 / norm2
        # SVD null space of one-row matrix.
        _, _, vh = np.linalg.svd(b0.reshape(1, -1), full_matrices=True)
        N = vh[1:].T
        object.__setattr__(self, "p", p)
        object.__setattr__(self, "N", N)
        object.__setattr__(self, "n_free", N.shape[1])

    def coefficients(self, join_level: float, z: np.ndarray) -> np.ndarray:
        z = np.asarray(z, dtype=float)
        if z.shape != (self.n_free,):
            raise ValueError(f"z must have shape {(self.n_free,)}")
        c = self.p * join_level + self.N @ z
        return c

    def coefficient_jacobian_wrt_z(self) -> np.ndarray:
        return self.N

    def coefficient_jacobian_wrt_level(self) -> np.ndarray:
        return self.p
