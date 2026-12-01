from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np


def _canonical_cubic(u: np.ndarray) -> np.ndarray:
    u = np.asarray(u, dtype=float)
    out = np.zeros_like(u)
    m0 = (u >= 0.0) & (u < 1.0)
    z = u[m0]
    out[m0] = z**3 / 6.0
    m1 = (u >= 1.0) & (u < 2.0)
    z = u[m1] - 1.0
    out[m1] = (-3.0*z**3 + 3.0*z**2 + 3.0*z + 1.0) / 6.0
    m2 = (u >= 2.0) & (u < 3.0)
    z = u[m2] - 2.0
    out[m2] = (3.0*z**3 - 6.0*z**2 + 4.0) / 6.0
    m3 = (u >= 3.0) & (u < 4.0)
    z = u[m3] - 3.0
    out[m3] = (1.0 - z)**3 / 6.0
    return out


def _canonical_cubic_derivative(u: np.ndarray, order: int) -> np.ndarray:
    u = np.asarray(u, dtype=float)
    if order == 0:
        return _canonical_cubic(u)
    if order < 0 or order > 3:
        raise ValueError("order must satisfy 0 <= order <= 3")
    out = np.zeros_like(u)
    m0 = (u >= 0.0) & (u < 1.0)
    z = u[m0]
    if order == 1:
        out[m0] = 0.5*z**2
    elif order == 2:
        out[m0] = z
    else:
        out[m0] = 1.0
    m1 = (u >= 1.0) & (u < 2.0)
    z = u[m1] - 1.0
    if order == 1:
        out[m1] = (-9.0*z**2 + 6.0*z + 3.0) / 6.0
    elif order == 2:
        out[m1] = 1.0 - 3.0*z
    else:
        out[m1] = -3.0
    m2 = (u >= 2.0) & (u < 3.0)
    z = u[m2] - 2.0
    if order == 1:
        out[m2] = (9.0*z**2 - 12.0*z) / 6.0
    elif order == 2:
        out[m2] = 3.0*z - 2.0
    else:
        out[m2] = 3.0
    m3 = (u >= 3.0) & (u < 4.0)
    z = u[m3] - 3.0
    if order == 1:
        out[m3] = -0.5*(1.0-z)**2
    elif order == 2:
        out[m3] = 1.0-z
    else:
        out[m3] = -1.0
    return out


def _canonical_cubic_antiderivative(u: np.ndarray) -> np.ndarray:
    u = np.asarray(u, dtype=float)
    out = np.zeros_like(u)
    m0 = (u > 0.0) & (u < 1.0)
    z = u[m0]
    out[m0] = z**4 / 24.0
    m1 = (u >= 1.0) & (u < 2.0)
    z = u[m1] - 1.0
    out[m1] = 1.0/24.0 + z/6.0 + z**2/4.0 + z**3/6.0 - z**4/8.0
    m2 = (u >= 2.0) & (u < 3.0)
    z = u[m2] - 2.0
    out[m2] = 0.5 + 2.0*z/3.0 - z**3/3.0 + z**4/8.0
    m3 = (u >= 3.0) & (u < 4.0)
    z = u[m3] - 3.0
    out[m3] = 23.0/24.0 + z/6.0 - z**2/4.0 + z**3/6.0 - z**4/24.0
    out[u >= 4.0] = 1.0
    return out


@dataclass(frozen=True)
class CubicBSplineBasis:
    """Treasury-production uniform extended cardinal cubic B-spline basis.

    This is the same basis construction used by the validated U.S. Treasury
    production curve, adapted to retain the SOFR package's historical API.
    The interior curve domain is [start,end] and the knot vector extends three
    half-year intervals beyond each endpoint.  The basis is therefore unclamped
    and is a true partition of unity over the full interior domain.
    """
    start: float
    end: float
    knot_spacing: float = 0.5
    extension: int = 3
    degree: int = field(default=3, init=False)

    def __post_init__(self):
        if self.knot_spacing <= 0.0:
            raise ValueError("knot_spacing must be positive")
        if self.end <= self.start:
            raise ValueError("end must exceed start")
        if self.extension < 3:
            raise ValueError("A cubic unclamped production basis requires extension >= 3")
        raw = (self.end - self.start) / self.knot_spacing
        if abs(raw - round(raw)) > 1e-12:
            raise ValueError("(end-start) must be an integer multiple of knot_spacing")
        left = self.start - self.extension*self.knot_spacing
        right = self.end + self.extension*self.knot_spacing
        n_steps = int(round((right-left)/self.knot_spacing))
        knots = left + self.knot_spacing*np.arange(n_steps+1, dtype=float)
        knots[-1] = right
        n_basis = len(knots)-4
        left_knots = knots[:n_basis].copy()
        breaks = self.start + self.knot_spacing*np.arange(int(round(raw))+1, dtype=float)
        breaks[-1] = self.end
        object.__setattr__(self, "knots", knots)
        object.__setattr__(self, "n_basis", n_basis)
        object.__setattr__(self, "_left_knots", left_knots)
        object.__setattr__(self, "breaks", breaks)

    @property
    def spacing(self) -> float:
        return float(self.knot_spacing)

    @property
    def t_min(self) -> float:
        return float(self.start)

    @property
    def t_max(self) -> float:
        return float(self.end)

    def _check_extended(self, x):
        a = np.asarray(x, dtype=float)
        if np.any(a < self.knots[0]-1e-12) or np.any(a > self.knots[-1]+1e-12):
            raise ValueError("evaluation point outside extended spline knot range")
        return a

    def basis(self, x):
        a = self._check_extended(x)
        scalar = a.ndim == 0
        xx = np.atleast_1d(a)
        u = (xx[:,None]-self._left_knots[None,:])/self.knot_spacing
        out = _canonical_cubic(u)
        return out[0] if scalar else out

    def basis_matrix(self, x):
        return np.atleast_2d(self.basis(x))

    def derivative(self, x, order: int = 1):
        a = self._check_extended(x)
        scalar = a.ndim == 0
        xx = np.atleast_1d(a)
        u = (xx[:,None]-self._left_knots[None,:])/self.knot_spacing
        out = _canonical_cubic_derivative(u, order)/(self.knot_spacing**order)
        return out[0] if scalar else out

    def derivative_matrix(self, x, order: int = 1):
        return np.atleast_2d(self.derivative(x, order))

    def integrated_basis_matrix(self, x, lower: float | None = None):
        if lower is None:
            lower = self.start
        a = self._check_extended(x)
        scalar = a.ndim == 0
        xx = np.atleast_1d(a)
        self._check_extended(lower)
        ux = (xx[:,None]-self._left_knots[None,:])/self.knot_spacing
        ul = (float(lower)-self._left_knots)/self.knot_spacing
        out = self.knot_spacing*(_canonical_cubic_antiderivative(ux)-_canonical_cubic_antiderivative(ul)[None,:])
        return out[0] if scalar else out

    def integrated_from_start(self, x):
        return self.integrated_basis_matrix(x, lower=self.start)

    def integral(self, a, b):
        return self.integrated_basis_matrix(b, lower=float(a))

    def greville_abscissae(self) -> np.ndarray:
        k = self.degree
        return np.array([np.mean(self.knots[i+1:i+k+1]) for i in range(self.n_basis)], dtype=float)


@dataclass(frozen=True)
class LevelConstrainedSpline:
    """Linear parameterization c=p*level+N*z enforcing B(start)c=level."""
    basis: CubicBSplineBasis

    def __post_init__(self):
        b0 = np.asarray(self.basis.basis(self.basis.start), dtype=float).reshape(-1)
        norm2 = float(np.dot(b0,b0))
        if norm2 <= 1e-14:
            raise ValueError("degenerate start basis")
        p = b0/norm2
        _,_,vh = np.linalg.svd(b0.reshape(1,-1), full_matrices=True)
        N = vh[1:].T
        object.__setattr__(self,"p",p)
        object.__setattr__(self,"N",N)
        object.__setattr__(self,"n_free",N.shape[1])

    def coefficients(self, join_level: float, z: np.ndarray) -> np.ndarray:
        z=np.asarray(z,dtype=float)
        if z.shape != (self.n_free,):
            raise ValueError(f"z must have shape {(self.n_free,)}")
        return self.p*join_level + self.N@z

    def coefficient_jacobian_wrt_z(self) -> np.ndarray:
        return self.N

    def coefficient_jacobian_wrt_level(self) -> np.ndarray:
        return self.p
