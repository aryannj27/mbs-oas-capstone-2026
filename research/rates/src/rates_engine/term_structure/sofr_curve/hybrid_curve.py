from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .bspline_basis import CubicBSplineBasis


@dataclass(frozen=True)
class PiecewiseFlatForwardCurve:
    edges: np.ndarray
    rates: np.ndarray

    def __post_init__(self):
        edges = np.asarray(self.edges, dtype=float)
        rates = np.asarray(self.rates, dtype=float)
        if len(edges) != len(rates) + 1:
            raise ValueError("edges must have len(rates)+1")
        if abs(edges[0]) > 1e-12:
            raise ValueError("short curve must begin at T=0")
        if np.any(np.diff(edges) <= 0):
            raise ValueError("edges must be increasing")
        object.__setattr__(self, "edges", edges)
        object.__setattr__(self, "rates", rates)

    @property
    def end(self) -> float:
        return float(self.edges[-1])

    @property
    def join_rate(self) -> float:
        return float(self.rates[-1])

    def forward(self, t):
        a = np.asarray(t, dtype=float)
        scalar = a.ndim == 0
        flat = np.atleast_1d(a)
        idx = np.searchsorted(self.edges, flat, side="right") - 1
        idx = np.where(np.isclose(flat, self.end), len(self.rates) - 1, idx)
        if np.any(idx < 0) or np.any(idx >= len(self.rates)):
            raise ValueError("time outside short-curve domain")
        out = self.rates[idx]
        return float(out[0]) if scalar else out.reshape(a.shape)

    def integral(self, t):
        a = np.asarray(t, dtype=float)
        scalar = a.ndim == 0
        flat = np.atleast_1d(a)
        if np.any(flat < -1e-12) or np.any(flat > self.end + 1e-12):
            raise ValueError("time outside short-curve domain")
        widths = np.diff(self.edges)
        cum = np.concatenate([[0.0], np.cumsum(widths * self.rates)])
        out = np.empty_like(flat)
        for k, x in enumerate(flat):
            if np.isclose(x, self.end):
                out[k] = cum[-1]
                continue
            j = np.searchsorted(self.edges, x, side="right") - 1
            j = max(j, 0)
            out[k] = cum[j] + self.rates[j] * (x - self.edges[j])
        return float(out[0]) if scalar else out.reshape(a.shape)

    def discount(self, t):
        return np.exp(-self.integral(t))

    def simple_forward(self, t1: float, t2: float, accrual_fraction: float) -> float:
        if t2 <= t1 or accrual_fraction <= 0:
            raise ValueError("invalid forward interval")
        return float((self.discount(t1) / self.discount(t2) - 1.0) / accrual_fraction)


@dataclass(frozen=True)
class HybridForwardCurve:
    short_curve: PiecewiseFlatForwardCurve
    spline_basis: CubicBSplineBasis
    coefficients: np.ndarray

    def __post_init__(self):
        c = np.asarray(self.coefficients, dtype=float)
        if c.shape != (self.spline_basis.n_basis,):
            raise ValueError("coefficient dimension mismatch")
        if abs(self.short_curve.end - self.spline_basis.start) > 1e-10:
            raise ValueError("short curve and spline must meet at same join time")
        join = float(self.spline_basis.basis(self.spline_basis.start) @ c)
        if abs(join - self.short_curve.join_rate) > 1e-8:
            raise ValueError("spline level is not continuous at join")
        object.__setattr__(self, "coefficients", c)
        object.__setattr__(self, "_p_join", float(self.short_curve.discount(self.short_curve.end)))

    @property
    def join_time(self) -> float:
        return self.short_curve.end

    def forward(self, t, derivative_order: int = 0):
        a = np.asarray(t, dtype=float)
        scalar = a.ndim == 0
        flat = np.atleast_1d(a)
        out = np.empty_like(flat)
        left = flat <= self.join_time + 1e-14
        right = ~left
        if derivative_order == 0:
            if np.any(left):
                out[left] = np.asarray(self.short_curve.forward(flat[left]))
            if np.any(right):
                xr = flat[right]
                inside = xr <= self.spline_basis.end + 1e-14
                vals = np.empty_like(xr)
                if np.any(inside):
                    vals[inside] = self.spline_basis.basis(xr[inside]) @ self.coefficients
                if np.any(~inside):
                    # Calendar-adjusted 30Y swap cashflows can lie a few days
                    # beyond 30.0 ACT/365F.  Preserve the exact Treasury 30Y
                    # spline domain and extend the terminal forward flat only
                    # for instrument pricing beyond the production endpoint.
                    vals[~inside] = float(self.spline_basis.basis(self.spline_basis.end) @ self.coefficients)
                out[right] = vals
        else:
            # Piecewise-flat front-end derivatives are zero away from jumps.
            if np.any(left):
                out[left] = 0.0
            if np.any(right):
                xr = flat[right]
                inside = xr <= self.spline_basis.end + 1e-14
                vals = np.zeros_like(xr)
                if np.any(inside):
                    vals[inside] = self.spline_basis.derivative(xr[inside], derivative_order) @ self.coefficients
                # Flat terminal pricing extension has zero maturity derivative.
                out[right] = vals
        return float(out[0]) if scalar else out.reshape(a.shape)

    def discount(self, t):
        a = np.asarray(t, dtype=float)
        scalar = a.ndim == 0
        flat = np.atleast_1d(a)
        out = np.empty_like(flat)
        left = flat <= self.join_time + 1e-14
        right = ~left
        if np.any(left):
            out[left] = np.asarray(self.short_curve.discount(flat[left]))
        if np.any(right):
            xr = flat[right]
            inside = xr <= self.spline_basis.end + 1e-14
            vals = np.empty_like(xr)
            if np.any(inside):
                I = self.spline_basis.integrated_from_start(xr[inside])
                vals[inside] = self._p_join * np.exp(-(I @ self.coefficients))
            if np.any(~inside):
                Iend = np.asarray(self.spline_basis.integrated_from_start(self.spline_basis.end), dtype=float).reshape(-1)
                fend = float(self.spline_basis.basis(self.spline_basis.end) @ self.coefficients)
                base = float(self._p_join * np.exp(-(Iend @ self.coefficients)))
                vals[~inside] = base * np.exp(-fend * (xr[~inside] - self.spline_basis.end))
            out[right] = vals
        return float(out[0]) if scalar else out.reshape(a.shape)

    def simple_forward(self, t1: float, t2: float, accrual_fraction: float) -> float:
        if t2 <= t1 or accrual_fraction <= 0:
            raise ValueError("invalid forward interval")
        return float((self.discount(t1) / self.discount(t2) - 1.0) / accrual_fraction)

    def spline_discount_jacobian(self, t) -> np.ndarray:
        """Derivative w.r.t. full spline coefficient vector, holding short curve fixed."""
        a = np.asarray(t, dtype=float)
        scalar = a.ndim == 0
        flat = np.atleast_1d(a)
        J = np.zeros((len(flat), self.spline_basis.n_basis))
        right = flat > self.join_time + 1e-14
        if np.any(right):
            xr = flat[right]
            P = np.asarray(self.discount(xr), dtype=float)
            inside = xr <= self.spline_basis.end + 1e-14
            Iall = np.empty((len(xr), self.spline_basis.n_basis), dtype=float)
            if np.any(inside):
                Iall[inside, :] = self.spline_basis.integrated_from_start(xr[inside])
            if np.any(~inside):
                Iend = np.asarray(self.spline_basis.integrated_from_start(self.spline_basis.end), dtype=float).reshape(-1)
                Bend = np.asarray(self.spline_basis.basis(self.spline_basis.end), dtype=float).reshape(-1)
                Iall[~inside, :] = Iend[None, :] + (xr[~inside] - self.spline_basis.end)[:, None] * Bend[None, :]
            J[right, :] = -P[:, None] * Iall
        return J[0] if scalar else J
