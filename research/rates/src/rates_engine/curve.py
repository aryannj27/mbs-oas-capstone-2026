"""Discount curves and annual fixed-leg conventions."""
from dataclasses import dataclass

import numpy as np

from .config import TERMINAL


@dataclass(frozen=True)
class DiscountCurve:
    times: np.ndarray
    discounts: np.ndarray

    def __call__(self, maturities):
        maturities = np.asarray(maturities, dtype=float)
        if np.any(~np.isfinite(maturities)) or np.any(maturities < 0):
            raise ValueError("Discount maturities must be finite and nonnegative")
        logp = np.log(self.discounts)
        tail = (logp[-1] - logp[-2]) / (self.times[-1] - self.times[-2])
        # The last quarterly instantaneous forward remains flat past 30Y.
        return np.exp(np.interp(maturities, self.times, logp)
                      + tail * np.maximum(maturities - self.times[-1], 0))


def fixed_schedule(start, end):
    """Annual payments from the swap start, with a final stub if needed."""
    payments = start + np.arange(1, int(np.floor(end - start + 1e-10)) + 1)
    if not payments.size or not np.isclose(payments[-1], end, rtol=0, atol=1e-10):
        payments = np.r_[payments, end]
    return payments, np.diff(np.r_[start, payments])


def forwards(discount, grid):
    bonds = discount(grid)
    return (bonds[:-1] / bonds[1:] - 1) / np.diff(grid)


class AnnualCurve:
    """Co-terminal annual states and the half-year-start swap."""

    def __init__(self, discount, starts):
        self.discount = discount
        self.nodes = np.r_[starts, TERMINAL]
        self.initial_bonds = discount(self.nodes) / discount(TERMINAL)
        self.schedules = [fixed_schedule(start, TERMINAL) for start in starts]
        dates, self.stub_accruals = self.schedules[0]
        self.stub_map = self.mapping(dates)
        self.initial_rates = np.array([
            (discount(start) - discount(TERMINAL)) / (discount(dates) @ accruals)
            for start, (dates, accruals) in zip(starts, self.schedules)
        ])

    def mapping(self, dates):
        dates = np.asarray(dates, dtype=float)
        if np.any(dates < self.nodes[0]) or np.any(dates > self.nodes[-1]):
            raise ValueError("Bond maturity lies outside the SMM tenor grid")
        hi = np.searchsorted(self.nodes, dates)
        lo = np.where(np.isclose(self.nodes[hi], dates, rtol=0, atol=1e-10),
                      hi, np.maximum(hi - 1, 0))
        span = self.nodes[hi] - self.nodes[lo]
        w = np.divide(dates - self.nodes[lo], span, out=np.zeros_like(dates), where=span > 0)
        initial_interpolated = self.interpolate(self.initial_bonds, (lo, hi, w, 1))
        correction = self.discount(dates) / self.discount(TERMINAL) / initial_interpolated
        return lo, hi, w, correction

    @staticmethod
    def interpolate(bonds, mapping):
        lo, hi, w, correction = mapping
        return correction * np.exp((1 - w) * np.log(bonds[..., lo]) + w * np.log(bonds[..., hi]))

    def reconstruct(self, rates):
        """Reconstruct terminal-normalized bonds for initial-state sensitivities."""
        bonds = np.ones(len(rates) + 1)
        annuity = 0.0
        for i in range(len(rates) - 1, 0, -1):
            annuity += bonds[i + 1]
            bonds[i] = 1 + rates[i] * annuity
        bonds[0] = 1 + rates[0] * (self.interpolate(bonds, self.stub_map) @ self.stub_accruals)
        return bonds
