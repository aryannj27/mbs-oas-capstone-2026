from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .dates import model_time
from .instruments import SofrSwap


@dataclass(frozen=True)
class SofrSwapPricer:
    valuation_date: object

    def fixed_annuity(self, curve, swap: SofrSwap) -> float:
        return float(sum(
            p.accrual_fraction * curve.discount(model_time(self.valuation_date, p.payment_date))
            for p in swap.fixed_periods
        ))

    def floating_pv(self, curve, swap: SofrSwap) -> float:
        pv = 0.0
        for p in swap.float_periods:
            t0 = model_time(self.valuation_date, p.accrual_start)
            t1 = model_time(self.valuation_date, p.accrual_end)
            tp = model_time(self.valuation_date, p.payment_date)
            fwd = curve.simple_forward(t0, t1, p.accrual_fraction)
            pv += p.accrual_fraction * fwd * curve.discount(tp)
        return float(pv)

    def par_rate(self, curve, swap: SofrSwap) -> float:
        ann = self.fixed_annuity(curve, swap)
        if ann <= 0:
            raise ValueError("nonpositive swap annuity")
        return self.floating_pv(curve, swap) / ann

    def npv(self, curve, swap: SofrSwap, fixed_rate: float | None = None, notional: float = 1.0) -> float:
        k = swap.fixed_rate if fixed_rate is None else fixed_rate
        return notional * (self.floating_pv(curve, swap) - k * self.fixed_annuity(curve, swap))

    def par_rate_spline_jacobian(self, curve, swap: SofrSwap) -> np.ndarray:
        """Analytic derivative of par rate wrt full spline coefficients.

        This works for general fixed and floating payment schedules. The short
        front end is held fixed; discount-factor derivatives before the join are zero.
        """
        n = curve.spline_basis.n_basis
        ann = 0.0
        dann = np.zeros(n)
        float_pv = 0.0
        dfloat = np.zeros(n)

        for p in swap.fixed_periods:
            tp = model_time(self.valuation_date, p.payment_date)
            Pp = curve.discount(tp)
            dPp = curve.spline_discount_jacobian(tp)
            ann += p.accrual_fraction * Pp
            dann += p.accrual_fraction * dPp

        for p in swap.float_periods:
            t0 = model_time(self.valuation_date, p.accrual_start)
            t1 = model_time(self.valuation_date, p.accrual_end)
            tp = model_time(self.valuation_date, p.payment_date)
            P0 = curve.discount(t0)
            P1 = curve.discount(t1)
            Pp = curve.discount(tp)
            dP0 = curve.spline_discount_jacobian(t0)
            dP1 = curve.spline_discount_jacobian(t1)
            dPp = curve.spline_discount_jacobian(tp)
            alpha = p.accrual_fraction
            fwd = (P0 / P1 - 1.0) / alpha
            dfwd = (dP0 / P1 - (P0 / (P1 * P1)) * dP1) / alpha
            float_pv += alpha * fwd * Pp
            dfloat += alpha * (dfwd * Pp + fwd * dPp)

        return (dfloat * ann - float_pv * dann) / (ann * ann)
