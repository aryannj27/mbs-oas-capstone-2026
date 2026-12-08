from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import numpy as np

from .calendars import BusinessCalendar
from .daycount import act360
from .dates import model_time
from .instruments import SofrFuture


@dataclass(frozen=True)
class SofrFutureDecomposition:
    """Realized/unrealized decomposition of an SR3 reference quarter.

    Rates are decimal annualized rates on an ACT/360 basis.  Factors are the
    associated compounded accumulation factors over their calendar-day spans.
    """

    projected_start: date
    reference_end: date
    total_days: int
    realized_days: int
    remaining_days: int
    quoted_full_rate: float
    quoted_full_factor: float
    realized_factor: float
    implied_remaining_futures_rate: float


def decompose_sofr_future(
    future: SofrFuture,
    valuation_date: date,
    calendar: BusinessCalendar,
    realized_sofr: dict[date, float] | None = None,
) -> SofrFutureDecomposition:
    """Separate a quoted SR3 rate into settled and unsettled components.

    For a started contract, the quoted full-quarter accumulation factor is
    divided by the factor already fixed from daily SOFR.  The residual factor
    is then expressed as an annualized rate over the remaining reference days.
    This is the rate that should be compared with a projected curve rate.
    """
    realized_sofr = realized_sofr or {}
    fixing_dates = calendar.business_days(future.reference_start, future.reference_end)
    if not fixing_dates:
        raise ValueError("No business-day fixing dates in SOFR future interval")

    total_days = (future.reference_end - future.reference_start).days
    if total_days <= 0:
        raise ValueError("SOFR future has a nonpositive reference interval")

    realized_factor = 1.0
    realized_days = 0
    projected_start = future.reference_end
    for d in fixing_dates:
        nxt = min(calendar.next_business_day(d), future.reference_end)
        if nxt <= d:
            continue
        if d < valuation_date:
            r = _latest_fixing_on_or_before(realized_sofr, d)
            realized_factor *= 1.0 + act360(d, nxt) * r
            realized_days += (nxt - d).days
        else:
            projected_start = d
            break

    remaining_days = (future.reference_end - projected_start).days
    full_factor = 1.0 + future.futures_rate * total_days / 360.0
    if full_factor <= 0.0 or realized_factor <= 0.0:
        raise ValueError("Invalid SOFR futures accumulation factor")
    if remaining_days <= 0:
        remaining_rate = 0.0
    else:
        remaining_factor = full_factor / realized_factor
        remaining_rate = (remaining_factor - 1.0) * 360.0 / remaining_days

    return SofrFutureDecomposition(
        projected_start=projected_start,
        reference_end=future.reference_end,
        total_days=total_days,
        realized_days=realized_days,
        remaining_days=remaining_days,
        quoted_full_rate=future.futures_rate,
        quoted_full_factor=full_factor,
        realized_factor=float(realized_factor),
        implied_remaining_futures_rate=float(remaining_rate),
    )


def projected_remaining_sofr_rate(
    decomposition: SofrFutureDecomposition,
    valuation_date: date,
    curve,
) -> float:
    """Curve-implied compounded rate for only the unsettled SR3 interval."""
    if decomposition.remaining_days <= 0:
        return 0.0
    t1 = model_time(valuation_date, decomposition.projected_start)
    t2 = model_time(valuation_date, decomposition.reference_end)
    factor = curve.discount(t1) / curve.discount(t2)
    return float((factor - 1.0) * 360.0 / decomposition.remaining_days)


def _latest_fixing_on_or_before(fixings: dict[date, float], d: date) -> float:
    candidates = [k for k in fixings if k <= d]
    if not candidates:
        raise KeyError(f"No SOFR fixing available on or before {d}")
    return float(fixings[max(candidates)])


def compounded_sofr_rate(
    future: SofrFuture,
    valuation_date: date,
    curve,
    calendar: BusinessCalendar,
    realized_sofr: dict[date, float] | None = None,
) -> float:
    """Model/realized compounded SOFR rate for an SR3 reference interval.

    Realized business-day fixings are used when fixing_date < valuation_date.
    Future fixing intervals are projected from discount-factor ratios.
    """
    realized_sofr = realized_sofr or {}
    fixing_dates = calendar.business_days(future.reference_start, future.reference_end)
    if not fixing_dates:
        raise ValueError("No business-day fixing dates in SOFR future interval")

    log_acc = 0.0
    total_days = (future.reference_end - future.reference_start).days
    for d in fixing_dates:
        nxt = min(calendar.next_business_day(d), future.reference_end)
        if nxt <= d:
            continue
        alpha = act360(d, nxt)
        if d < valuation_date:
            r = _latest_fixing_on_or_before(realized_sofr, d)
        else:
            t1 = model_time(valuation_date, d)
            t2 = model_time(valuation_date, nxt)
            r = curve.simple_forward(t1, t2, alpha)
        log_acc += np.log1p(alpha * r)
    return float(np.expm1(log_acc) * 360.0 / total_days)


def pure_forward_compounded_rate(future: SofrFuture, valuation_date: date, curve) -> float:
    """Projected compounded forward for a fully future reference interval.

    With one internally consistent deterministic curve, daily simple forwards
    telescope to P(T1)/P(T2), so this is exact and much faster than day-by-day
    projection when no fixings have occurred.
    """
    T1 = model_time(valuation_date, future.reference_start)
    T2 = model_time(valuation_date, future.reference_end)
    D = (future.reference_end - future.reference_start).days
    return float((curve.discount(T1) / curve.discount(T2) - 1.0) * 360.0 / D)
