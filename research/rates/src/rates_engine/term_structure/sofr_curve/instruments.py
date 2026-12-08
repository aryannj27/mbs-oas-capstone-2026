from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Optional


@dataclass(frozen=True)
class FedFundsFuture:
    start_date: date
    end_date: date
    price: float
    weight: float = 1.0
    bid: Optional[float] = None
    ask: Optional[float] = None
    contract_code: str = ""

    @property
    def implied_rate(self) -> float:
        return (100.0 - self.price) / 100.0


@dataclass(frozen=True)
class SofrFuture:
    reference_start: date
    reference_end: date
    price: float
    liquidity_weight: float = 1.0
    bid: Optional[float] = None
    ask: Optional[float] = None
    contract_code: str = ""

    @property
    def futures_rate(self) -> float:
        return (100.0 - self.price) / 100.0


@dataclass(frozen=True)
class CashflowPeriod:
    accrual_start: date
    accrual_end: date
    payment_date: date
    accrual_fraction: float


@dataclass(frozen=True)
class SofrSwap:
    effective_date: date
    maturity_date: date
    fixed_rate: float
    fixed_periods: tuple[CashflowPeriod, ...]
    float_periods: tuple[CashflowPeriod, ...]
    weight: float = 1.0
    bid: Optional[float] = None
    ask: Optional[float] = None
    name: str = ""



def make_sofr_swap(
    effective_date: date,
    maturity_date: date,
    fixed_rate: float,
    calendar,
    fixed_frequency_months: int = 12,
    float_frequency_months: int = 12,
    weight: float = 1.0,
    bid: float | None = None,
    ask: float | None = None,
    name: str = "",
) -> SofrSwap:
    from .dates import generate_schedule
    from .daycount import act360

    def periods(freq):
        sched = generate_schedule(effective_date, maturity_date, freq, calendar)
        return tuple(
            CashflowPeriod(a, b, b, act360(a, b))
            for a, b in zip(sched[:-1], sched[1:])
        )

    return SofrSwap(
        effective_date=effective_date,
        maturity_date=maturity_date,
        fixed_rate=fixed_rate,
        fixed_periods=periods(fixed_frequency_months),
        float_periods=periods(float_frequency_months),
        weight=weight,
        bid=bid,
        ask=ask,
        name=name,
    )
