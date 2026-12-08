from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Mapping


@dataclass(frozen=True)
class RateFixing:
    fixing_date: date
    rate: float


@dataclass(frozen=True)
class FundingEventWindow:
    start: date
    end: date
    name: str = ""


@dataclass(frozen=True)
class MarketSnapshot:
    valuation_date: date
    fed_funds_futures: tuple = field(default_factory=tuple)
    sofr_futures: tuple = field(default_factory=tuple)
    sofr_swaps: tuple = field(default_factory=tuple)
    realized_effr: Mapping[date, float] = field(default_factory=dict)
    realized_sofr: Mapping[date, float] = field(default_factory=dict)
    overnight_effr: float | None = None
    overnight_sofr: float | None = None
    fomc_effective_dates: tuple[date, ...] = field(default_factory=tuple)
    funding_event_windows: tuple[FundingEventWindow, ...] = field(default_factory=tuple)
