from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Iterable


@dataclass(frozen=True)
class BusinessCalendar:
    """Weekend calendar plus an explicit holiday set.

    Production use should supply the correct SOFR and Fed Funds holiday sets.
    Keeping holidays explicit avoids silently hard-coding a possibly incorrect
    SIFMA/Federal-Reserve calendar convention.
    """

    holidays: frozenset[date] = field(default_factory=frozenset)
    weekend: frozenset[int] = field(default_factory=lambda: frozenset({5, 6}))

    @classmethod
    def from_holidays(cls, holidays: Iterable[date]) -> "BusinessCalendar":
        return cls(frozenset(holidays))

    def is_business_day(self, d: date) -> bool:
        return d.weekday() not in self.weekend and d not in self.holidays

    def following(self, d: date) -> date:
        x = d
        while not self.is_business_day(x):
            x += timedelta(days=1)
        return x

    def preceding(self, d: date) -> date:
        x = d
        while not self.is_business_day(x):
            x -= timedelta(days=1)
        return x

    def modified_following(self, d: date) -> date:
        f = self.following(d)
        return f if f.month == d.month else self.preceding(d)

    def business_days(self, start: date, end: date) -> list[date]:
        out: list[date] = []
        d = start
        while d < end:
            if self.is_business_day(d):
                out.append(d)
            d += timedelta(days=1)
        return out

    def next_business_day(self, d: date) -> date:
        return self.following(d + timedelta(days=1))
