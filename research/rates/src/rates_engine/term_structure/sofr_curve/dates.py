from __future__ import annotations

from datetime import date, timedelta
from dateutil.relativedelta import relativedelta

from .calendars import BusinessCalendar
from .daycount import act365f


def model_time(valuation_date: date, d: date) -> float:
    return act365f(valuation_date, d)


def month_start(d: date) -> date:
    return date(d.year, d.month, 1)


def next_month_start(d: date) -> date:
    return month_start(d) + relativedelta(months=1)


def iter_calendar_days(start: date, end: date):
    d = start
    while d < end:
        yield d
        d += timedelta(days=1)


def generate_schedule(
    start: date,
    end: date,
    frequency_months: int,
    calendar: BusinessCalendar,
    convention: str = "modified_following",
) -> list[date]:
    if end <= start:
        raise ValueError("end must be after start")
    unadjusted = [start]
    d = start
    while True:
        nxt = d + relativedelta(months=frequency_months)
        if nxt >= end:
            unadjusted.append(end)
            break
        unadjusted.append(nxt)
        d = nxt
    adjust = getattr(calendar, convention)
    adjusted = [unadjusted[0]] + [adjust(x) for x in unadjusted[1:]]
    # Keep schedule strictly increasing after adjustment.
    for a, b in zip(adjusted[:-1], adjusted[1:]):
        if b <= a:
            raise ValueError("business-day adjustment produced non-increasing schedule")
    return adjusted
