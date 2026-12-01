from datetime import date

from sofr_curve.calendars import BusinessCalendar
from sofr_curve.daycount import act360, act365f
from sofr_curve.dates import generate_schedule


def test_daycounts_and_schedule():
    assert abs(act365f(date(2024, 1, 1), date(2025, 1, 1)) - 366/365) < 1e-14
    assert abs(act360(date(2024, 1, 1), date(2024, 7, 1)) - 182/360) < 1e-14
    cal = BusinessCalendar()
    s = generate_schedule(date(2026, 1, 2), date(2028, 1, 2), 12, cal)
    assert s[0] == date(2026, 1, 2)
    assert s[-1] >= date(2028, 1, 2)
    assert all(b > a for a, b in zip(s[:-1], s[1:]))
