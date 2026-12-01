from __future__ import annotations

from datetime import date


def act365f(start: date, end: date) -> float:
    return (end - start).days / 365.0


def act360(start: date, end: date) -> float:
    return (end - start).days / 360.0


def calendar_days(start: date, end: date) -> int:
    return (end - start).days
