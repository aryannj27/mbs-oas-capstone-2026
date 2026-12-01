from datetime import date

import numpy as np

from sofr_curve.calendars import BusinessCalendar
from sofr_curve.hybrid_curve import PiecewiseFlatForwardCurve
from sofr_curve.instruments import SofrFuture
from sofr_curve.sofr_futures import decompose_sofr_future, projected_remaining_sofr_rate


def test_started_future_separates_realized_and_remaining_factors():
    cal = BusinessCalendar()
    future = SofrFuture(date(2026, 3, 18), date(2026, 6, 17), 96.35, contract_code="SFRH26")
    valuation = date(2026, 5, 1)
    fixings = {date(2026, 3, 18): 0.036}
    d = date(2026, 3, 19)
    while d <= valuation:
        if d.weekday() < 5:
            fixings[d] = 0.036
        d = date.fromordinal(d.toordinal() + 1)

    split = decompose_sofr_future(future, valuation, cal, fixings)
    assert split.realized_days == 44
    assert split.remaining_days == 47
    assert split.realized_factor > 1.0
    reconstructed = split.realized_factor * (
        1.0 + split.implied_remaining_futures_rate * split.remaining_days / 360.0
    )
    assert abs(reconstructed - split.quoted_full_factor) < 1e-14

    curve = PiecewiseFlatForwardCurve(np.array([0.0, 1.0]), np.array([0.04]))
    model = projected_remaining_sofr_rate(split, valuation, curve)
    assert 0.039 < model < 0.041
