from __future__ import annotations

from dataclasses import replace
from datetime import date
from dateutil.relativedelta import relativedelta
import numpy as np

from .bspline_basis import CubicBSplineBasis, LevelConstrainedSpline
from .calendars import BusinessCalendar
from .convexity import QuadraticHullConvexity
from .dates import iter_calendar_days, model_time
from .fedfunds_frontend import DateStepCurve
from .hybrid_curve import PiecewiseFlatForwardCurve, HybridForwardCurve
from .instruments import FedFundsFuture, SofrFuture, make_sofr_swap
from .market_data import MarketSnapshot
from .sofr_futures import pure_forward_compounded_rate
from .swap_pricer import SofrSwapPricer


def _month_average_step(curve: DateStepCurve, start: date, end: date) -> float:
    vals = [curve.rate(d) for d in iter_calendar_days(start, end)]
    return float(np.mean(vals))


def build_synthetic_snapshot(
    valuation_date: date = date(2026, 1, 2),
    spline_end_years: float = 12.0,
    convexity_sigma: float = 0.01,
):
    """Create internally consistent synthetic instruments and the true curve.

    The synthetic long-end instantaneous forward is quadratic, so the f''' penalty
    is exactly aligned with the data-generating curve.
    """
    cal = BusinessCalendar()
    front_end_date = valuation_date + relativedelta(years=2)
    fomc_dates = tuple(valuation_date + relativedelta(months=3 * k) for k in range(1, 8))
    edges = (valuation_date,) + fomc_dates + (front_end_date,)
    effr_levels = np.array([0.0400, 0.0395, 0.0390, 0.0385, 0.0380, 0.0378, 0.0376, 0.0375])
    effr = DateStepCurve(edges, effr_levels)
    basis_spread = 0.0006
    sofr_levels = effr_levels + basis_spread
    times = np.array([model_time(valuation_date, d) for d in edges])
    short = PiecewiseFlatForwardCurve(times, sofr_levels)

    basis = CubicBSplineBasis(2.0, spline_end_years, 0.5)
    param = LevelConstrainedSpline(basis)
    grid = np.linspace(2.0, spline_end_years, 8 * int(spline_end_years - 2.0) + 1)
    x = grid - 2.0
    f_target = short.join_rate - 0.00020 * x - 0.000005 * x * x
    rhs = f_target - basis.basis(grid) @ (param.p * short.join_rate)
    z, *_ = np.linalg.lstsq(basis.basis(grid) @ param.N, rhs, rcond=None)
    coeff = param.coefficients(short.join_rate, z)
    true_curve = HybridForwardCurve(short, basis, coeff)

    # Monthly Fed Funds futures through 2Y.
    ff = []
    m = date(valuation_date.year, valuation_date.month, 1)
    if m < valuation_date:
        m += relativedelta(months=1)
    while m < front_end_date:
        e = min(m + relativedelta(months=1), front_end_date)
        avg = _month_average_step(effr, m, e)
        ff.append(FedFundsFuture(m, e, 100.0 - 100.0 * avg, weight=1.0, contract_code=m.strftime("FF%Y%m")))
        m = e

    # Quarterly SOFR futures from 3M through ~5.5Y or spline end.
    conv = QuadraticHullConvexity(convexity_sigma)
    sr3 = []
    qstart = valuation_date + relativedelta(months=3)
    max_end = valuation_date + relativedelta(months=int(min(5.5, spline_end_years - 0.25) * 12))
    while qstart + relativedelta(months=3) <= max_end:
        qend = qstart + relativedelta(months=3)
        dummy = SofrFuture(qstart, qend, 100.0, 1.0, contract_code=qstart.strftime("SR3%Y%m"))
        fwd = pure_forward_compounded_rate(dummy, valuation_date, true_curve)
        t1 = model_time(valuation_date, qstart); t2 = model_time(valuation_date, qend)
        fut_rate = fwd + float(conv.adjustment(t1, t2))
        sr3.append(replace(dummy, price=100.0 - 100.0 * fut_rate))
        qstart = qend

    # OIS swaps.
    pricer = SofrSwapPricer(valuation_date)
    maturities = [2, 3, 4, 5, 7, 10]
    maturities = [y for y in maturities if y <= spline_end_years - 0.05]
    swaps = []
    for y in maturities:
        mat = valuation_date + relativedelta(years=y)
        dummy = make_sofr_swap(valuation_date, mat, 0.0, cal, name=f"{y}Y")
        k = pricer.par_rate(true_curve, dummy)
        swaps.append(replace(dummy, fixed_rate=k))

    snapshot = MarketSnapshot(
        valuation_date=valuation_date,
        fed_funds_futures=tuple(ff),
        sofr_futures=tuple(sr3),
        sofr_swaps=tuple(swaps),
        realized_effr={},
        realized_sofr={},
        fomc_effective_dates=fomc_dates,
    )
    return snapshot, true_curve, convexity_sigma
