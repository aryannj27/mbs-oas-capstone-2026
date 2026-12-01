from datetime import date
from dateutil.relativedelta import relativedelta
import numpy as np

from sofr_curve.bspline_basis import CubicBSplineBasis, LevelConstrainedSpline
from sofr_curve.calendars import BusinessCalendar
from sofr_curve.hybrid_curve import PiecewiseFlatForwardCurve, HybridForwardCurve
from sofr_curve.instruments import make_sofr_swap
from sofr_curve.swap_pricer import SofrSwapPricer


def test_swap_par_rate_and_jacobian():
    vd = date(2026, 1, 2)
    cal = BusinessCalendar()
    short = PiecewiseFlatForwardCurve(np.array([0.0, 1.0, 2.0]), np.array([0.04, 0.039]))
    basis = CubicBSplineBasis(2.0, 12.0, 0.5)
    param = LevelConstrainedSpline(basis)
    x = np.linspace(2, 12, 100)
    target = 0.039 - 0.0002*(x-2) - 5e-6*(x-2)**2
    rhs = target - basis.basis(x) @ (param.p * short.join_rate)
    z, *_ = np.linalg.lstsq(basis.basis(x) @ param.N, rhs, rcond=None)
    c = param.coefficients(short.join_rate, z)
    curve = HybridForwardCurve(short, basis, c)

    swap = make_sofr_swap(vd, vd + relativedelta(years=7), 0.0, cal)
    pricer = SofrSwapPricer(vd)
    k = pricer.par_rate(curve, swap)
    assert abs(pricer.npv(curve, swap, fixed_rate=k)) < 1e-13

    analytic = pricer.par_rate_spline_jacobian(curve, swap)
    fd = np.zeros_like(analytic)
    h = 1e-7
    for j in range(len(c)):
        cp = c.copy(); cp[j] += h
        cm = c.copy(); cm[j] -= h
        # For arbitrary full-coefficient bumps, bypass exact-join constructor by
        # pairing each bumped spline with a matching last short rate.
        sp = PiecewiseFlatForwardCurve(short.edges, np.array([0.04, float(basis.basis(2.0) @ cp)]))
        sm = PiecewiseFlatForwardCurve(short.edges, np.array([0.04, float(basis.basis(2.0) @ cm)]))
        kp = pricer.par_rate(HybridForwardCurve(sp, basis, cp), swap)
        km = pricer.par_rate(HybridForwardCurve(sm, basis, cm), swap)
        # Analytic derivative holds short curve fixed, so coefficient directions
        # affecting the join level are not comparable. Project those out below.
        fd[j] = (kp-km)/(2*h)

    # Compare only null-space directions that preserve join level.
    A = analytic @ param.N
    F = fd @ param.N
    assert np.max(np.abs(A-F)) < 2e-6
