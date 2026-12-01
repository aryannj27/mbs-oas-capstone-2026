import numpy as np
from scipy.integrate import quad

from sofr_curve.bspline_basis import CubicBSplineBasis


def test_partition_of_unity_and_integral():
    b = CubicBSplineBasis(2.0, 12.0, 0.5)
    x = np.linspace(2.0, 12.0, 101)
    B = b.basis(x)
    assert np.max(np.abs(B.sum(axis=1) - 1.0)) < 1e-12

    j = min(5, b.n_basis - 1)
    analytic = b.integral(2.0, 7.3)[j]
    numeric = quad(lambda t: b.basis(t)[j], 2.0, 7.3, epsabs=1e-12)[0]
    assert abs(analytic - numeric) < 3e-10
