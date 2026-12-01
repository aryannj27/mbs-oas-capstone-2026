import numpy as np

from sofr_curve.bspline_basis import CubicBSplineBasis, LevelConstrainedSpline
from sofr_curve.hybrid_curve import PiecewiseFlatForwardCurve, HybridForwardCurve


def test_constant_forward_discount_and_join():
    r = 0.04
    short = PiecewiseFlatForwardCurve(np.array([0.0, 1.0, 2.0]), np.array([r, r]))
    basis = CubicBSplineBasis(2.0, 12.0, 0.5)
    param = LevelConstrainedSpline(basis)
    c_target = np.full(basis.n_basis, r)
    z = param.N.T @ (c_target - param.p * r)
    c = param.coefficients(r, z)
    curve = HybridForwardCurve(short, basis, c)

    x = np.array([0.5, 2.0, 3.0, 7.0, 12.0])
    assert np.max(np.abs(curve.discount(x) - np.exp(-r*x))) < 2e-12
    assert abs(curve.forward(2.0) - r) < 1e-14
    assert abs(basis.basis(2.0) @ c - r) < 1e-14
