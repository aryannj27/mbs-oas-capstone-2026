import numpy as np

from sofr_curve.bspline_basis import CubicBSplineBasis
from sofr_curve.penalty_matrices import forward_difference_matrix, terminal_slope_matrix


def test_forward_difference_penalty_zero_for_no_change():
    basis = CubicBSplineBasis(2.0, 30.0, 0.5)
    R = forward_difference_matrix(basis, 2.0, 30.0)
    d = np.zeros(basis.n_basis)
    assert abs(float(d @ R @ d)) < 1e-14


def test_terminal_slope_penalty_zero_for_constant_forward():
    basis = CubicBSplineBasis(2.0, 30.0, 0.5)
    R = terminal_slope_matrix(basis, 25.0, 30.0, power=2.0)
    # Partition of unity: equal coefficients produce a constant forward curve.
    c = np.full(basis.n_basis, 0.04)
    assert abs(float(c @ R @ c)) < 1e-9


def test_terminal_slope_penalty_positive_for_sloped_forward():
    basis = CubicBSplineBasis(2.0, 30.0, 0.5)
    R = terminal_slope_matrix(basis, 25.0, 30.0, power=2.0)
    x = basis.greville_abscissae()
    c = 0.03 + 0.001 * x
    assert float(c @ R @ c) > 0.0
