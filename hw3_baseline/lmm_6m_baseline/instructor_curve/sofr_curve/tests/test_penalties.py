import numpy as np

from sofr_curve.bspline_basis import CubicBSplineBasis
from sofr_curve.penalty_matrices import roughness_matrix


def fit_polynomial_coefficients(basis, fn):
    x = np.linspace(basis.start, basis.end, 501)
    c, *_ = np.linalg.lstsq(basis.basis(x), fn(x), rcond=None)
    return c


def test_penalty_null_spaces():
    b = CubicBSplineBasis(2.0, 12.0, 0.5)
    R2 = roughness_matrix(b, 2, 2.0, 12.0)
    R3 = roughness_matrix(b, 3, 2.0, 12.0)

    c_lin = fit_polynomial_coefficients(b, lambda x: 0.03 + 0.001*x)
    c_quad = fit_polynomial_coefficients(b, lambda x: 0.03 + 0.001*x - 1e-5*x*x)
    c_cubic = fit_polynomial_coefficients(b, lambda x: 0.03 + 0.001*x - 1e-5*x*x + 1e-6*x**3)

    assert c_lin @ R2 @ c_lin < 1e-15
    assert c_quad @ R3 @ c_quad < 1e-15
    assert c_cubic @ R3 @ c_cubic > 1e-12
