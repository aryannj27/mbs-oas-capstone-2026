from __future__ import annotations

import numpy as np


def central_difference_jacobian(fun, x: np.ndarray, step: float = 1e-6) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    y0 = np.atleast_1d(fun(x))
    J = np.empty((len(y0), len(x)), dtype=float)
    for j in range(len(x)):
        h = step * max(1.0, abs(x[j]))
        xp = x.copy(); xp[j] += h
        xm = x.copy(); xm[j] -= h
        J[:, j] = (np.atleast_1d(fun(xp)) - np.atleast_1d(fun(xm))) / (2.0 * h)
    return J
