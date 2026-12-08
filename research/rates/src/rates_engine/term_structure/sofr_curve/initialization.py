from __future__ import annotations

import numpy as np

from .bspline_basis import LevelConstrainedSpline


def constant_forward_initial_z(param: LevelConstrainedSpline, join_level: float) -> np.ndarray:
    c_target = np.full(param.basis.n_basis, join_level, dtype=float)
    c0 = param.p * join_level
    return param.N.T @ (c_target - c0)
