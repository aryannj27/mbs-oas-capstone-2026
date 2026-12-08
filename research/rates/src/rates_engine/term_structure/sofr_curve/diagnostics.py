from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class ConditionDiagnostics:
    singular_values: np.ndarray
    condition_number: float
    normal_condition_number: float


def condition_diagnostics(J: np.ndarray) -> ConditionDiagnostics:
    J = np.asarray(J, dtype=float)
    s = np.linalg.svd(J, compute_uv=False)
    if len(s) == 0 or s[-1] <= 1e-15:
        cond = np.inf
    else:
        cond = float(s[0] / s[-1])
    normal = np.inf if not np.isfinite(cond) else float(cond * cond)
    return ConditionDiagnostics(singular_values=s, condition_number=cond, normal_condition_number=normal)


def roughness_value(R: np.ndarray, c: np.ndarray) -> float:
    c = np.asarray(c, dtype=float)
    return float(c @ np.asarray(R, dtype=float) @ c)
