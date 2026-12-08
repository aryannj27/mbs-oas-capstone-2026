from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import numpy as np

from .fedfunds_frontend import DateStepCurve


@dataclass(frozen=True)
class FundingEvent:
    start: date
    end: date
    amplitude: float = 0.0
    name: str = ""

    def active(self, d: date) -> bool:
        return self.start <= d < self.end


@dataclass(frozen=True)
class SofrFrontendCurve:
    effr: DateStepCurve
    basis_levels: np.ndarray
    funding_events: tuple[FundingEvent, ...] = ()

    def __post_init__(self):
        if len(self.basis_levels) != len(self.effr.levels):
            raise ValueError("basis_levels must match EFFR intervals")

    @property
    def edges(self):
        return self.effr.edges

    def structural_basis(self, d: date) -> float:
        return float(self.basis_levels[self.effr.interval_index(d)])

    def event_basis(self, d: date) -> float:
        return float(sum(ev.amplitude for ev in self.funding_events if ev.active(d)))

    def rate(self, d: date) -> float:
        return self.effr.rate(d) + self.structural_basis(d) + self.event_basis(d)


def basis_regularization_residuals(
    basis_levels: np.ndarray,
    long_run_basis: float,
    lambda_smooth: float,
    lambda_terminal: float,
) -> np.ndarray:
    basis_levels = np.asarray(basis_levels, dtype=float)
    parts = []
    if len(basis_levels) > 1 and lambda_smooth > 0:
        parts.append(np.sqrt(lambda_smooth) * np.diff(basis_levels))
    if lambda_terminal > 0:
        # Increasing terminal pull: the far intervals are most strongly tied to s_infinity.
        weights = np.linspace(0.1, 1.0, len(basis_levels))
        parts.append(np.sqrt(lambda_terminal * weights) * (basis_levels - long_run_basis))
    return np.concatenate(parts) if parts else np.zeros(0)
