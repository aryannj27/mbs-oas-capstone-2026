from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from bisect import bisect_right

import numpy as np
from scipy.linalg import lstsq

from .instruments import FedFundsFuture
from .dates import iter_calendar_days


@dataclass(frozen=True)
class DateStepCurve:
    """Piecewise-constant rate curve on date intervals [edge_i, edge_{i+1})."""

    edges: tuple[date, ...]
    levels: np.ndarray

    def __post_init__(self):
        if len(self.edges) != len(self.levels) + 1:
            raise ValueError("edges must have len(levels)+1 elements")
        if any(b <= a for a, b in zip(self.edges[:-1], self.edges[1:])):
            raise ValueError("edges must be strictly increasing")

    def interval_index(self, d: date) -> int:
        i = bisect_right(self.edges, d) - 1
        if i < 0 or i >= len(self.levels):
            raise ValueError(f"date {d} outside step-curve domain")
        return i

    def rate(self, d: date) -> float:
        return float(self.levels[self.interval_index(d)])


@dataclass(frozen=True)
class EffrFrontendResult:
    curve: DateStepCurve
    design_matrix: np.ndarray
    rhs: np.ndarray
    residuals: np.ndarray
    rank: int
    condition_number: float
    quote_sensitivities: np.ndarray


def build_event_edges(
    valuation_date: date,
    fomc_effective_dates: tuple[date, ...] | list[date],
    horizon_end: date,
) -> tuple[date, ...]:
    if horizon_end <= valuation_date:
        raise ValueError("horizon_end must be after valuation_date")
    internal = sorted({d for d in fomc_effective_dates if valuation_date < d < horizon_end})
    return tuple([valuation_date, *internal, horizon_end])


def _latest_fixing_on_or_before(fixings: dict[date, float], d: date) -> float:
    candidates = [k for k in fixings.keys() if k <= d]
    if not candidates:
        raise KeyError(f"No fixing available on or before {d}")
    return float(fixings[max(candidates)])


def _interval_index(edges: tuple[date, ...], d: date) -> int:
    i = bisect_right(edges, d) - 1
    if i < 0 or i >= len(edges) - 1:
        raise ValueError(f"date {d} outside event edges")
    return i


class FedFundsFrontendCalibrator:
    """Infer expected EFFR levels on FOMC event intervals from Fed Funds futures."""

    def __init__(self, valuation_date: date, weak_lambda: float = 1e-8):
        self.valuation_date = valuation_date
        self.weak_lambda = weak_lambda

    def design_system(
        self,
        futures: tuple[FedFundsFuture, ...] | list[FedFundsFuture],
        event_edges: tuple[date, ...],
        realized_effr: dict[date, float] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        realized_effr = realized_effr or {}
        n = len(event_edges) - 1
        A = np.zeros((len(futures), n), dtype=float)
        b = np.zeros(len(futures), dtype=float)
        w = np.zeros(len(futures), dtype=float)

        for k, fut in enumerate(futures):
            total_days = (fut.end_date - fut.start_date).days
            if total_days <= 0:
                raise ValueError("Fed Funds future has nonpositive delivery interval")
            realized_sum = 0.0
            for d in iter_calendar_days(fut.start_date, fut.end_date):
                if d < self.valuation_date:
                    realized_sum += _latest_fixing_on_or_before(realized_effr, d)
                else:
                    j = _interval_index(event_edges, d)
                    A[k, j] += 1.0 / total_days
            b[k] = fut.implied_rate - realized_sum / total_days
            w[k] = max(float(fut.weight), 0.0)
        return A, b, w

    def calibrate(
        self,
        futures: tuple[FedFundsFuture, ...] | list[FedFundsFuture],
        fomc_effective_dates: tuple[date, ...] | list[date],
        horizon_end: date,
        realized_effr: dict[date, float] | None = None,
    ) -> EffrFrontendResult:
        edges = build_event_edges(self.valuation_date, fomc_effective_dates, horizon_end)
        A, b, w = self.design_system(futures, edges, realized_effr)
        sw = np.sqrt(np.maximum(w, 0.0))
        Aw = sw[:, None] * A
        bw = sw * b

        n = A.shape[1]
        if n > 1 and self.weak_lambda > 0:
            # Weak first-difference regularizer only for underdetermined/ill-conditioned cases.
            D = np.zeros((n - 1, n))
            for i in range(n - 1):
                D[i, i] = -1.0
                D[i, i + 1] = 1.0
            A_aug = np.vstack([Aw, np.sqrt(self.weak_lambda) * D])
            b_aug = np.concatenate([bw, np.zeros(n - 1)])
        else:
            A_aug, b_aug = Aw, bw

        levels, _, rank_aug, _ = lstsq(A_aug, b_aug)
        residuals = A @ levels - b
        rank = int(np.linalg.matrix_rank(Aw))
        svals = np.linalg.svd(Aw, compute_uv=False)
        condition = float(np.inf if len(svals) == 0 or svals[-1] <= 1e-15 else svals[0] / svals[-1])

        # Local sensitivity of levels to raw quote-rate changes; pseudo-inverse is robust to rectangular A.
        pinv = np.linalg.pinv(Aw)
        sensitivities = pinv @ np.diag(sw)
        curve = DateStepCurve(edges=edges, levels=np.asarray(levels, dtype=float))
        return EffrFrontendResult(
            curve=curve,
            design_matrix=A,
            rhs=b,
            residuals=residuals,
            rank=rank,
            condition_number=condition,
            quote_sensitivities=sensitivities,
        )
