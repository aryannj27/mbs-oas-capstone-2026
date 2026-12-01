from __future__ import annotations

from dataclasses import dataclass, asdict
from datetime import date
import json
import numpy as np


@dataclass(frozen=True)
class CurveState:
    valuation_date: str
    effr_step_levels: tuple[float, ...]
    sofr_effr_basis_levels: tuple[float, ...]
    funding_event_adjustments: tuple[float, ...]
    convexity_sigma: float
    spline_coefficients: tuple[float, ...]
    spline_free_parameters: tuple[float, ...]
    diagnostics: dict

    @classmethod
    def from_calibration(cls, snapshot, result) -> "CurveState":
        return cls(
            valuation_date=snapshot.valuation_date.isoformat(),
            effr_step_levels=tuple(map(float, result.effr.curve.levels)),
            sofr_effr_basis_levels=tuple(map(float, result.sofr_basis.basis_levels)),
            funding_event_adjustments=tuple(map(float, result.sofr_basis.event_amplitudes)),
            convexity_sigma=float(result.convexity.sigma),
            spline_coefficients=tuple(map(float, result.spline.coefficients)),
            spline_free_parameters=tuple(map(float, result.spline.free_parameters)),
            diagnostics=dict(result.diagnostics),
        )

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, path=None, indent: int = 2) -> str:
        text = json.dumps(self.to_dict(), indent=indent, sort_keys=True)
        if path is not None:
            with open(path, "w", encoding="utf-8") as f:
                f.write(text)
        return text
